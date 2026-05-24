// PyTorch C++ extension wrapper for Craftax CUDA kernels
#include <torch/extension.h>
#include "craftax.cuh"

// Forward declare kernels
extern "C" __global__ void reset_kernel(EnvState* states, float* obs, int num_envs, uint64_t seed);
extern "C" __global__ void step_kernel(EnvState* states, const int32_t* actions, float* obs, float* rewards, int8_t* dones, int num_envs, uint64_t reset_seed);
extern "C" __global__ void step_only_kernel(EnvState* states, const int32_t* actions, float* rewards, int8_t* dones, int num_envs);
extern "C" __global__ void autoreset_obs_kernel(EnvState* states, const int8_t* dones, float* obs, int num_envs, uint64_t reset_seed);
extern "C" __global__ void transpose_obs_kernel(const float* obs_t, float* obs, int num_envs);
extern "C" __global__ void get_maps_kernel(const EnvState* states, int8_t* out, int num_envs);
extern "C" __global__ void sample_prng_kernel(const EnvState* states, float* out, int num_envs, int n_per_env);

#include "craftax.cu"

static_assert(sizeof(EnvState) < 16384, "EnvState too large");

// Compile-time switch: when 1, skip the explicit (OBS_DIM, num_envs) ->
// (num_envs, OBS_DIM) transpose pass and return obs_t.t() as a
// non-contiguous view. Validate.py and bench.py work with non-contiguous
// observations because they only call .reshape() / .cpu() / element
// access (all of which copy / handle strides automatically). When 0, run
// the tiled transpose kernel and return a contiguous obs.
#ifndef CRAFTAX_OBS_RETURN_VIEW
#define CRAFTAX_OBS_RETURN_VIEW 1
#endif

class CraftaxEnv {
public:
    torch::Tensor states;
    torch::Tensor obs_t;      // (OBS_DIM, num_envs) — kernels write here.
    torch::Tensor obs;        // (num_envs, OBS_DIM) — what consumers see.
                              // When CRAFTAX_OBS_RETURN_VIEW=1, this is a
                              // non-contiguous .t() view of obs_t.
                              // Otherwise it's a separate contiguous tensor
                              // that transpose_obs_kernel copies obs_t into.
    torch::Tensor rewards;
    torch::Tensor dones;
    int num_envs;
    uint64_t seed;
    uint64_t step_count;
    bool use_split_kernels;

    CraftaxEnv(int num_envs_, uint64_t seed_)
        : num_envs(num_envs_), seed(seed_), step_count(0), use_split_kernels(true) {

        auto opts_byte = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
        auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
        auto opts_i8 = torch::TensorOptions().dtype(torch::kInt8).device(torch::kCUDA);

        int state_bytes = sizeof(EnvState) * num_envs;
        states = torch::zeros({state_bytes}, opts_byte);
        obs_t = torch::zeros({OBS_DIM, num_envs}, opts_f32);
#if CRAFTAX_OBS_RETURN_VIEW
        // Non-owning .t() view; shares storage with obs_t, no extra alloc.
        obs = obs_t.t();
#else
        obs = torch::zeros({num_envs, OBS_DIM}, opts_f32);
#endif
        rewards = torch::zeros({num_envs}, opts_f32);
        dones = torch::zeros({num_envs}, opts_i8);
    }

    void maybe_launch_transpose() {
#if !CRAFTAX_OBS_RETURN_VIEW
        // 32x32 tiles; ceil-div over (num_envs, OBS_DIM).
        const int TILE = 32;
        dim3 block_dim(TILE, TILE);
        dim3 grid_dim((num_envs + TILE - 1) / TILE,
                      (OBS_DIM   + TILE - 1) / TILE);
        transpose_obs_kernel<<<grid_dim, block_dim>>>(
            obs_t.data_ptr<float>(),
            obs.data_ptr<float>(),
            num_envs
        );
#endif
    }

    torch::Tensor reset() {
        int block = 256;
        int grid = (num_envs + block - 1) / block;
        reset_kernel<<<grid, block>>>(
            (EnvState*)states.data_ptr(),
            obs_t.data_ptr<float>(),
            num_envs, seed
        );
        maybe_launch_transpose();
        step_count = 0;
        return obs;
    }

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> step(torch::Tensor actions) {
        TORCH_CHECK(actions.device().is_cuda(), "actions must be on CUDA");
        TORCH_CHECK(actions.dtype() == torch::kInt32, "actions must be int32");

        step_count++;
        int block = 256;
        int grid = (num_envs + block - 1) / block;
        // Smaller block for autoreset_obs_kernel: at low num_envs the launch
        // grid is tiny (4 blocks for NE=1024), so smaller blocks expose more
        // parallelism. With transposed coalesced stores, warp-aligned blocks
        // of 64 keep the same store coalescing properties (32-thread warps
        // still write 32 contiguous floats) but quadruple the grid count.
        int obs_block = 32;
        int obs_grid = (num_envs + obs_block - 1) / obs_block;
        uint64_t reset_seed = seed + step_count * 1000000ULL;

        if (use_split_kernels) {
            // Split: step logic first (uniform work), then autoreset+obs (divergent)
            step_only_kernel<<<grid, block>>>(
                (EnvState*)states.data_ptr(),
                actions.data_ptr<int32_t>(),
                rewards.data_ptr<float>(),
                dones.data_ptr<int8_t>(),
                num_envs
            );
            autoreset_obs_kernel<<<obs_grid, obs_block>>>(
                (EnvState*)states.data_ptr(),
                dones.data_ptr<int8_t>(),
                obs_t.data_ptr<float>(),
                num_envs, reset_seed
            );
            maybe_launch_transpose();
        } else {
            // Legacy fused step_kernel now also writes the (OBS_DIM, num_envs)
            // transposed layout into obs_t (consistent with the split path).
            step_kernel<<<grid, block>>>(
                (EnvState*)states.data_ptr(),
                actions.data_ptr<int32_t>(),
                obs_t.data_ptr<float>(),
                rewards.data_ptr<float>(),
                dones.data_ptr<int8_t>(),
                num_envs, reset_seed
            );
            maybe_launch_transpose();
        }
        return {obs, rewards, dones};
    }

    int get_obs_dim() { return OBS_DIM; }
    int get_num_actions() { return NUM_ACTIONS; }
    int get_num_envs() { return num_envs; }
    int get_state_size() { return (int)sizeof(EnvState); }

    // Returns the unpacked block grid for every env: (num_envs, MAP_SIZE, MAP_SIZE) int8.
    // Used by validate.py Phase 6 (block-histogram chi-square).
    torch::Tensor get_maps() {
        auto opts_i8 = torch::TensorOptions().dtype(torch::kInt8).device(torch::kCUDA);
        auto out = torch::zeros({num_envs, MAP_SIZE, MAP_SIZE}, opts_i8);
        int block = 256;
        int grid = (num_envs + block - 1) / block;
        get_maps_kernel<<<grid, block>>>(
            (const EnvState*)states.data_ptr(),
            out.data_ptr<int8_t>(),
            num_envs
        );
        return out;
    }

    // Pulls n_per_env uniform samples from each env's rand_f without
    // perturbing the live RNG state. Used by validate.py Phase 7
    // (PRNG uniformity + serial correlation).
    torch::Tensor sample_prng(int n_per_env) {
        TORCH_CHECK(n_per_env > 0, "n_per_env must be positive");
        auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
        auto out = torch::zeros({num_envs, n_per_env}, opts_f32);
        int block = 256;
        int grid = (num_envs + block - 1) / block;
        sample_prng_kernel<<<grid, block>>>(
            (const EnvState*)states.data_ptr(),
            out.data_ptr<float>(),
            num_envs, n_per_env
        );
        return out;
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "craftax.cu: CUDA Craftax-Classic (17 actions, 22 achievements, "
              "single 64x64 map). This is Craftax-Classic, NOT Craftax-Full.";
    pybind11::class_<CraftaxEnv>(m, "CraftaxEnv",
        "Batched CUDA Craftax-Classic environment. Classic, not Full: 17 actions, "
        "22 achievements, single 64x64 map, no dungeon floors/potions/enchant/bosses.")
        .def(pybind11::init<int, uint64_t>(), pybind11::arg("num_envs") = 4096, pybind11::arg("seed") = 42)
        .def("reset", &CraftaxEnv::reset)
        .def("step", &CraftaxEnv::step)
        .def("get_obs_dim", &CraftaxEnv::get_obs_dim)
        .def("get_num_actions", &CraftaxEnv::get_num_actions)
        .def("get_num_envs", &CraftaxEnv::get_num_envs)
        .def("get_state_size", &CraftaxEnv::get_state_size)
        .def("get_maps", &CraftaxEnv::get_maps)
        .def("sample_prng", &CraftaxEnv::sample_prng)
        .def_readonly("obs", &CraftaxEnv::obs)
        .def_readonly("rewards", &CraftaxEnv::rewards)
        .def_readonly("dones", &CraftaxEnv::dones)
        .def_readwrite("use_split_kernels", &CraftaxEnv::use_split_kernels);
}
