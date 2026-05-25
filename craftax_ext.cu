// PyTorch C++ extension wrapper for Craftax CUDA kernels
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <vector>
#include "craftax.cuh"

// Forward declare kernels
extern "C" __global__ void reset_kernel(EnvState* states, float* obs, int num_envs, uint64_t seed);
extern "C" __global__ void step_kernel(EnvState* states, const int32_t* actions, float* obs, float* rewards, int8_t* dones, int num_envs, uint64_t reset_seed);
extern "C" __global__ void step_only_kernel(EnvState* states, const int32_t* actions, float* rewards, int8_t* dones, int32_t* done_indices, int32_t* num_done, int num_envs);
extern "C" __global__ void step_only_kernel_warp(EnvState* states, const int32_t* actions, float* rewards, int8_t* dones, int32_t* done_indices, int32_t* num_done, int num_envs);
extern "C" __global__ void autoreset_obs_kernel(EnvState* states, const int8_t* dones, float* obs, int num_envs, uint64_t reset_seed);
extern "C" __global__ void worldgen_done_kernel(EnvState* states, const int32_t* done_indices, const int32_t* num_done, int num_envs, const uint64_t* reset_seed_ptr);
extern "C" __global__ void obs_only_kernel(const EnvState* states, float* obs, int num_envs, int32_t* num_done, uint64_t* reset_seed_ptr);
extern "C" __global__ void get_maps_kernel(const EnvState* states, int8_t* out, int num_envs);
extern "C" __global__ void sample_prng_kernel(const EnvState* states, float* out, int num_envs, int n_per_env);

#include "craftax.cu"

static_assert(sizeof(EnvState) < 16384, "EnvState too large");

// Compile-time switch: when 1, capture the step()'s 3-kernel + cub launch
// sequence as a CUDA graph and replay it via cudaGraphLaunch. Saves
// ~5us per launched kernel of host-side launch overhead — at NE=4096
// where the step body costs ~170us this is a meaningful fraction. The
// graph is instantiated lazily on the first step() call.
#ifndef CRAFTAX_STEP_USE_GRAPH
#define CRAFTAX_STEP_USE_GRAPH 1
#endif

// Helper: throw on cudaError_t errors with a contextual message.
#define CRAFTAX_CHECK_CUDA(call, what)                                      \
    do {                                                                    \
        cudaError_t _err = (call);                                          \
        TORCH_CHECK(_err == cudaSuccess, what ": ",                         \
                    cudaGetErrorName(_err), " (", (int)_err, "): ",         \
                    cudaGetErrorString(_err));                              \
    } while (0)

class CraftaxEnv {
public:
    torch::Tensor states;
    // (num_envs, OBS_DIM_PADDED) — kernels write here. OBS_DIM_PADDED=1348
    // is OBS_DIM rounded up to a multiple of 4 so each env's row starts
    // at a 16-byte boundary. Enables float4 STG.E.128 stores in the
    // build_observation_tile_v4 grid phase. Public 'obs' is a slice.
    torch::Tensor obs_storage;
    torch::Tensor obs;        // (num_envs, OBS_DIM) — sliced view consumers see.
                              // Shares storage with obs_storage; the 3
                              // padding floats per env are invisible.
    torch::Tensor rewards;
    torch::Tensor dones;
    // Compaction buffers for the split-kernel autoreset path:
    //   done_indices[0..num_done) — env-ids of envs flagged done last step
    //   num_done                  — single int32 written by step_only_kernel atomicAdd
    //   reset_seed_buf            — single uint64 advanced by obs_only_kernel each step
    torch::Tensor done_indices;
    torch::Tensor num_done;
    // Device-side reset_seed counter, advanced by obs_only_kernel each
    // step. Stable pointer means worldgen_done_kernel doesn't need a
    // per-step cudaGraphExecKernelNodeSetParams host call.
    torch::Tensor reset_seed_buf;
    int num_envs;
    uint64_t seed;
    uint64_t step_count;
    bool use_split_kernels;

    // ---------- CUDA-graph capture of the step() body ----------
    //
    // bench.py drives ~4000 env.step() calls per benchmark in a tight
    // Python loop. Each call dispatches 4 device operations
    //   step_only_kernel -> cub::DeviceSelect::Flagged
    //                    -> worldgen_done_kernel -> obs_only_kernel
    // plus a memcpy for the user's `actions` tensor. Host-side launch
    // overhead per kernel is ~5us — at NE=4096 the step body is ~170us
    // so launch overhead is a measurable fraction. Replacing per-step
    // launches with a single cudaGraphLaunch collapses the per-step
    // host work into one driver round-trip.
    //
    // Capture invariants:
    //   - All persistent buffers (states, rewards, dones, done_indices,
    //     num_done, cub_temp, obs_t, actions_stable) are torch tensors
    //     owned by this object — their data_ptr is stable for the env's
    //     lifetime, so we can bake them into kernel-node params at
    //     capture and reuse for every replay.
    //   - The user's `actions` tensor is *not* under our control: PPO
    //     mode reallocates it every step, and validate.py creates a new
    //     tensor for every step. We side-step that by copying user
    //     actions into our own `actions_stable` buffer with a
    //     cudaMemcpyAsync that runs on the per-env capture stream
    //     *outside* the captured graph (between user-stream sync and
    //     graph launch). The captured kernel reads from `actions_stable`,
    //     whose pointer is fixed for the env's lifetime.
    //   - `reset_seed = seed + step_count * 1e6` changes every step. It
    //     is baked into the worldgen_done_kernel node params at capture
    //     time; we patch it before each launch via
    //     cudaGraphExecKernelNodeSetParams on `worldgen_node_`.
    //
    // We use a *dedicated* CUDA stream for capture/replay: PyTorch's
    // current CUDA stream is the legacy default stream (handle = 0x0)
    // by default, which CUDA refuses to capture (cudaErrorIllegalState).
    // The capture stream is rendezvoused with the user's stream via
    // events at the start (wait for user actions to be live) and end
    // (signal that obs/rewards/dones writes are complete).
    bool graph_initialized_ = false;
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t graph_exec_ = nullptr;
    cudaStream_t graph_stream_ = nullptr;
    cudaEvent_t  user_to_graph_ = nullptr;  // user stream -> graph stream
    cudaEvent_t  graph_to_user_ = nullptr;  // graph stream -> user stream
    // Handle of the worldgen_done_kernel node inside the captured
    // graph; remembered at capture time so we can update reset_seed
    // via cudaGraphExecKernelNodeSetParams without re-walking the
    // graph every step.
    cudaGraphNode_t worldgen_node_ = nullptr;
    // Persistent storage backing the kernelParams pointer-array stored
    // inside cudaKernelNodeParams. We only mutate the reset_seed slot;
    // the pointer-arg slots are stable for the env's lifetime.
    EnvState*       wg_arg_states_         = nullptr;
    const int32_t*  wg_arg_done_idx_       = nullptr;
    const int32_t*  wg_arg_num_done_       = nullptr;
    int             wg_arg_num_envs_       = 0;
    const uint64_t* wg_arg_reset_seed_ptr_ = nullptr;
    void* wg_kernel_args_[5] = {nullptr};
    cudaKernelNodeParams wg_kparams_{};
    // Captured-step kernel node + its parameters. We patch the
    // `actions` pointer in this node when the user passes a tensor
    // whose data_ptr differs from what we last captured — which lets
    // us skip the per-step actions memcpy (~5us/step at NE=4096) for
    // the bench loop where the same actions tensor is reused.
    cudaGraphNode_t step_node_ = nullptr;
    EnvState*       so_arg_states_   = nullptr;
    const int32_t*  so_arg_actions_  = nullptr;
    float*          so_arg_rewards_  = nullptr;
    int8_t*         so_arg_dones_    = nullptr;
    int32_t*        so_arg_done_idx_ = nullptr;
    int32_t*        so_arg_num_done_ = nullptr;
    int             so_arg_num_envs_ = 0;
    void* so_kernel_args_[7] = {nullptr};
    cudaKernelNodeParams so_kparams_{};
    // Cached pointer of the most recent user actions. If the next
    // step's actions.data_ptr() matches we skip the
    // ExecKernelNodeSetParams call — bench reuses the same tensor.
    const int32_t* last_actions_ptr_ = nullptr;

    CraftaxEnv(int num_envs_, uint64_t seed_)
        : num_envs(num_envs_), seed(seed_), step_count(0), use_split_kernels(true) {

        auto opts_byte = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
        auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
        auto opts_i8 = torch::TensorOptions().dtype(torch::kInt8).device(torch::kCUDA);
        auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);

        int state_bytes = sizeof(EnvState) * num_envs;
        states = torch::zeros({state_bytes}, opts_byte);
        // Padded storage so each env's obs row is 16-byte aligned for
        // float4 stores. Public 'obs' is a slice of the first OBS_DIM
        // columns; padding floats are invisible to consumers.
        obs_storage = torch::zeros({num_envs, OBS_DIM_PADDED}, opts_f32);
        obs = obs_storage.slice(/*dim=*/1, /*start=*/0, /*end=*/OBS_DIM);
        rewards = torch::zeros({num_envs}, opts_f32);
        dones = torch::zeros({num_envs}, opts_i8);
        done_indices = torch::zeros({num_envs}, opts_i32);
        num_done = torch::zeros({1}, opts_i32);
        // Device-side reset_seed counter. Initialised to seed + 1e6 (the
        // value the FIRST worldgen_done_kernel will read); obs_only_kernel
        // increments after each step. Pointer is stable across replays.
        auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
        reset_seed_buf = torch::full({1}, (int64_t)(seed + 1000000ULL), opts_i64);

#if CRAFTAX_STEP_USE_GRAPH
        // Dedicated stream for capture/replay (legacy default stream
        // can't be captured). Non-blocking so it doesn't gate on the
        // legacy stream — we explicitly cross-sync via events.
        CRAFTAX_CHECK_CUDA(
            cudaStreamCreateWithFlags(&graph_stream_, cudaStreamNonBlocking),
            "cudaStreamCreateWithFlags(graph_stream_) failed");
        CRAFTAX_CHECK_CUDA(
            cudaEventCreateWithFlags(&user_to_graph_, cudaEventDisableTiming),
            "cudaEventCreateWithFlags(user_to_graph_) failed");
        CRAFTAX_CHECK_CUDA(
            cudaEventCreateWithFlags(&graph_to_user_, cudaEventDisableTiming),
            "cudaEventCreateWithFlags(graph_to_user_) failed");
#endif
    }

    ~CraftaxEnv() {
#if CRAFTAX_STEP_USE_GRAPH
        if (graph_exec_) cudaGraphExecDestroy(graph_exec_);
        if (graph_)      cudaGraphDestroy(graph_);
        if (graph_to_user_) cudaEventDestroy(graph_to_user_);
        if (user_to_graph_) cudaEventDestroy(user_to_graph_);
        if (graph_stream_)  cudaStreamDestroy(graph_stream_);
#endif
    }

    // Reset/autoreset launch shape: warp-per-env block. One block has
    // RESET_BLOCK_THREADS threads = RESET_WARPS_PER_BLOCK warps; each
    // warp builds one env's obs cooperatively. Shared memory: 63 cells
    // * 2 bytes * RESET_WARPS_PER_BLOCK warps.
    static constexpr int RESET_BLOCK_THREADS = 256;
    static constexpr int RESET_WARPS_PER_BLOCK = RESET_BLOCK_THREADS / 32;
    static constexpr int RESET_SHMEM_BYTES = 63 * sizeof(CellInfo) * RESET_WARPS_PER_BLOCK;

    // obs-only launch shape: block-per-env, one warp per block. 1323
    // grid features + 22 tail features = 1345; the 32-thread tile
    // covers them with float4 grid stores + scalar tail.
    static constexpr int OBS_TILE_THREADS = 32;
    static constexpr int OBS_TILE_SHMEM = 63 * sizeof(CellInfo);

    torch::Tensor reset() {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        int reset_grid = (num_envs + RESET_WARPS_PER_BLOCK - 1) / RESET_WARPS_PER_BLOCK;
        reset_kernel<<<reset_grid, RESET_BLOCK_THREADS, RESET_SHMEM_BYTES, stream>>>(
            (EnvState*)states.data_ptr(),
            obs_storage.data_ptr<float>(),
            num_envs, seed
        );
        step_count = 0;
        // Reset the device-side reset_seed counter to its initial value
        // (matching what the first step's worldgen would compute).
        int64_t init_val = (int64_t)(seed + 1000000ULL);
        cudaMemcpyAsync(reset_seed_buf.data_ptr(), &init_val, sizeof(int64_t),
                        cudaMemcpyHostToDevice, stream);
        // Also reset num_done to 0 so the first step's atomicAdd starts fresh.
        cudaMemsetAsync(num_done.data_ptr<int32_t>(), 0, sizeof(int32_t), stream);
        return obs;
    }

    // Launch the 3-kernel split-kernel sequence on the given stream.
    // Reads actions from `actions_ptr`. Used both during graph capture
    // (stream is in capture mode) and from the eager fallback path.
    //
    // No more cub::DeviceSelect call: step_only_kernel does atomicAdd
    // compaction directly into done_indices, so the host launches only
    // 3 kernels per step (step -> worldgen -> obs) and the captured
    // graph has no DeviceCompactInit nodes.
    //
    // No more cudaMemsetAsync(num_done, 0) here: obs_only_kernel resets
    // num_done at end of each step. Initial state set in ctor / reset().
    //
    // No more reset_seed parameter: reset_seed lives in reset_seed_buf
    // (a device int64 advanced by obs_only_kernel each step) and is
    // read by worldgen_done_kernel via reset_seed_ptr.
    void launch_split_kernels(cudaStream_t stream,
                              const int32_t* actions_ptr) {
        // Two step kernels with different layouts:
        //  - step_only_kernel_warp: block=32 warp-per-env, smem-stages
        //    one EnvState per warp; lane 0 runs the serial step against
        //    the smem copy. Wins at low NE where the per-thread layout
        //    couldn't fill the GPU (NE=4096 occupancy was 2.97pct).
        //  - step_only_kernel: block=64 thread-per-env, plain gmem
        //    accesses with rng hoist. Wins at high NE where the 32x
        //    extra parallelism beats the per-env smem speedup.
        // Threshold (8192 envs) chosen so each kernel runs in its sweet
        // spot. At 8192 the warp variant covers half the GPU's
        // thread-block headroom; above that the thread variant has
        // enough envs to saturate.
        constexpr int WARP_THRESHOLD = 8192;
        // obs-only: block-per-env, 1 warp/block, with cell-info shmem.
        int obs_grid = num_envs;

        if (num_envs <= WARP_THRESHOLD) {
            int block = 32;
            int grid = num_envs;
            step_only_kernel_warp<<<grid, block, 0, stream>>>(
                (EnvState*)states.data_ptr(),
                actions_ptr,
                rewards.data_ptr<float>(),
                dones.data_ptr<int8_t>(),
                done_indices.data_ptr<int32_t>(),
                num_done.data_ptr<int32_t>(),
                num_envs
            );
        } else {
            int block = 64;
            int grid = (num_envs + block - 1) / block;
            step_only_kernel<<<grid, block, 0, stream>>>(
                (EnvState*)states.data_ptr(),
                actions_ptr,
                rewards.data_ptr<float>(),
                dones.data_ptr<int8_t>(),
                done_indices.data_ptr<int32_t>(),
                num_done.data_ptr<int32_t>(),
                num_envs
            );
        }
        int wg_grid = num_envs < 256 ? num_envs : 256;
        worldgen_done_kernel<<<wg_grid, 512, 0, stream>>>(
            (EnvState*)states.data_ptr(),
            done_indices.data_ptr<int32_t>(),
            num_done.data_ptr<int32_t>(),
            num_envs, (const uint64_t*)reset_seed_buf.data_ptr()
        );
        obs_only_kernel<<<obs_grid, OBS_TILE_THREADS, OBS_TILE_SHMEM, stream>>>(
            (EnvState*)states.data_ptr(),
            obs_storage.data_ptr<float>(),
            num_envs,
            num_done.data_ptr<int32_t>(),
            (uint64_t*)reset_seed_buf.data_ptr()
        );
    }

#if CRAFTAX_STEP_USE_GRAPH
    // Build the captured graph by stream-capturing
    // launch_split_kernels on graph_stream_. Identifies the
    // step_only_kernel node by walking the captured graph and matching
    // the function symbol; caches that handle so we can patch
    // actions when the user passes a tensor with a different data_ptr.
    //
    // The worldgen_done_kernel node no longer needs per-step patching:
    // its reset_seed is read from a stable device pointer that
    // obs_only_kernel advances each step.
    void build_graph(const int32_t* initial_actions_ptr) {
        // Begin capture. ThreadLocal mode keeps the capture local to
        // this host thread — torch's caching allocator can do
        // allocations on side streams in other threads, which would
        // pollute Global capture.
        CRAFTAX_CHECK_CUDA(
            cudaStreamBeginCapture(graph_stream_, cudaStreamCaptureModeThreadLocal),
            "cudaStreamBeginCapture failed");

        launch_split_kernels(graph_stream_, initial_actions_ptr);

        CRAFTAX_CHECK_CUDA(
            cudaStreamEndCapture(graph_stream_, &graph_),
            "cudaStreamEndCapture failed");

        // Walk the captured graph to find the step_only_kernel node.
        // Match by function symbol so positional indexing is robust.
        size_t num_nodes = 0;
        CRAFTAX_CHECK_CUDA(
            cudaGraphGetNodes(graph_, nullptr, &num_nodes),
            "cudaGraphGetNodes(count) failed");
        std::vector<cudaGraphNode_t> nodes(num_nodes);
        CRAFTAX_CHECK_CUDA(
            cudaGraphGetNodes(graph_, nodes.data(), &num_nodes),
            "cudaGraphGetNodes(fill) failed");

        worldgen_node_ = nullptr;
        step_node_ = nullptr;
        for (size_t i = 0; i < num_nodes; ++i) {
            cudaGraphNodeType type = cudaGraphNodeTypeEmpty;
            if (cudaGraphNodeGetType(nodes[i], &type) != cudaSuccess) continue;
            if (type != cudaGraphNodeTypeKernel) continue;
            cudaKernelNodeParams params{};
            if (cudaGraphKernelNodeGetParams(nodes[i], &params) != cudaSuccess) continue;
            if (params.func == (void*)worldgen_done_kernel) {
                worldgen_node_ = nodes[i];
            } else if (params.func == (void*)step_only_kernel ||
                       params.func == (void*)step_only_kernel_warp) {
                step_node_ = nodes[i];
            }
        }
        TORCH_CHECK(step_node_ != nullptr,
                    "did not find step_only_kernel node in captured graph");

        // Pre-fill the step_only kernel-node params we'll patch when
        // the user passes an actions tensor with a different data_ptr.
        // signature: step_only_kernel(states, actions, rewards, dones,
        //                              done_indices, num_done, num_envs)
        so_arg_states_   = (EnvState*)states.data_ptr();
        so_arg_actions_  = initial_actions_ptr;
        so_arg_rewards_  = rewards.data_ptr<float>();
        so_arg_dones_    = dones.data_ptr<int8_t>();
        so_arg_done_idx_ = done_indices.data_ptr<int32_t>();
        so_arg_num_done_ = num_done.data_ptr<int32_t>();
        so_arg_num_envs_ = num_envs;
        so_kernel_args_[0] = &so_arg_states_;
        so_kernel_args_[1] = &so_arg_actions_;
        so_kernel_args_[2] = &so_arg_rewards_;
        so_kernel_args_[3] = &so_arg_dones_;
        so_kernel_args_[4] = &so_arg_done_idx_;
        so_kernel_args_[5] = &so_arg_num_done_;
        so_kernel_args_[6] = &so_arg_num_envs_;

        // Match launch_split_kernels' threshold-based kernel choice.
        constexpr int WARP_THRESHOLD = 8192;
        int so_block, so_grid;
        if (num_envs <= WARP_THRESHOLD) {
            so_block = 32;
            so_grid = num_envs;
            so_kparams_.func = (void*)step_only_kernel_warp;
        } else {
            so_block = 64;
            so_grid = (num_envs + so_block - 1) / so_block;
            so_kparams_.func = (void*)step_only_kernel;
        }
        so_kparams_.gridDim        = dim3(so_grid, 1, 1);
        so_kparams_.blockDim       = dim3(so_block, 1, 1);
        so_kparams_.sharedMemBytes = 0;
        so_kparams_.kernelParams   = so_kernel_args_;
        so_kparams_.extra          = nullptr;

        last_actions_ptr_ = initial_actions_ptr;

        CRAFTAX_CHECK_CUDA(
            cudaGraphInstantiate(&graph_exec_, graph_, nullptr, nullptr, 0),
            "cudaGraphInstantiate failed");

        graph_initialized_ = true;
    }
#endif

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> step(torch::Tensor actions) {
        TORCH_CHECK(actions.device().is_cuda(), "actions must be on CUDA");
        TORCH_CHECK(actions.dtype() == torch::kInt32, "actions must be int32");

        cudaStream_t user_stream = at::cuda::getCurrentCUDAStream();
        step_count++;
        uint64_t reset_seed = seed + step_count * 1000000ULL;

#if CRAFTAX_STEP_USE_GRAPH
        if (use_split_kernels) {
            const int32_t* user_actions = actions.data_ptr<int32_t>();

            // 1. Cross-stream sync: user_stream -> graph_stream_.
            //    Ensures any prior writes to the user's `actions`
            //    tensor are visible to the captured graph.
            CRAFTAX_CHECK_CUDA(
                cudaEventRecord(user_to_graph_, user_stream),
                "cudaEventRecord(user_to_graph_) failed");
            CRAFTAX_CHECK_CUDA(
                cudaStreamWaitEvent(graph_stream_, user_to_graph_, 0),
                "cudaStreamWaitEvent(graph_stream_) failed");

            // 2. Build the graph on the first step. Subsequent steps
            //    patch step_only's actions ptr only when changed; the
            //    worldgen's reset_seed comes from a device pointer that
            //    obs_only_kernel advances each step (no per-step host
            //    cudaGraphExecKernelNodeSetParams call needed).
            if (!graph_initialized_) {
                build_graph(user_actions);
                CRAFTAX_CHECK_CUDA(
                    cudaGraphLaunch(graph_exec_, graph_stream_),
                    "cudaGraphLaunch (initial) failed");
            } else {
                if (user_actions != last_actions_ptr_) {
                    so_arg_actions_ = user_actions;
                    CRAFTAX_CHECK_CUDA(
                        cudaGraphExecKernelNodeSetParams(
                            graph_exec_, step_node_, &so_kparams_),
                        "cudaGraphExecKernelNodeSetParams(step) failed");
                    last_actions_ptr_ = user_actions;
                }
                CRAFTAX_CHECK_CUDA(
                    cudaGraphLaunch(graph_exec_, graph_stream_),
                    "cudaGraphLaunch failed");
            }

            // 3. Cross-stream sync: graph_stream_ -> user_stream so
            //    subsequent torch ops see the obs/rewards/dones writes.
            CRAFTAX_CHECK_CUDA(
                cudaEventRecord(graph_to_user_, graph_stream_),
                "cudaEventRecord(graph_to_user_) failed");
            CRAFTAX_CHECK_CUDA(
                cudaStreamWaitEvent(user_stream, graph_to_user_, 0),
                "cudaStreamWaitEvent(user_stream) failed");

            return {obs, rewards, dones};
        }
#endif

        // Eager (non-graph) fallback path. Used when use_split_kernels
        // is false (legacy fused step_kernel) or when CRAFTAX_STEP_USE_GRAPH=0.
        if (use_split_kernels) {
            launch_split_kernels(user_stream, actions.data_ptr<int32_t>());
        } else {
            int block = 64;
            int grid = (num_envs + block - 1) / block;
            step_kernel<<<grid, block, 0, user_stream>>>(
                (EnvState*)states.data_ptr(),
                actions.data_ptr<int32_t>(),
                obs_storage.data_ptr<float>(),
                rewards.data_ptr<float>(),
                dones.data_ptr<int8_t>(),
                num_envs, reset_seed
            );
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
