#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <curand_kernel.h>

// ============================================================
// This is Craftax-CLASSIC, not Craftax-Full.
// Classic: 17 actions, 22 achievements, single 64x64 map, no
// dungeon floors / potions / enchantments / bosses.
// ============================================================

// ============================================================
// Constants
// ============================================================
#define MAP_SIZE 64
#define MAX_ZOMBIES 3
#define MAX_COWS 3
#define MAX_SKELETONS 2
#define MAX_ARROWS 3
#define MAX_PLANTS 10
#define NUM_ACHIEVEMENTS 22
#define NUM_ACTIONS 17
#define NUM_BLOCK_TYPES 17
#define OBS_DIM 1345
// Padded per-env stride for the obs buffer: 1348 = ceil(1345/4)*4 floats.
// Enables float4 stores aligned to 16 bytes per env. The 3 padding floats
// per env are invisible to consumers (the public obs is a sliced view).
#define OBS_DIM_PADDED 1348
#define OBS_MAP_ROWS 7
#define OBS_MAP_COLS 9
#define OBS_MAP_CHANNELS 21  // 17 block types + 4 mob types
#define NUM_INVENTORY 12
#define MAX_TIMESTEPS 10000
#define DAY_LENGTH 300
#define MOB_DESPAWN_DIST 14

// Packed map: 2 blocks per byte (4-bit each), row = 32 bytes
#define MAP_PACKED_ROW 32
#define MAP_PACKED_SIZE (MAP_SIZE * MAP_PACKED_ROW)

// Block types
#define BLK_INVALID      0
#define BLK_OUT_OF_BOUNDS 1
#define BLK_GRASS        2
#define BLK_WATER        3
#define BLK_STONE        4
#define BLK_TREE         5
#define BLK_WOOD         6
#define BLK_PATH         7
#define BLK_COAL         8
#define BLK_IRON         9
#define BLK_DIAMOND      10
#define BLK_TABLE        11
#define BLK_FURNACE      12
#define BLK_SAND         13
#define BLK_LAVA         14
#define BLK_PLANT        15
#define BLK_RIPE_PLANT   16

// Actions
#define ACT_NOOP         0
#define ACT_LEFT         1
#define ACT_RIGHT        2
#define ACT_UP           3
#define ACT_DOWN         4
#define ACT_DO           5
#define ACT_SLEEP        6
#define ACT_PLACE_STONE  7
#define ACT_PLACE_TABLE  8
#define ACT_PLACE_FURNACE 9
#define ACT_PLACE_PLANT  10
#define ACT_MAKE_WOOD_PICK  11
#define ACT_MAKE_STONE_PICK 12
#define ACT_MAKE_IRON_PICK  13
#define ACT_MAKE_WOOD_SWORD 14
#define ACT_MAKE_STONE_SWORD 15
#define ACT_MAKE_IRON_SWORD  16

// Achievements
#define ACH_COLLECT_WOOD     0
#define ACH_PLACE_TABLE      1
#define ACH_EAT_COW          2
#define ACH_COLLECT_SAPLING  3
#define ACH_COLLECT_DRINK    4
#define ACH_MAKE_WOOD_PICK   5
#define ACH_MAKE_WOOD_SWORD  6
#define ACH_PLACE_PLANT      7
#define ACH_DEFEAT_ZOMBIE    8
#define ACH_COLLECT_STONE    9
#define ACH_PLACE_STONE      10
#define ACH_EAT_PLANT        11
#define ACH_DEFEAT_SKELETON  12
#define ACH_MAKE_STONE_PICK  13
#define ACH_MAKE_STONE_SWORD 14
#define ACH_WAKE_UP          15
#define ACH_PLACE_FURNACE    16
#define ACH_COLLECT_COAL     17
#define ACH_COLLECT_IRON     18
#define ACH_COLLECT_DIAMOND  19
#define ACH_MAKE_IRON_PICK   20
#define ACH_MAKE_IRON_SWORD  21

// Direction vectors: NOOP, LEFT, RIGHT, UP, DOWN
__constant__ int DIR_DR[5] = {0, 0, 0, -1, 1};
__constant__ int DIR_DC[5] = {0, -1, 1, 0, 0};

// ============================================================
// Game State (per environment) -- packed for minimal size
// ============================================================
//
// EnvState is the small "header" of per-env state — everything except
// the 2KB packed map. The map_packed bytes live in a separate device
// buffer (`uint8_t map_buffer[num_envs][MAP_PACKED_SIZE]`, indexed by
// env_id). Decoupling rationale:
//   - 2KB map dominated 88pct of EnvState size (2256B total). Cooperative
//     LDG.128 state loads in step_only_kernel_warp's prologue went from
//     5 strides of 32 lanes to ~1 stride.
//   - Map is rarely mutated: only do_action mining/place_block (~1 cell/
//     step in expectation) — read-mostly pattern that benefits from L1/L2
//     residency more than from being staged through smem on every step.
//   - The warp-staged kernel now copies only ~208B of EnvState to shmem
//     and reads the map directly from gmem (cached in L1). Mutations
//     write through to gmem rather than dirtying smem and then needing
//     a coalesced writeback.
//
// Helpers `map_get(s, ptr, r, c)` and `map_set(s, ptr, r, c, val)` take
// the per-env map pointer as their second argument; the EnvState ref
// remains as the first argument for backward compatibility with helpers
// that read non-map fields (in_bounds is computed against MAP_SIZE).
// ============================================================
struct __align__(16) EnvState {
    // Player
    int16_t player_r, player_c;
    int8_t player_dir; // 1=LEFT,2=RIGHT,3=UP,4=DOWN

    // Intrinsics
    int8_t health, food, drink, energy;
    bool is_sleeping;
    float recover, hunger, thirst, fatigue;

    // Inventory
    int8_t inv[NUM_INVENTORY]; // wood,stone,coal,iron,diamond,sapling,wpick,spick,ipick,wsword,ssword,isword

    // Mobs -- positions stored compactly, no mob_map needed
    int16_t zombie_r[MAX_ZOMBIES], zombie_c[MAX_ZOMBIES];
    int8_t zombie_hp[MAX_ZOMBIES], zombie_cd[MAX_ZOMBIES];
    bool zombie_mask[MAX_ZOMBIES];

    int16_t cow_r[MAX_COWS], cow_c[MAX_COWS];
    int8_t cow_hp[MAX_COWS];
    bool cow_mask[MAX_COWS];

    int16_t skel_r[MAX_SKELETONS], skel_c[MAX_SKELETONS];
    int8_t skel_hp[MAX_SKELETONS], skel_cd[MAX_SKELETONS];
    bool skel_mask[MAX_SKELETONS];

    int16_t arrow_r[MAX_ARROWS], arrow_c[MAX_ARROWS];
    int8_t arrow_dr[MAX_ARROWS], arrow_dc[MAX_ARROWS];
    bool arrow_mask[MAX_ARROWS];

    // Plants
    int16_t plant_r[MAX_PLANTS], plant_c[MAX_PLANTS];
    int16_t plant_age[MAX_PLANTS];
    bool plant_mask[MAX_PLANTS];

    // Misc
    float light_level;
    // Packed achievements bitmask: bit i = ACH_* defined in 0..21. Replaces
    // bool[22] which used 22 bytes; uint32_t is 4 bytes (saves 18 bytes per env)
    // and matches the in-kernel uint32 already used for the warp-reduce-or
    // diff at end-of-step. The reward path becomes __popc(new & ~old) which
    // was already computed by the warp-cooperative path.
    uint32_t achievements_bm;
    int32_t timestep;

    // RNG: tiny xorshift64* state (8 bytes vs Philox's 64 bytes — 56 bytes
    // saved per env, 1.75 MB less L1/L2 working set at NE=32768). Each
    // step-rolls call is just an XOR + 3 shifts + a multiply rather than
    // Philox's 10-round AES-style chain or XORWOW's matrix-vector init.
    // Statistical quality: passes BigCrush minus a few suites at 64-bit
    // output, fine for game-mechanics rolls (validate.py PRNG checks are
    // chi-square / lag-1 / per-env mean / stddev — see worker-1 brief-4
    // log).
    uint64_t rng;
};

// ============================================================
// Packed achievements accessors
// ============================================================
__device__ __forceinline__ bool ach_get(const EnvState& s, int i) {
    return (s.achievements_bm >> i) & 1u;
}
__device__ __forceinline__ void ach_set_true(EnvState& s, int i) {
    s.achievements_bm |= (1u << i);
}

// ============================================================
// Packed map accessors
//
// `map_packed` points at the per-env 2048-byte map buffer
// (map_buffer + env_id * MAP_PACKED_SIZE). The accessors take a raw
// pointer rather than indirecting through EnvState because the map
// lives in its own gmem allocation and the read-mostly access pattern
// benefits from being treated as a separate L1-cacheable stream.
// ============================================================
__device__ __forceinline__ int8_t map_get(const uint8_t* __restrict__ map_packed, int r, int c) {
    int idx = r * MAP_PACKED_ROW + (c >> 1);
    uint8_t byte = map_packed[idx];
    return (c & 1) ? (byte >> 4) : (byte & 0x0F);
}

__device__ __forceinline__ void map_set(uint8_t* __restrict__ map_packed, int r, int c, int8_t val) {
    int idx = r * MAP_PACKED_ROW + (c >> 1);
    uint8_t byte = map_packed[idx];
    if (c & 1)
        map_packed[idx] = (byte & 0x0F) | ((val & 0x0F) << 4);
    else
        map_packed[idx] = (byte & 0xF0) | (val & 0x0F);
}

// ============================================================
// Inline helpers
// ============================================================
__device__ __forceinline__ bool in_bounds(int r, int c) {
    return (unsigned)r < MAP_SIZE && (unsigned)c < MAP_SIZE;
}

__device__ __forceinline__ bool is_solid(int8_t blk) {
    return blk == BLK_WATER || blk == BLK_STONE || blk == BLK_TREE ||
           blk == BLK_COAL || blk == BLK_IRON || blk == BLK_DIAMOND ||
           blk == BLK_TABLE || blk == BLK_FURNACE ||
           blk == BLK_PLANT || blk == BLK_RIPE_PLANT;
}

__device__ __forceinline__ int l1_dist(int r1, int c1, int r2, int c2) {
    int dr = r1 - r2; if (dr < 0) dr = -dr;
    int dc = c1 - c2; if (dc < 0) dc = -dc;
    return dr + dc;
}

// xorshift64* — Marsaglia's xorshift with a multiplicative output transform.
// State must be non-zero; we initialize via a splitmix64-style seed mixer in
// craftax.cu's worldgen path so each env gets an independent stream.
__device__ __forceinline__ uint64_t rng_next_u64(uint64_t* rng) {
    uint64_t x = *rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng = x;
    return x * 0x2545F4914F6CDD1DULL;
}

__device__ __forceinline__ float rand_f(uint64_t* rng) {
    // Top 24 bits as a [0,1) float (1.0 - exclusive_top), curand_uniform's
    // distribution matches: returns x in (0, 1].
    uint32_t u = (uint32_t)(rng_next_u64(rng) >> 40);
    return 1.0f - (u * (1.0f / 16777216.0f));
}

__device__ __forceinline__ int rand_int(uint64_t* rng, int n) {
    // Use top 32 bits then % n. n is at most 64 (MAP_SIZE) here so a 32-bit
    // numerator is plenty.
    return (int)((uint32_t)(rng_next_u64(rng) >> 32) % (uint32_t)n);
}

__device__ __forceinline__ int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ int min_i(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int max_i(int a, int b) { return a > b ? a : b; }
__device__ __forceinline__ float min_f(float a, float b) { return a < b ? a : b; }
__device__ __forceinline__ float max_f(float a, float b) { return a > b ? a : b; }

__device__ __forceinline__ int sign_i(int v) { return (v > 0) - (v < 0); }

// Check if position has a mob (scan compact arrays instead of 64x64 map)
__device__ __forceinline__ bool has_mob_at(const EnvState& s, int r, int c) {
    for (int i = 0; i < MAX_ZOMBIES; i++)
        if (s.zombie_mask[i] && s.zombie_r[i] == r && s.zombie_c[i] == c) return true;
    for (int i = 0; i < MAX_COWS; i++)
        if (s.cow_mask[i] && s.cow_r[i] == r && s.cow_c[i] == c) return true;
    for (int i = 0; i < MAX_SKELETONS; i++)
        if (s.skel_mask[i] && s.skel_r[i] == r && s.skel_c[i] == c) return true;
    return false;
}

// Check if any of 8 neighbors contains a specific block type
__device__ bool is_near_block(const EnvState& s, const uint8_t* __restrict__ map_packed, int8_t blk_type) {
    int pr = s.player_r, pc = s.player_c;
    const int dr8[8] = {0, 0, -1, 1, -1, -1, 1, 1};
    const int dc8[8] = {-1, 1, 0, 0, -1, 1, -1, 1};
    for (int i = 0; i < 8; i++) {
        int nr = pr + dr8[i], nc = pc + dc8[i];
        if (in_bounds(nr, nc) && map_get(map_packed, nr, nc) == blk_type) return true;
    }
    return false;
}

// Get sword damage
__device__ __forceinline__ int get_damage(const EnvState& s) {
    if (s.inv[11] > 0) return 5; // iron sword
    if (s.inv[10] > 0) return 3; // stone sword
    if (s.inv[9] > 0)  return 2; // wood sword
    return 1;
}
