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
    // Layout reordered for tight packing:
    // - All 4-byte aligned scalars together (no padding between them).
    // - All int16-aligned arrays together (no padding between them).
    // - All uint8 arrays consolidated at the end (no padding between them).
    // - 8-byte rng last (naturally aligned at multiple-of-8 offset).

    // ===== 8-byte aligned scalars (placed first) =====
    // RNG: tiny xorshift64* state (8 bytes).
    uint64_t rng;

    // Inventory: 12 nibbles packed into a uint64_t.
    // wood,stone,coal,iron,diamond,sapling are 0..9 (4 bits each).
    // wpick,spick,ipick,wsword,ssword,isword are 0..1 (1 bit, but stored as a nibble for uniformity).
    // Slot i occupies bits [i*4 : i*4+4].
    uint64_t inv;

    // ===== 4-byte aligned scalars (all packed contiguously) =====
    // Packed alive-flags bitmask: bits 0-20 are mob/plant masks; bits 21-23
    // are player_dir (1..4); bit 24 is is_sleeping.
    uint32_t mob_plant_bm;

    // Packed achievements bitmask: bit i = ACH_* defined in 0..21.
    uint32_t achievements_bm;

    int32_t timestep;
    float light_level;
    float recover, hunger, thirst, fatigue;

    // ===== int16-aligned arrays =====
    // plant_age stays int16 (values up to 600, exceeds uint8 range).
    int16_t plant_age[MAX_PLANTS];

    // ===== uint8 arrays (consolidated, no padding between them) =====
    // All mob/arrow/plant positions store r,c as uint8_t (0..63 = MAP_SIZE-1).
    // can_move_mob() gates moves through in_bounds(); arrows that step
    // out-of-bounds despawn before storing nr/nc; spawn_mobs draws coords
    // via rand_int(MAP_SIZE). So coordinates are always 0..63 — uint8
    // is sufficient and the comparison-against-out-of-window-r/c paths
    // remain correct (uint8 wraps to >63 / 0 for negative or >=64 inputs,
    // but no mob exists at those coords so == comparisons always miss).
    uint8_t zombie_r[MAX_ZOMBIES], zombie_c[MAX_ZOMBIES];
    uint8_t cow_r[MAX_COWS], cow_c[MAX_COWS];
    uint8_t skel_r[MAX_SKELETONS], skel_c[MAX_SKELETONS];
    uint8_t arrow_r[MAX_ARROWS], arrow_c[MAX_ARROWS];
    uint8_t plant_r[MAX_PLANTS], plant_c[MAX_PLANTS];

    // Player position. uint8_t suffices: 0 <= r,c < MAP_SIZE=64.
    uint8_t player_r, player_c;
    int8_t health, food, drink, energy;

    // hp/cd values fit in 4 bits — packed into uint8 nibble pairs.
    uint8_t zombie_hpcd[MAX_ZOMBIES];
    uint8_t cow_hp[MAX_COWS];
    uint8_t skel_hpcd[MAX_SKELETONS];
    // arrow_dr/dc nibble pair, low = dr+1, high = dc+1.
    uint8_t arrow_drc[MAX_ARROWS];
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
// Packed inventory accessors. Slot i occupies bits [i*4 : i*4+4] of
// `s.inv` (uint64_t). All values fit in [0, 9].
// ============================================================
__device__ __forceinline__ int inv_get(const EnvState& s, int i) {
    return (int)((s.inv >> (i * 4)) & 0xFu);
}
__device__ __forceinline__ void inv_set(EnvState& s, int i, int v) {
    uint64_t mask = ~((uint64_t)0xFu << (i * 4));
    s.inv = (s.inv & mask) | ((uint64_t)(v & 0xFu) << (i * 4));
}
// inv_inc, inv_dec assume the new value still fits in 0..15.
__device__ __forceinline__ void inv_inc(EnvState& s, int i) {
    s.inv += ((uint64_t)1u << (i * 4));
}
__device__ __forceinline__ void inv_dec(EnvState& s, int i) {
    s.inv -= ((uint64_t)1u << (i * 4));
}
// Increment slot i by 1, capped at max_v (typically 9).
__device__ __forceinline__ void inv_inc_clamp(EnvState& s, int i, int max_v) {
    int v = inv_get(s, i);
    if (v < max_v) inv_inc(s, i);
}

// ============================================================
// Packed mob/plant alive-flag accessors and player_dir / is_sleeping
// accessors. Bit offsets in mob_plant_bm; MUST match the layout comment
// on the field.
// ============================================================
#define ZOMBIE_MASK_BIT_OFFSET 0   // bits 0..2
#define COW_MASK_BIT_OFFSET    3   // bits 3..5
#define SKEL_MASK_BIT_OFFSET   6   // bits 6..7
#define ARROW_MASK_BIT_OFFSET  8   // bits 8..10
#define PLANT_MASK_BIT_OFFSET  11  // bits 11..20
#define PLAYER_DIR_BIT_OFFSET  21  // bits 21..23 (3 bits, values 1..4)
#define IS_SLEEPING_BIT_OFFSET 24  // bit 24 (1 bit)
#define PLAYER_DIR_MASK ((uint32_t)0x7u << PLAYER_DIR_BIT_OFFSET)
#define IS_SLEEPING_MASK ((uint32_t)0x1u << IS_SLEEPING_BIT_OFFSET)

__device__ __forceinline__ int player_dir_get(const EnvState& s) {
    return (int)((s.mob_plant_bm >> PLAYER_DIR_BIT_OFFSET) & 0x7u);
}
__device__ __forceinline__ void player_dir_set(EnvState& s, int v) {
    uint32_t bm = s.mob_plant_bm;
    bm &= ~PLAYER_DIR_MASK;
    bm |= (((uint32_t)v) & 0x7u) << PLAYER_DIR_BIT_OFFSET;
    s.mob_plant_bm = bm;
}
__device__ __forceinline__ bool is_sleeping_get(const EnvState& s) {
    return (s.mob_plant_bm >> IS_SLEEPING_BIT_OFFSET) & 1u;
}
__device__ __forceinline__ void is_sleeping_set(EnvState& s, bool v) {
    if (v) s.mob_plant_bm |= IS_SLEEPING_MASK;
    else   s.mob_plant_bm &= ~IS_SLEEPING_MASK;
}

// zombie_hp/cd accessors via packed uint8_t nibbles (low=hp, high=cd).
__device__ __forceinline__ int zombie_hp_get(const EnvState& s, int i) {
    return (int)(s.zombie_hpcd[i] & 0xFu);
}
__device__ __forceinline__ int zombie_cd_get(const EnvState& s, int i) {
    return (int)((s.zombie_hpcd[i] >> 4) & 0xFu);
}
__device__ __forceinline__ void zombie_hp_set(EnvState& s, int i, int v) {
    uint8_t cur = s.zombie_hpcd[i];
    s.zombie_hpcd[i] = (uint8_t)((cur & 0xF0u) | (uint8_t)(v & 0xFu));
}
__device__ __forceinline__ void zombie_cd_set(EnvState& s, int i, int v) {
    uint8_t cur = s.zombie_hpcd[i];
    s.zombie_hpcd[i] = (uint8_t)((cur & 0x0Fu) | (uint8_t)((v & 0xFu) << 4));
}
// signed-decrement helpers: hp -= dmg, then check if <= 0
__device__ __forceinline__ void zombie_hp_sub(EnvState& s, int i, int dmg) {
    int hp = zombie_hp_get(s, i) - dmg;
    if (hp < 0) hp = 0;
    zombie_hp_set(s, i, hp);
}

// skel_hp/cd accessors (same nibble layout).
__device__ __forceinline__ int skel_hp_get(const EnvState& s, int i) {
    return (int)(s.skel_hpcd[i] & 0xFu);
}
__device__ __forceinline__ int skel_cd_get(const EnvState& s, int i) {
    return (int)((s.skel_hpcd[i] >> 4) & 0xFu);
}
__device__ __forceinline__ void skel_hp_set(EnvState& s, int i, int v) {
    uint8_t cur = s.skel_hpcd[i];
    s.skel_hpcd[i] = (uint8_t)((cur & 0xF0u) | (uint8_t)(v & 0xFu));
}
__device__ __forceinline__ void skel_cd_set(EnvState& s, int i, int v) {
    uint8_t cur = s.skel_hpcd[i];
    s.skel_hpcd[i] = (uint8_t)((cur & 0x0Fu) | (uint8_t)((v & 0xFu) << 4));
}
__device__ __forceinline__ void skel_hp_sub(EnvState& s, int i, int dmg) {
    int hp = skel_hp_get(s, i) - dmg;
    if (hp < 0) hp = 0;
    skel_hp_set(s, i, hp);
}

// arrow_drc accessors. dr/dc are -1/0/+1, stored as (dr+1) in low nibble
// (0..2) and (dc+1) in high nibble. Get returns the signed value.
__device__ __forceinline__ int arrow_dr_get(const EnvState& s, int i) {
    return (int)(s.arrow_drc[i] & 0xFu) - 1;
}
__device__ __forceinline__ int arrow_dc_get(const EnvState& s, int i) {
    return (int)((s.arrow_drc[i] >> 4) & 0xFu) - 1;
}
__device__ __forceinline__ void arrow_dr_set(EnvState& s, int i, int v) {
    uint8_t cur = s.arrow_drc[i];
    s.arrow_drc[i] = (uint8_t)((cur & 0xF0u) | (uint8_t)((v + 1) & 0xFu));
}
__device__ __forceinline__ void arrow_dc_set(EnvState& s, int i, int v) {
    uint8_t cur = s.arrow_drc[i];
    s.arrow_drc[i] = (uint8_t)((cur & 0x0Fu) | (uint8_t)(((v + 1) & 0xFu) << 4));
}

__device__ __forceinline__ bool zombie_mask_get(const EnvState& s, int i) {
    return (s.mob_plant_bm >> (ZOMBIE_MASK_BIT_OFFSET + i)) & 1u;
}
__device__ __forceinline__ void zombie_mask_set(EnvState& s, int i, bool v) {
    uint32_t bit = 1u << (ZOMBIE_MASK_BIT_OFFSET + i);
    if (v) s.mob_plant_bm |= bit; else s.mob_plant_bm &= ~bit;
}
__device__ __forceinline__ bool cow_mask_get(const EnvState& s, int i) {
    return (s.mob_plant_bm >> (COW_MASK_BIT_OFFSET + i)) & 1u;
}
__device__ __forceinline__ void cow_mask_set(EnvState& s, int i, bool v) {
    uint32_t bit = 1u << (COW_MASK_BIT_OFFSET + i);
    if (v) s.mob_plant_bm |= bit; else s.mob_plant_bm &= ~bit;
}
__device__ __forceinline__ bool skel_mask_get(const EnvState& s, int i) {
    return (s.mob_plant_bm >> (SKEL_MASK_BIT_OFFSET + i)) & 1u;
}
__device__ __forceinline__ void skel_mask_set(EnvState& s, int i, bool v) {
    uint32_t bit = 1u << (SKEL_MASK_BIT_OFFSET + i);
    if (v) s.mob_plant_bm |= bit; else s.mob_plant_bm &= ~bit;
}
__device__ __forceinline__ bool arrow_mask_get(const EnvState& s, int i) {
    return (s.mob_plant_bm >> (ARROW_MASK_BIT_OFFSET + i)) & 1u;
}
__device__ __forceinline__ void arrow_mask_set(EnvState& s, int i, bool v) {
    uint32_t bit = 1u << (ARROW_MASK_BIT_OFFSET + i);
    if (v) s.mob_plant_bm |= bit; else s.mob_plant_bm &= ~bit;
}
__device__ __forceinline__ bool plant_mask_get(const EnvState& s, int i) {
    return (s.mob_plant_bm >> (PLANT_MASK_BIT_OFFSET + i)) & 1u;
}
__device__ __forceinline__ void plant_mask_set(EnvState& s, int i, bool v) {
    uint32_t bit = 1u << (PLANT_MASK_BIT_OFFSET + i);
    if (v) s.mob_plant_bm |= bit; else s.mob_plant_bm &= ~bit;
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

// Read-only variant of map_get. Use in obs_only_kernel where map_packed
// is never mutated; avoids L1TEX scoreboard stalls by reading through
// the read-only cache (texture path). UNSAFE in step kernels because
// do_action / place_block call map_set which doesn't invalidate the
// read-only cache.
__device__ __forceinline__ int8_t map_get_const(const uint8_t* __restrict__ map_packed, int r, int c) {
    int idx = r * MAP_PACKED_ROW + (c >> 1);
    uint8_t byte = __ldg(&map_packed[idx]);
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
        if (zombie_mask_get(s, i) && s.zombie_r[i] == r && s.zombie_c[i] == c) return true;
    for (int i = 0; i < MAX_COWS; i++)
        if (cow_mask_get(s, i) && s.cow_r[i] == r && s.cow_c[i] == c) return true;
    for (int i = 0; i < MAX_SKELETONS; i++)
        if (skel_mask_get(s, i) && s.skel_r[i] == r && s.skel_c[i] == c) return true;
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
    if (inv_get(s, 11) > 0) return 5; // iron sword
    if (inv_get(s, 10) > 0) return 3; // stone sword
    if (inv_get(s, 9) > 0)  return 2; // wood sword
    return 1;
}
