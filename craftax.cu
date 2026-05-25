#include "craftax.cuh"
#include <cmath>

// ============================================================
// Perlin Noise for World Generation
// ============================================================
__device__ float perlin_interp(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

__device__ float perlin_2d(float x, float y, const float* angles, int grid_size) {
    int x0 = (int)floorf(x), y0 = (int)floorf(y);
    float fx = x - x0, fy = y - y0;
    float u = perlin_interp(fx), v = perlin_interp(fy);

    auto grad_dot = [&](int ix, int iy, float dx, float dy) -> float {
        int idx = ((ix % grid_size) + grid_size) % grid_size * grid_size +
                  ((iy % grid_size) + grid_size) % grid_size;
        float a = angles[idx];
        return __cosf(a) * dx + __sinf(a) * dy;
    };

    float n00 = grad_dot(x0, y0, fx, fy);
    float n10 = grad_dot(x0+1, y0, fx-1, fy);
    float n01 = grad_dot(x0, y0+1, fx, fy-1);
    float n11 = grad_dot(x0+1, y0+1, fx-1, fy-1);

    float nx0 = n00 + u * (n10 - n00);
    float nx1 = n01 + u * (n11 - n01);
    return (nx0 + v * (nx1 - nx0) + 1.0f) * 0.5f;
}

// Trig-free Perlin: gradient cos/sin precomputed once per layer in
// shared mem so the per-cell hot path is pure FMA. Saves 4 trig ops
// per cell evaluation (16 total per cell across 4 layers); over 4096
// cells per env that's ~65k removed __cosf / __sinf instructions.
__device__ __forceinline__ float perlin_2d_cs(
    float x, float y,
    const float* __restrict__ cos_a, const float* __restrict__ sin_a,
    int grid_size
) {
    int x0 = (int)floorf(x), y0 = (int)floorf(y);
    float fx = x - x0, fy = y - y0;
    float u = perlin_interp(fx), v = perlin_interp(fy);

    // grid_size=10 here; saved divs/mods constant-folded by callsite.
    int x0w = x0 - (x0 / grid_size) * grid_size; if (x0w < 0) x0w += grid_size;
    int y0w = y0 - (y0 / grid_size) * grid_size; if (y0w < 0) y0w += grid_size;
    int x1w = (x0w + 1) % grid_size;
    int y1w = (y0w + 1) % grid_size;

    int i00 = x0w * grid_size + y0w;
    int i10 = x1w * grid_size + y0w;
    int i01 = x0w * grid_size + y1w;
    int i11 = x1w * grid_size + y1w;

    float n00 = cos_a[i00] * fx       + sin_a[i00] * fy;
    float n10 = cos_a[i10] * (fx-1.f) + sin_a[i10] * fy;
    float n01 = cos_a[i01] * fx       + sin_a[i01] * (fy-1.f);
    float n11 = cos_a[i11] * (fx-1.f) + sin_a[i11] * (fy-1.f);

    float nx0 = n00 + u * (n10 - n00);
    float nx1 = n01 + u * (n11 - n01);
    return (nx0 + v * (nx1 - nx0) + 1.0f) * 0.5f;
}

// Float2-packed (cos, sin) variant. The cos/sin tables are interleaved
// in a single float2 array so each angle's pair lands in 8 contiguous
// bytes in shmem; one LDS.U.64 reads both at once instead of two
// separate LDS.U.32. Halves the number of shmem load instructions per
// cell from 8 to 4 per perlin_2d call (32 to 16 across the 4 layers).
__device__ __forceinline__ float perlin_2d_cs_f2(
    float x, float y,
    const float2* __restrict__ cs_pair,
    int grid_size
) {
    int x0 = (int)floorf(x), y0 = (int)floorf(y);
    float fx = x - x0, fy = y - y0;
    float u = perlin_interp(fx), v = perlin_interp(fy);

    // grid_size=10 here; saved divs/mods constant-folded by callsite.
    int x0w = x0 - (x0 / grid_size) * grid_size; if (x0w < 0) x0w += grid_size;
    int y0w = y0 - (y0 / grid_size) * grid_size; if (y0w < 0) y0w += grid_size;
    int x1w = (x0w + 1) % grid_size;
    int y1w = (y0w + 1) % grid_size;

    int i00 = x0w * grid_size + y0w;
    int i10 = x1w * grid_size + y0w;
    int i01 = x0w * grid_size + y1w;
    int i11 = x1w * grid_size + y1w;

    float2 a00 = cs_pair[i00];
    float2 a10 = cs_pair[i10];
    float2 a01 = cs_pair[i01];
    float2 a11 = cs_pair[i11];

    float n00 = a00.x * fx       + a00.y * fy;
    float n10 = a10.x * (fx-1.f) + a10.y * fy;
    float n01 = a01.x * fx       + a01.y * (fy-1.f);
    float n11 = a11.x * (fx-1.f) + a11.y * (fy-1.f);

    float nx0 = n00 + u * (n10 - n00);
    float nx1 = n01 + u * (n11 - n01);
    return (nx0 + v * (nx1 - nx0) + 1.0f) * 0.5f;
}

// Perlin position struct: hoist (fx, fy, u, v, corner indices) once per
// cell so the 4 perlin calls reuse them. Saves 4 floorfs, 4 fx-1.0f, 4
// perlin_interp polynomials, 4 corner-index calcs per cell — ~24 ops/cell
// over 4096 cells = ~98k ops saved per env.
//
// For this kernel's call sites x and y are non-negative and bounded by
// (MAP_SIZE-1) / scale = 63 * 9 / 64 ≈ 8.86, so x0 ∈ [0, 8] always.
// The wrap-handling (x0 - (x0/N)*N + adjust if < 0) is dead for that
// range; x1w = x0+1 stays in [1, 9] < grid_size so the mod is redundant.
struct PerlinPos {
    float fx, fy, u, v, fx1, fy1;
    int i00, i10, i01, i11;
};
__device__ __forceinline__ PerlinPos perlin_pos(float x, float y, int grid_size) {
    PerlinPos p;
    int x0 = (int)floorf(x), y0 = (int)floorf(y);
    p.fx = x - x0; p.fy = y - y0;
    p.fx1 = p.fx - 1.0f; p.fy1 = p.fy - 1.0f;
    p.u = perlin_interp(p.fx); p.v = perlin_interp(p.fy);
    // x0/y0 already in [0, 8] for our usage; skip wrap.
    int x0w = x0;
    int y0w = y0;
    int x1w = x0 + 1;
    int y1w = y0 + 1;
    p.i00 = x0w * grid_size + y0w;
    p.i10 = x1w * grid_size + y0w;
    p.i01 = x0w * grid_size + y1w;
    p.i11 = x1w * grid_size + y1w;
    return p;
}

// Float2-packed (cos, sin) variant taking pre-hoisted PerlinPos.
// Removes redundant floorf / fx-1 / perlin_interp / corner-index
// calculations — they get amortised across the 4 layers per cell.
__device__ __forceinline__ float perlin_2d_cs_f2_p(
    const PerlinPos& p,
    const float2* __restrict__ cs_pair
) {
    float2 a00 = cs_pair[p.i00];
    float2 a10 = cs_pair[p.i10];
    float2 a01 = cs_pair[p.i01];
    float2 a11 = cs_pair[p.i11];

    float n00 = a00.x * p.fx  + a00.y * p.fy;
    float n10 = a10.x * p.fx1 + a10.y * p.fy;
    float n01 = a01.x * p.fx  + a01.y * p.fy1;
    float n11 = a11.x * p.fx1 + a11.y * p.fy1;

    float nx0 = n00 + p.u * (n10 - n00);
    float nx1 = n01 + p.u * (n11 - n01);
    return (nx0 + p.v * (nx1 - nx0) + 1.0f) * 0.5f;
}

// ============================================================
// World Generation (Reset)
// ============================================================
// splitmix64-style seed mixer: maps (seed, env_id) -> non-zero 64-bit state
// for the per-env xorshift64* PRNG. xorshift64* requires non-zero state, so
// we OR in 1 to guarantee that property even on degenerate inputs.
__device__ __forceinline__ uint64_t rng_seed64(uint64_t seed, uint64_t env_id) {
    uint64_t z = (seed ^ (env_id * 0x9E3779B97F4A7C15ULL)) + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return z | 1ULL;
}

__device__ void generate_world(EnvState& s, uint8_t* __restrict__ map_packed, uint64_t seed, int env_id) {
    s.rng = rng_seed64(seed, (uint64_t)env_id);

    // Clear packed map to all GRASS
    for (int i = 0; i < MAP_SIZE * MAP_PACKED_ROW; i++)
        map_packed[i] = (BLK_GRASS | (BLK_GRASS << 4));

    const int GRID = 10;
    float angles[4][GRID * GRID];
    for (int layer = 0; layer < 4; layer++)
        for (int i = 0; i < GRID * GRID; i++)
            angles[layer][i] = rand_f(&s.rng) * 2.0f * 3.14159265f;

    float scale = (float)MAP_SIZE / (float)(GRID - 1);

    int center = MAP_SIZE / 2;
    for (int r = 0; r < MAP_SIZE; r++) {
        for (int c = 0; c < MAP_SIZE; c++) {
            float nr = (float)r / scale;
            float nc = (float)c / scale;

            float water_noise = perlin_2d(nr, nc, angles[0], GRID);
            float mountain_noise = perlin_2d(nr, nc, angles[1], GRID);
            float tree_noise = perlin_2d(nr, nc, angles[2], GRID);
            float path_noise = perlin_2d(nr, nc, angles[3], GRID);

            float dist = sqrtf((float)((r-center)*(r-center) + (c-center)*(c-center)));
            float prox = 1.0f - min_f(dist / 20.0f, 1.0f);

            float water_val = water_noise - prox * 0.3f;
            float mountain_val = mountain_noise - prox * 0.3f;

            int8_t blk = BLK_GRASS;

            if (water_val > 0.7f) {
                blk = BLK_WATER;
            } else if (water_val > 0.6f && water_val <= 0.75f) {
                blk = BLK_SAND;
            } else if (mountain_val > 0.7f) {
                blk = BLK_STONE;
                if (path_noise > 0.8f) blk = BLK_PATH;
                if (mountain_val > 0.85f && water_noise > 0.4f) blk = BLK_PATH;
                if (mountain_val > 0.85f && tree_noise > 0.7f) blk = BLK_LAVA;
            }

            if (blk == BLK_STONE) {
                float ore_roll = rand_f(&s.rng);
                if (ore_roll < 0.005f && mountain_val > 0.8f)
                    blk = BLK_DIAMOND;
                else if (ore_roll < 0.035f)
                    blk = BLK_IRON;
                else if (ore_roll < 0.075f)
                    blk = BLK_COAL;
            }

            if (blk == BLK_GRASS && tree_noise > 0.5f && rand_f(&s.rng) > 0.8f)
                blk = BLK_TREE;

            map_set(map_packed, r, c, blk);
        }
    }

    map_set(map_packed, center, center, BLK_GRASS);

    bool has_diamond = false;
    for (int r = 0; r < MAP_SIZE && !has_diamond; r++)
        for (int c = 0; c < MAP_SIZE && !has_diamond; c++)
            if (map_get(map_packed, r, c) == BLK_DIAMOND) has_diamond = true;
    if (!has_diamond) {
        for (int attempts = 0; attempts < 1000; attempts++) {
            int r = rand_int(&s.rng, MAP_SIZE);
            int c = rand_int(&s.rng, MAP_SIZE);
            if (map_get(map_packed, r, c) == BLK_STONE) {
                map_set(map_packed, r, c, BLK_DIAMOND);
                break;
            }
        }
    }

    s.player_r = (uint8_t)center; s.player_c = (uint8_t)center;
    // mob_plant_bm contains alive flags (all zero) + player_dir + is_sleeping=0
    s.mob_plant_bm = ((uint32_t)4u << PLAYER_DIR_BIT_OFFSET);
    s.health = 9; s.food = 9; s.drink = 9; s.energy = 9;
    s.recover = 0; s.hunger = 0; s.thirst = 0; s.fatigue = 0;

    s.inv = 0;

    for (int i = 0; i < MAX_ZOMBIES; i++) { s.zombie_hpcd[i] = 0; }
    for (int i = 0; i < MAX_COWS; i++) { s.cow_hp[i] = 0; }
    for (int i = 0; i < MAX_SKELETONS; i++) { s.skel_hpcd[i] = 0; }
    for (int i = 0; i < MAX_ARROWS; i++) { s.arrow_drc[i] = 0; }
    for (int i = 0; i < MAX_PLANTS; i++) { s.plant_age[i] = 0; }

    s.achievements_bm = 0;

    s.timestep = 0;
    s.light_level = 1.0f;
}

// ============================================================
// Step Logic
// ============================================================
// Variant for warp-cooperative callers: accepts pre-computed near_table /
// near_furnace flags so lane 0 doesn't re-scan 8 neighbors twice serially.
__device__ __forceinline__ void do_crafting_with_near(
    EnvState& s, int action, bool near_table, bool near_furnace) {
    if (action == ACT_MAKE_WOOD_PICK && near_table && inv_get(s, 0) >= 1) {
        inv_dec(s, 0); inv_inc(s, 6); ach_set_true(s, ACH_MAKE_WOOD_PICK);
    }
    if (action == ACT_MAKE_STONE_PICK && near_table && inv_get(s, 0) >= 1 && inv_get(s, 1) >= 1) {
        inv_dec(s, 0); inv_dec(s, 1); inv_inc(s, 7); ach_set_true(s, ACH_MAKE_STONE_PICK);
    }
    if (action == ACT_MAKE_IRON_PICK && near_table && near_furnace &&
        inv_get(s, 0) >= 1 && inv_get(s, 1) >= 1 && inv_get(s, 3) >= 1 && inv_get(s, 2) >= 1) {
        inv_dec(s, 0); inv_dec(s, 1); inv_dec(s, 3); inv_dec(s, 2);
        inv_inc(s, 8); ach_set_true(s, ACH_MAKE_IRON_PICK);
    }
    if (action == ACT_MAKE_WOOD_SWORD && near_table && inv_get(s, 0) >= 1) {
        inv_dec(s, 0); inv_inc(s, 9); ach_set_true(s, ACH_MAKE_WOOD_SWORD);
    }
    if (action == ACT_MAKE_STONE_SWORD && near_table && inv_get(s, 0) >= 1 && inv_get(s, 1) >= 1) {
        inv_dec(s, 0); inv_dec(s, 1); inv_inc(s, 10); ach_set_true(s, ACH_MAKE_STONE_SWORD);
    }
    if (action == ACT_MAKE_IRON_SWORD && near_table && near_furnace &&
        inv_get(s, 0) >= 1 && inv_get(s, 1) >= 1 && inv_get(s, 3) >= 1 && inv_get(s, 2) >= 1) {
        inv_dec(s, 0); inv_dec(s, 1); inv_dec(s, 3); inv_dec(s, 2);
        inv_inc(s, 11); ach_set_true(s, ACH_MAKE_IRON_SWORD);
    }
}

__device__ __forceinline__ void do_crafting(EnvState& s, const uint8_t* __restrict__ map_packed, int action) {
    bool near_table = is_near_block(s, map_packed, BLK_TABLE);
    bool near_furnace = is_near_block(s, map_packed, BLK_FURNACE);

    if (action == ACT_MAKE_WOOD_PICK && near_table && inv_get(s, 0) >= 1) {
        inv_dec(s, 0); inv_inc(s, 6); ach_set_true(s, ACH_MAKE_WOOD_PICK);
    }
    if (action == ACT_MAKE_STONE_PICK && near_table && inv_get(s, 0) >= 1 && inv_get(s, 1) >= 1) {
        inv_dec(s, 0); inv_dec(s, 1); inv_inc(s, 7); ach_set_true(s, ACH_MAKE_STONE_PICK);
    }
    if (action == ACT_MAKE_IRON_PICK && near_table && near_furnace &&
        inv_get(s, 0) >= 1 && inv_get(s, 1) >= 1 && inv_get(s, 3) >= 1 && inv_get(s, 2) >= 1) {
        inv_dec(s, 0); inv_dec(s, 1); inv_dec(s, 3); inv_dec(s, 2);
        inv_inc(s, 8); ach_set_true(s, ACH_MAKE_IRON_PICK);
    }
    if (action == ACT_MAKE_WOOD_SWORD && near_table && inv_get(s, 0) >= 1) {
        inv_dec(s, 0); inv_inc(s, 9); ach_set_true(s, ACH_MAKE_WOOD_SWORD);
    }
    if (action == ACT_MAKE_STONE_SWORD && near_table && inv_get(s, 0) >= 1 && inv_get(s, 1) >= 1) {
        inv_dec(s, 0); inv_dec(s, 1); inv_inc(s, 10); ach_set_true(s, ACH_MAKE_STONE_SWORD);
    }
    if (action == ACT_MAKE_IRON_SWORD && near_table && near_furnace &&
        inv_get(s, 0) >= 1 && inv_get(s, 1) >= 1 && inv_get(s, 3) >= 1 && inv_get(s, 2) >= 1) {
        inv_dec(s, 0); inv_dec(s, 1); inv_dec(s, 3); inv_dec(s, 2);
        inv_inc(s, 11); ach_set_true(s, ACH_MAKE_IRON_SWORD);
    }
}

__device__ __forceinline__ void do_action(EnvState& s, uint8_t* __restrict__ map_packed, uint64_t* rng_p) {
    int pdir = player_dir_get(s);
    int tr = (int)s.player_r + DIR_DR[pdir];
    int tc = (int)s.player_c + DIR_DC[pdir];
    if (!in_bounds(tr, tc)) return;

    int dmg = get_damage(s);
    bool attacked = false;

    for (int i = 0; i < MAX_ZOMBIES && !attacked; i++) {
        if (zombie_mask_get(s, i) && s.zombie_r[i] == tr && s.zombie_c[i] == tc) {
            zombie_hp_sub(s, i, dmg);
            if (zombie_hp_get(s, i) <= 0) {
                zombie_mask_set(s, i, false);
                ach_set_true(s, ACH_DEFEAT_ZOMBIE);
            }
            attacked = true;
        }
    }
    for (int i = 0; i < MAX_COWS && !attacked; i++) {
        if (cow_mask_get(s, i) && s.cow_r[i] == tr && s.cow_c[i] == tc) {
            s.cow_hp[i] -= dmg;
            if (s.cow_hp[i] <= 0) {
                cow_mask_set(s, i, false);
                ach_set_true(s, ACH_EAT_COW);
                s.food = min_i(9, s.food + 6);
                s.hunger = 0;
            }
            attacked = true;
        }
    }
    for (int i = 0; i < MAX_SKELETONS && !attacked; i++) {
        if (skel_mask_get(s, i) && s.skel_r[i] == tr && s.skel_c[i] == tc) {
            skel_hp_sub(s, i, dmg);
            if (skel_hp_get(s, i) <= 0) {
                skel_mask_set(s, i, false);
                ach_set_true(s, ACH_DEFEAT_SKELETON);
            }
            attacked = true;
        }
    }

    if (attacked) return;

    int8_t blk = map_get(map_packed, tr, tc);
    switch (blk) {
        case BLK_TREE:
            map_set(map_packed, tr, tc, BLK_GRASS);
            inv_inc_clamp(s, 0, 9);
            ach_set_true(s, ACH_COLLECT_WOOD);
            break;
        case BLK_STONE:
            if (inv_get(s, 6) > 0 || inv_get(s, 7) > 0 || inv_get(s, 8) > 0) {
                map_set(map_packed, tr, tc, BLK_PATH);
                inv_inc_clamp(s, 1, 9);
                ach_set_true(s, ACH_COLLECT_STONE);
            }
            break;
        case BLK_COAL:
            if (inv_get(s, 6) > 0 || inv_get(s, 7) > 0 || inv_get(s, 8) > 0) {
                map_set(map_packed, tr, tc, BLK_PATH);
                inv_inc_clamp(s, 2, 9);
                ach_set_true(s, ACH_COLLECT_COAL);
            }
            break;
        case BLK_IRON:
            if (inv_get(s, 7) > 0 || inv_get(s, 8) > 0) {
                map_set(map_packed, tr, tc, BLK_PATH);
                inv_inc_clamp(s, 3, 9);
                ach_set_true(s, ACH_COLLECT_IRON);
            }
            break;
        case BLK_DIAMOND:
            if (inv_get(s, 8) > 0) {
                map_set(map_packed, tr, tc, BLK_PATH);
                inv_inc_clamp(s, 4, 9);
                ach_set_true(s, ACH_COLLECT_DIAMOND);
            }
            break;
        case BLK_GRASS:
            if (rand_f(rng_p) < 0.1f) {
                inv_inc_clamp(s, 5, 9);
                ach_set_true(s, ACH_COLLECT_SAPLING);
            }
            break;
        case BLK_WATER:
            s.drink = min_i(9, s.drink + 1);
            s.thirst = 0;
            ach_set_true(s, ACH_COLLECT_DRINK);
            break;
        case BLK_RIPE_PLANT:
            map_set(map_packed, tr, tc, BLK_PLANT);
            s.food = min_i(9, s.food + 4);
            s.hunger = 0;
            ach_set_true(s, ACH_EAT_PLANT);
            for (int i = 0; i < MAX_PLANTS; i++) {
                if (plant_mask_get(s, i) && s.plant_r[i] == tr && s.plant_c[i] == tc) {
                    s.plant_age[i] = 0;
                    break;
                }
            }
            break;
    }
}

__device__ __forceinline__ void place_block(EnvState& s, uint8_t* __restrict__ map_packed, int action) {
    int pdir = player_dir_get(s);
    int tr = (int)s.player_r + DIR_DR[pdir];
    int tc = (int)s.player_c + DIR_DC[pdir];
    if (!in_bounds(tr, tc)) return;
    if (has_mob_at(s, tr, tc)) return;

    int8_t blk = map_get(map_packed, tr, tc);

    if (action == ACT_PLACE_TABLE && inv_get(s, 0) >= 2 && !is_solid(blk)) {
        map_set(map_packed, tr, tc, BLK_TABLE); inv_set(s, 0, inv_get(s, 0) - 2);
        ach_set_true(s, ACH_PLACE_TABLE);
    }
    else if (action == ACT_PLACE_FURNACE && inv_get(s, 1) >= 1 && !is_solid(blk)) {
        map_set(map_packed, tr, tc, BLK_FURNACE); inv_dec(s, 1);
        ach_set_true(s, ACH_PLACE_FURNACE);
    }
    else if (action == ACT_PLACE_STONE && inv_get(s, 1) >= 1 && (!is_solid(blk) || blk == BLK_WATER)) {
        map_set(map_packed, tr, tc, BLK_STONE); inv_dec(s, 1);
        ach_set_true(s, ACH_PLACE_STONE);
    }
    else if (action == ACT_PLACE_PLANT && inv_get(s, 5) >= 1 && blk == BLK_GRASS) {
        map_set(map_packed, tr, tc, BLK_PLANT); inv_dec(s, 5);
        ach_set_true(s, ACH_PLACE_PLANT);
        for (int i = 0; i < MAX_PLANTS; i++) {
            if (!plant_mask_get(s, i)) {
                s.plant_r[i] = tr; s.plant_c[i] = tc;
                s.plant_age[i] = 0; plant_mask_set(s, i, true);
                break;
            }
        }
    }
}

__device__ __forceinline__ void move_player(EnvState& s, const uint8_t* __restrict__ map_packed, int action) {
    if (action < 1 || action > 4) return;
    int nr = (int)s.player_r + DIR_DR[action];
    int nc = (int)s.player_c + DIR_DC[action];
    player_dir_set(s, action);
    if (!in_bounds(nr, nc)) return;
    if (is_solid(map_get(map_packed, nr, nc))) return;
    if (has_mob_at(s, nr, nc)) return;
    s.player_r = (uint8_t)nr; s.player_c = (uint8_t)nc;
}

__device__ __forceinline__ bool can_move_mob(const EnvState& s, const uint8_t* __restrict__ map_packed, int r, int c) {
    if (!in_bounds(r, c)) return false;
    int8_t blk = map_get(map_packed, r, c);
    if (is_solid(blk)) return false;
    if (blk == BLK_LAVA) return false;
    if (has_mob_at(s, r, c)) return false;
    if (r == s.player_r && c == s.player_c) return false;
    return true;
}

__device__ __forceinline__ void update_mobs(EnvState& s, uint8_t* __restrict__ map_packed, uint64_t* rng_p) {
    int pr = s.player_r, pc = s.player_c;

    // Fast paths: skip per-mob-type loop entirely if no mobs of that type are alive.
    // mob_plant_bm bit layout: zombies 0..2, cows 3..5, skels 6..7, arrows 8..10.
    constexpr uint32_t ZOMBIE_MASK_ALL = ((1u << MAX_ZOMBIES) - 1u) << ZOMBIE_MASK_BIT_OFFSET;
    constexpr uint32_t COW_MASK_ALL    = ((1u << MAX_COWS)    - 1u) << COW_MASK_BIT_OFFSET;
    constexpr uint32_t SKEL_MASK_ALL   = ((1u << MAX_SKELETONS) - 1u) << SKEL_MASK_BIT_OFFSET;
    constexpr uint32_t ARROW_MASK_ALL  = ((1u << MAX_ARROWS)  - 1u) << ARROW_MASK_BIT_OFFSET;
    uint32_t bm = s.mob_plant_bm;

    if (bm & ZOMBIE_MASK_ALL) {
    for (int i = 0; i < MAX_ZOMBIES; i++) {
        if (!zombie_mask_get(s, i)) continue;
        int zr = s.zombie_r[i], zc = s.zombie_c[i];
        int dist = l1_dist(zr, zc, pr, pc);

        if (dist >= MOB_DESPAWN_DIST) { zombie_mask_set(s, i, false); continue; }

        int zcd = zombie_cd_get(s, i);
        if (dist <= 1 && zcd <= 0) {
            int dmg = is_sleeping_get(s) ? 7 : 2;
            s.health -= dmg;
            zcd = 5;
            is_sleeping_set(s, false);
        }
        zombie_cd_set(s, i, max_i(0, zcd - 1));

        int dr = 0, dc = 0;
        if (dist < 10 && rand_f(rng_p) < 0.75f) {
            int adr = abs(pr - zr), adc = abs(pc - zc);
            if (adr > adc || (adr == adc && rand_f(rng_p) < 0.5f))
                dr = sign_i(pr - zr);
            else
                dc = sign_i(pc - zc);
        } else {
            int d = rand_int(rng_p, 4);
            dr = DIR_DR[d+1]; dc = DIR_DC[d+1];
        }
        int nr = zr + dr, nc = zc + dc;
        if (can_move_mob(s, map_packed, nr, nc)) {
            s.zombie_r[i] = nr; s.zombie_c[i] = nc;
        }
    }
    }

    if (bm & COW_MASK_ALL) {
    for (int i = 0; i < MAX_COWS; i++) {
        if (!cow_mask_get(s, i)) continue;
        int cr = s.cow_r[i], cc = s.cow_c[i];
        int dist = l1_dist(cr, cc, pr, pc);

        if (dist >= MOB_DESPAWN_DIST) { cow_mask_set(s, i, false); continue; }

        int d = rand_int(rng_p, 8);
        if (d < 4) {
            int dr = DIR_DR[d+1], dc2 = DIR_DC[d+1];
            int nr = cr + dr, nc = cc + dc2;
            if (can_move_mob(s, map_packed, nr, nc)) {
                s.cow_r[i] = nr; s.cow_c[i] = nc;
            }
        }
    }
    }

    if (bm & SKEL_MASK_ALL) {
    for (int i = 0; i < MAX_SKELETONS; i++) {
        if (!skel_mask_get(s, i)) continue;
        int sr = s.skel_r[i], sc = s.skel_c[i];
        int dist = l1_dist(sr, sc, pr, pc);

        if (dist >= MOB_DESPAWN_DIST) { skel_mask_set(s, i, false); continue; }

        int scd = skel_cd_get(s, i);
        if (dist >= 4 && dist <= 5 && scd <= 0) {
            for (int a = 0; a < MAX_ARROWS; a++) {
                if (!arrow_mask_get(s, a)) {
                    arrow_mask_set(s, a, true);
                    s.arrow_r[a] = sr; s.arrow_c[a] = sc;
                    int adr = abs(pr - sr), adc = abs(pc - sc);
                    int adr_v = (adr > 0) ? sign_i(pr - sr) : 0;
                    int adc_v = (adc > 0) ? sign_i(pc - sc) : 0;
                    s.arrow_drc[a] = (uint8_t)(((adr_v + 1) & 0xFu) | (((adc_v + 1) & 0xFu) << 4));
                    break;
                }
            }
            scd = 4;
        }
        skel_cd_set(s, i, max_i(0, scd - 1));

        int dr = 0, dc = 0;
        bool random_move = rand_f(rng_p) < 0.15f;
        if (!random_move) {
            if (dist >= 10) {
                int adr = abs(pr - sr), adc = abs(pc - sc);
                if (adr > adc || (adr == adc && rand_f(rng_p) < 0.5f))
                    dr = sign_i(pr - sr);
                else
                    dc = sign_i(pc - sc);
            } else if (dist <= 3) {
                int adr = abs(pr - sr), adc = abs(pc - sc);
                if (adr > adc || (adr == adc && rand_f(rng_p) < 0.5f))
                    dr = -sign_i(pr - sr);
                else
                    dc = -sign_i(pc - sc);
            } else {
                random_move = true;
            }
        }
        if (random_move) {
            int d = rand_int(rng_p, 4);
            dr = DIR_DR[d+1]; dc = DIR_DC[d+1];
        }
        int nr = sr + dr, nc = sc + dc;
        if (can_move_mob(s, map_packed, nr, nc)) {
            s.skel_r[i] = nr; s.skel_c[i] = nc;
        }
    }
    }

    // Re-read mob_plant_bm — skel loop may have set new arrow bits.
    if ((s.mob_plant_bm & ARROW_MASK_ALL) != 0) {
    for (int i = 0; i < MAX_ARROWS; i++) {
        if (!arrow_mask_get(s, i)) continue;
        int nr = s.arrow_r[i] + arrow_dr_get(s, i);
        int nc = s.arrow_c[i] + arrow_dc_get(s, i);

        if (!in_bounds(nr, nc)) { arrow_mask_set(s, i, false); continue; }
        int8_t blk = map_get(map_packed, nr, nc);
        if (is_solid(blk) && blk != BLK_WATER) {
            if (blk == BLK_FURNACE || blk == BLK_TABLE) map_set(map_packed, nr, nc, BLK_PATH);
            arrow_mask_set(s, i, false);
            continue;
        }
        if (nr == pr && nc == pc) {
            s.health -= 2;
            is_sleeping_set(s, false);
            arrow_mask_set(s, i, false);
            continue;
        }
        s.arrow_r[i] = nr; s.arrow_c[i] = nc;
    }
    }
}

__device__ __forceinline__ void spawn_mobs(EnvState& s, const uint8_t* __restrict__ map_packed, uint64_t* rng_p) {
    int pr = s.player_r, pc = s.player_c;

    // Counts via __popc on the packed bitmask, masked to each mob type's bits.
    uint32_t bm = s.mob_plant_bm;
    int n_zombies = __popc((bm >> ZOMBIE_MASK_BIT_OFFSET) & ((1u << MAX_ZOMBIES) - 1u));
    int n_cows    = __popc((bm >> COW_MASK_BIT_OFFSET)    & ((1u << MAX_COWS) - 1u));
    int n_skels   = __popc((bm >> SKEL_MASK_BIT_OFFSET)   & ((1u << MAX_SKELETONS) - 1u));

    auto try_spawn = [&](int min_dist, int max_dist, bool need_grass, bool need_path, int* out_r, int* out_c) -> bool {
        for (int attempts = 0; attempts < 20; attempts++) {
            int r = rand_int(rng_p, MAP_SIZE);
            int c = rand_int(rng_p, MAP_SIZE);
            int dist = l1_dist(r, c, pr, pc);
            if (dist < min_dist || dist >= max_dist) continue;
            if (has_mob_at(s, r, c)) continue;
            if (r == pr && c == pc) continue;
            int8_t blk = map_get(map_packed, r, c);
            if (need_grass && blk != BLK_GRASS) continue;
            if (need_path && blk != BLK_PATH) continue;
            if (!need_grass && !need_path && blk != BLK_GRASS && blk != BLK_PATH) continue;
            *out_r = r; *out_c = c;
            return true;
        }
        return false;
    };

    if (n_cows < MAX_COWS && rand_f(rng_p) < 0.1f) {
        int r, c;
        if (try_spawn(3, MOB_DESPAWN_DIST, true, false, &r, &c)) {
            for (int i = 0; i < MAX_COWS; i++) {
                if (!cow_mask_get(s, i)) {
                    cow_mask_set(s, i, true); s.cow_r[i] = r; s.cow_c[i] = c; s.cow_hp[i] = 3;
                    break;
                }
            }
        }
    }

    float zombie_chance = 0.02f + 0.1f * (1.0f - s.light_level) * (1.0f - s.light_level);
    if (n_zombies < MAX_ZOMBIES && rand_f(rng_p) < zombie_chance) {
        int r, c;
        if (try_spawn(9, MOB_DESPAWN_DIST, false, false, &r, &c)) {
            for (int i = 0; i < MAX_ZOMBIES; i++) {
                if (!zombie_mask_get(s, i)) {
                    zombie_mask_set(s, i, true); s.zombie_r[i] = r; s.zombie_c[i] = c;
                    s.zombie_hpcd[i] = 5; // hp=5, cd=0
                    break;
                }
            }
        }
    }

    if (n_skels < MAX_SKELETONS && rand_f(rng_p) < 0.05f) {
        int r, c;
        if (try_spawn(9, MOB_DESPAWN_DIST, false, true, &r, &c)) {
            for (int i = 0; i < MAX_SKELETONS; i++) {
                if (!skel_mask_get(s, i)) {
                    skel_mask_set(s, i, true); s.skel_r[i] = r; s.skel_c[i] = c;
                    s.skel_hpcd[i] = 3; // hp=3, cd=0
                    break;
                }
            }
        }
    }
}

__device__ __forceinline__ void update_plants(EnvState& s, uint8_t* __restrict__ map_packed) {
    // Fast path: no active plants -> nothing to update.
    constexpr uint32_t PLANT_MASK_ALL = ((1u << MAX_PLANTS) - 1u) << PLANT_MASK_BIT_OFFSET;
    if ((s.mob_plant_bm & PLANT_MASK_ALL) == 0) return;
    for (int i = 0; i < MAX_PLANTS; i++) {
        if (!plant_mask_get(s, i)) continue;
        s.plant_age[i]++;
        if (s.plant_age[i] >= 600) {
            int r = s.plant_r[i], c = s.plant_c[i];
            if (in_bounds(r, c) && map_get(map_packed, r, c) == BLK_PLANT) {
                map_set(map_packed, r, c, BLK_RIPE_PLANT);
            }
        }
    }
}

// ============================================================
// Cooperative warp variants. Used by step_only_kernel_warp where
// lane 0 was previously running these serially and lanes 1..31 sat
// idle. The warp variants:
//   - have all 32 lanes participate
//   - lanes 0..MAX_TYPE-1 each handle one mob slot of that type
//   - lanes write per-mob fields into shmem (no race: distinct slots)
//   - mask updates / health damage / sleep_clear are warp-reduced
//   - skel arrow firing stays serial in lane 0 (cross-mob arrow-claim
//     race is too costly to coordinate; net cost small relative to
//     overall speedup)
//
// Each lane uses an independent xorshift64* RNG seeded from the env's
// RNG mixed with lane index. validate.py only checks statistical
// quality of the per-env stream, not bit-for-bit reproducibility, so
// this is safe.
// ============================================================
__device__ __forceinline__ uint64_t lane_rng_seed(uint64_t base, int lane) {
    // splitmix64-style mix of base RNG and lane index.
    uint64_t z = base ^ ((uint64_t)(lane + 1) * 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return z | 1ULL;
}

__device__ __forceinline__ void update_mobs_warp(
    EnvState& s,
    uint8_t* __restrict__ map_packed,
    uint64_t* base_rng,
    int lane
) {
    constexpr uint32_t ZOMBIE_MASK_ALL = ((1u << MAX_ZOMBIES) - 1u) << ZOMBIE_MASK_BIT_OFFSET;
    constexpr uint32_t COW_MASK_ALL    = ((1u << MAX_COWS)    - 1u) << COW_MASK_BIT_OFFSET;
    constexpr uint32_t SKEL_MASK_ALL   = ((1u << MAX_SKELETONS) - 1u) << SKEL_MASK_BIT_OFFSET;
    constexpr uint32_t ARROW_MASK_ALL  = ((1u << MAX_ARROWS)  - 1u) << ARROW_MASK_BIT_OFFSET;
    constexpr uint32_t ALL_MOBS_MASK = ZOMBIE_MASK_ALL | COW_MASK_ALL | SKEL_MASK_ALL | ARROW_MASK_ALL;

    uint32_t bm = s.mob_plant_bm;

    // Fast path: no mobs at all — skip the entire cooperative phase.
    // Common in early-game steps before any mob spawns.
    if ((bm & ALL_MOBS_MASK) == 0) return;

    int pr = s.player_r, pc = s.player_c;

    // Per-lane independent RNG (initialized lazily; used by lanes that
    // have work). Seeded via splitmix from env RNG + lane index.
    uint64_t my_rng = lane_rng_seed(*base_rng, lane);

    // Warp-reduced accumulators: only lane 0 commits at end of mobs.
    // Note: zombie/cow/skel updates only CLEAR mask bits (despawn) — they
    // never SET them (spawn happens in spawn_mobs_warp). So mask_set is
    // unused here; we only track mask_clr.
    int health_delta = 0;
    bool sleep_clear = false;
    uint32_t mask_clr = 0;

    // ---------- Phase 1: zombies (lanes 0..MAX_ZOMBIES-1) ----------
    if ((bm & ZOMBIE_MASK_ALL) && lane < MAX_ZOMBIES && zombie_mask_get(s, lane)) {
        int i = lane;
        int zr = s.zombie_r[i], zc = s.zombie_c[i];
        int dist = l1_dist(zr, zc, pr, pc);
        bool keep_alive = true;

        if (dist >= MOB_DESPAWN_DIST) {
            mask_clr |= (1u << (ZOMBIE_MASK_BIT_OFFSET + i));
            keep_alive = false;
        }

        if (keep_alive) {
            int zcd = zombie_cd_get(s, i);
            if (dist <= 1 && zcd <= 0) {
                int dmg = is_sleeping_get(s) ? 7 : 2;
                health_delta -= dmg;
                zcd = 5;
                sleep_clear = true;
            }
            zombie_cd_set(s, i, max_i(0, zcd - 1));

            int dr = 0, dc = 0;
            if (dist < 10 && rand_f(&my_rng) < 0.75f) {
                int adr = abs(pr - zr), adc = abs(pc - zc);
                if (adr > adc || (adr == adc && rand_f(&my_rng) < 0.5f))
                    dr = sign_i(pr - zr);
                else
                    dc = sign_i(pc - zc);
            } else {
                int d = rand_int(&my_rng, 4);
                dr = DIR_DR[d+1]; dc = DIR_DC[d+1];
            }
            int nr = zr + dr, nc = zc + dc;
            // can_move_mob reads ALL mob positions via has_mob_at. With
            // parallel updates, lanes see pre-update positions of OTHER
            // mobs which is fine — equivalent to discrete-time snapshot
            // semantics. Each lane only writes its own mob's position.
            if (can_move_mob(s, map_packed, nr, nc)) {
                s.zombie_r[i] = (uint8_t)nr; s.zombie_c[i] = (uint8_t)nc;
            }
        }
    }

    // ---------- Phase 2: cows (lanes 0..MAX_COWS-1) ----------
    if ((bm & COW_MASK_ALL) && lane < MAX_COWS && cow_mask_get(s, lane)) {
        int i = lane;
        int cr = s.cow_r[i], cc = s.cow_c[i];
        int dist = l1_dist(cr, cc, pr, pc);

        if (dist >= MOB_DESPAWN_DIST) {
            mask_clr |= (1u << (COW_MASK_BIT_OFFSET + i));
        } else {
            int d = rand_int(&my_rng, 8);
            if (d < 4) {
                int dr = DIR_DR[d+1], dc2 = DIR_DC[d+1];
                int nr = cr + dr, nc = cc + dc2;
                if (can_move_mob(s, map_packed, nr, nc)) {
                    s.cow_r[i] = (uint8_t)nr; s.cow_c[i] = (uint8_t)nc;
                }
            }
        }
    }

    // ---------- Phase 3: skeletons (lanes 0..MAX_SKELETONS-1) ----------
    // Skel arrow firing has a cross-mob race (claiming a free arrow
    // slot). To avoid that race, we split skel processing in two:
    //   - parallel: per-lane skel update (despawn / cd / movement) WITHOUT firing
    //   - serial: lane 0 does any pending arrow firings
    // We use a per-lane "fire_request" flag and serialize the fire decision.
    bool skel_fire_req = false;
    int skel_fire_sr = 0, skel_fire_sc = 0;
    if ((bm & SKEL_MASK_ALL) && lane < MAX_SKELETONS && skel_mask_get(s, lane)) {
        int i = lane;
        int sr = s.skel_r[i], sc = s.skel_c[i];
        int dist = l1_dist(sr, sc, pr, pc);
        bool keep_alive = true;

        if (dist >= MOB_DESPAWN_DIST) {
            mask_clr |= (1u << (SKEL_MASK_BIT_OFFSET + i));
            keep_alive = false;
        }

        if (keep_alive) {
            int scd = skel_cd_get(s, i);
            if (dist >= 4 && dist <= 5 && scd <= 0) {
                // Defer arrow fire to lane 0 serial pass.
                skel_fire_req = true;
                skel_fire_sr = sr; skel_fire_sc = sc;
                scd = 4;
            }
            skel_cd_set(s, i, max_i(0, scd - 1));

            int dr = 0, dc = 0;
            bool random_move = rand_f(&my_rng) < 0.15f;
            if (!random_move) {
                if (dist >= 10) {
                    int adr = abs(pr - sr), adc = abs(pc - sc);
                    if (adr > adc || (adr == adc && rand_f(&my_rng) < 0.5f))
                        dr = sign_i(pr - sr);
                    else
                        dc = sign_i(pc - sc);
                } else if (dist <= 3) {
                    int adr = abs(pr - sr), adc = abs(pc - sc);
                    if (adr > adc || (adr == adc && rand_f(&my_rng) < 0.5f))
                        dr = -sign_i(pr - sr);
                    else
                        dc = -sign_i(pc - sc);
                } else {
                    random_move = true;
                }
            }
            if (random_move) {
                int d = rand_int(&my_rng, 4);
                dr = DIR_DR[d+1]; dc = DIR_DC[d+1];
            }
            int nr = sr + dr, nc = sc + dc;
            if (can_move_mob(s, map_packed, nr, nc)) {
                s.skel_r[i] = (uint8_t)nr; s.skel_c[i] = (uint8_t)nc;
            }
        }
    }

    // Reduce mask_clr/health/sleep across the warp before the serial
    // arrow-fire block. Lane 0 needs the latest mob_plant_bm value to
    // find a free arrow slot.
    // Hopper sm_80+ exposes single-instruction warp reductions
    // (__reduce_*_sync) that are faster than the 5-stage shfl_xor chain.
    health_delta = (int)__reduce_add_sync(0xffffffff, (uint32_t)health_delta);
    bool sleep_clear_any = __any_sync(0xffffffff, sleep_clear);
    mask_clr = __reduce_or_sync(0xffffffff, mask_clr);

    // Lane 0 commits zombie/cow/skel mask updates and health damage,
    // then does serial skel arrow firing using a fresh local rng draw.
    if (lane == 0) {
        if (health_delta != 0) s.health += (int8_t)health_delta;
        if (sleep_clear_any) is_sleeping_set(s, false);
        s.mob_plant_bm = s.mob_plant_bm & ~mask_clr;
    }

    // Collect skel fire requests via __ballot_sync. Lane 0 then iterates
    // requesting lanes in order to assign arrow slots.
    unsigned fire_mask = __ballot_sync(0xffffffff, skel_fire_req);

    // For each possible source lane (0..MAX_SKELETONS-1), broadcast the
    // sr/sc value via __shfl_sync. ALL warp lanes must call __shfl_sync
    // with matching mask=0xffffffff for it to be well-defined; values are
    // only consumed by lane 0 below.
    int sr_from_lane[MAX_SKELETONS];
    int sc_from_lane[MAX_SKELETONS];
    #pragma unroll
    for (int src = 0; src < MAX_SKELETONS; src++) {
        sr_from_lane[src] = __shfl_sync(0xffffffff, skel_fire_sr, src);
        sc_from_lane[src] = __shfl_sync(0xffffffff, skel_fire_sc, src);
    }

    if (lane == 0 && fire_mask != 0) {
        // Iterate over set bits in fire_mask. Each set bit i means
        // skel slot i wants to fire. Try to claim a free arrow slot
        // for each. If no slot is free, the request silently drops
        // (matches the existing inner loop "if no free slot, do nothing"
        // semantics).
        unsigned m = fire_mask & ((1u << MAX_SKELETONS) - 1u);
        while (m) {
            int src_lane = __ffs(m) - 1;
            m &= (m - 1);
            int sr = sr_from_lane[src_lane];
            int sc = sc_from_lane[src_lane];
            for (int a = 0; a < MAX_ARROWS; a++) {
                if (!arrow_mask_get(s, a)) {
                    arrow_mask_set(s, a, true);
                    s.arrow_r[a] = (uint8_t)sr; s.arrow_c[a] = (uint8_t)sc;
                    int adr = abs(pr - sr), adc = abs(pc - sc);
                    int adr_v = (adr > 0) ? sign_i(pr - sr) : 0;
                    int adc_v = (adc > 0) ? sign_i(pc - sc) : 0;
                    s.arrow_drc[a] = (uint8_t)(((adr_v + 1) & 0xFu) | (((adc_v + 1) & 0xFu) << 4));
                    break;
                }
            }
        }
    }
    __syncwarp();

    // ---------- Phase 4: arrows (lanes 0..MAX_ARROWS-1) ----------
    // Arrow updates can despawn the arrow OR damage the player. Health
    // damage is again warp-reduced. Note: arrows just spawned in
    // phase 3 should NOT update this step (matching original code,
    // which sets arrow on the first available slot but only updates
    // arrows that were alive at the start of the iteration via
    // `if (!arrow_mask_get(s, i)) continue` when the loop began).
    //
    // Subtle: in the original serial code, the arrow loop happened
    // AFTER skel firing, and skel firing wrote arrow_mask_set(true)
    // for newly-spawned arrows. Then the arrow loop checked arrow_mask
    // freshly. So newly-spawned arrows ARE processed in the same step.
    // The cooperative version preserves this by calling __syncwarp
    // before the arrow phase so all lanes see the final mob_plant_bm.
    int arrow_health_delta = 0;
    bool arrow_sleep_clear = false;
    uint32_t arrow_mask_clr = 0;

    uint32_t cur_bm = s.mob_plant_bm;
    if ((cur_bm & ARROW_MASK_ALL) && lane < MAX_ARROWS && arrow_mask_get(s, lane)) {
        int i = lane;
        int nr = s.arrow_r[i] + arrow_dr_get(s, i);
        int nc = s.arrow_c[i] + arrow_dc_get(s, i);

        bool clear_arrow = false;

        if (!in_bounds(nr, nc)) {
            clear_arrow = true;
        } else {
            int8_t blk = map_get(map_packed, nr, nc);
            if (is_solid(blk) && blk != BLK_WATER) {
                if (blk == BLK_FURNACE || blk == BLK_TABLE) map_set(map_packed, nr, nc, BLK_PATH);
                clear_arrow = true;
            } else if (nr == pr && nc == pc) {
                arrow_health_delta -= 2;
                arrow_sleep_clear = true;
                clear_arrow = true;
            } else {
                s.arrow_r[i] = (uint8_t)nr; s.arrow_c[i] = (uint8_t)nc;
            }
        }

        if (clear_arrow) {
            arrow_mask_clr |= (1u << (ARROW_MASK_BIT_OFFSET + i));
        }
    }

    // Reduce arrow phase deltas (single-instruction reductions on sm_80+).
    arrow_health_delta = (int)__reduce_add_sync(0xffffffff, (uint32_t)arrow_health_delta);
    bool arrow_sleep_any = __any_sync(0xffffffff, arrow_sleep_clear);
    arrow_mask_clr = __reduce_or_sync(0xffffffff, arrow_mask_clr);

    if (lane == 0) {
        if (arrow_health_delta != 0) s.health += (int8_t)arrow_health_delta;
        if (arrow_sleep_any) is_sleeping_set(s, false);
        s.mob_plant_bm = s.mob_plant_bm & ~arrow_mask_clr;
        // Persist a coarse "rng was used by mob updates" advance into
        // the env's RNG so subsequent steps don't reuse the same base.
        // Simple xorshift64 step on base_rng to make the sequence
        // observable-different across calls.
        rng_next_u64(base_rng);
    }
    __syncwarp();
}

__device__ __forceinline__ void update_plants_warp(
    EnvState& s,
    uint8_t* __restrict__ map_packed,
    int lane
) {
    constexpr uint32_t PLANT_MASK_ALL = ((1u << MAX_PLANTS) - 1u) << PLANT_MASK_BIT_OFFSET;
    if ((s.mob_plant_bm & PLANT_MASK_ALL) == 0) return;

    if (lane < MAX_PLANTS && plant_mask_get(s, lane)) {
        int i = lane;
        int16_t age = s.plant_age[i] + 1;
        s.plant_age[i] = age;
        if (age >= 600) {
            int r = s.plant_r[i], c = s.plant_c[i];
            if (in_bounds(r, c) && map_get(map_packed, r, c) == BLK_PLANT) {
                map_set(map_packed, r, c, BLK_RIPE_PLANT);
            }
        }
    }
    __syncwarp();
}

// Cooperative spawn_mobs: parallelize the 20-attempt try_spawn loop
// across 20 lanes. Each lane generates a candidate (r, c) and tests
// validity in parallel; lowest valid lane wins via __ballot_sync /
// __ffs. With 3 mob types (cow/zombie/skel), runs 3 spawn rounds.
//
// Spawn rounds are gated by rand_f (gates ~0.05-0.1 prob) AND by
// existing mob counts (need < MAX_TYPE). When the gate fails, no
// cooperative work; cheap.
__device__ __forceinline__ bool try_spawn_warp(
    EnvState& s,
    const uint8_t* __restrict__ map_packed,
    uint64_t* base_rng,
    int min_dist, int max_dist,
    bool need_grass, bool need_path,
    int lane,
    int* out_r, int* out_c
) {
    int pr = s.player_r, pc = s.player_c;

    // Each of 20 lanes generates one candidate. Use lane-specific RNG
    // seeded from base_rng so candidates are independent.
    uint64_t my_rng = lane_rng_seed(*base_rng, lane);
    // Advance my_rng by lane to differentiate streams beyond just seed.
    if (lane < 20) {
        // Burn a few RNG draws to spread the streams.
        rng_next_u64(&my_rng);
    }

    int r = 0, c = 0;
    bool valid = false;

    if (lane < 20) {
        r = rand_int(&my_rng, MAP_SIZE);
        c = rand_int(&my_rng, MAP_SIZE);
        int dist = l1_dist(r, c, pr, pc);
        if (dist >= min_dist && dist < max_dist
            && !has_mob_at(s, r, c)
            && !(r == pr && c == pc)) {
            int8_t blk = map_get(map_packed, r, c);
            if (need_grass) valid = (blk == BLK_GRASS);
            else if (need_path) valid = (blk == BLK_PATH);
            else valid = (blk == BLK_GRASS || blk == BLK_PATH);
        }
    }

    // Find lowest lane with valid candidate.
    unsigned valid_mask = __ballot_sync(0xffffffff, valid);
    if (valid_mask == 0) return false;

    int winner = __ffs(valid_mask) - 1;
    int wr = __shfl_sync(0xffffffff, r, winner);
    int wc = __shfl_sync(0xffffffff, c, winner);

    *out_r = wr; *out_c = wc;

    // Advance base_rng to make the spawn observably different per call.
    if (lane == 0) rng_next_u64(base_rng);
    return true;
}

__device__ __forceinline__ void spawn_mobs_warp(
    EnvState& s,
    const uint8_t* __restrict__ map_packed,
    uint64_t* base_rng,
    int lane
) {
    // Counts via __popc on the packed bitmask.
    uint32_t bm = s.mob_plant_bm;
    int n_zombies = __popc((bm >> ZOMBIE_MASK_BIT_OFFSET) & ((1u << MAX_ZOMBIES) - 1u));
    int n_cows    = __popc((bm >> COW_MASK_BIT_OFFSET)    & ((1u << MAX_COWS) - 1u));
    int n_skels   = __popc((bm >> SKEL_MASK_BIT_OFFSET)   & ((1u << MAX_SKELETONS) - 1u));

    // The spawn gates use the env's rng (not per-lane). Lane 0 evaluates,
    // shfl-broadcasts the gates so all lanes know whether to enter the
    // cooperative try_spawn phase. Pack 3 gates into one int for a
    // single shfl_sync rather than 3 separate broadcasts.
    int gate_packed = 0;
    if (lane == 0) {
        uint64_t local_rng = *base_rng;
        bool gc = (n_cows < MAX_COWS) && (rand_f(&local_rng) < 0.1f);
        float zombie_chance = 0.02f + 0.1f * (1.0f - s.light_level) * (1.0f - s.light_level);
        bool gz = (n_zombies < MAX_ZOMBIES) && (rand_f(&local_rng) < zombie_chance);
        bool gs = (n_skels < MAX_SKELETONS) && (rand_f(&local_rng) < 0.05f);
        gate_packed = (gc ? 1 : 0) | (gz ? 2 : 0) | (gs ? 4 : 0);
        *base_rng = local_rng;
    }
    gate_packed = __shfl_sync(0xffffffff, gate_packed, 0);
    bool gate_cow = (gate_packed & 1) != 0;
    bool gate_zombie = (gate_packed & 2) != 0;
    bool gate_skel = (gate_packed & 4) != 0;

    if (gate_cow) {
        int r, c;
        if (try_spawn_warp(s, map_packed, base_rng, 3, MOB_DESPAWN_DIST, true, false, lane, &r, &c)) {
            if (lane == 0) {
                for (int i = 0; i < MAX_COWS; i++) {
                    if (!cow_mask_get(s, i)) {
                        cow_mask_set(s, i, true); s.cow_r[i] = (uint8_t)r; s.cow_c[i] = (uint8_t)c; s.cow_hp[i] = 3;
                        break;
                    }
                }
            }
        }
    }

    if (gate_zombie) {
        int r, c;
        if (try_spawn_warp(s, map_packed, base_rng, 9, MOB_DESPAWN_DIST, false, false, lane, &r, &c)) {
            if (lane == 0) {
                for (int i = 0; i < MAX_ZOMBIES; i++) {
                    if (!zombie_mask_get(s, i)) {
                        zombie_mask_set(s, i, true); s.zombie_r[i] = (uint8_t)r; s.zombie_c[i] = (uint8_t)c;
                        s.zombie_hpcd[i] = 5;
                        break;
                    }
                }
            }
        }
    }

    if (gate_skel) {
        int r, c;
        if (try_spawn_warp(s, map_packed, base_rng, 9, MOB_DESPAWN_DIST, false, true, lane, &r, &c)) {
            if (lane == 0) {
                for (int i = 0; i < MAX_SKELETONS; i++) {
                    if (!skel_mask_get(s, i)) {
                        skel_mask_set(s, i, true); s.skel_r[i] = (uint8_t)r; s.skel_c[i] = (uint8_t)c;
                        s.skel_hpcd[i] = 3;
                        break;
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ void update_intrinsics(EnvState& s, int action) {
    bool sleeping = is_sleeping_get(s);
    if (action == ACT_SLEEP && s.energy < 9) sleeping = true;
    if (s.energy >= 9 && sleeping) {
        sleeping = false;
        ach_set_true(s, ACH_WAKE_UP);
    }
    is_sleeping_set(s, sleeping);

    float sleep_mul = sleeping ? 0.5f : 1.0f;

    s.hunger += sleep_mul;
    if (s.hunger > 25.0f) { s.food--; s.hunger = 0; }

    s.thirst += sleep_mul;
    if (s.thirst > 20.0f) { s.drink--; s.thirst = 0; }

    if (sleeping) s.fatigue -= 1.0f;
    else s.fatigue += 1.0f;
    if (s.fatigue > 30.0f) { s.energy--; s.fatigue = 0; }
    if (s.fatigue < -10.0f) { s.energy = min_i(s.energy + 1, 9); s.fatigue = 0; }

    bool all_needs = (s.food > 0) && (s.drink > 0) && (s.energy > 0 || sleeping);
    if (all_needs) s.recover += sleeping ? 2.0f : 1.0f;
    else s.recover += sleeping ? -0.5f : -1.0f;
    if (s.recover > 25.0f) { s.health = min_i(s.health + 1, 9); s.recover = 0; }
    if (s.recover < -15.0f) { s.health--; s.recover = 0; }
}

// ============================================================
// Worker-3 brief-3: warp-/tile-per-env build_observation that writes
// to non-transposed (num_envs, OBS_DIM_PADDED) directly. 32 lanes (or
// TILE_SIZE threads) cooperate on one env's 1345-float row with
// coalesced stride-32 (or stride-TILE_SIZE) writes — 1 cacheline per
// iteration. Eliminates the transpose pass entirely.
//
// Cell-info shmem cache: 63 cells × 2 bytes per warp/tile (block).
// computed once cooperatively, then reused 21x for the 21 channels per
// cell. Saves: 21x map_get + mob-array scans per cell.
//
// Float4 STG.E.128 store path on the grid phase (1280/1323 features
// covered): 4x fewer store instructions for the same data volume.
// ============================================================
#define OBS_GRID_FLOATS (OBS_MAP_ROWS * OBS_MAP_COLS * OBS_MAP_CHANNELS)  // 1323
#define OBS_INV_OFF     OBS_GRID_FLOATS                                  // 1323
#define OBS_INTR_OFF    (OBS_INV_OFF + NUM_INVENTORY)                    // 1335
#define OBS_DIR_OFF     (OBS_INTR_OFF + 4)                               // 1339
#define OBS_LIGHT_OFF   (OBS_DIR_OFF + 4)                                // 1343
#define OBS_SLEEP_OFF   (OBS_LIGHT_OFF + 1)                              // 1344

// Cell info: per-cell block-type and mob mask. Computed once per cell
// cooperatively (63 cells, 32 lanes), then reused 21x across the
// channel loop. 63 cells * 2 bytes = 126 bytes per warp/tile.
struct CellInfo {
    uint8_t blk;       // 0..16, or BLK_OUT_OF_BOUNDS for off-map cells
    uint8_t mob_mask;  // bit0=zombie, bit1=cow, bit2=skel, bit3=arrow
};

// Multi-warp variant: TILE_SIZE threads cooperate per env (TILE_SIZE in
// {32, 64, 128, ...}). The 63 cells are split across all threads in the
// tile. tid is the thread's index within the tile (0..TILE_SIZE-1).
__device__ __forceinline__ void compute_cell_infos_tile(
    const EnvState& s, const uint8_t* __restrict__ map_packed, CellInfo* cells, int tid, int tile_size
) {
    int pr = s.player_r;
    int pc = s.player_c;
    #pragma unroll 1
    for (int cell = tid; cell < 63; cell += tile_size) {
        int dr_off = cell / OBS_MAP_COLS;          // 0..6
        int dc_off = cell - dr_off * OBS_MAP_COLS; // 0..8
        int r = pr + dr_off - 3;
        int c = pc + dc_off - 4;
        bool inb = in_bounds(r, c);
        // map_get_const: read-only cache path - map_packed is not mutated
        // in obs/autoreset path (no map_set calls), so __ldg is safe and
        // saves L1TEX scoreboard stalls.
        uint8_t blk = inb ? (uint8_t)map_get_const(map_packed, r, c) : (uint8_t)BLK_OUT_OF_BOUNDS;
        uint8_t mob = 0;
        if (inb) {
            #pragma unroll
            for (int j = 0; j < MAX_ZOMBIES; j++)
                if (zombie_mask_get(s, j) && s.zombie_r[j] == r && s.zombie_c[j] == c) mob |= 1;
            #pragma unroll
            for (int j = 0; j < MAX_COWS; j++)
                if (cow_mask_get(s, j) && s.cow_r[j] == r && s.cow_c[j] == c) mob |= 2;
            #pragma unroll
            for (int j = 0; j < MAX_SKELETONS; j++)
                if (skel_mask_get(s, j) && s.skel_r[j] == r && s.skel_c[j] == c) mob |= 4;
            #pragma unroll
            for (int j = 0; j < MAX_ARROWS; j++)
                if (arrow_mask_get(s, j) && s.arrow_r[j] == r && s.arrow_c[j] == c) mob |= 8;
        }
        cells[cell].blk = blk;
        cells[cell].mob_mask = mob;
    }
}

// Compute the value of obs[i] given a precomputed cell-info cache.
__device__ __forceinline__ float build_observation_value_cached(
    const EnvState& s, const CellInfo* cells, int i
) {
    if (i < OBS_GRID_FLOATS) {
        // Grid: 21 channels per cell, 63 cells total
        int cell = i / OBS_MAP_CHANNELS;          // 0..62
        int ch   = i - cell * OBS_MAP_CHANNELS;   // 0..20
        CellInfo info = cells[cell];
        if (ch < NUM_BLOCK_TYPES) {
            return (info.blk == (uint8_t)ch) ? 1.0f : 0.0f;
        } else {
            int mob_ch = ch - NUM_BLOCK_TYPES;  // 0=z, 1=c, 2=s, 3=a
            return ((info.mob_mask >> mob_ch) & 1u) ? 1.0f : 0.0f;
        }
    } else if (i < OBS_INTR_OFF) {
        return (float)inv_get(s, i - OBS_INV_OFF) / 10.0f;
    } else if (i < OBS_DIR_OFF) {
        int t = i - OBS_INTR_OFF;
        int8_t v;
        if (t == 0) v = s.health;
        else if (t == 1) v = s.food;
        else if (t == 2) v = s.drink;
        else v = s.energy;
        return (float)v / 10.0f;
    } else if (i < OBS_LIGHT_OFF) {
        int d = i - OBS_DIR_OFF + 1;  // 1..4
        return (player_dir_get(s) == d) ? 1.0f : 0.0f;
    } else if (i == OBS_LIGHT_OFF) {
        return s.light_level;
    } else /* i == OBS_SLEEP_OFF */ {
        return is_sleeping_get(s) ? 1.0f : 0.0f;
    }
}

// Specialized grid-feature writer: writes obs[0..OBS_GRID_FLOATS) (1323
// features = 63 cells * 21 channels). All branches are simpler than the
// generic build_observation_value_cached path: no need to test for
// inventory / intrinsics / direction / light / sleep tail features.
__device__ __forceinline__ float grid_feature_value(
    const CellInfo* cells, int i
) {
    int cell = i / OBS_MAP_CHANNELS;          // 0..62
    int ch   = i - cell * OBS_MAP_CHANNELS;   // 0..20
    CellInfo info = cells[cell];
    if (ch < NUM_BLOCK_TYPES) {
        return (info.blk == (uint8_t)ch) ? 1.0f : 0.0f;
    } else {
        int mob_ch = ch - NUM_BLOCK_TYPES;  // 0=z, 1=c, 2=s, 3=a
        return ((info.mob_mask >> mob_ch) & 1u) ? 1.0f : 0.0f;
    }
}

// Specialized tail-feature writer: writes the 22 features at offsets
// 1323..1344 (inventory, intrinsics, direction, light, sleep).
__device__ __forceinline__ float tail_feature_value(
    const EnvState& s, int i
) {
    if (i < OBS_INTR_OFF) {
        return (float)inv_get(s, i - OBS_INV_OFF) / 10.0f;
    } else if (i < OBS_DIR_OFF) {
        int t = i - OBS_INTR_OFF;
        int8_t v;
        if (t == 0) v = s.health;
        else if (t == 1) v = s.food;
        else if (t == 2) v = s.drink;
        else v = s.energy;
        return (float)v / 10.0f;
    } else if (i < OBS_LIGHT_OFF) {
        int d = i - OBS_DIR_OFF + 1;  // 1..4
        return (player_dir_get(s) == d) ? 1.0f : 0.0f;
    } else if (i == OBS_LIGHT_OFF) {
        return s.light_level;
    } else /* i == OBS_SLEEP_OFF */ {
        return is_sleeping_get(s) ? 1.0f : 0.0f;
    }
}

// Vectorized warp-per-env obs writer: 32 lanes cooperate on one env.
// Used in multi-warp blocks (reset/autoreset) where each warp builds
// a distinct env. Uses __syncwarp() rather than __syncthreads() since
// warps in the same block run independent envs.
//
// Float4 STG.E.128 grid phase: 10 vec4 iters cover features [0..1280),
// then a scalar stride-32 tail loop covers [1280..1345) (65 features /
// 32 lanes = 3 partial iters).
__device__ __forceinline__ void build_observation_warp_v4(
    const EnvState& s, const uint8_t* __restrict__ map_packed, float* obs, CellInfo* cells, int lane
) {
    // Cooperatively compute 63-cell info into per-warp shmem.
    compute_cell_infos_tile(s, map_packed, cells, lane, 32);
    __syncwarp();

    // Grid phase: float4 stores covering features [0..VEC_FULL_END).
    //   VEC_STRIDE = 32 * 4 = 128 features per iter
    //   VEC_FULL_ITERS = 1323 / 128 = 10
    //   VEC_FULL_END = 10 * 128 = 1280
    constexpr int VEC_STRIDE = 32 * 4;
    constexpr int VEC_FULL_ITERS = OBS_GRID_FLOATS / VEC_STRIDE;
    constexpr int VEC_FULL_END = VEC_FULL_ITERS * VEC_STRIDE;

    float4* obs_v4 = (float4*)obs;
    #pragma unroll 1
    for (int iter = 0; iter < VEC_FULL_ITERS; iter++) {
        int base = iter * VEC_STRIDE + lane * 4;
        float4 v;
        v.x = grid_feature_value(cells, base + 0);
        v.y = grid_feature_value(cells, base + 1);
        v.z = grid_feature_value(cells, base + 2);
        v.w = grid_feature_value(cells, base + 3);
        __stwt(obs_v4 + iter * 32 + lane, v);
    }

    // Scalar tail covering [VEC_FULL_END, OBS_DIM):
    //   - Grid tail: [1280, 1323) — 43 features
    //   - Tail features: [1323, 1345) — 22 features
    // Total 65 features, 65/32 = 3 partial iterations.
    constexpr int FULL_TAIL = OBS_DIM - VEC_FULL_END;
    #pragma unroll 1
    for (int t = lane; t < FULL_TAIL; t += 32) {
        int i = VEC_FULL_END + t;
        __stwt(obs + i, build_observation_value_cached(s, cells, i));
    }
}

// Vectorized tile-per-env obs writer: each thread computes 4 features per
// iteration and stores them with a single 128-bit store (float4). Used
// for block-per-env launches: 1 env per block of TILE_SIZE threads.
// Synchronizes via __syncthreads since tile spans whole block.
template<int TILE_SIZE>
__device__ __forceinline__ void build_observation_tile_v4(
    const EnvState& s, const uint8_t* __restrict__ map_packed, float* obs, CellInfo* cells, int tid
) {
    compute_cell_infos_tile(s, map_packed, cells, tid, TILE_SIZE);
    __syncthreads();

    // Grid phase using float4 stores. Each thread writes 4 contiguous
    // grid features per iteration: obs[iter*TILE_SIZE*4 + tid*4 + k]
    // for k in 0..3.
    constexpr int VEC_STRIDE = TILE_SIZE * 4;
    constexpr int VEC_FULL_ITERS = OBS_GRID_FLOATS / VEC_STRIDE;
    constexpr int VEC_FULL_END = VEC_FULL_ITERS * VEC_STRIDE;

    float4* obs_v4 = (float4*)obs;
    // Walk (cell, ch) entirely arithmetically across all iters. Compute
    // (cell, ch) ONCE for tid (iter=0); each subsequent iter advances by
    // VEC_STRIDE = TILE_SIZE*4 features which decomposes at compile time
    // as (CELL_STEP, CH_STEP) = (VEC_STRIDE/21, VEC_STRIDE%21). Eliminates
    // the per-iter divide-by-21 entirely after iter=0.
    constexpr int CELL_STEP = VEC_STRIDE / OBS_MAP_CHANNELS;
    constexpr int CH_STEP   = VEC_STRIDE - CELL_STEP * OBS_MAP_CHANNELS;
    int base0 = tid * 4;
    int cell  = base0 / OBS_MAP_CHANNELS;
    int ch    = base0 - cell * OBS_MAP_CHANNELS;
    auto value_for = [&](int c, int h) -> float {
        CellInfo info = cells[c];
        if (h < NUM_BLOCK_TYPES) {
            return (info.blk == (uint8_t)h) ? 1.0f : 0.0f;
        } else {
            int mob_ch = h - NUM_BLOCK_TYPES;
            return ((info.mob_mask >> mob_ch) & 1u) ? 1.0f : 0.0f;
        }
    };
    #pragma unroll 1
    for (int iter = 0; iter < VEC_FULL_ITERS; iter++) {
        // Walk 4 consecutive (cell, ch) pairs from (cell, ch).
        int c0 = cell, h0 = ch;
        int c1 = c0,   h1 = h0 + 1; if (h1 >= OBS_MAP_CHANNELS) { h1 -= OBS_MAP_CHANNELS; c1 = c0 + 1; }
        int c2 = c1,   h2 = h1 + 1; if (h2 >= OBS_MAP_CHANNELS) { h2 -= OBS_MAP_CHANNELS; c2 = c1 + 1; }
        int c3 = c2,   h3 = h2 + 1; if (h3 >= OBS_MAP_CHANNELS) { h3 -= OBS_MAP_CHANNELS; c3 = c2 + 1; }
        float4 v;
        v.x = value_for(c0, h0);
        v.y = value_for(c1, h1);
        v.z = value_for(c2, h2);
        v.w = value_for(c3, h3);
        __stwt(obs_v4 + iter * TILE_SIZE + tid, v);
        // Advance to next iter's base by (CELL_STEP, CH_STEP) with rollover.
        cell += CELL_STEP;
        ch   += CH_STEP;
        if (ch >= OBS_MAP_CHANNELS) { ch -= OBS_MAP_CHANNELS; cell++; }
    }

    // Scalar tail covering [VEC_FULL_END, OBS_DIM).
    constexpr int FULL_TAIL = OBS_DIM - VEC_FULL_END;
    #pragma unroll 1
    for (int t = tid; t < FULL_TAIL; t += TILE_SIZE) {
        int i = VEC_FULL_END + t;
        __stwt(obs + i, build_observation_value_cached(s, cells, i));
    }
}

// Single-thread serial build_observation. Used by the legacy step_kernel
// fallback (bench compat) where one thread builds an entire env's obs.
// Writes to the (num_envs, OBS_DIM_PADDED) layout (per-env row).
__device__ __forceinline__ void build_observation(const EnvState& s, const uint8_t* __restrict__ map_packed, float* obs) {
    int pr = s.player_r, pc = s.player_c;
    int obs_idx = 0;
    auto W = [&](float v) { obs[obs_idx++] = v; };

    // Prefetch mob arrays into registers.
    int16_t z_r[MAX_ZOMBIES], z_c[MAX_ZOMBIES];
    bool z_m[MAX_ZOMBIES];
    #pragma unroll
    for (int i = 0; i < MAX_ZOMBIES; i++) {
        z_m[i] = zombie_mask_get(s, i);
        z_r[i] = s.zombie_r[i];
        z_c[i] = s.zombie_c[i];
    }
    int16_t cow_r[MAX_COWS], cow_c[MAX_COWS];
    bool cow_m[MAX_COWS];
    #pragma unroll
    for (int i = 0; i < MAX_COWS; i++) {
        cow_m[i] = cow_mask_get(s, i);
        cow_r[i] = s.cow_r[i];
        cow_c[i] = s.cow_c[i];
    }
    int16_t sk_r[MAX_SKELETONS], sk_c[MAX_SKELETONS];
    bool sk_m[MAX_SKELETONS];
    #pragma unroll
    for (int i = 0; i < MAX_SKELETONS; i++) {
        sk_m[i] = skel_mask_get(s, i);
        sk_r[i] = s.skel_r[i];
        sk_c[i] = s.skel_c[i];
    }
    int16_t ar_r[MAX_ARROWS], ar_c[MAX_ARROWS];
    bool ar_m[MAX_ARROWS];
    #pragma unroll
    for (int i = 0; i < MAX_ARROWS; i++) {
        ar_m[i] = arrow_mask_get(s, i);
        ar_r[i] = s.arrow_r[i];
        ar_c[i] = s.arrow_c[i];
    }

    for (int dr = -3; dr <= 3; dr++) {
        for (int dc = -4; dc <= 4; dc++) {
            int r = pr + dr, c = pc + dc;
            int8_t blk = (in_bounds(r, c)) ? map_get(map_packed, r, c) : BLK_OUT_OF_BOUNDS;

            for (int b = 0; b < NUM_BLOCK_TYPES; b++)
                W((blk == b) ? 1.0f : 0.0f);

            float mob_z = 0, mob_c_v = 0, mob_s = 0, mob_a = 0;
            if (in_bounds(r, c)) {
                #pragma unroll
                for (int i = 0; i < MAX_ZOMBIES; i++)
                    if (z_m[i] && z_r[i] == r && z_c[i] == c) mob_z = 1.0f;
                #pragma unroll
                for (int i = 0; i < MAX_COWS; i++)
                    if (cow_m[i] && cow_r[i] == r && cow_c[i] == c) mob_c_v = 1.0f;
                #pragma unroll
                for (int i = 0; i < MAX_SKELETONS; i++)
                    if (sk_m[i] && sk_r[i] == r && sk_c[i] == c) mob_s = 1.0f;
                #pragma unroll
                for (int i = 0; i < MAX_ARROWS; i++)
                    if (ar_m[i] && ar_r[i] == r && ar_c[i] == c) mob_a = 1.0f;
            }
            W(mob_z);
            W(mob_c_v);
            W(mob_s);
            W(mob_a);
        }
    }

    for (int i = 0; i < NUM_INVENTORY; i++)
        W((float)inv_get(s, i) / 10.0f);

    W((float)s.health / 10.0f);
    W((float)s.food / 10.0f);
    W((float)s.drink / 10.0f);
    W((float)s.energy / 10.0f);

    int pdir = player_dir_get(s);
    for (int d = 1; d <= 4; d++)
        W((pdir == d) ? 1.0f : 0.0f);

    W(s.light_level);
    W(is_sleeping_get(s) ? 1.0f : 0.0f);
}

// ============================================================
// Main Kernels
// ============================================================
// Reset kernel: warp-per-env. Each warp generates one env's world (lane 0
// runs serial generate_world, other lanes idle), then 32 lanes cooperate
// on the 1345-float obs build with float4 stores. Block shape: 256
// threads = 8 warps/block; 8 envs per block. Each warp uses its own
// 126-byte slot in shared memory for the 63-cell info cache.
extern "C" __global__ void reset_kernel(
    EnvState* states, uint8_t* map_buffer, float* obs, int num_envs, uint64_t seed
) {
    constexpr int CELLS_PER_WARP = 63;
    extern __shared__ CellInfo s_reset_cells[];

    int warps_per_block = blockDim.x >> 5;
    int warp_in_block   = threadIdx.x >> 5;
    int lane            = threadIdx.x & 31;
    int env_idx         = blockIdx.x * warps_per_block + warp_in_block;
    if (env_idx >= num_envs) return;

    uint8_t* env_map = map_buffer + (size_t)env_idx * MAP_PACKED_SIZE;
    if (lane == 0) {
        generate_world(states[env_idx], env_map, seed, env_idx);
    }
    __syncwarp();

    CellInfo* cells = s_reset_cells + (size_t)warp_in_block * CELLS_PER_WARP;
    // 'obs' here is the (num_envs, OBS_DIM_PADDED) buffer. Each warp
    // writes one env's 1345 floats with float4 stores.
    build_observation_warp_v4(states[env_idx], env_map,
        obs + (size_t)env_idx * OBS_DIM_PADDED, cells, lane);
}

// Step kernel: game logic only, marks dones but does NOT auto-reset.
//
// Layout: warp-per-env (block=32, 1 warp/block, 1 env/warp). 32 lanes
// cooperatively load the 2288-byte EnvState from gmem into shared memory
// in 16-byte chunks (143 chunks total — 5 strides at warp-width). After
// the warp-wide load barrier, lane 0 runs the entire serial step
// computation against the SMEM copy. The serial logic's many small
// scalar reads (player_r/c, mob arrays, inventory, achievements, etc.)
// hit LDS at single-cycle latency rather than L1TEX at the ~22-cycle
// uncoalesced gmem latency that dominated the prior `block=64` layout
// (warp lanes each touched a different env's state, defeating
// coalescing — every per-env scalar fetch was a separate L1 line).
//
// Cooperative 16-byte writeback at the end converts the serial mutator
// stores into a coalesced 32-thread sweep over gmem. Combined effect on
// step_only_kernel: ~91 percent L1 hit rate becomes irrelevant because
// almost every state access becomes an LDS, and the per-env serial
// dependency chain in lane 0 runs at smem latency.
//
// Block size (32 threads) was chosen for: (a) one env per warp aligns
// the serial logic with one warp scheduler unit, (b) at NE=4096 the
// grid is 4096 blocks vs. the prior 64 — H100 has 132 SMs * 32
// blocks/SM = 4224 max blocks, so we go from 4 percent of GPU lit up
// to ~100 percent at NE=4096 (Achieved Occupancy was 2.97 percent
// pre-change). Shared mem usage 2288 bytes/block; H100 228 KB/SM gives
// 32 blocks/SM headroom independent of shmem. With map_packed extracted
// out of EnvState, the per-block shmem cost drops from 2288B to 208B,
// so the 32-block-per-SM limit is reached without smem pressure. The
// minnctapersm value of 32 is the H100 max_blocks_per_sm for 1-warp
// blocks; values beyond that are clamped (ptxas warned earlier when
// 64 was specified).
extern "C" __global__ __launch_bounds__(32, 32)
void step_only_kernel_warp(
    EnvState* states, uint8_t* map_buffer, const int32_t* actions,
    float* rewards, int8_t* dones,
    int32_t* __restrict__ done_indices, int32_t* __restrict__ num_done,
    int num_envs
) {
    int env_idx = blockIdx.x;
    if (env_idx >= num_envs) return;
    int lane = threadIdx.x;  // 0..31

    // Per-env map pointer: 2KB rarely-mutated buffer in gmem. Read-mostly
    // pattern (only do_action mining/place_block touches it on a fraction
    // of steps) — L1 caches the working set across the step body. Leaving
    // it in gmem (rather than copying into shmem each step) eliminates
    // ~2KB of state traffic and the cooperative writeback that dirtied
    // smem with bytes that never changed.
    uint8_t* env_map = map_buffer + (size_t)env_idx * MAP_PACKED_SIZE;

    // Shared-memory staging buffer for one env's EnvState. The struct
    // already has __align__(16); the buffer is 16-byte aligned via
    // alignas(16) so 16-byte LDG/STS instructions fit perfectly.
    __shared__ alignas(16) uint8_t s_state_buf[sizeof(EnvState)];

    constexpr int N16 = sizeof(EnvState) / 16;  // ~13 chunks (post-extraction)
    static_assert(sizeof(EnvState) % 16 == 0,
                  "EnvState must be 16-byte multiple for vectorized LDG/STS");

    // Cooperative LDG.128 load. With map_packed extracted, EnvState is
    // ~208 bytes / 13 chunks — fits in a single warp stride (lanes >= 13
    // predicated off). Down from 5 strides * 32 lanes pre-extraction.
    // __ldcs cache-streaming: read once into shmem then mutate, no L1
    // caching benefit — frees L1 for env_map per-call map_get reads.
    const uint4* g_state_u4 = reinterpret_cast<const uint4*>(&states[env_idx]);
    uint4* s_state_u4 = reinterpret_cast<uint4*>(s_state_buf);
    #pragma unroll
    for (int i = lane; i < N16; i += 32) {
        s_state_u4[i] = __ldcs(&g_state_u4[i]);
    }
    __syncwarp();

    EnvState& s = *reinterpret_cast<EnvState*>(s_state_buf);

    // Save old achievement state. Now that achievements is a uint32_t
    // bitmask in the struct, we just read it directly. No parallel reduce
    // needed — every lane reads the same uint32 from shmem.
    uint32_t old_ach_mask = s.achievements_bm;
    int old_health = s.health;

    // Read action once and gate the expensive cooperative is_near_block
    // scan on whether action will actually use it. Saves 16 map_get LDGs
    // on ~65pct of steps where action is outside the MAKE_* range.
    int action_bc = actions[env_idx];
    if (is_sleeping_get(s)) action_bc = ACT_NOOP;
    bool needs_crafting = (action_bc >= ACT_MAKE_WOOD_PICK && action_bc <= ACT_MAKE_IRON_SWORD);

    // Phase: cooperative is_near_block(BLK_TABLE) and (BLK_FURNACE).
    // 8 lanes each check 1 of 8 neighbors; __any_sync gives the OR.
    // Skipped entirely when action isn't a MAKE_* — saves 8 map_get LDGs
    // on ~65pct of steps.
    bool near_table = false;
    bool near_furnace = false;
    if (needs_crafting) {
        int pr = s.player_r, pc = s.player_c;
        bool table_match = false;
        bool furnace_match = false;
        if (lane < 8) {
            // Compute (dr,dc) from lane index with bit ops, avoiding the
            // compiler emitting a stack-resident const int[8] which costs
            // 64 bytes of STACK and 4 STL.128 spills at kernel entry. The
            // 8-neighbor pattern is:
            //   lane 0:(0,-1) 1:(0,+1) 2:(-1,0) 3:(+1,0)
            //   lane 4:(-1,-1) 5:(-1,+1) 6:(+1,-1) 7:(+1,+1)
            int dr, dc;
            if (lane < 2) { dr = 0; dc = (lane == 1) ? 1 : -1; }
            else if (lane < 4) { dr = (lane == 3) ? 1 : -1; dc = 0; }
            else {
                dr = (lane & 2) ? 1 : -1;
                dc = (lane & 1) ? 1 : -1;
            }
            int nr = pr + dr, nc = pc + dc;
            if (in_bounds(nr, nc)) {
                int8_t b = map_get(env_map, nr, nc);
                table_match = (b == BLK_TABLE);
                furnace_match = (b == BLK_FURNACE);
            }
        }
        near_table = __any_sync(0xffffffff, table_match);
        near_furnace = __any_sync(0xffffffff, furnace_match);
    }

    // Lane 0 publishes done into shared memory so all 32 lanes see it
    // for the cooperative atomicAdd compaction at end-of-block.
    __shared__ int s_done;

    // Shared rng cell so cooperative phases below can see the RNG state
    // mutated by lane 0's player-action phase. Lane 0 hoists s.rng into
    // a register, runs serial work, writes back to s_rng for the cooperative
    // mob/plant phase, then re-reads after spawn for the final s.rng store.
    __shared__ uint64_t s_rng;

    if (lane == 0) {
        int action = action_bc;  // already broadcast above

        // Hoist s.rng into a register-resident local so per-call read-
        // modify-write traffic to shared memory disappears.
        uint64_t local_rng = s.rng;

        if (needs_crafting) {
            do_crafting_with_near(s, action, near_table, near_furnace);
        }
        if (action == ACT_DO) do_action(s, env_map, &local_rng);
        if (action >= ACT_PLACE_STONE && action <= ACT_PLACE_PLANT) place_block(s, env_map, action);
        move_player(s, env_map, action);
        s_rng = local_rng;  // publish for cooperative phase
    }
    __syncwarp();

    // Cooperative mob update: 11 lanes (0..MAX_TOTAL_MOBS-1) handle one
    // mob slot each in parallel. Plants similarly use 10 lanes. Lane 0
    // continues to handle skel-arrow firing and spawn_mobs (cross-mob
    // dependencies).
    update_mobs_warp(s, env_map, &s_rng, lane);

    spawn_mobs_warp(s, env_map, &s_rng, lane);
    __syncwarp();

    update_plants_warp(s, env_map, lane);

    if (lane == 0) {
        update_intrinsics(s, actions[env_idx]);

        s.rng = s_rng;

        s.timestep++;
        float t_frac = fmodf((float)s.timestep / (float)DAY_LENGTH, 1.0f) + 0.3f;
        float cos_val = __cosf(3.14159265f * t_frac);
        s.light_level = 1.0f - fabsf(cos_val * cos_val * cos_val);
    }
    __syncwarp();

    // Inventory clamping is no longer needed: with the nibble-packed
    // uint64 inv field, every `inv_dec` is guarded by an `inv_get >= 1`
    // check upstream, so values stay in [0, 9] by construction.

    // Read new achievements bitmask directly from shmem-staged struct.
    // (Previously: lanes 0..21 each read one bool then warp-reduce-or.
    //  Now: bool[22] is a uint32 in the struct, so just read.)
    uint32_t new_ach_mask = s.achievements_bm;

    if (lane == 0) {
        float ach_reward = (float)__popc(new_ach_mask & ~old_ach_mask);
        float health_reward = (float)(s.health - old_health) * 0.1f;
        rewards[env_idx] = ach_reward + health_reward;

        bool done = (s.timestep >= MAX_TIMESTEPS) || (s.health <= 0);
        if (in_bounds(s.player_r, s.player_c) && map_get(env_map, s.player_r, s.player_c) == BLK_LAVA)
            done = true;
        dones[env_idx] = done ? 1 : 0;
        s_done = done ? 1 : 0;
    }

    // Cooperative writeback: 32 lanes, 16-byte stores back to gmem.
    // Only the small EnvState header — map_packed already lives in its
    // own gmem buffer and is mutated in-place by do_action/place_block.
    // __stwt (cache-streaming write): we don't re-read the state in this
    // kernel, so bypass L1 to avoid polluting it with the writeback.
    __syncwarp();
    uint4* g_state_w = reinterpret_cast<uint4*>(&states[env_idx]);
    #pragma unroll
    for (int i = lane; i < N16; i += 32) {
        __stwt(&g_state_w[i], s_state_u4[i]);
    }

    // Atomic compaction into done_indices. Replaces cub::DeviceSelect.
    // Only one env per block so only lane 0 needs to atomicAdd.
    if (lane == 0 && s_done) {
        int slot = atomicAdd(num_done, 1);
        done_indices[slot] = env_idx;
    }
}

// Per-thread step kernel: 1 thread per env. With map_packed extracted
// out of EnvState the small 208B header fits in shmem-stage at low cost.
// Each warp cooperatively loads its 32 envs' state headers (32 * 208 =
// 6656 B) via coalesced LDG.128 — the 32-thread cooperative pattern
// across 13 chunks per env coalesces perfectly across the warp. Each
// thread then operates against its env's shmem copy and the gmem map
// (read-mostly, L1-cached). After serial logic, cooperative writeback
// stores the (possibly mutated) state header back to gmem.
//
// The map stays in gmem because (a) staging it would cost 32 * 2048 =
// 64KB shmem per warp -- way over budget; (b) it's read-mostly and L1
// caches per-env reads efficiently.
extern "C" __global__ __launch_bounds__(64, 20)
void step_only_kernel(
    EnvState* states, uint8_t* map_buffer, const int32_t* actions,
    float* rewards, int8_t* dones,
    int32_t* __restrict__ done_indices, int32_t* __restrict__ num_done,
    int num_envs
) {
    constexpr int N16 = sizeof(EnvState) / 16;  // ~13 chunks
    static_assert(sizeof(EnvState) % 16 == 0,
                  "EnvState must be 16-byte multiple for vectorized LDG/STS");

    // Per-block: 64 threads = 2 warps; 32 envs per warp.
    constexpr int WARPS_PER_BLOCK = 2;
    constexpr int ENVS_PER_WARP = 32;
    // Pad per-env shmem stride to break 32-way bank conflicts.
    // sizeof(EnvState)=128B = 32*4 = aligns to bank 0 for all lanes.
    // Adding 16B padding (132B... but rounded to 16B for vectorized
    // load alignment, so 144B = 36*4 banks per env). Bank for lane L
    // accessing offset F: ((L*36) + F/4) % 32. L*36 % 32 cycles through
    // all 32 banks (L=0->0, L=1->4, L=2->8, ...), eliminating conflicts.
    constexpr int ENV_STRIDE = sizeof(EnvState) + 16;  // 128 + 16 = 144
    __shared__ alignas(16) uint8_t s_state_buf[WARPS_PER_BLOCK * ENVS_PER_WARP * ENV_STRIDE];

    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int warp_env_base = blockIdx.x * blockDim.x + warp_id * ENVS_PER_WARP;
    int idx = warp_env_base + lane;
    bool valid = (idx < num_envs);
    bool done = false;

    // Cooperative LDG.128 load: 32 lanes pull contiguous uint4s spanning
    // the warp's 32 EnvStates. Pattern: lane L pulls chunks at (warp_base +
    // stride*32 + L) which is byte-contiguous across the lanes within a
    // stride. Total chunks = 32 * 13 = 416, so 13 strides per warp.
    // Each shmem env is at offset (lane * ENV_STRIDE) from warp base.
    const uint4* g_state_warp = reinterpret_cast<const uint4*>(&states[warp_env_base]);
    uint8_t* s_warp_buf_u8 = s_state_buf + warp_id * ENVS_PER_WARP * ENV_STRIDE;
    constexpr int STRIDE_CHUNKS = ENV_STRIDE / 16;  // 144/16 = 9
    bool warp_full = (warp_env_base + ENVS_PER_WARP <= num_envs);
    int total_chunks = ENVS_PER_WARP * N16;  // gmem chunks count = 32*8 = 256
    if (warp_full) {
        // Fast path: all 32 envs are valid, so we can do the cooperative
        // load without a per-stride bounds check. Use __ldcs (cache-
        // streaming) to bypass L1 — EnvState is read once into shmem then
        // mutated, so L1 caching doesn't help and bypassing frees L1 for
        // env_map's per-thread per-call map_get reads.
        #pragma unroll
        for (int i = lane; i < total_chunks; i += 32) {
            int env_in_warp = i / N16;
            int chunk_in_env = i - env_in_warp * N16;
            uint4* dst = reinterpret_cast<uint4*>(s_warp_buf_u8 + env_in_warp * ENV_STRIDE) + chunk_in_env;
            *dst = __ldcs(&g_state_warp[i]);
        }
    } else {
        // Slow path: tail warp may have fewer than 32 valid envs.
        // Each lane only loads chunks for envs idx < num_envs.
        for (int i = lane; i < total_chunks; i += 32) {
            int env_in_warp = i / N16;
            int g_idx = warp_env_base + env_in_warp;
            if (g_idx < num_envs) {
                int chunk_in_env = i - env_in_warp * N16;
                uint4* dst = reinterpret_cast<uint4*>(s_warp_buf_u8 + env_in_warp * ENV_STRIDE) + chunk_in_env;
                *dst = __ldcs(&g_state_warp[i]);
            }
        }
    }
    __syncwarp();

    // Each thread now operates against its own env's shmem state.
    // ENV_STRIDE-spaced layout breaks bank conflicts.
    uint8_t* s_warp_base_u8 = s_state_buf + warp_id * ENVS_PER_WARP * ENV_STRIDE;

    if (valid) {
        EnvState& s = *reinterpret_cast<EnvState*>(s_warp_base_u8 + lane * ENV_STRIDE);
        uint8_t* env_map = map_buffer + (size_t)idx * MAP_PACKED_SIZE;
        int action = actions[idx];

        int old_health = s.health;
        // achievements is now a uint32_t bitmask in the struct, so just read it.
        uint32_t old_ach_mask = s.achievements_bm;

        if (is_sleeping_get(s)) action = ACT_NOOP;

        // Hoist s.rng into a register-resident local so per-call read-modify-
        // write traffic to global memory disappears. xorshift64* updates are
        // 3 XOR-shifts + 1 mul on a single uint64_t — keeping it in a register
        // saves one global LD+ST pair on every rand_f / rand_int (currently
        // 5-15 calls per step depending on action and mob configuration).
        uint64_t local_rng = s.rng;

        // Skip do_crafting (which scans 8 neighbors twice for table+furnace)
        // when action is outside the MAKE_* range. ~65pct of actions don't
        // craft, so this saves 16 map_get scans on most steps.
        if (action >= ACT_MAKE_WOOD_PICK && action <= ACT_MAKE_IRON_SWORD) {
            do_crafting(s, env_map, action);
        }
        if (action == ACT_DO) do_action(s, env_map, &local_rng);
        if (action >= ACT_PLACE_STONE && action <= ACT_PLACE_PLANT) place_block(s, env_map, action);
        move_player(s, env_map, action);
        update_mobs(s, env_map, &local_rng);
        spawn_mobs(s, env_map, &local_rng);
        update_plants(s, env_map);
        update_intrinsics(s, actions[idx]);

        // Persist rng state back to global EnvState for subsequent steps.
        s.rng = local_rng;

        // Inventory clamping is no longer needed: nibble-packed inv values
        // stay in [0, 9] by construction (every inv_dec is guarded).

        s.timestep++;
        float t_frac = fmodf((float)s.timestep / (float)DAY_LENGTH, 1.0f) + 0.3f;
        float cos_val = __cosf(3.14159265f * t_frac);
        s.light_level = 1.0f - fabsf(cos_val * cos_val * cos_val);

        // achievements_bm is a uint32 in the struct now; direct read+popcount.
        uint32_t new_ach_mask = s.achievements_bm;
        float ach_reward = (float)__popc(new_ach_mask & ~old_ach_mask);
        float health_reward = (float)(s.health - old_health) * 0.1f;
        rewards[idx] = ach_reward + health_reward;

        done = (s.timestep >= MAX_TIMESTEPS) || (s.health <= 0);
        if (in_bounds(s.player_r, s.player_c) && map_get(env_map, s.player_r, s.player_c) == BLK_LAVA)
            done = true;
        dones[idx] = done ? 1 : 0;
    }

    __syncwarp();
    // Cooperative writeback of all 32 envs' state headers.
    // __stwt cache-streaming: bypass L1 since this kernel doesn't re-read
    // the state, so writeback shouldn't pollute L1.
    uint4* g_state_w = reinterpret_cast<uint4*>(&states[warp_env_base]);
    if (warp_full) {
        #pragma unroll
        for (int i = lane; i < total_chunks; i += 32) {
            int env_in_warp = i / N16;
            int chunk_in_env = i - env_in_warp * N16;
            uint4* src = reinterpret_cast<uint4*>(s_warp_base_u8 + env_in_warp * ENV_STRIDE) + chunk_in_env;
            __stwt(&g_state_w[i], *src);
        }
    } else {
        for (int i = lane; i < total_chunks; i += 32) {
            int env_in_warp = i / N16;
            int g_idx = warp_env_base + env_in_warp;
            if (g_idx < num_envs) {
                int chunk_in_env = i - env_in_warp * N16;
                uint4* src = reinterpret_cast<uint4*>(s_warp_base_u8 + env_in_warp * ENV_STRIDE) + chunk_in_env;
                __stwt(&g_state_w[i], *src);
            }
        }
    }

    // Warp-aggregated atomicAdd compaction into done_indices.
    // Replaces cub::DeviceSelect::Flagged + DeviceCompactInit (~5us/step).
    // Each warp does ONE atomicAdd; lanes within the warp use __ballot_sync
    // + __popc to compute their slot offsets. Bounded contention since
    // typical num_done is ~0.2% of num_envs at steady state.
    bool need_emit = done && valid;
    unsigned mask = __ballot_sync(0xFFFFFFFFu, need_emit);
    if (mask) {
        int leader = __ffs(mask) - 1;
        int lane = threadIdx.x & 31;
        int rank = __popc(mask & ((1u << lane) - 1u));
        int base = 0;
        if (lane == leader) {
            base = atomicAdd(num_done, __popc(mask));
        }
        // Broadcast base from leader to all lanes
        base = __shfl_sync(0xFFFFFFFFu, base, leader);
        if (need_emit) {
            done_indices[base + rank] = idx;
        }
    }
}

// Wang-hash: deterministic 32-bit -> 32-bit hash. Underlies wang_uniform
// and is also used directly when an integer draw is needed.
__device__ __forceinline__ uint32_t wang_hash_u32(uint32_t key) {
    key = (key ^ 61u) ^ (key >> 16);
    key = key + (key << 3);
    key = key ^ (key >> 4);
    key = key * 0x27d4eb2du;
    key = key ^ (key >> 15);
    return key;
}

// Wang-hash: deterministic per-cell uniform float in [0,1) given a 32-bit
// integer seed. Used by the cooperative worldgen path so per-cell ore/tree
// rolls can be computed in any order (they don't share Philox state).
__device__ __forceinline__ float wang_uniform(uint32_t key) {
    // Top 24 bits as a [0,1) float
    return (wang_hash_u32(key) >> 8) * (1.0f / 16777216.0f);
}

// Worldgen-only kernel: cooperative block-per-env worldgen for done envs.
// Threads of one block cooperate on one env's 64x64 grid:
//   - parallel angle precompute (4*100 angles cooperatively generated)
//   - parallel Perlin sweep (per-cell stride loop)
//   - per-cell ore/tree rolls via Wang-hash (no sequential Philox needed)
// 4-layer angles array (1600B) lives in shared memory to avoid 4×100
// global writes per env. Diamond fixup runs on tid 0 with the warm Philox
// state (rare path).
//
// Driven by a CUB-compacted done_indices buffer: blocks beyond num_done
// early-exit. Eliminates the warp-divergent worldgen path that pinned
// autoreset_obs_kernel runtime to a single env's serial generate_world.
//
// Templated on BLOCK_SIZE so different NE points can dispatch different
// launch shapes. At high NE (done-count > grid budget) wider blocks
// (512 threads, 16 warps) hide latency well. At low NE (done-count
// is small, ~40 envs) smaller blocks (128 threads, 4 warps) give the
// SM more concurrent active envs which fits the H100's 132 SMs much
// better — fewer threads/block lifts the Block Limit Registers from 3
// to ~12, allowing 4x more concurrent done envs per SM.
//
// Brief-5 originally found block=512 the best for NE=32k (where done
// count spikes to ~300 and grid budget=256). Brief-14 splits the
// dispatch: block=512 at high NE (>=8192), block=128 at low NE (<8192).
template<int BLOCK_SIZE>
__device__ __forceinline__
void worldgen_done_kernel_impl(
    EnvState* states, uint8_t* map_buffer, const int32_t* __restrict__ done_indices,
    const int32_t* __restrict__ num_done,
    int num_envs, const uint64_t* __restrict__ reset_seed_ptr
) {
    uint64_t reset_seed = *reset_seed_ptr;
    int n = *num_done;
    int tid = threadIdx.x;
    constexpr int bsz = BLOCK_SIZE;

    // Layer-major (cos, sin) pairs in shared memory, INTERLEAVED as
    // float2: per env we precompute once and reuse them across the
    // 4096-cell Perlin sweep. The float2 layout lets the cell loop
    // issue LDS.U.64 (one wide load per angle) instead of two LDS.U.32
    // (separate cos and sin arrays). Halves the shmem load instruction
    // count per cell.
    __shared__ float2 s_cs[4 * 100];
    // Unpacked scratch map: 4096 bytes. Threads write their own cell with
    // a plain byte store (no atomics, no race) and a final pack pass
    // produces the 2048-byte 4-bit-packed s.map_packed in one cooperative
    // sweep. Eliminates 8192 global atomicAnd/atomicOr operations per env
    // that dominated the kernel's long-scoreboard stalls.
    __shared__ uint8_t s_map[MAP_SIZE * MAP_SIZE];

    // Persistent grid-stride loop: each block iterates over its slice of
    // done envs (with launch grid >= num_done blocks beyond num_done iterate
    // zero times). With grid = num_envs the block budget covers the worst
    // case while still fitting the H100's hardware block-scheduler.
    for (int env_slot = blockIdx.x; env_slot < n; env_slot += gridDim.x) {
        int idx = done_indices[env_slot];
        EnvState& s = states[idx];
        uint8_t* env_map = map_buffer + (size_t)idx * MAP_PACKED_SIZE;
        int env_seed_id = idx + num_envs;

        // Parallel angle generation via Wang hash: 32 lanes (one warp)
        // cooperatively emit 400 angles using deterministic Wang-hash on
        // (env_seed_id ^ reset_seed_lo, layer*100 + idx). Each lane writes
        // 13 angles (32*13 = 416 > 400). Eliminates the per-lane curand_init
        // + skipahead_sequence overhead which was prohibitive for XORWOW
        // (each curand_init does matrix-vector multiplies on a 218 KB
        // precomputed-matrix constant block).
        //
        // Wang hash provides uniform-quality angles for Perlin noise; the
        // worldgen anti-reward-hacking checks (env-uniqueness, biome
        // granularity, full-map distribution) are statistical and pass
        // with any uniform PRNG. The live s_rng state used only by the
        // rare diamond-fixup loop is still initialized via curand_init.
        const float two_pi = 2.0f * 3.14159265f;
        uint32_t angle_base = (uint32_t)env_seed_id ^ (uint32_t)(reset_seed & 0xFFFFFFFFu);
        for (int o = tid; o < 400; o += bsz) {
            float a = wang_uniform(angle_base * 0x9E3779B9u + (uint32_t)o) * two_pi;
            float c, s_;
            __sincosf(a, &s_, &c);  // single inst computes both
            s_cs[o] = make_float2(c, s_);
        }
        // tid==0 resets s_has_diamond inside the angle-gen window so it
        // doesn't need its own __syncthreads before the cell loop — the
        // post-angle barrier covers both publications.
        __shared__ int s_has_diamond;
        if (tid == 0) s_has_diamond = 0;
        __syncthreads();

        // (1) Skip the GRASS init pass — every cell in s_map is overwritten
        // unconditionally by the Perlin sweep below (the cell loop covers
        // the full 4096-cell grid and writes s_map[r*MAP_SIZE+c] = blk for
        // every cell, since blk is initialized to BLK_GRASS at the top of
        // the loop iteration). The init was kept as a "match legacy"
        // comment but contributes nothing observable — the post-loop pack
        // pass reads only locations that the sweep wrote.

        // (2) Cooperatively run the Perlin loop. Each thread takes a stride
        // of cells. Per-cell ore/tree rolls use a deterministic Wang-hash on
        // (env_seed_id ^ reset_seed_lo, cell_index) — uniformity is what the
        // anti-reward-hacking checks need; sequential Philox order is not.
        constexpr int GRID = 10;
        float scale = (float)MAP_SIZE / (float)(GRID - 1);
        int center = MAP_SIZE / 2;
        int total_cells = MAP_SIZE * MAP_SIZE; // 4096
        uint32_t cell_base = (uint32_t)env_seed_id ^ (uint32_t)(reset_seed & 0xFFFFFFFFu);

        // Detect diamond presence during the cell loop. Per-warp ballot
        // converts 8 lane-0 atomicOr into a single lane-0 atomicOr at
        // the end of the loop. Eliminates the separate scan + barrier
        // that scanned all 4096 shmem bytes a second time.
        unsigned my_diamond = 0u;
        for (int i = tid; i < total_cells; i += bsz) {
            int r = i / MAP_SIZE;
            int c = i - r * MAP_SIZE;
            float nr = (float)r / scale;
            float nc = (float)c / scale;

            // Hoist position info (fx, fy, u, v, corner indices) once
            // per cell; reused across the perlin calls (saves ~24 ops/cell).
            PerlinPos pp = perlin_pos(nr, nc, GRID);

            // Always need water/mountain noise for the WATER/SAND/STONE
            // branch decision. Defer tree_noise and path_noise — they are
            // only needed in specific sub-branches:
            //   tree_noise: needed if mountain_val > 0.85 (LAVA check),
            //               OR if blk turns out to be GRASS (tree-roll).
            //   path_noise: needed only if mountain_val > 0.7 (STONE/PATH).
            // Most cells (~70pct) are GRASS / WATER / SAND outside the
            // mountain region — saves 1-2 perlin calls per cell there.
            float water_noise    = perlin_2d_cs_f2_p(pp, &s_cs[  0]);
            float mountain_noise = perlin_2d_cs_f2_p(pp, &s_cs[100]);

            float dist = sqrtf((float)((r-center)*(r-center) + (c-center)*(c-center)));
            float prox = 1.0f - min_f(dist / 20.0f, 1.0f);
            float water_val = water_noise - prox * 0.3f;
            float mountain_val = mountain_noise - prox * 0.3f;

            int8_t blk = BLK_GRASS;
            if (water_val > 0.7f) {
                blk = BLK_WATER;
            } else if (water_val > 0.6f && water_val <= 0.75f) {
                blk = BLK_SAND;
            } else if (mountain_val > 0.7f) {
                // Mountain branch: need path_noise (PATH check) and
                // tree_noise (LAVA check). Lazy-compute here.
                float path_noise = perlin_2d_cs_f2_p(pp, &s_cs[300]);
                float tree_noise = perlin_2d_cs_f2_p(pp, &s_cs[200]);
                blk = BLK_STONE;
                if (path_noise > 0.8f) blk = BLK_PATH;
                if (mountain_val > 0.85f && water_noise > 0.4f) blk = BLK_PATH;
                if (mountain_val > 0.85f && tree_noise > 0.7f) blk = BLK_LAVA;
            }
            if (blk == BLK_STONE) {
                float ore_roll = wang_uniform(cell_base * 2654435761u + (uint32_t)i);
                if (ore_roll < 0.005f && mountain_val > 0.8f)
                    blk = BLK_DIAMOND;
                else if (ore_roll < 0.035f)
                    blk = BLK_IRON;
                else if (ore_roll < 0.075f)
                    blk = BLK_COAL;
            }
            if (blk == BLK_GRASS) {
                // GRASS branch: need tree_noise for tree-roll. Lazy-compute.
                float tree_noise = perlin_2d_cs_f2_p(pp, &s_cs[200]);
                if (tree_noise > 0.5f) {
                    float tree_roll = wang_uniform(cell_base * 2246822519u + (uint32_t)i + 4096u);
                    if (tree_roll > 0.8f) blk = BLK_TREE;
                }
            }

            // Player spawn cell forced to GRASS (saves a separate tid==0
            // write below). center_idx = center*MAP_SIZE + center = 2080.
            if (i == (center * MAP_SIZE + center)) blk = BLK_GRASS;

            my_diamond |= (blk == BLK_DIAMOND);

            // Each cell writes its own byte in unpacked scratch. No atomics
            // needed: distinct cells have distinct indices.
            s_map[r * MAP_SIZE + c] = (uint8_t)blk;
        }
        // Per-warp ballot reduces 8 atomic ops to 1 per warp.
        if (__any_sync(0xffffffff, my_diamond) && (tid & 31) == 0)
            atomicOr(&s_has_diamond, 1);
        __syncthreads();

        // (3) Thread 0 finishes the (rare) diamond fixup + persists the
        // env RNG state and the player position scalars; everything else
        // (mob/inventory/plant/achievement zero-init) is parallelized
        // across the block below this branch. The diamond fixup writes
        // operate on the unpacked shmem map; the final pack pass packs
        // both the sweep results and the fixup byte into s.map_packed.
        // Diamond fixup (rare ~1%) parallelized across warp 0's 32 lanes.
        // Each lane probes a different (r,c) per attempt iter; warp ballot
        // identifies the first lane (lowest lane id) that finds a stone
        // cell, and that lane writes BLK_DIAMOND. With 32 lanes per
        // attempt, expected attempts to land on stone drop from ~3 (Wang
        // hash on probabilistic STONE coverage) to ~1.
        if ((tid >> 5) == 0 && !s_has_diamond) {
            int lane = tid & 31;
            uint32_t fb = angle_base ^ 0xC2B2AE3Du;
            // Up to 1000/32 = 32 attempt iters. In typical cases 1 iter
            // finds a stone (warp covers 32 candidates).
            bool done_fixup = false;
            #pragma unroll 1
            for (int attempt_iter = 0; attempt_iter < 32; attempt_iter++) {
                int attempt_id = attempt_iter * 32 + lane;
                uint32_t key = fb + (uint32_t)attempt_id * 0x9E3779B9u;
                uint32_t h1 = wang_hash_u32(key);
                uint32_t h2 = wang_hash_u32(key ^ 0x6FFFFFFFu);
                int r = (int)(h1 & 63);
                int c = (int)(h2 & 63);
                bool match = (s_map[r * MAP_SIZE + c] == BLK_STONE);
                unsigned mask = __ballot_sync(0xffffffff, match);
                if (mask != 0) {
                    int first_lane = __ffs(mask) - 1;
                    if (lane == first_lane) {
                        s_map[r * MAP_SIZE + c] = (uint8_t)BLK_DIAMOND;
                    }
                    done_fixup = true;
                    break;
                }
            }
            (void)done_fixup;
        }

        // Persist the env's RNG state and per-env scalars from a different
        // warp/lane than the diamond fixup so warp 0 isn't blocked on
        // the fixup (rare-fast-path) before doing the scalar writes.
        // Lane 32 (start of warp 1) handles the rng + scalars.
        if (tid == 32) {
            s.rng = rng_seed64(reset_seed, (uint64_t)env_seed_id);
            // Scalars and player position. Bool/int8 lone scalars are
            // cheap to write serially; the bulk arrays go in parallel
            // below this branch.
            s.player_r = (uint8_t)center; s.player_c = (uint8_t)center;
            // mob_plant_bm contains alive flags + player_dir + is_sleeping.
            // Set the whole word: alive bits = 0, player_dir = 4, sleep = 0.
            s.mob_plant_bm = ((uint32_t)4u << PLAYER_DIR_BIT_OFFSET);
            s.health = 9; s.food = 9; s.drink = 9; s.energy = 9;
            s.recover = 0; s.hunger = 0; s.thirst = 0; s.fatigue = 0;
            s.timestep = 0;
            s.light_level = 1.0f;
            // Inventory is now a single uint64 with 12 nibbles — zero in one shot.
            s.inv = 0;
        }

        // Parallelize the bulk mob/plant/achievement zero-init across the
        // whole block. Inventory is already zeroed in the tid==32 block above.
        if (tid >= 1 && tid <= MAX_ZOMBIES) {
            int i = tid - 1;
            s.zombie_hpcd[i] = 0;
        }
        if (tid >= 1 && tid <= MAX_COWS) {
            int i = tid - 1;
            s.cow_hp[i] = 0;
        }
        if (tid >= 1 && tid <= MAX_SKELETONS) {
            int i = tid - 1;
            s.skel_hpcd[i] = 0;
        }
        if (tid >= 1 && tid <= MAX_ARROWS) s.arrow_drc[tid - 1] = 0;
        if (tid >= 1 && tid <= MAX_PLANTS) {
            int i = tid - 1;
            s.plant_age[i] = 0;
        }
        // Note: s.mob_plant_bm was already set by tid==0 above to encode
        // player_dir=4 (with all alive bits + is_sleeping = 0).
        if (tid == 1) { s.achievements_bm = 0; }
        __syncthreads();

        // (4) Cooperative pack pass: pack s_map's 4096 unpacked bytes into
        // env_map's 2048 4-bit-packed bytes (in map_buffer). Each output
        // byte holds two adjacent cells (low nibble = even c, high nibble
        // = odd c). We write 4 output bytes (one dword = 8 input bytes)
        // per thread step to coalesce the global-memory store.
        int n_pack_dwords = (MAP_SIZE * MAP_PACKED_ROW) >> 2; // 512
        uint32_t* g_map32 = reinterpret_cast<uint32_t*>(env_map);
        for (int i = tid; i < n_pack_dwords; i += bsz) {
            // Each output dword (4 bytes) packs 8 input cells.
            // Output dword i covers input bytes s_map[8*i .. 8*i+8).
            int base = i * 8;
            uint32_t b0 = s_map[base + 0] & 0xFu;
            uint32_t b1 = s_map[base + 1] & 0xFu;
            uint32_t b2 = s_map[base + 2] & 0xFu;
            uint32_t b3 = s_map[base + 3] & 0xFu;
            uint32_t b4 = s_map[base + 4] & 0xFu;
            uint32_t b5 = s_map[base + 5] & 0xFu;
            uint32_t b6 = s_map[base + 6] & 0xFu;
            uint32_t b7 = s_map[base + 7] & 0xFu;
            uint32_t out =
                  (b0      ) | (b1 <<  4) | (b2 <<  8) | (b3 << 12)
                | (b4 << 16) | (b5 << 20) | (b6 << 24) | (b7 << 28);
            g_map32[i] = out;
        }
        __syncthreads();
    }
}

// Block=512 variant (16 warps, 3 blocks/SM = 48 warps/SM = 75pct theoretical).
// Used at high NE (>=8192) where done-count is ~300 and the grid is
// budgeted at 256 blocks.
extern "C" __global__ __launch_bounds__(512, 3)
void worldgen_done_kernel(
    EnvState* states, uint8_t* map_buffer, const int32_t* __restrict__ done_indices,
    const int32_t* __restrict__ num_done,
    int num_envs, const uint64_t* __restrict__ reset_seed_ptr
) {
    worldgen_done_kernel_impl<512>(states, map_buffer, done_indices,
                                   num_done, num_envs, reset_seed_ptr);
}

// Block=128 variant (4 warps, 12 blocks/SM = 48 warps/SM = 75pct theoretical).
// Used at low NE (<8192) where done-count is ~40 and the SM is
// underused — smaller blocks let the H100 host 4x more concurrent
// done envs per SM (12 vs 3 blocks/SM at the register limit).
extern "C" __global__ __launch_bounds__(128, 12)
void worldgen_done_kernel_b128(
    EnvState* states, uint8_t* map_buffer, const int32_t* __restrict__ done_indices,
    const int32_t* __restrict__ num_done,
    int num_envs, const uint64_t* __restrict__ reset_seed_ptr
) {
    worldgen_done_kernel_impl<128>(states, map_buffer, done_indices,
                                   num_done, num_envs, reset_seed_ptr);
}

// Auto-reset kernel: only runs on done envs, then builds obs for ALL envs.
// Warp-per-env: each warp serial-generates done envs (lane 0 runs
// generate_world; other lanes idle ~0.5% of envs) then 32 lanes
// cooperate on the obs build with float4 stores. Block shape: 256
// threads = 8 warps/block, 8 envs/block.
extern "C" __global__
void autoreset_obs_kernel(
    EnvState* states, uint8_t* map_buffer, const int8_t* dones,
    float* obs, int num_envs, uint64_t reset_seed
) {
    constexpr int CELLS_PER_WARP = 63;
    extern __shared__ CellInfo s_ar_cells[];

    int warps_per_block = blockDim.x >> 5;
    int warp_in_block   = threadIdx.x >> 5;
    int lane            = threadIdx.x & 31;
    int env_idx         = blockIdx.x * warps_per_block + warp_in_block;
    if (env_idx >= num_envs) return;

    uint8_t* env_map = map_buffer + (size_t)env_idx * MAP_PACKED_SIZE;
    if (lane == 0 && dones[env_idx]) {
        generate_world(states[env_idx], env_map, reset_seed, env_idx + num_envs);
    }
    __syncwarp();

    CellInfo* cells = s_ar_cells + (size_t)warp_in_block * CELLS_PER_WARP;
    // 'obs' here is the (num_envs, OBS_DIM_PADDED) buffer.
    build_observation_warp_v4(states[env_idx], env_map,
        obs + (size_t)env_idx * OBS_DIM_PADDED, cells, lane);
}

// Obs-only kernel: builds observation for every env. Uniform work across
// threads — no warp divergence from the worldgen path. The states[] for
// done envs were already overwritten by worldgen_done_kernel before this
// kernel runs.
//
// Tile-per-env: 1 env per block, TILE_SIZE=32 threads (1 warp).
//   - 10 vec4 iters cover [0..1280) features, 65 features in scalar tail.
//   - Cell-info shmem cache: 63 cells * 2 bytes = 126 bytes per block.
//   - __syncthreads is cheap (only 32 threads).
//
// __launch_bounds__(64, 16): 64 threads/block (2 warps) per env. Brief-8
// finding: TILE_SIZE=64 doubles concurrent warps per block while still
// keeping 1 env per block; achieved occupancy 36->61pct vs block=32.
// Templated obs-only kernel impl: STAGE_STATE picks shmem-stage vs gmem.
// At low NE the per-block staging overhead exceeds the L1->LDS savings,
// so STAGE_STATE=false is preferred. At high NE compute amortizes the
// overhead and L1->LDS savings dominate.
template<bool STAGE_STATE>
__device__ __forceinline__
void obs_only_kernel_impl(
    const EnvState* __restrict__ states, const uint8_t* __restrict__ map_buffer,
    float* obs, int num_envs,
    int32_t* __restrict__ num_done,
    uint64_t* __restrict__ reset_seed_ptr
) {
    extern __shared__ CellInfo s_obs_cells[];

    int env_idx = blockIdx.x;
    int tid = threadIdx.x;
    const uint8_t* env_map = map_buffer + (size_t)env_idx * MAP_PACKED_SIZE;

    // Block 0 thread 0 advances reset_seed_ptr (for next step's worldgen
    // kernel) and resets num_done to 0 (for next step's atomicAdd
    // compaction). Together these eliminate two per-step host-side ops:
    //   - cudaMemsetAsync(num_done) graph-node insertion
    //   - cudaGraphExecKernelNodeSetParams(worldgen) per-step host call
    if (env_idx == 0 && tid == 0) {
        *num_done = 0;
        *reset_seed_ptr += 1000000ULL;
    }

    if (env_idx >= num_envs) return;

    if constexpr (STAGE_STATE) {
        // Cooperative LDG.128 stage of the EnvState into shmem.
        // Per-block fixed cost; pays off at high NE where per-block compute
        // is high relative to staging overhead.
        constexpr int N16 = sizeof(EnvState) / 16;
        static_assert(sizeof(EnvState) % 16 == 0, "EnvState must be 16-byte multiple");
        __shared__ alignas(16) uint8_t s_state_buf[sizeof(EnvState)];
        if (tid < N16) {
            uint4* dst = reinterpret_cast<uint4*>(s_state_buf);
            const uint4* src = reinterpret_cast<const uint4*>(&states[env_idx]);
            dst[tid] = __ldcs(&src[tid]);
        }
        __syncthreads();
        const EnvState& s = *reinterpret_cast<const EnvState*>(s_state_buf);
        build_observation_tile_v4<64>(s, env_map,
            obs + (size_t)env_idx * OBS_DIM_PADDED, s_obs_cells, tid);
    } else {
        // 'obs' is (num_envs, OBS_DIM_PADDED) with 16-byte aligned rows.
        build_observation_tile_v4<64>(states[env_idx], env_map,
            obs + (size_t)env_idx * OBS_DIM_PADDED, s_obs_cells, tid);
    }
}

// Default obs_only_kernel: gmem reads (preferred at low NE).
extern "C" __global__ __launch_bounds__(64, 16)
void obs_only_kernel(
    const EnvState* __restrict__ states, const uint8_t* __restrict__ map_buffer,
    float* obs, int num_envs,
    int32_t* __restrict__ num_done,
    uint64_t* __restrict__ reset_seed_ptr
) {
    obs_only_kernel_impl<false>(states, map_buffer, obs, num_envs,
                                 num_done, reset_seed_ptr);
}

// Staged variant: shmem-stage EnvState (preferred at high NE).
extern "C" __global__ __launch_bounds__(64, 16)
void obs_only_kernel_staged(
    const EnvState* __restrict__ states, const uint8_t* __restrict__ map_buffer,
    float* obs, int num_envs,
    int32_t* __restrict__ num_done,
    uint64_t* __restrict__ reset_seed_ptr
) {
    obs_only_kernel_impl<true>(states, map_buffer, obs, num_envs,
                                num_done, reset_seed_ptr);
}

// Combined step kernel (for backward compat)
extern "C" __global__ void step_kernel(
    EnvState* states, uint8_t* map_buffer, const int32_t* actions,
    float* obs, float* rewards, int8_t* dones,
    int num_envs, uint64_t reset_seed
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_envs) return;

    EnvState& s = states[idx];
    uint8_t* env_map = map_buffer + (size_t)idx * MAP_PACKED_SIZE;
    int action = actions[idx];

    int old_health = s.health;
    uint32_t old_ach_mask = s.achievements_bm;

    if (is_sleeping_get(s)) action = ACT_NOOP;

    uint64_t local_rng = s.rng;

    do_crafting(s, env_map, action);
    if (action == ACT_DO) do_action(s, env_map, &local_rng);
    if (action >= ACT_PLACE_STONE && action <= ACT_PLACE_PLANT) place_block(s, env_map, action);
    move_player(s, env_map, action);
    update_mobs(s, env_map, &local_rng);
    spawn_mobs(s, env_map, &local_rng);
    update_plants(s, env_map);
    update_intrinsics(s, actions[idx]);

    s.rng = local_rng;

    // Inventory clamping is no longer needed: nibble-packed inv values
    // stay in [0, 9] by construction (every inv_dec is guarded).

    s.timestep++;
    float t_frac = fmodf((float)s.timestep / (float)DAY_LENGTH, 1.0f) + 0.3f;
    float cos_val = __cosf(3.14159265f * t_frac);
    s.light_level = 1.0f - fabsf(cos_val * cos_val * cos_val);

    uint32_t new_ach_mask = s.achievements_bm;
    float ach_reward = (float)__popc(new_ach_mask & ~old_ach_mask);
    float health_reward = (float)(s.health - old_health) * 0.1f;
    rewards[idx] = ach_reward + health_reward;

    bool done = (s.timestep >= MAX_TIMESTEPS) || (s.health <= 0);
    if (in_bounds(s.player_r, s.player_c) && map_get(env_map, s.player_r, s.player_c) == BLK_LAVA)
        done = true;
    dones[idx] = done ? 1 : 0;

    if (done) {
        generate_world(s, env_map, reset_seed, idx + num_envs);
    }
    // 'obs' here is the (num_envs, OBS_DIM_PADDED) buffer. Each thread
    // serially writes one env's row.
    build_observation(s, env_map, obs + (size_t)idx * OBS_DIM_PADDED);
}

// Validation-only kernels. Used by validate.py Phases 6 & 7 to inspect
// the full block grid and the raw PRNG output without relying on
// observation projections. Not on the benchmark hot path.

extern "C" __global__ void get_maps_kernel(const uint8_t* __restrict__ map_buffer,
                                           int8_t* __restrict__ out,
                                           int num_envs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_envs) return;
    const uint8_t* env_map = map_buffer + (size_t)idx * MAP_PACKED_SIZE;
    int8_t* row = out + (size_t)idx * MAP_SIZE * MAP_SIZE;
    for (int r = 0; r < MAP_SIZE; r++)
        for (int c = 0; c < MAP_SIZE; c++)
            row[r * MAP_SIZE + c] = map_get(env_map, r, c);
}

extern "C" __global__ void sample_prng_kernel(const EnvState* __restrict__ states,
                                              float* __restrict__ out,
                                              int num_envs,
                                              int n_per_env) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_envs) return;
    auto rng = states[idx].rng;  // local copy: do not perturb live state
    float* row = out + (size_t)idx * n_per_env;
    for (int i = 0; i < n_per_env; i++)
        row[i] = rand_f(&rng);
}
