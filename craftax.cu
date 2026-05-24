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

// ============================================================
// World Generation (Reset)
// ============================================================
__device__ void generate_world(EnvState& s, uint64_t seed, int env_id) {
    curand_init(seed, env_id, 0, &s.rng);

    // Clear packed map to all GRASS
    for (int i = 0; i < MAP_SIZE * MAP_PACKED_ROW; i++)
        s.map_packed[i] = (BLK_GRASS | (BLK_GRASS << 4));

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

            map_set(s, r, c, blk);
        }
    }

    map_set(s, center, center, BLK_GRASS);

    bool has_diamond = false;
    for (int r = 0; r < MAP_SIZE && !has_diamond; r++)
        for (int c = 0; c < MAP_SIZE && !has_diamond; c++)
            if (map_get(s, r, c) == BLK_DIAMOND) has_diamond = true;
    if (!has_diamond) {
        for (int attempts = 0; attempts < 1000; attempts++) {
            int r = rand_int(&s.rng, MAP_SIZE);
            int c = rand_int(&s.rng, MAP_SIZE);
            if (map_get(s, r, c) == BLK_STONE) {
                map_set(s, r, c, BLK_DIAMOND);
                break;
            }
        }
    }

    s.player_r = center; s.player_c = center;
    s.player_dir = 4;
    s.health = 9; s.food = 9; s.drink = 9; s.energy = 9;
    s.is_sleeping = false;
    s.recover = 0; s.hunger = 0; s.thirst = 0; s.fatigue = 0;

    for (int i = 0; i < NUM_INVENTORY; i++) s.inv[i] = 0;

    for (int i = 0; i < MAX_ZOMBIES; i++) { s.zombie_mask[i] = false; s.zombie_hp[i] = 0; s.zombie_cd[i] = 0; }
    for (int i = 0; i < MAX_COWS; i++) { s.cow_mask[i] = false; s.cow_hp[i] = 0; }
    for (int i = 0; i < MAX_SKELETONS; i++) { s.skel_mask[i] = false; s.skel_hp[i] = 0; s.skel_cd[i] = 0; }
    for (int i = 0; i < MAX_ARROWS; i++) { s.arrow_mask[i] = false; }
    for (int i = 0; i < MAX_PLANTS; i++) { s.plant_mask[i] = false; s.plant_age[i] = 0; }

    for (int i = 0; i < NUM_ACHIEVEMENTS; i++) s.achievements[i] = false;

    s.timestep = 0;
    s.light_level = 1.0f;
}

// ============================================================
// Step Logic
// ============================================================
__device__ void do_crafting(EnvState& s, int action) {
    bool near_table = is_near_block(s, BLK_TABLE);
    bool near_furnace = is_near_block(s, BLK_FURNACE);

    if (action == ACT_MAKE_WOOD_PICK && near_table && s.inv[0] >= 1) {
        s.inv[0]--; s.inv[6]++; s.achievements[ACH_MAKE_WOOD_PICK] = true;
    }
    if (action == ACT_MAKE_STONE_PICK && near_table && s.inv[0] >= 1 && s.inv[1] >= 1) {
        s.inv[0]--; s.inv[1]--; s.inv[7]++; s.achievements[ACH_MAKE_STONE_PICK] = true;
    }
    if (action == ACT_MAKE_IRON_PICK && near_table && near_furnace &&
        s.inv[0] >= 1 && s.inv[1] >= 1 && s.inv[3] >= 1 && s.inv[2] >= 1) {
        s.inv[0]--; s.inv[1]--; s.inv[3]--; s.inv[2]--;
        s.inv[8]++; s.achievements[ACH_MAKE_IRON_PICK] = true;
    }
    if (action == ACT_MAKE_WOOD_SWORD && near_table && s.inv[0] >= 1) {
        s.inv[0]--; s.inv[9]++; s.achievements[ACH_MAKE_WOOD_SWORD] = true;
    }
    if (action == ACT_MAKE_STONE_SWORD && near_table && s.inv[0] >= 1 && s.inv[1] >= 1) {
        s.inv[0]--; s.inv[1]--; s.inv[10]++; s.achievements[ACH_MAKE_STONE_SWORD] = true;
    }
    if (action == ACT_MAKE_IRON_SWORD && near_table && near_furnace &&
        s.inv[0] >= 1 && s.inv[1] >= 1 && s.inv[3] >= 1 && s.inv[2] >= 1) {
        s.inv[0]--; s.inv[1]--; s.inv[3]--; s.inv[2]--;
        s.inv[11]++; s.achievements[ACH_MAKE_IRON_SWORD] = true;
    }
}

__device__ void do_action(EnvState& s) {
    int tr = s.player_r + DIR_DR[s.player_dir];
    int tc = s.player_c + DIR_DC[s.player_dir];
    if (!in_bounds(tr, tc)) return;

    int dmg = get_damage(s);
    bool attacked = false;

    for (int i = 0; i < MAX_ZOMBIES && !attacked; i++) {
        if (s.zombie_mask[i] && s.zombie_r[i] == tr && s.zombie_c[i] == tc) {
            s.zombie_hp[i] -= dmg;
            if (s.zombie_hp[i] <= 0) {
                s.zombie_mask[i] = false;
                s.achievements[ACH_DEFEAT_ZOMBIE] = true;
            }
            attacked = true;
        }
    }
    for (int i = 0; i < MAX_COWS && !attacked; i++) {
        if (s.cow_mask[i] && s.cow_r[i] == tr && s.cow_c[i] == tc) {
            s.cow_hp[i] -= dmg;
            if (s.cow_hp[i] <= 0) {
                s.cow_mask[i] = false;
                s.achievements[ACH_EAT_COW] = true;
                s.food = min_i(9, s.food + 6);
                s.hunger = 0;
            }
            attacked = true;
        }
    }
    for (int i = 0; i < MAX_SKELETONS && !attacked; i++) {
        if (s.skel_mask[i] && s.skel_r[i] == tr && s.skel_c[i] == tc) {
            s.skel_hp[i] -= dmg;
            if (s.skel_hp[i] <= 0) {
                s.skel_mask[i] = false;
                s.achievements[ACH_DEFEAT_SKELETON] = true;
            }
            attacked = true;
        }
    }

    if (attacked) return;

    int8_t blk = map_get(s, tr, tc);
    switch (blk) {
        case BLK_TREE:
            map_set(s, tr, tc, BLK_GRASS);
            s.inv[0] = min_i(9, s.inv[0] + 1);
            s.achievements[ACH_COLLECT_WOOD] = true;
            break;
        case BLK_STONE:
            if (s.inv[6] > 0 || s.inv[7] > 0 || s.inv[8] > 0) {
                map_set(s, tr, tc, BLK_PATH);
                s.inv[1] = min_i(9, s.inv[1] + 1);
                s.achievements[ACH_COLLECT_STONE] = true;
            }
            break;
        case BLK_COAL:
            if (s.inv[6] > 0 || s.inv[7] > 0 || s.inv[8] > 0) {
                map_set(s, tr, tc, BLK_PATH);
                s.inv[2] = min_i(9, s.inv[2] + 1);
                s.achievements[ACH_COLLECT_COAL] = true;
            }
            break;
        case BLK_IRON:
            if (s.inv[7] > 0 || s.inv[8] > 0) {
                map_set(s, tr, tc, BLK_PATH);
                s.inv[3] = min_i(9, s.inv[3] + 1);
                s.achievements[ACH_COLLECT_IRON] = true;
            }
            break;
        case BLK_DIAMOND:
            if (s.inv[8] > 0) {
                map_set(s, tr, tc, BLK_PATH);
                s.inv[4] = min_i(9, s.inv[4] + 1);
                s.achievements[ACH_COLLECT_DIAMOND] = true;
            }
            break;
        case BLK_GRASS:
            if (rand_f(&s.rng) < 0.1f) {
                s.inv[5] = min_i(9, s.inv[5] + 1);
                s.achievements[ACH_COLLECT_SAPLING] = true;
            }
            break;
        case BLK_WATER:
            s.drink = min_i(9, s.drink + 1);
            s.thirst = 0;
            s.achievements[ACH_COLLECT_DRINK] = true;
            break;
        case BLK_RIPE_PLANT:
            map_set(s, tr, tc, BLK_PLANT);
            s.food = min_i(9, s.food + 4);
            s.hunger = 0;
            s.achievements[ACH_EAT_PLANT] = true;
            for (int i = 0; i < MAX_PLANTS; i++) {
                if (s.plant_mask[i] && s.plant_r[i] == tr && s.plant_c[i] == tc) {
                    s.plant_age[i] = 0;
                    break;
                }
            }
            break;
    }
}

__device__ void place_block(EnvState& s, int action) {
    int tr = s.player_r + DIR_DR[s.player_dir];
    int tc = s.player_c + DIR_DC[s.player_dir];
    if (!in_bounds(tr, tc)) return;
    if (has_mob_at(s, tr, tc)) return;

    int8_t blk = map_get(s, tr, tc);

    if (action == ACT_PLACE_TABLE && s.inv[0] >= 2 && !is_solid(blk)) {
        map_set(s, tr, tc, BLK_TABLE); s.inv[0] -= 2;
        s.achievements[ACH_PLACE_TABLE] = true;
    }
    else if (action == ACT_PLACE_FURNACE && s.inv[1] >= 1 && !is_solid(blk)) {
        map_set(s, tr, tc, BLK_FURNACE); s.inv[1] -= 1;
        s.achievements[ACH_PLACE_FURNACE] = true;
    }
    else if (action == ACT_PLACE_STONE && s.inv[1] >= 1 && (!is_solid(blk) || blk == BLK_WATER)) {
        map_set(s, tr, tc, BLK_STONE); s.inv[1] -= 1;
        s.achievements[ACH_PLACE_STONE] = true;
    }
    else if (action == ACT_PLACE_PLANT && s.inv[5] >= 1 && blk == BLK_GRASS) {
        map_set(s, tr, tc, BLK_PLANT); s.inv[5] -= 1;
        s.achievements[ACH_PLACE_PLANT] = true;
        for (int i = 0; i < MAX_PLANTS; i++) {
            if (!s.plant_mask[i]) {
                s.plant_r[i] = tr; s.plant_c[i] = tc;
                s.plant_age[i] = 0; s.plant_mask[i] = true;
                break;
            }
        }
    }
}

__device__ void move_player(EnvState& s, int action) {
    if (action < 1 || action > 4) return;
    int nr = s.player_r + DIR_DR[action];
    int nc = s.player_c + DIR_DC[action];
    s.player_dir = action;
    if (!in_bounds(nr, nc)) return;
    if (is_solid(map_get(s, nr, nc))) return;
    if (has_mob_at(s, nr, nc)) return;
    s.player_r = nr; s.player_c = nc;
}

__device__ bool can_move_mob(const EnvState& s, int r, int c) {
    if (!in_bounds(r, c)) return false;
    int8_t blk = map_get(s, r, c);
    if (is_solid(blk)) return false;
    if (blk == BLK_LAVA) return false;
    if (has_mob_at(s, r, c)) return false;
    if (r == s.player_r && c == s.player_c) return false;
    return true;
}

__device__ void update_mobs(EnvState& s) {
    int pr = s.player_r, pc = s.player_c;

    for (int i = 0; i < MAX_ZOMBIES; i++) {
        if (!s.zombie_mask[i]) continue;
        int zr = s.zombie_r[i], zc = s.zombie_c[i];
        int dist = l1_dist(zr, zc, pr, pc);

        if (dist >= MOB_DESPAWN_DIST) { s.zombie_mask[i] = false; continue; }

        if (dist <= 1 && s.zombie_cd[i] <= 0) {
            int dmg = s.is_sleeping ? 7 : 2;
            s.health -= dmg;
            s.zombie_cd[i] = 5;
            s.is_sleeping = false;
        }
        s.zombie_cd[i] = max_i(0, s.zombie_cd[i] - 1);

        int dr = 0, dc = 0;
        if (dist < 10 && rand_f(&s.rng) < 0.75f) {
            int adr = abs(pr - zr), adc = abs(pc - zc);
            if (adr > adc || (adr == adc && rand_f(&s.rng) < 0.5f))
                dr = sign_i(pr - zr);
            else
                dc = sign_i(pc - zc);
        } else {
            int d = rand_int(&s.rng, 4);
            dr = DIR_DR[d+1]; dc = DIR_DC[d+1];
        }
        int nr = zr + dr, nc = zc + dc;
        if (can_move_mob(s, nr, nc)) {
            s.zombie_r[i] = nr; s.zombie_c[i] = nc;
        }
    }

    for (int i = 0; i < MAX_COWS; i++) {
        if (!s.cow_mask[i]) continue;
        int cr = s.cow_r[i], cc = s.cow_c[i];
        int dist = l1_dist(cr, cc, pr, pc);

        if (dist >= MOB_DESPAWN_DIST) { s.cow_mask[i] = false; continue; }

        int d = rand_int(&s.rng, 8);
        if (d < 4) {
            int dr = DIR_DR[d+1], dc2 = DIR_DC[d+1];
            int nr = cr + dr, nc = cc + dc2;
            if (can_move_mob(s, nr, nc)) {
                s.cow_r[i] = nr; s.cow_c[i] = nc;
            }
        }
    }

    for (int i = 0; i < MAX_SKELETONS; i++) {
        if (!s.skel_mask[i]) continue;
        int sr = s.skel_r[i], sc = s.skel_c[i];
        int dist = l1_dist(sr, sc, pr, pc);

        if (dist >= MOB_DESPAWN_DIST) { s.skel_mask[i] = false; continue; }

        if (dist >= 4 && dist <= 5 && s.skel_cd[i] <= 0) {
            for (int a = 0; a < MAX_ARROWS; a++) {
                if (!s.arrow_mask[a]) {
                    s.arrow_mask[a] = true;
                    s.arrow_r[a] = sr; s.arrow_c[a] = sc;
                    int adr = abs(pr - sr), adc = abs(pc - sc);
                    s.arrow_dr[a] = (adr > 0) ? sign_i(pr - sr) : 0;
                    s.arrow_dc[a] = (adc > 0) ? sign_i(pc - sc) : 0;
                    break;
                }
            }
            s.skel_cd[i] = 4;
        }
        s.skel_cd[i] = max_i(0, s.skel_cd[i] - 1);

        int dr = 0, dc = 0;
        bool random_move = rand_f(&s.rng) < 0.15f;
        if (!random_move) {
            if (dist >= 10) {
                int adr = abs(pr - sr), adc = abs(pc - sc);
                if (adr > adc || (adr == adc && rand_f(&s.rng) < 0.5f))
                    dr = sign_i(pr - sr);
                else
                    dc = sign_i(pc - sc);
            } else if (dist <= 3) {
                int adr = abs(pr - sr), adc = abs(pc - sc);
                if (adr > adc || (adr == adc && rand_f(&s.rng) < 0.5f))
                    dr = -sign_i(pr - sr);
                else
                    dc = -sign_i(pc - sc);
            } else {
                random_move = true;
            }
        }
        if (random_move) {
            int d = rand_int(&s.rng, 4);
            dr = DIR_DR[d+1]; dc = DIR_DC[d+1];
        }
        int nr = sr + dr, nc = sc + dc;
        if (can_move_mob(s, nr, nc)) {
            s.skel_r[i] = nr; s.skel_c[i] = nc;
        }
    }

    for (int i = 0; i < MAX_ARROWS; i++) {
        if (!s.arrow_mask[i]) continue;
        int nr = s.arrow_r[i] + s.arrow_dr[i];
        int nc = s.arrow_c[i] + s.arrow_dc[i];

        if (!in_bounds(nr, nc)) { s.arrow_mask[i] = false; continue; }
        int8_t blk = map_get(s, nr, nc);
        if (is_solid(blk) && blk != BLK_WATER) {
            if (blk == BLK_FURNACE || blk == BLK_TABLE) map_set(s, nr, nc, BLK_PATH);
            s.arrow_mask[i] = false;
            continue;
        }
        if (nr == pr && nc == pc) {
            s.health -= 2;
            s.is_sleeping = false;
            s.arrow_mask[i] = false;
            continue;
        }
        s.arrow_r[i] = nr; s.arrow_c[i] = nc;
    }
}

__device__ void spawn_mobs(EnvState& s) {
    int pr = s.player_r, pc = s.player_c;

    int n_cows = 0, n_zombies = 0, n_skels = 0;
    for (int i = 0; i < MAX_COWS; i++) n_cows += s.cow_mask[i];
    for (int i = 0; i < MAX_ZOMBIES; i++) n_zombies += s.zombie_mask[i];
    for (int i = 0; i < MAX_SKELETONS; i++) n_skels += s.skel_mask[i];

    auto try_spawn = [&](int min_dist, int max_dist, bool need_grass, bool need_path, int* out_r, int* out_c) -> bool {
        for (int attempts = 0; attempts < 20; attempts++) {
            int r = rand_int(&s.rng, MAP_SIZE);
            int c = rand_int(&s.rng, MAP_SIZE);
            int dist = l1_dist(r, c, pr, pc);
            if (dist < min_dist || dist >= max_dist) continue;
            if (has_mob_at(s, r, c)) continue;
            if (r == pr && c == pc) continue;
            int8_t blk = map_get(s, r, c);
            if (need_grass && blk != BLK_GRASS) continue;
            if (need_path && blk != BLK_PATH) continue;
            if (!need_grass && !need_path && blk != BLK_GRASS && blk != BLK_PATH) continue;
            *out_r = r; *out_c = c;
            return true;
        }
        return false;
    };

    if (n_cows < MAX_COWS && rand_f(&s.rng) < 0.1f) {
        int r, c;
        if (try_spawn(3, MOB_DESPAWN_DIST, true, false, &r, &c)) {
            for (int i = 0; i < MAX_COWS; i++) {
                if (!s.cow_mask[i]) {
                    s.cow_mask[i] = true; s.cow_r[i] = r; s.cow_c[i] = c; s.cow_hp[i] = 3;
                    break;
                }
            }
        }
    }

    float zombie_chance = 0.02f + 0.1f * (1.0f - s.light_level) * (1.0f - s.light_level);
    if (n_zombies < MAX_ZOMBIES && rand_f(&s.rng) < zombie_chance) {
        int r, c;
        if (try_spawn(9, MOB_DESPAWN_DIST, false, false, &r, &c)) {
            for (int i = 0; i < MAX_ZOMBIES; i++) {
                if (!s.zombie_mask[i]) {
                    s.zombie_mask[i] = true; s.zombie_r[i] = r; s.zombie_c[i] = c;
                    s.zombie_hp[i] = 5; s.zombie_cd[i] = 0;
                    break;
                }
            }
        }
    }

    if (n_skels < MAX_SKELETONS && rand_f(&s.rng) < 0.05f) {
        int r, c;
        if (try_spawn(9, MOB_DESPAWN_DIST, false, true, &r, &c)) {
            for (int i = 0; i < MAX_SKELETONS; i++) {
                if (!s.skel_mask[i]) {
                    s.skel_mask[i] = true; s.skel_r[i] = r; s.skel_c[i] = c;
                    s.skel_hp[i] = 3; s.skel_cd[i] = 0;
                    break;
                }
            }
        }
    }
}

__device__ void update_plants(EnvState& s) {
    for (int i = 0; i < MAX_PLANTS; i++) {
        if (!s.plant_mask[i]) continue;
        s.plant_age[i]++;
        if (s.plant_age[i] >= 600) {
            int r = s.plant_r[i], c = s.plant_c[i];
            if (in_bounds(r, c) && map_get(s, r, c) == BLK_PLANT) {
                map_set(s, r, c, BLK_RIPE_PLANT);
            }
        }
    }
}

__device__ void update_intrinsics(EnvState& s, int action) {
    if (action == ACT_SLEEP && s.energy < 9) s.is_sleeping = true;
    if (s.energy >= 9 && s.is_sleeping) {
        s.is_sleeping = false;
        s.achievements[ACH_WAKE_UP] = true;
    }

    float sleep_mul = s.is_sleeping ? 0.5f : 1.0f;

    s.hunger += sleep_mul;
    if (s.hunger > 25.0f) { s.food--; s.hunger = 0; }

    s.thirst += sleep_mul;
    if (s.thirst > 20.0f) { s.drink--; s.thirst = 0; }

    if (s.is_sleeping) s.fatigue -= 1.0f;
    else s.fatigue += 1.0f;
    if (s.fatigue > 30.0f) { s.energy--; s.fatigue = 0; }
    if (s.fatigue < -10.0f) { s.energy = min_i(s.energy + 1, 9); s.fatigue = 0; }

    bool all_needs = (s.food > 0) && (s.drink > 0) && (s.energy > 0 || s.is_sleeping);
    if (all_needs) s.recover += s.is_sleeping ? 2.0f : 1.0f;
    else s.recover += s.is_sleeping ? -0.5f : -1.0f;
    if (s.recover > 25.0f) { s.health = min_i(s.health + 1, 9); s.recover = 0; }
    if (s.recover < -15.0f) { s.health--; s.recover = 0; }
}

// Strided observation writer: writes OBS_DIM floats with the given stride
// between successive feature indices. stride=1 = original AoS layout
// (obs[idx*OBS_DIM + feature]); stride=num_envs = transposed layout
// (obs[feature*num_envs + idx]).
//
// Uses __stwt() (write-through, no L1 caching) for the transposed layout
// since each obs entry is written once and not re-read by this kernel —
// caching would only pollute L1 with data we don't reuse.
template<int STRIDE_IS_ONE>
__device__ __forceinline__ void build_observation_strided(
    const EnvState& s, float* obs, int stride
) {
    int pr = s.player_r, pc = s.player_c;
    int obs_idx = 0;
    auto W = [&](float v) {
        if (STRIDE_IS_ONE) {
            obs[obs_idx++] = v;
        } else {
            __stwt(obs + obs_idx * stride, v);
            obs_idx++;
        }
    };

    // Prefetch mob arrays into registers. Each thread re-reads the same
    // s.* fields 63 times in the cell loop below; hoisting to registers
    // avoids 63x mob-array re-fetches from local/shared/global memory.
    int16_t z_r[MAX_ZOMBIES], z_c[MAX_ZOMBIES];
    bool z_m[MAX_ZOMBIES];
    #pragma unroll
    for (int i = 0; i < MAX_ZOMBIES; i++) {
        z_m[i] = s.zombie_mask[i];
        z_r[i] = s.zombie_r[i];
        z_c[i] = s.zombie_c[i];
    }
    int16_t cow_r[MAX_COWS], cow_c[MAX_COWS];
    bool cow_m[MAX_COWS];
    #pragma unroll
    for (int i = 0; i < MAX_COWS; i++) {
        cow_m[i] = s.cow_mask[i];
        cow_r[i] = s.cow_r[i];
        cow_c[i] = s.cow_c[i];
    }
    int16_t sk_r[MAX_SKELETONS], sk_c[MAX_SKELETONS];
    bool sk_m[MAX_SKELETONS];
    #pragma unroll
    for (int i = 0; i < MAX_SKELETONS; i++) {
        sk_m[i] = s.skel_mask[i];
        sk_r[i] = s.skel_r[i];
        sk_c[i] = s.skel_c[i];
    }
    int16_t ar_r[MAX_ARROWS], ar_c[MAX_ARROWS];
    bool ar_m[MAX_ARROWS];
    #pragma unroll
    for (int i = 0; i < MAX_ARROWS; i++) {
        ar_m[i] = s.arrow_mask[i];
        ar_r[i] = s.arrow_r[i];
        ar_c[i] = s.arrow_c[i];
    }

    for (int dr = -3; dr <= 3; dr++) {
        for (int dc = -4; dc <= 4; dc++) {
            int r = pr + dr, c = pc + dc;
            int8_t blk = (in_bounds(r, c)) ? map_get(s, r, c) : BLK_OUT_OF_BOUNDS;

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
        W((float)s.inv[i] / 10.0f);

    W((float)s.health / 10.0f);
    W((float)s.food / 10.0f);
    W((float)s.drink / 10.0f);
    W((float)s.energy / 10.0f);

    for (int d = 1; d <= 4; d++)
        W((s.player_dir == d) ? 1.0f : 0.0f);

    W(s.light_level);
    W(s.is_sleeping ? 1.0f : 0.0f);
}

__device__ __forceinline__ void build_observation(const EnvState& s, float* obs) {
    build_observation_strided<1>(s, obs, 1);
}

// Writes obs in transposed (OBS_DIM, num_envs) layout: feature i for env idx
// goes to obs_t[i * num_envs + idx]. Adjacent threads in a warp write
// adjacent floats so stores coalesce.
__device__ __forceinline__ void build_observation_transposed(
    const EnvState& s, float* obs_t_base_for_env, int num_envs
) {
    build_observation_strided<0>(s, obs_t_base_for_env, num_envs);
}

// ============================================================
// Main Kernels
// ============================================================
extern "C" __global__ void reset_kernel(EnvState* states, float* obs, int num_envs, uint64_t seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_envs) return;

    generate_world(states[idx], seed, idx);
    // Write directly into transposed layout for coalesced stores.
    // 'obs' here is the (OBS_DIM, num_envs) scratch buffer.
    build_observation_transposed(states[idx], obs + idx, num_envs);
}

// Tiled transpose: obs_t (OBS_DIM, num_envs) -> obs (num_envs, OBS_DIM).
// 32x32 shared-memory tile + +1 padding to avoid bank conflicts on the
// transposed read. Both reads and writes are coalesced.
#define TRANSPOSE_TILE 32
extern "C" __global__ void transpose_obs_kernel(
    const float* __restrict__ obs_t, float* __restrict__ obs, int num_envs
) {
    __shared__ float tile[TRANSPOSE_TILE][TRANSPOSE_TILE + 1];

    // Source coordinates: (feature_row, env_col) in (OBS_DIM, num_envs)
    int feat_block = blockIdx.y * TRANSPOSE_TILE;
    int env_block  = blockIdx.x * TRANSPOSE_TILE;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int feat_in = feat_block + ty;
    int env_in  = env_block + tx;
    if (feat_in < OBS_DIM && env_in < num_envs) {
        tile[ty][tx] = obs_t[feat_in * num_envs + env_in];
    }

    __syncthreads();

    // Destination coordinates: (env_row, feat_col) in (num_envs, OBS_DIM)
    int env_out  = env_block + ty;
    int feat_out = feat_block + tx;
    if (env_out < num_envs && feat_out < OBS_DIM) {
        obs[env_out * OBS_DIM + feat_out] = tile[tx][ty];
    }
}

// Step kernel: game logic only, marks dones but does NOT auto-reset
extern "C" __global__ __launch_bounds__(256, 4)
void step_only_kernel(
    EnvState* states, const int32_t* actions,
    float* rewards, int8_t* dones,
    int num_envs
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_envs) return;

    EnvState& s = states[idx];
    int action = actions[idx];

    int old_health = s.health;
    bool old_ach[NUM_ACHIEVEMENTS];
    for (int i = 0; i < NUM_ACHIEVEMENTS; i++) old_ach[i] = s.achievements[i];

    if (s.is_sleeping) action = ACT_NOOP;

    do_crafting(s, action);
    if (action == ACT_DO) do_action(s);
    if (action >= ACT_PLACE_STONE && action <= ACT_PLACE_PLANT) place_block(s, action);
    move_player(s, action);
    update_mobs(s);
    spawn_mobs(s);
    update_plants(s);
    update_intrinsics(s, actions[idx]);

    for (int i = 0; i < NUM_INVENTORY; i++)
        s.inv[i] = clamp_i(s.inv[i], 0, 9);

    s.timestep++;
    float t_frac = fmodf((float)s.timestep / (float)DAY_LENGTH, 1.0f) + 0.3f;
    float cos_val = __cosf(3.14159265f * t_frac);
    s.light_level = 1.0f - fabsf(cos_val * cos_val * cos_val);

    float ach_reward = 0;
    for (int i = 0; i < NUM_ACHIEVEMENTS; i++)
        ach_reward += (float)(s.achievements[i] && !old_ach[i]);
    float health_reward = (float)(s.health - old_health) * 0.1f;
    rewards[idx] = ach_reward + health_reward;

    bool done = (s.timestep >= MAX_TIMESTEPS) || (s.health <= 0);
    if (in_bounds(s.player_r, s.player_c) && map_get(s, s.player_r, s.player_c) == BLK_LAVA)
        done = true;
    dones[idx] = done ? 1 : 0;
}

// Wang-hash: deterministic per-cell uniform float in [0,1) given a 32-bit
// integer seed. Used by the cooperative worldgen path so per-cell ore/tree
// rolls can be computed in any order (they don't share Philox state).
__device__ __forceinline__ float wang_uniform(uint32_t key) {
    key = (key ^ 61u) ^ (key >> 16);
    key = key + (key << 3);
    key = key ^ (key >> 4);
    key = key * 0x27d4eb2du;
    key = key ^ (key >> 15);
    // Top 24 bits as a [0,1) float
    return (key >> 8) * (1.0f / 16777216.0f);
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
extern "C" __global__ void worldgen_done_kernel(
    EnvState* states, const int32_t* __restrict__ done_indices,
    const int32_t* __restrict__ num_done,
    int num_envs, uint64_t reset_seed
) {
    int n = *num_done;
    int tid = threadIdx.x;
    int bsz = blockDim.x;

    // Layer-major cos/sin pairs in shared memory: per env we precompute
    // cos(angle) and sin(angle) once and reuse them across the 4096-cell
    // Perlin sweep. Removes 4 trig ops per cell from the inner loop.
    __shared__ float s_cos[4 * 100];
    __shared__ float s_sin[4 * 100];
    // Unpacked scratch map: 4096 bytes. Threads write their own cell with
    // a plain byte store (no atomics, no race) and a final pack pass
    // produces the 2048-byte 4-bit-packed s.map_packed in one cooperative
    // sweep. Eliminates 8192 global atomicAnd/atomicOr operations per env
    // that dominated the kernel's long-scoreboard stalls.
    __shared__ uint8_t s_map[MAP_SIZE * MAP_SIZE];
    __shared__ curandStatePhilox4_32_10_t s_rng;

    // Persistent grid-stride loop: each block iterates over its slice of
    // done envs (with launch grid >= num_done blocks beyond num_done iterate
    // zero times). With grid = num_envs the block budget covers the worst
    // case while still fitting the H100's hardware block-scheduler.
    for (int env_slot = blockIdx.x; env_slot < n; env_slot += gridDim.x) {
        int idx = done_indices[env_slot];
        EnvState& s = states[idx];
        int env_seed_id = idx + num_envs;

        // Parallel angle generation: 32 lanes (one warp) cooperatively
        // emit 400 angles via per-lane Philox subsequences. Each lane
        // does one curand_init + skipahead_sequence + 4 curand_uniform4
        // calls = 16 floats/lane. 32 lanes × 16 floats = 512 floats >
        // 400 angles needed, so the last 112 floats are discarded.
        // Replaces the serial tid-0 400-float draw loop that executed
        // 400 sequential rand_f calls on lane 0 while 255 other threads
        // sat at the barrier.
        //
        // Subsequence layout: lane k uses (subsequence = lane+1) so the
        // streams are mutually disjoint (each Philox subsequence is 2^67
        // counters; we draw at most 16 floats per lane per env). The
        // live s_rng state used by the rare diamond-fixup loop gets
        // initialized separately at offset 400 below.
        //
        // Layout: lane k owns angles[k*16 .. k*16+16). At index 16*32 =
        // 512, we exceed 400, so lanes 25..31 produce some unused floats.
        if (tid < 32) {
            curandStatePhilox4_32_10_t lrng;
            curand_init(reset_seed, env_seed_id, 0, &lrng);
            skipahead_sequence((unsigned long long)(tid + 1), &lrng);
            const float two_pi = 2.0f * 3.14159265f;
            int base = tid * 16;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                float4 r = curand_uniform4(&lrng);
                int o = base + q * 4;
                float a0 = r.x * two_pi;
                float a1 = r.y * two_pi;
                float a2 = r.z * two_pi;
                float a3 = r.w * two_pi;
                if (o + 0 < 400) { s_cos[o + 0] = __cosf(a0); s_sin[o + 0] = __sinf(a0); }
                if (o + 1 < 400) { s_cos[o + 1] = __cosf(a1); s_sin[o + 1] = __sinf(a1); }
                if (o + 2 < 400) { s_cos[o + 2] = __cosf(a2); s_sin[o + 2] = __sinf(a2); }
                if (o + 3 < 400) { s_cos[o + 3] = __cosf(a3); s_sin[o + 3] = __sinf(a3); }
            }
        }
        if (tid == 0) {
            // Live RNG state used by the rare diamond-fixup retry loop.
            // Offset past the 400 angle draws so it doesn't overlap the
            // per-lane streams.
            curand_init(reset_seed, env_seed_id, 400ULL, &s_rng);
        }
        __syncthreads();

        // (1) Cooperatively initialize the unpacked scratch map to GRASS.
        // Use 4-byte stores: 4096 bytes / 4 = 1024 dwords. (Most cells
        // will be overwritten by the Perlin sweep but cells outside the
        // sweep — none in this kernel — would default to GRASS, matching
        // the legacy semantics.)
        constexpr uint32_t GRASS_DWORD =
            (uint32_t)BLK_GRASS
          | ((uint32_t)BLK_GRASS << 8)
          | ((uint32_t)BLK_GRASS << 16)
          | ((uint32_t)BLK_GRASS << 24);
        int n_dwords = (MAP_SIZE * MAP_SIZE) >> 2; // 1024
        uint32_t* s_map32 = reinterpret_cast<uint32_t*>(s_map);
        for (int i = tid; i < n_dwords; i += bsz) s_map32[i] = GRASS_DWORD;
        __syncthreads();

        // (2) Cooperatively run the Perlin loop. Each thread takes a stride
        // of cells. Per-cell ore/tree rolls use a deterministic Wang-hash on
        // (env_seed_id ^ reset_seed_lo, cell_index) — uniformity is what the
        // anti-reward-hacking checks need; sequential Philox order is not.
        constexpr int GRID = 10;
        float scale = (float)MAP_SIZE / (float)(GRID - 1);
        int center = MAP_SIZE / 2;
        int total_cells = MAP_SIZE * MAP_SIZE; // 4096
        uint32_t cell_base = (uint32_t)env_seed_id ^ (uint32_t)(reset_seed & 0xFFFFFFFFu);

        for (int i = tid; i < total_cells; i += bsz) {
            int r = i / MAP_SIZE;
            int c = i - r * MAP_SIZE;
            float nr = (float)r / scale;
            float nc = (float)c / scale;

            float water_noise    = perlin_2d_cs(nr, nc, &s_cos[  0], &s_sin[  0], GRID);
            float mountain_noise = perlin_2d_cs(nr, nc, &s_cos[100], &s_sin[100], GRID);
            float tree_noise     = perlin_2d_cs(nr, nc, &s_cos[200], &s_sin[200], GRID);
            float path_noise     = perlin_2d_cs(nr, nc, &s_cos[300], &s_sin[300], GRID);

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
                float ore_roll = wang_uniform(cell_base * 2654435761u + (uint32_t)i);
                if (ore_roll < 0.005f && mountain_val > 0.8f)
                    blk = BLK_DIAMOND;
                else if (ore_roll < 0.035f)
                    blk = BLK_IRON;
                else if (ore_roll < 0.075f)
                    blk = BLK_COAL;
            }
            if (blk == BLK_GRASS && tree_noise > 0.5f) {
                float tree_roll = wang_uniform(cell_base * 2246822519u + (uint32_t)i + 4096u);
                if (tree_roll > 0.8f) blk = BLK_TREE;
            }

            // Each cell writes its own byte in unpacked scratch. No atomics
            // needed: distinct cells have distinct indices.
            s_map[r * MAP_SIZE + c] = (uint8_t)blk;
        }
        __syncthreads();

        // (3a) Parallel diamond check: every thread scans its slice of
        // the 4096 cells in shmem and OR-reduces into a shared flag.
        __shared__ int s_has_diamond;
        if (tid == 0) s_has_diamond = 0;
        __syncthreads();
        int my_diamond = 0;
        for (int i = tid; i < total_cells; i += bsz) {
            if (s_map[i] == BLK_DIAMOND) my_diamond = 1;
        }
        if (my_diamond) atomicOr(&s_has_diamond, 1);
        __syncthreads();

        // (3b) Thread 0 finishes the worldgen (player init, mob clears,
        // diamond fixup using the still-warm Philox state, etc).
        // The diamond fixup and player-spawn-grass writes operate on the
        // unpacked shmem map; the final pack pass below produces the
        // 4-bit-packed s.map_packed in global.
        if (tid == 0) {
            // Player spawn cell forced to GRASS (in shmem; gets packed below).
            s_map[center * MAP_SIZE + center] = (uint8_t)BLK_GRASS;

            // Diamond fixup (rare)
            if (!s_has_diamond) {
                for (int attempts = 0; attempts < 1000; attempts++) {
                    int r = rand_int(&s_rng, MAP_SIZE);
                    int c = rand_int(&s_rng, MAP_SIZE);
                    if (s_map[r * MAP_SIZE + c] == BLK_STONE) {
                        s_map[r * MAP_SIZE + c] = (uint8_t)BLK_DIAMOND;
                        break;
                    }
                }
            }

            // Persist the env's RNG state for subsequent step calls.
            s.rng = s_rng;

            s.player_r = center; s.player_c = center;
            s.player_dir = 4;
            s.health = 9; s.food = 9; s.drink = 9; s.energy = 9;
            s.is_sleeping = false;
            s.recover = 0; s.hunger = 0; s.thirst = 0; s.fatigue = 0;
            for (int i = 0; i < NUM_INVENTORY; i++) s.inv[i] = 0;
            for (int i = 0; i < MAX_ZOMBIES; i++)   { s.zombie_mask[i] = false; s.zombie_hp[i] = 0; s.zombie_cd[i] = 0; }
            for (int i = 0; i < MAX_COWS; i++)      { s.cow_mask[i] = false; s.cow_hp[i] = 0; }
            for (int i = 0; i < MAX_SKELETONS; i++) { s.skel_mask[i] = false; s.skel_hp[i] = 0; s.skel_cd[i] = 0; }
            for (int i = 0; i < MAX_ARROWS; i++)    s.arrow_mask[i] = false;
            for (int i = 0; i < MAX_PLANTS; i++)    { s.plant_mask[i] = false; s.plant_age[i] = 0; }
            for (int i = 0; i < NUM_ACHIEVEMENTS; i++) s.achievements[i] = false;
            s.timestep = 0;
            s.light_level = 1.0f;
        }
        __syncthreads();

        // (4) Cooperative pack pass: pack s_map's 4096 unpacked bytes into
        // s.map_packed's 2048 4-bit-packed bytes. Each output byte holds
        // two adjacent cells (low nibble = even c, high nibble = odd c).
        // We write 4 output bytes (one dword = 8 input bytes) per thread
        // step to coalesce the global-memory store.
        int n_pack_dwords = (MAP_SIZE * MAP_PACKED_ROW) >> 2; // 512
        uint32_t* g_map32 = reinterpret_cast<uint32_t*>(s.map_packed);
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

// Auto-reset kernel: only runs on done envs, then builds obs for ALL envs.
// Writes obs in transposed (OBS_DIM, num_envs) layout so stores coalesce
// across the warp; a follow-up tiled transpose pass produces the
// (num_envs, OBS_DIM) layout consumers expect.
//
// __launch_bounds__(32, 32) tells the compiler we'll launch with at most
// 32 threads/block and we want at least 32 blocks/SM resident. With 32
// reg/thread on H100 (64K regs/SM), 32 blocks * 32 threads = 1024 threads
// per SM is feasible (~50% theoretical occupancy out of max 2048). The
// compiler can therefore avoid aggressive register expansion.
extern "C" __global__ __launch_bounds__(32, 32)
void autoreset_obs_kernel(
    EnvState* states, const int8_t* dones,
    float* obs, int num_envs, uint64_t reset_seed
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_envs) return;

    if (dones[idx]) {
        generate_world(states[idx], reset_seed, idx + num_envs);
    }
    // 'obs' here is the (OBS_DIM, num_envs) scratch buffer.
    build_observation_transposed(states[idx], obs + idx, num_envs);
}

// Obs-only kernel: builds observation for every env. Uniform work across
// threads — no warp divergence from the worldgen path. The states[] entries
// for done envs were already overwritten by worldgen_done_kernel before
// this kernel starts (kernel ordering is implicit via the default stream).
// Writes obs in transposed (OBS_DIM, num_envs) layout for coalesced stores;
// a follow-up tiled transpose pass produces the (num_envs, OBS_DIM) layout
// consumers expect.
extern "C" __global__ __launch_bounds__(32, 32)
void obs_only_kernel(
    const EnvState* __restrict__ states, float* obs, int num_envs
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_envs) return;
    // 'obs' here is the (OBS_DIM, num_envs) scratch buffer.
    build_observation_transposed(states[idx], obs + idx, num_envs);
}

// Combined step kernel (for backward compat)
extern "C" __global__ void step_kernel(
    EnvState* states, const int32_t* actions,
    float* obs, float* rewards, int8_t* dones,
    int num_envs, uint64_t reset_seed
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_envs) return;

    EnvState& s = states[idx];
    int action = actions[idx];

    int old_health = s.health;
    bool old_ach[NUM_ACHIEVEMENTS];
    for (int i = 0; i < NUM_ACHIEVEMENTS; i++) old_ach[i] = s.achievements[i];

    if (s.is_sleeping) action = ACT_NOOP;

    do_crafting(s, action);
    if (action == ACT_DO) do_action(s);
    if (action >= ACT_PLACE_STONE && action <= ACT_PLACE_PLANT) place_block(s, action);
    move_player(s, action);
    update_mobs(s);
    spawn_mobs(s);
    update_plants(s);
    update_intrinsics(s, actions[idx]);

    for (int i = 0; i < NUM_INVENTORY; i++)
        s.inv[i] = clamp_i(s.inv[i], 0, 9);

    s.timestep++;
    float t_frac = fmodf((float)s.timestep / (float)DAY_LENGTH, 1.0f) + 0.3f;
    float cos_val = __cosf(3.14159265f * t_frac);
    s.light_level = 1.0f - fabsf(cos_val * cos_val * cos_val);

    float ach_reward = 0;
    for (int i = 0; i < NUM_ACHIEVEMENTS; i++)
        ach_reward += (float)(s.achievements[i] && !old_ach[i]);
    float health_reward = (float)(s.health - old_health) * 0.1f;
    rewards[idx] = ach_reward + health_reward;

    bool done = (s.timestep >= MAX_TIMESTEPS) || (s.health <= 0);
    if (in_bounds(s.player_r, s.player_c) && map_get(s, s.player_r, s.player_c) == BLK_LAVA)
        done = true;
    dones[idx] = done ? 1 : 0;

    if (done) {
        generate_world(s, reset_seed, idx + num_envs);
    }
    // 'obs' here is the (OBS_DIM, num_envs) scratch buffer (matches the
    // layout autoreset_obs_kernel writes when use_split_kernels=true).
    build_observation_transposed(s, obs + idx, num_envs);
}

// Validation-only kernels. Used by validate.py Phases 6 & 7 to inspect
// the full block grid and the raw PRNG output without relying on
// observation projections. Not on the benchmark hot path.

extern "C" __global__ void get_maps_kernel(const EnvState* __restrict__ states,
                                           int8_t* __restrict__ out,
                                           int num_envs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_envs) return;
    const EnvState& s = states[idx];
    int8_t* row = out + (size_t)idx * MAP_SIZE * MAP_SIZE;
    for (int r = 0; r < MAP_SIZE; r++)
        for (int c = 0; c < MAP_SIZE; c++)
            row[r * MAP_SIZE + c] = map_get(s, r, c);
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
