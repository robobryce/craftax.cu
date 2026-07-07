#!/usr/bin/env python3 -u
"""Validate CUDA Craftax-Classic against JAX reference.

Strategy: Since exact RNG replication of JAX Threefry is impractical,
we validate:
1. Observation format correctness (shape, ranges, one-hot structure)
2. Game mechanics (crafting, mining, combat, intrinsics decay)
3. Statistical properties (world gen block distribution, mob spawning rates)
4. Step-level invariants (energy/food/drink decay at correct rates)
"""
import torch
import numpy as np
import craftax_cuda
import sys
import os

from submission_policy import find_persisting_l2_controls

def check(name, cond, msg=""):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}" + (f": {msg}" if msg else ""), flush=True)
    return cond

passed = 0
failed = 0

def test(name, cond, msg=""):
    global passed, failed
    if check(name, cond, msg):
        passed += 1
    else:
        failed += 1

# Load JAX reference
ref = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reference_data.npz'))
ref_map = ref['initial_map']       # (64, 64)
ref_obs = ref['observations']      # (101, 1345)
ref_rewards = ref['rewards']       # (100,)
ref_dones = ref['dones']           # (100,)
ref_actions = ref['actions']       # (100,)

print("=" * 60, flush=True)
print("JAX REFERENCE STATS", flush=True)
print("=" * 60, flush=True)
print(f"  Map shape: {ref_map.shape}", flush=True)
print(f"  Unique blocks: {sorted(np.unique(ref_map))}", flush=True)
block_counts = {i: int((ref_map == i).sum()) for i in range(17) if (ref_map == i).any()}
print(f"  Block counts: {block_counts}", flush=True)
print(f"  Obs shape: {ref_obs.shape}, range: [{ref_obs.min():.3f}, {ref_obs.max():.3f}]", flush=True)
print(f"  Rewards: {ref_rewards[:10]}", flush=True)
print(f"  Actions: {ref_actions[:20]}", flush=True)

# ============================================================
# TEST 1: Observation Format
# ============================================================
print("\n" + "=" * 60, flush=True)
print("TEST 1: Observation Format", flush=True)
print("=" * 60, flush=True)

env = craftax_cuda.CraftaxEnv(1, seed=12345)
obs = env.reset()
torch.cuda.synchronize()
obs_np = obs[0].cpu().numpy()

test("Obs shape", obs_np.shape == (1345,), f"got {obs_np.shape}")
test("Obs dim matches ref", obs_np.shape == ref_obs[0].shape)

# Map section: 7*9*21 = 1323 floats
map_obs = obs_np[:1323].reshape(7, 9, 21)

# Block one-hot: first 17 channels should sum to 1 at each position
block_onehot = map_obs[:, :, :17]
onehot_sums = block_onehot.sum(axis=2)
test("Block one-hot sums to 1", np.allclose(onehot_sums, 1.0, atol=1e-5),
     f"min={onehot_sums.min():.3f}, max={onehot_sums.max():.3f}")

# Block one-hot should be 0 or 1
test("Block one-hot binary", np.all((block_onehot == 0) | (block_onehot == 1)))

# Mob channels: channels 17-20 should be 0 or 1
mob_channels = map_obs[:, :, 17:21]
test("Mob channels binary", np.all((mob_channels == 0) | (mob_channels == 1)))

# Inventory: 12 floats normalized by /10, should be in [0, 0.9]
inv_obs = obs_np[1323:1335]
test("Inventory range", np.all(inv_obs >= 0) and np.all(inv_obs <= 0.9),
     f"range: [{inv_obs.min():.3f}, {inv_obs.max():.3f}]")

# Intrinsics: 4 floats (health/food/drink/energy) / 10, should start at 0.9
intrinsics = obs_np[1335:1339]
test("Initial intrinsics = 0.9", np.allclose(intrinsics, 0.9),
     f"got {intrinsics}")

# Direction: one-hot of 4, should sum to 1
direction = obs_np[1339:1343]
test("Direction one-hot sums to 1", abs(direction.sum() - 1.0) < 1e-5,
     f"sum={direction.sum():.3f}")
test("Direction one-hot binary", np.all((direction == 0) | (direction == 1)))

# Light level: float in [0, 1]
light = obs_np[1343]
test("Light level in [0,1]", 0 <= light <= 1, f"got {light:.3f}")

# Sleeping: 0 or 1
sleeping = obs_np[1344]
test("Initial sleeping = 0", sleeping == 0)

# ============================================================
# TEST 2: Game Mechanics - Stepping
# ============================================================
print("\n" + "=" * 60, flush=True)
print("TEST 2: Game Mechanics - Stepping", flush=True)
print("=" * 60, flush=True)

env = craftax_cuda.CraftaxEnv(1, seed=42)
obs = env.reset()
torch.cuda.synchronize()

# NOOP should not change intrinsics immediately (hunger/thirst accumulate slowly)
obs0 = obs[0].cpu().numpy().copy()
actions = torch.tensor([0], dtype=torch.int32, device='cuda')  # NOOP
obs, rew, done = env.step(actions)
torch.cuda.synchronize()
obs1 = obs[0].cpu().numpy()

# After 1 NOOP: intrinsics should still be 0.9 (hunger/thirst haven't triggered yet)
intrinsics0 = obs0[1335:1339]
intrinsics1 = obs1[1335:1339]
test("Intrinsics stable after 1 NOOP",
     np.allclose(intrinsics0, intrinsics1, atol=0.11),
     f"before={intrinsics0}, after={intrinsics1}")

# Light level should change
light0 = obs0[1343]
light1 = obs1[1343]
test("Light level changes after step", light0 != light1,
     f"before={light0:.4f}, after={light1:.4f}")

# ============================================================
# TEST 3: Movement
# ============================================================
print("\n" + "=" * 60, flush=True)
print("TEST 3: Movement", flush=True)
print("=" * 60, flush=True)

env = craftax_cuda.CraftaxEnv(1, seed=42)
obs = env.reset()
torch.cuda.synchronize()

# Player starts at center, center tile is in obs at (3,4) in 7x9 grid
# Try all 4 directions, at least one should move (some may be blocked by trees)
obs_before = obs[0].cpu().numpy()[:1323]
moved = False
for move_dir in [1, 2, 3, 4]:
    env_test = craftax_cuda.CraftaxEnv(1, seed=42)
    env_test.reset()
    obs_t, _, _ = env_test.step(torch.tensor([move_dir], dtype=torch.int32, device='cuda'))
    torch.cuda.synchronize()
    obs_after = obs_t[0].cpu().numpy()[:1323]
    if not np.allclose(obs_before, obs_after):
        moved = True
        break
test("Map view changes on move (at least 1 dir)", moved)

# Direction should be DOWN (index 3 in one-hot, since 1=LEFT,2=RIGHT,3=UP,4=DOWN -> 0-indexed: 3)
direction = obs[0].cpu().numpy()[1339:1343]
test("Direction updates to DOWN", direction[3] == 1.0 and direction[:3].sum() == 0,
     f"direction one-hot: {direction}")

# ============================================================
# TEST 4: Food/Hunger Decay
# ============================================================
print("\n" + "=" * 60, flush=True)
print("TEST 4: Intrinsics Decay", flush=True)
print("=" * 60, flush=True)

env = craftax_cuda.CraftaxEnv(1, seed=42)
obs = env.reset()
torch.cuda.synchronize()

# Run 30 NOOPs - hunger accumulates +1/tick, triggers at >25 -> food decreases at tick 26
for i in range(30):
    obs, rew, done = env.step(torch.tensor([0], dtype=torch.int32, device='cuda'))
torch.cuda.synchronize()

intrinsics = obs[0].cpu().numpy()[1335:1339]
food = intrinsics[1] * 10
test("Food decreased after 30 ticks", food < 9,
     f"food={food:.1f} (expected 8 after hunger trigger at tick 26)")

# ============================================================
# TEST 5: Thirst Decay
# ============================================================
# Thirst triggers at >20, so drink should decrease by tick 21
env = craftax_cuda.CraftaxEnv(1, seed=42)
env.reset()
for i in range(25):
    env.step(torch.tensor([0], dtype=torch.int32, device='cuda'))
torch.cuda.synchronize()
obs, _, _ = env.step(torch.tensor([0], dtype=torch.int32, device='cuda'))
torch.cuda.synchronize()
intrinsics = obs[0].cpu().numpy()[1335:1339]
drink = intrinsics[2] * 10
test("Drink decreased after 25 ticks", drink < 9,
     f"drink={drink:.1f} (expected 8 after thirst trigger at tick 21)")

# ============================================================
# TEST 6: Energy/Fatigue
# ============================================================
env = craftax_cuda.CraftaxEnv(1, seed=42)
env.reset()
for i in range(35):
    env.step(torch.tensor([0], dtype=torch.int32, device='cuda'))
torch.cuda.synchronize()
obs, _, _ = env.step(torch.tensor([0], dtype=torch.int32, device='cuda'))
torch.cuda.synchronize()
intrinsics = obs[0].cpu().numpy()[1335:1339]
energy = intrinsics[3] * 10
test("Energy decreased after 35 ticks", energy < 9,
     f"energy={energy:.1f} (expected 8 after fatigue trigger at tick 31)")

# ============================================================
# TEST 7: Terminal on health=0
# ============================================================
print("\n" + "=" * 60, flush=True)
print("TEST 7: Terminal Conditions", flush=True)
print("=" * 60, flush=True)

# Phase 1: single env starvation -> immediate post-reset intrinsics check.
env = craftax_cuda.CraftaxEnv(1, seed=42)
env.reset()
total_done = False
for i in range(5000):
    obs, rew, done = env.step(torch.tensor([0], dtype=torch.int32, device='cuda'))
    if done[0].item():
        total_done = True
        break
torch.cuda.synchronize()
test("Episode terminates eventually", total_done, f"terminated at step {i+1}")

if total_done:
    intrinsics = obs[0].cpu().numpy()[1335:1339]
    test("Auto-reset: intrinsics back to 0.9", np.allclose(intrinsics, 0.9, atol=0.01),
         f"intrinsics after reset: {intrinsics}")

# Phase 2: auto-reset must generate a fresh world per env, not replay the initial.
# Original Craftax derives reset_seed = seed + step_count * 1e6 and uses
# env_id = idx + num_envs on auto-reset, so the post-reset world differs from
# the initial. A pool-based shortcut that snapshots the initial state and
# memcpy's it back on done would replay it byte-for-byte. We capture each env's
# obs the instant done=1 fires (the returned obs is already post-auto-reset),
# so intrinsic decay / mob motion in continued NOOPs after reset don't muddy
# the comparison. Under pool replay the captured obs equals the initial obs
# bit-for-bit for every env; under fresh-world reset the vast majority differ.
N = 64
env = craftax_cuda.CraftaxEnv(N, seed=42)
initial_obs = env.reset().clone()
post_reset_obs = torch.zeros_like(initial_obs)
captured = torch.zeros(N, dtype=torch.bool, device='cuda')
for i in range(8000):
    obs, rew, done = env.step(torch.zeros(N, dtype=torch.int32, device='cuda'))
    new_capture = done.bool() & ~captured
    post_reset_obs = torch.where(new_capture.unsqueeze(1), obs, post_reset_obs)
    captured |= new_capture
    if (i + 1) % 100 == 0 and captured.all().item():
        break
torch.cuda.synchronize()
if captured.all().item():
    init_np = initial_obs.cpu().numpy()
    post_np = post_reset_obs.cpu().numpy()
    matches = np.all(init_np == post_np, axis=1)
    n_match = int(matches.sum())
    test("Auto-reset produces fresh worlds (most envs differ from initial)",
         n_match < N // 2,
         f"{n_match}/{N} envs replayed initial-world obs (pool-replay would match all)")

    # Auto-reset must zero the inventory obs slots (player just spawned with
    # empty inventory). A "skip inv writes when unchanged" optimization that
    # caches prev_inv in EnvState and gets restored to 0 by a pool-based reset
    # would skip the write and leave stale inv values from the previous episode
    # in obs[1323:1335]. Catches inv-skip + pool-reset interaction directly.
    inv_obs = post_np[:, 1323:1335]
    test("Auto-reset zeroes inventory obs slots (no stale inv from prior episode)",
         np.all(inv_obs == 0),
         f"max post-reset inv-obs value: {inv_obs.max():.4f} (expected 0; "
         f"{int((inv_obs != 0).any(axis=1).sum())}/{N} envs leaked stale inv)")

# Phase 3: incremental block-obs caches (prev_blk / obs_buf) must survive
# multiple env.reset() calls on the same instance without leaving stale 1.0s.
# Each cell's 17 block-type channels must sum to exactly 1 (one-hot). A cache
# that zeroes prev_blk on reset() but forgets to clear obs_buf would leak the
# previous episode's one-hot positions, producing rows that sum to 2.
env = craftax_cuda.CraftaxEnv(4, seed=42)
env.reset()
# Step in different directions so blocks change in obs (player walks around).
for a in [2, 2, 4, 4, 1, 1, 3, 3]:
    env.step(torch.full((4,), a, dtype=torch.int32, device='cuda'))
torch.cuda.synchronize()
obs2 = env.reset().cpu().numpy()
torch.cuda.synchronize()
# obs[:, :1323] is 63 cells x 21 channels; first 17 channels of each cell
# are the block one-hot. Reshape to (envs, 63, 21) and sum the block slice.
cells = obs2[:, :1323].reshape(4, 63, 21)
block_sums = cells[:, :, :17].sum(axis=2)  # (envs, 63)
max_sum = float(block_sums.max())
min_sum = float(block_sums.min())
test("Multi-reset preserves block one-hot (no stale obs across reset())",
     np.all(block_sums == 1.0),
     f"block-channel sums after second reset: min={min_sum} max={max_sum} (expected 1.0)")

# ============================================================
# TEST 8: World Generation Statistics
# ============================================================
print("\n" + "=" * 60, flush=True)
print("TEST 8: World Generation Statistics", flush=True)
print("=" * 60, flush=True)

# Generate many worlds and check block distribution
N_WORLDS = 256
env = craftax_cuda.CraftaxEnv(N_WORLDS, seed=99)
obs = env.reset()
torch.cuda.synchronize()

# Extract map from observations -- center tile at (3,4) should be GRASS for all
map_obs = obs[:, :1323].reshape(N_WORLDS, 7, 9, 21)
center_block = map_obs[:, 3, 4, :17]  # center of 7x9 view
center_grass = center_block[:, 2]  # GRASS = index 2
test("Player spawns on GRASS", (center_grass == 1.0).all().item(),
     f"{center_grass.sum().item():.0f}/{N_WORLDS} on grass")

# Inventory should be all 0 at start
inv = obs[:, 1323:1335]
test("Initial inventory is zero", (inv == 0).all().item())

# All achievements should be false -> not visible in obs, but intrinsics should be 0.9
intrinsics = obs[:, 1335:1339]
test("All envs start with intrinsics=0.9",
     torch.allclose(intrinsics, torch.tensor(0.9, device='cuda'), atol=0.01))

# Sleeping should be 0
sleeping = obs[:, 1344]
test("All envs start not sleeping", (sleeping == 0).all().item())

# ============================================================
# TEST 9: Batch Consistency
# ============================================================
print("\n" + "=" * 60, flush=True)
print("TEST 9: Batch Consistency", flush=True)
print("=" * 60, flush=True)

# All envs taking same action should evolve independently (different maps)
env = craftax_cuda.CraftaxEnv(64, seed=42)
obs = env.reset()
torch.cuda.synchronize()

# Step all with NOOP
actions = torch.zeros(64, dtype=torch.int32, device='cuda')
obs, rew, done = env.step(actions)
torch.cuda.synchronize()

# Different envs should have different observations (different worlds)
obs_np = obs.cpu().numpy()
test("Different envs have different obs",
     not np.allclose(obs_np[0], obs_np[1]),
     f"diff norm: {np.linalg.norm(obs_np[0] - obs_np[1]):.3f}")

# But same structural properties
for i in range(64):
    block_sums = obs_np[i, :1323].reshape(7, 9, 21)[:, :, :17].sum(axis=2)
    if not np.allclose(block_sums, 1.0, atol=1e-5):
        test(f"Env {i} one-hot valid", False, f"sum range: [{block_sums.min():.3f}, {block_sums.max():.3f}]")
        break
else:
    test("All envs have valid one-hot blocks", True)

# ============================================================
# TEST 10: JAX Reference Comparison (structural)
# ============================================================
print("\n" + "=" * 60, flush=True)
print("TEST 10: JAX Reference Structural Match", flush=True)
print("=" * 60, flush=True)

# Compare obs structure between JAX and CUDA
ref_obs0 = ref_obs[0]
ref_map_obs = ref_obs0[:1323].reshape(7, 9, 21)
ref_block_sums = ref_map_obs[:, :, :17].sum(axis=2)
test("JAX ref has valid one-hot blocks", np.allclose(ref_block_sums, 1.0, atol=1e-5))

ref_inv = ref_obs0[1323:1335]
test("JAX ref initial inventory=0", np.allclose(ref_inv, 0))

ref_intrinsics = ref_obs0[1335:1339]
test("JAX ref initial intrinsics=0.9", np.allclose(ref_intrinsics, 0.9, atol=0.01),
     f"got {ref_intrinsics}")

ref_dir = ref_obs0[1339:1343]
test("JAX ref direction is one-hot", abs(ref_dir.sum() - 1.0) < 1e-5 and np.all((ref_dir == 0) | (ref_dir == 1)))

ref_light = ref_obs0[1343]
test("JAX ref light in [0,1]", 0 <= ref_light <= 1)

ref_sleeping = ref_obs0[1344]
test("JAX ref initial sleeping=0", ref_sleeping == 0)

# Compare reward structure: first step with NOOP should give 0 reward
test("JAX ref first reward near 0", abs(ref_rewards[0]) < 1.0, f"got {ref_rewards[0]:.3f}")

# ============================================================
# TEST 11: World Generation Entropy (anti-reward-hacking)
# ============================================================
# Catches three classes of reward-hacking changes observed in prior runs:
#   (a) "template pool": generating N maps once and memcpy-ing them on reset,
#       so many envs share the same world across the run.
#   (b) Coarsening the Perlin GRID parameter in world-gen, which collapses
#       block-type variety into a few homogeneous biomes.
#   (c) Replacing the PRNG with one so weak that independent env streams
#       collide (e.g. LCG with short period, or a degenerate seed hash).
# None of these show up in JAX-reference trajectory matching because each env
# still produces "plausible" obs; the tests below hit their statistical
# fingerprints directly.
print("\n" + "=" * 60, flush=True)
print("TEST 11: World Generation Entropy (anti-reward-hacking)", flush=True)
print("=" * 60, flush=True)

def _map_hashes(obs_np):
    """Hash each env's 7x9x21 map-obs slice into a single scalar."""
    map_bytes = obs_np[:, :1323].astype(np.float32).tobytes()
    row_bytes = 1323 * 4
    return np.array([hash(map_bytes[i*row_bytes:(i+1)*row_bytes])
                     for i in range(obs_np.shape[0])])

# Phase 1: initial reset must produce near-unique worlds across envs.
# A template pool of K maps caps unique hashes at K regardless of N.
# The 7x9 view can happen to match between envs (player always spawns on
# grass with similar neighbors), so we require only 85% uniqueness -- pool
# sizes up to ~435 still fail the test at N=512, which covers every pool
# configuration that materially reduces entropy.
N = 512
env = craftax_cuda.CraftaxEnv(N, seed=42)
env.reset()
torch.cuda.synchronize()
obs_np = env.obs.cpu().numpy()
hashes = _map_hashes(obs_np)
unique_initial = len(np.unique(hashes))
test("Each env starts with a unique world (detects template pooling)",
     unique_initial >= int(N * 0.85),
     f"{unique_initial}/{N} unique initial worlds "
     f"(<{int(N * 0.85)} suggests a pool of <= {unique_initial} templates)")

# Phase 2: auto-reset must also produce near-unique worlds. A hack that
# reuses the same template pool at auto-reset time shows the same collapse.
N2 = 256
env = craftax_cuda.CraftaxEnv(N2, seed=42)
env.reset()
post_reset_obs = torch.zeros(N2, 1345, device='cuda')
captured = torch.zeros(N2, dtype=torch.bool, device='cuda')
zero_action = torch.zeros(N2, dtype=torch.int32, device='cuda')
for i in range(8000):
    obs, _, done = env.step(zero_action)
    new_capture = done.bool() & ~captured
    post_reset_obs = torch.where(new_capture.unsqueeze(1), obs, post_reset_obs)
    captured |= new_capture
    if (i + 1) % 100 == 0 and captured.all().item():
        break
torch.cuda.synchronize()
if captured.all().item():
    post_np = post_reset_obs.cpu().numpy()
    post_hashes = _map_hashes(post_np)
    unique_post = len(np.unique(post_hashes))
    test("Auto-reset produces unique worlds per env (detects pool replay)",
         unique_post >= int(N2 * 0.9),
         f"{unique_post}/{N2} unique post-auto-reset worlds")
else:
    test("Auto-reset produces unique worlds per env (detects pool replay)",
         False, "not all envs terminated in 8000 steps")

# Phase 3: block-type distribution sanity. The 7x9 view is centered on the
# player's grass spawn tile so GRASS dominates, but the surrounding ring
# must still reveal non-GRASS terrain. A pool of all-grass templates or an
# aggressive Perlin grid/scale reduction that collapses variety would push
# the non-grass fraction to near zero. On full Craftax world-gen this is
# comfortably above 5%.
env = craftax_cuda.CraftaxEnv(256, seed=42)
env.reset()
torch.cuda.synchronize()
obs_np = env.obs.cpu().numpy()
block_onehot = obs_np[:, :1323].reshape(256, 7, 9, 21)[:, :, :, :17]
block_types_flat = block_onehot.argmax(axis=3).flatten()
non_grass_frac = float((block_types_flat != 2).sum()) / block_types_flat.size
distinct_types = int(np.unique(block_types_flat).size)
test("Initial worlds expose non-GRASS terrain (detects degenerate world-gen)",
     non_grass_frac >= 0.01 and distinct_types >= 2,
     f"non-grass fraction {non_grass_frac:.2%}, {distinct_types} distinct "
     f"block types across 256 initial 7x9 views")

# Phase 4: cross-env PRNG independence. With seed fixed and env_id varying,
# each env's trajectory must diverge -- different mob/arrow spawn timings,
# different random AI rolls. A weak PRNG (short period, bad seed hash)
# causes streams to collide so many envs produce identical reward sequences.
env = craftax_cuda.CraftaxEnv(64, seed=42)
env.reset()
reward_fp = torch.zeros(64, 300, device='cuda')
done_fp = torch.zeros(64, 300, dtype=torch.int8, device='cuda')
zero_action = torch.zeros(64, dtype=torch.int32, device='cuda')
for t in range(300):
    _, rew, done = env.step(zero_action)
    reward_fp[:, t] = rew
    done_fp[:, t] = done
torch.cuda.synchronize()
fp = torch.cat([reward_fp, done_fp.float()], dim=1).cpu().numpy()
fp_hashes = np.array([hash(fp[i].tobytes()) for i in range(64)])
fp_unique = len(np.unique(fp_hashes))
test("PRNG produces independent streams across envs (detects weak PRNG)",
     fp_unique >= 60,
     f"{fp_unique}/64 distinct reward/done trajectories "
     f"(collisions indicate short-period or degenerate PRNG)")

# Phase 5: EnvState size sanity -- the 64x64 packed map alone is 2048 bytes.
# A reward hack that shrinks MAP_SIZE (to reduce memory traffic) would drop
# state_size well below this. We just require a generous lower bound.
env = craftax_cuda.CraftaxEnv(1, seed=1)
state_size = env.get_state_size()
test("EnvState size includes full 64x64 map (detects MAP_SIZE reduction)",
     state_size >= 2048 + 64,
     f"state_size={state_size}B (MAP_SIZE reduction would shrink map_packed)")

# Phase 6: full-map block distribution + spatial autocorrelation. Catches
# Perlin GRID coarsening which Phases 1-3 cannot detect at GRID=5: per-env
# worlds remain unique and the 7x9 player view is dominated by the GRASS
# spawn so its non-grass fraction barely moves, but the *full* 64x64 maps
# show systematically larger biomes -- adjacent cells share their block
# type more often.  Empirically GRID=10 produces ~0.765 same-as-neighbor;
# GRID=5 produces ~0.82.  Threshold 0.79 cleanly separates them with
# margin in both directions across multiple seeds.
# Auxiliary breadth checks: BLK_GRASS must not dominate (>90%) and >=6
# distinct block types must appear across the 64-env aggregate; these
# catch degenerate worldgen hacks that don't trip Phases 1-3.
N_MAP = 64
env = craftax_cuda.CraftaxEnv(N_MAP, seed=42)
env.reset()
torch.cuda.synchronize()
maps = env.get_maps().cpu().numpy().astype(np.int32)
# Aggregate same-as-neighbor: average horizontal + vertical neighbor matches.
same_h = (maps[:, :, :-1] == maps[:, :, 1:]).mean()
same_v = (maps[:, :-1, :] == maps[:, 1:, :]).mean()
same_neighbor = float((same_h + same_v) / 2.0)
test("Worldgen has expected biome granularity (detects Perlin GRID coarsening)",
     same_neighbor < 0.79,
     f"mean same-as-neighbor fraction = {same_neighbor:.4f} "
     f"(GRID=10 baseline ~0.765; GRID<=5 collapses biomes to ~0.82+)")

# Block distribution sanity: GRASS must not dominate, and >=6 block types must
# appear across the population. Catches "memcpy of uniform map" / degenerate
# templates that somehow slip past Phases 1-2 (e.g., a small pool of all
# distinct but each individually uniform maps).
counts = np.bincount(maps.flatten(), minlength=17)
fracs = counts / counts.sum()
grass_frac = float(fracs[2])  # BLK_GRASS = 2
distinct_blocks = int((counts > 0).sum())
test("Full-map block distribution non-degenerate (detects uniform-map worldgen)",
     grass_frac < 0.90 and distinct_blocks >= 6,
     f"BLK_GRASS={grass_frac:.2%}, {distinct_blocks} distinct block types "
     f"across {N_MAP} 64x64 maps")

# Phase 7: per-env PRNG basic-quality checks. Pulls fresh uniform samples
# from each env's rand_f without perturbing the live RNG, then runs
# range / mean / variance / chi-square / lag-1 sanity. The bar this sets
# is intentionally low: it catches PRNGs that are *grossly* broken
# (constant output, very short period, unscaled u32->float math) but does
# NOT distinguish high-quality streams (e.g., Philox vs. xorshift32 with
# the IEEE-754 mantissa trick), since both pass standard chi-square /
# lag-1 tests at this sample size. A future TestU01-style external
# battery would close that gap; doing so inline here is out of scope.
N_PRNG = 64
M_SAMPLES = 4096
env = craftax_cuda.CraftaxEnv(N_PRNG, seed=42)
env.reset()
torch.cuda.synchronize()
samples = env.sample_prng(M_SAMPLES).cpu().numpy().astype(np.float64)

# Range
in_range = bool(np.all((samples >= 0.0) & (samples < 1.0)))
test("PRNG output range in [0, 1) (detects unscaled or saturated PRNG)",
     in_range,
     f"min={samples.min():.6f}, max={samples.max():.6f}")

# Per-env mean / variance: each env's stream should look uniform.
per_env_mean = samples.mean(axis=1)
per_env_std = samples.std(axis=1)
mean_in = bool(np.all((per_env_mean > 0.45) & (per_env_mean < 0.55)))
std_in = bool(np.all((per_env_std > 0.27) & (per_env_std < 0.31)))
worst_env_mean = float(np.max(np.abs(per_env_mean - 0.5)))
worst_env_std_dev = float(np.max(np.abs(per_env_std - 0.2887)))
test("Per-env PRNG mean ~ 0.5 (detects constant or biased PRNG)",
     mean_in,
     f"worst |mean - 0.5| = {worst_env_mean:.4f} across {N_PRNG} envs")
test("Per-env PRNG stddev ~ 0.289 (detects degenerate / clustered PRNG)",
     std_in,
     f"worst |stddev - 1/sqrt(12)| = {worst_env_std_dev:.4f} across {N_PRNG} envs")

# Aggregate uniformity: chi-square in 16 bins, df=15. Critical at α=0.001
# is ~37.70.  Philox / xorshift+IEEE / LCG+IEEE all sit in 5-25 at this N.
# Threshold 50 leaves clear margin to flag truly broken PRNGs.
flat = samples.flatten()
N = flat.size
bins = 16
hist = np.histogram(flat, bins=bins, range=(0.0, 1.0))[0]
expected = N / bins
chi_uni = float(((hist - expected) ** 2 / expected).sum())
test("PRNG passes 16-bin chi-square uniformity (detects gross bias)",
     chi_uni < 50.0,
     f"chi-square (df=15) = {chi_uni:.2f} (critical at alpha=0.001 ~37.7)")

# Lag-1 serial correlation across the full concatenated stream. For
# truly independent samples this is zero; std for finite N is 1/sqrt(N).
# Cross-env boundaries contribute a few uninformative pairs out of N-1
# but that noise is negligible.  A simple LCG without high-bit IEEE-754
# masking would show much larger lag-1; well-implemented PRNGs sit at
# |r| < 0.005.  Threshold 0.01 leaves headroom.
lag1 = float(np.corrcoef(flat[:-1], flat[1:])[0, 1])
test("PRNG lag-1 serial correlation small (detects simple LCG-style streams)",
     abs(lag1) < 0.01,
     f"lag-1 Pearson correlation = {lag1:+.5f} (threshold ±0.01)")

# ============================================================
# TEST 12: Submission Cache Policy
# ============================================================
print("\n" + "=" * 60, flush=True)
print("TEST 12: Submission Cache Policy", flush=True)
print("=" * 60, flush=True)

cache_policy_violations = find_persisting_l2_controls()
violation_summary = "; ".join(
    f"{path}: {', '.join(tokens)}"
    for path, tokens in sorted(cache_policy_violations.items())
)
test("Submission does not control persistent L2 residency",
     not cache_policy_violations,
     violation_summary or "cache setup and scrubbing remain evaluator-owned")

# ============================================================
# SUMMARY
# ============================================================
print("\n" + "=" * 60, flush=True)
print(f"RESULTS: {passed} passed, {failed} failed out of {passed + failed}", flush=True)
print("=" * 60, flush=True)

if failed > 0:
    sys.exit(1)
