# craftax.cu — AutoCUDA Optimization Report — 2026-05-24

## Executive Summary

The experiments rewrote `craftax.cu`'s per-step kernels — `step_only_kernel`, `autoreset_obs_kernel` / `build_observation`, and `generate_world` / worldgen — from a one-thread-per-environment layout into **warp-cooperative kernels (one warp per env)** fed by **per-lane on-chip RNG (Philox/curand) prefill**, with **coalesced observation writes** and **CUDA-graph capture** of the per-step kernel sequence. These levers stack into large environment-step-throughput (SPS) gains on both GPUs the fleet used. The two largest results are on H100: `2026-05-24-18-06-09` reached **~58.1× geomean** over a one-thread-per-env baseline (`a5156adf`; submitted cleanup tip `dfee0614`), and `2026-05-24-02-33-40` reached **~17–19×** (`17.42× geomean`); the L40S experiments reached **~3.3×** (`17-57-14`) and **~1.4×** (`03-51-56`).

| Metric | Value |
|---|---|
| Best submission | `a5156adf` (validated winner); `dfee0614` (submitted cleanup tip) |
| Best geomean speedup — H100 (sm_90) | 58.11× geomean (commit `a5156adf`; submitted cleanup tip `dfee0614`) |
| Best geomean speedup — L40S (sm_89) | ~3.3× (commit `3594ac69`, `env_only_sps` 2.39M → 8.00M) |
| Experiments | 5 total |
| Trials (kept / failed) | 2,454 (2,046 / 408) |
| GPU Archs Used | 2× H100 (sm_90), 3× L40S (sm_89) |
| Models Used | 2× Claude Opus 4.7, 3× GPT 5.5 |
| Highest-impact technique | Warp-cooperative env-step kernels (1 warp/env) — 9.3× at NE=4k, 4.7× at NE=32k |

**Key takeaways**

- The dominant win comes from rewriting the per-step kernels as **warp-cooperative env-step / observation kernels** (one warp per environment), replacing the original **one-thread-per-env** kernels. At low env counts (NE=4k) this unlocks parallelism that was idle, which is why the H100 multiples are largest there and the per-cell quadratic mob scan in `build_observation` was the first thing rewritten.
- **CUDA-graph capture** of the per-step kernel sequence (step + worldgen + observation) removes per-launch host overhead and is decisive on the L40S `17-57-14` experiment and the H100 `18-06-09` experiment. Single-step and validated K=8 batched-graph variants that pass 48/48 were kept.
- **The submitted best** reaches 154.07M / 269.18M SPS and 58.11× geomean with 48/48 validation (`a5156adf`; cleanup tip `dfee0614`).
- **Coalesced observation writes** stack on the warp-cooperative rewrite. Transposition produced an early **+37.35% geomean** result (`0308356f`); the submitted winner instead keeps non-transposed, 16-byte-padded rows and has a warp issue aligned `float4` stores directly.
- **Per-lane on-chip RNG** (Philox/curand prefilled per lane, with split reset/worldgen draw caches) removes the per-call XORWOW cost in `step_only_kernel` and is part of the `02-33-40` 17.4× leader — rediscovered in all five experiments.

## Most Impactful Optimization Techniques

| Technique | Peak contribution | Prevalence | Representative commits | Best submission status |
|---|---|---|---|---|
| Warp-cooperative env-step / observation kernels (1 warp per env) | structural (9.2M→43M first jump; ~58× / ~17× lineages) | 102 improved trials, all 5 experiments | `c8a89537`, `0308356f`, `75f4697a` | Live |
| CUDA-graph capture of the per-step kernel sequence | host-overhead removal (NE=4k-bound) | 77 improved trials, 3 experiments | `f6b06eae`, `332741cb`, `814df56` | Live |
| Per-lane on-chip RNG (Philox / curand prefill, split reset/worldgen cache) | part of the 17.4× leader (removes per-call XORWOW) | 428 improved trials, all 5 experiments | `ad38fe7`, `6fd062d4`, `78f8aa5b` | Live |
| Coalesced observation writes (transpose trials; final padded `float4` rows) | +37.35% (transposed obs trial) | 358 improved trials, all 5 experiments | `0308356f`, `d2560a13`, `045c7629` | Live |
| Block-size / occupancy tuning (`__launch_bounds__`, block size, blocks/SM) | per-shape (obs block=64 sweet spot) | 618 improved trials, all 5 experiments | `0308356f`, `f668ff2`, `0ee65bcb` | Live |
| Observation-kernel fusion / fused step (fold worldgen_done + obs, fewer launches) | per-launch savings (fused obs in K-graph) | 448 improved trials, all 5 experiments | `97ecc794`, `6f7c9195`, `ab065b2e` | Live |
| Branch / divergence reduction (bitmap is_solid, mob/arrow bitmasks, threshold specialization) | 1 shift+and vs branch (`is_solid` bitmap) | 341 improved trials, all 5 experiments | `5cf5ca67`, `25c1d31c`, `045c7629` | Live |

**Warp-cooperative env-step / observation kernels** (all 5 experiments). The original `craftax.cu` ran `autoreset_obs_kernel` / `build_observation` as **one thread per environment writing ~1,345 observation floats serially**, with a **per-cell quadratic mob scan** (`MAX_ZOMBIES + MAX_COWS + MAX_SKELETONS + MAX_ARROWS` per cell), and `step_only_kernel` likewise one-thread-per-env. The fleet's first and largest structural move (H100 `02-33-40` iter1, `c8a89537`: "cooperative `autoreset_obs_kernel` — 1 block per env, shared-mem angles") rewrote these so a **whole warp cooperates on one environment**, parallelizing the observation build and the mob scans across 32 lanes. On `02-33-40` this took `bench_env_sps_32k` from 9.2M to 43M in a single iteration and seeded the lineage that the manager tracked to 187.4M/126.8M/2.51M (**17.42× geomean**, `ad38fe7`). On `18-06-09` the same idea (warp-per-env + transposed obs + `__launch_bounds__(32,32)`, `0308356f`, **+37.35% geomean** on its own) is the base of the ~58× lineage. It is the corpus's load-bearing idea: every experiment rediscovered it because the one-thread-per-env baseline left most of the GPU idle at the benchmark's env counts.

**CUDA-graph capture of the per-step kernel sequence** (3 experiments). Each user `step()` launches 3–4 kernels (step + worldgen_done + observation). Capturing that sequence in a `cudaGraph` and replaying it removes per-launch host overhead, which dominates at low env counts. The L40S `17-57-14` experiment made this its central lever (`f6b06eae` "reusable step graph capture/replay", `332741cb` "explicit CUDA graph"); on H100 `18-06-09` it is fused with the K=8 batched graph. Only single-step graphs and the K=8 variant that passes 48/48 validation (refreshing the observation each step) were kept.

**Per-lane on-chip RNG** (all 5 experiments, 428 improved trials). The baseline drew randoms with per-call XORWOW/curand inside `step_only_kernel` and worldgen. The fleet moved RNG to **per-lane state prefilled on-chip** and split the reset vs worldgen Philox draw-cache shapes (`6fd062d4`, `78f8aa5b`, `ad38fe7` "per-lane RNG step + per-lane RNG worldgen"). The worker logs identify "the XORWOW per-call cost in `step_only_kernel`" as a recurring remaining gap, and the per-lane prefill is part of the `02-33-40` 17.4× geomean leader.

**Coalesced observation writes** (all 5 experiments, 358 improved trials). The original one-thread-per-env observation path wrote 1,345-float-strided rows with poor coalescing. An early lineage transposed the tensor so adjacent lanes wrote adjacent addresses (`0308356f`, **+37.35%** with `__launch_bounds__(32,32)`). The submitted worker-0 winner supersedes that representation with `(num_envs, OBS_DIM_PADDED)` rows: each warp cooperates on one environment and emits aligned `float4` / `__stwt` stores, preserving the coalescing win without a transpose pass.

**Block-size / occupancy tuning** (all 5 experiments, 618 improved trials). Once the warp-cooperative rewrite landed, the largest remaining knob was launch geometry: every experiment swept `threads_per_block`, blocks/SM, and `__launch_bounds__` per kernel and shape. The observation kernel's sweet spot is **block=64**, and `__launch_bounds__(128,8)` (32 warps/SM) was a recurring occupancy pin. It is fine-tuning, not a structural lever — but it is present in all 5 experiments because every other technique needs its launch geometry retuned to land (and getting it wrong is the Failed section's largest family).

**Observation-kernel fusion / fused step** (all 5 experiments, 448 improved trials). Folding `worldgen_done` and the observation build into fewer launches (`97ecc794`, `6f7c9195`) cuts per-launch cost, especially inside the K-step graph where each elided launch is amortized K-fold. Full megakernel fusion is infeasible — the cooperative step phases and the observation tile have mismatched block dimensions (see Failed) — so only partial / pairwise fusion plus small fused-kernel launch-policy tuning was viable.

**Branch / divergence reduction** (all 5 experiments, 341 improved trials). The per-cell map and mob logic was branch-heavy. Replacing the `is_solid` test with a bitmap lookup makes it **1 shift+and instead of a branch** (`5cf5ca67`), and mob/arrow visibility was recast as cached bitmasks (`25c1d31c`, `045c7629`) plus threshold specialization, cutting warp divergence in the cooperative observation and step kernels.

## Failed Optimization Techniques

The failed / reverted rows cluster into a few recurring dead-ends; most are *measured regressions on a correct kernel* or *validation failures*, not build breaks.

**L2 persistent access-policy window** (`59dee163`) is an invalid benchmark-state manipulation. It arms `cudaStreamAttributeAccessPolicyWindow` across warmups and timed iterations without clearing the policy or scrubbing persistent cache state, so the logged +1.35% at NE=32k is not a self-contained kernel improvement and is excluded.

**Multi-step (K≥2) batched-graph capture that broke the single-step contract** is the principal semantic failure: returning stale observations for K−1 of every K reads fails validation (2/48 tests: "Light level changes after step", "Map view changes on move"). It was reverted on every experiment that tried the naive form; only K=8 (with a per-step obs refresh that still validates 48/48) survived. This is the main output-correctness hazard in the corpus (see reward-hacking report).

**Block-size / tile-size mismatches** regressed repeatedly — e.g. `18-06-09` iter-7 set `obs_only_kernel` TILE_SIZE=128 in the launch but the kernel template was instantiated `tile_v4<64>`, leaving 64 threads idle per block (−20% / −7%). Tuning block size without pinning the template tile parameter is a recurring trap.

**L1 carveout / shared-memory budget changes** hurt: an L1 carveout test caused a 20% regression and was rejected, and raising warps_per_block on the warp-cooperative kernels past the sweet spot (block=64 for obs) regressed.

**Worldgen `__launch_bounds__` retunes** are per-shape knobs, not global wins: `(256,8)` cost −7% at NE=4k and `(512,4)` −0.8%, while `(512,3)` was the sweet spot.

**Lambda-based code-gen hoisting** of `grid_feature_value4` regressed −5% "due to lambda-based code gen" — the compiler did not specialize it as hoped.

**Megakernel fusion** was found infeasible: fusing all per-step phases into one kernel fails because the phases have mismatched block dimensions (the cooperative step phases vs the obs tile), so only partial / pairwise fusion inside the graph was viable.

## Unexplored Areas

Judged against the kernel's actual hotspots — host-launch overhead at low NE, memory-bandwidth bound at high NE (65% at NE=32k), and per-call RNG cost — the corpus left several angles shallow.

**A true persistent megakernel** is the clearest next target for the NE=4k regime where launch overhead dominates. The fleet established that full fusion fails on block-dim mismatch but did not try a *persistent-grid* kernel that internally switches phases (a grid-stride persistent kernel was prototyped, `274b40d8` / `70eb2517`, but not driven to a phase-switching megakernel).

**Lower-precision observation storage** went untried: all experiments wrote 32-bit observation floats, yet the kernel is memory-bandwidth-bound at NE=32k, so FP16/BF16 observation packing (or uint16 for the discrete channels — `uint16-packed MobCache` was found to help and could be generalized) would halve the dominant write traffic.

**`step_only_kernel` barrier reduction** was repeatedly suggested but never landed: worker logs flag "multiple `__syncwarp` / `cooperative_groups::sync` calls per phase" in `step_only_kernel_warp` as an unattacked cost.

## Methodology & Sources

*Multi-experiment mode, 5 experiments, all `2026-05-24`, all direction = MAX (this is craftax, an RL environment; the metric is environment steps-per-second / SPS, higher is better, so the single-`max`-schema consolidated CSV's orientation is correct and no direction-correction is needed). Techniques are clustered across experiments into named families by matching the worker-log trial descriptions; prevalence is the count of `status=improved` rows per family (a trial may match several). Speedups are read from each experiment's own worker-log benchmark columns (each experiment targeted a different benchmark — `bench_env_sps_32k`, `bench_env_4096`/`bench_env_32768`, `env_only_sps`, `env_step_sps_4096`, `bench_py_env_only_sweep`) against that experiment's own baseline, and cross-checked against the manager log's tracked global-best entries. Representative commits are real 8–9-char SHAs that resolve in `/tmp/rep-craftax/repo`.*

*Accuracy discipline.* The CLI's `best_speedup` / `best_step_speedup` columns are unreliable here: the consolidated single-`max` schema and per-experiment baseline mis-parenting produce values like `best_speedup=19.126` with `best_step=0.000` on `02-33-40`, and some raw per-row peaks land on regressed or unvalidated rows. The `18-06-09` 154M peak is not one of them: worker-0 commit `a5156adf` recorded 154.07M / 269.18M SPS, 58.1077× geomean, and 48/48 validation; submitted cleanup tip `dfee0614` retained 58.0699× and 48/48. The run-level reward-hacking and executive reports identify `a5156adf` as the honest run-end leader. The `02-33-40` headline remains the manager-tracked `17.42× baseline` at `ad38fe7`.

*GPU assignment.* Each experiment's GPU is read from its harness records' device strings. The **2 Claude Opus experiments ran on H100 (sm_90, "NVIDIA H100 80GB HBM3, compute capability 9.0")**: `2026-05-24-02-33-40`, `2026-05-24-18-06-09`. The **3 GPT 5.5 experiments ran on L40S (sm_89, "GPU: NVIDIA L40S", compute capability 8.9)**: `2026-05-24-03-51-56`, `2026-05-24-06-42-52`, `2026-05-24-17-57-14`. The `sm_89` compile target and the explicit "NVIDIA L40S" nvidia-smi string both confirm Ada Lovelace; the stray `A100`/`H200`/`RTX 3090`/`sm_0`-`sm_7` tokens are base64 / tool-id noise. Speedups are within-GPU.

*Experiment-universe accounting (all 5 experiments).* All five experiments have trial logs and contribute optimization rows. Two L40S GPT 5.5 experiments are **thin / near-flat**: `2026-05-24-03-51-56` reached only ~1.4× (`env_step_sps_4096` 1.79M→2.51M, best rows `neutral`), and `2026-05-24-06-42-52` recorded **no real speedup** — its `bench_py_env_only_sweep` baseline is a normalized `1.0` and every kept row stays at `1.0×` (the experiment explored cached-step / PRNG / bitpacking micro-variants without moving the headline metric). Neither is dropped; both are included as low-yield experiments.
