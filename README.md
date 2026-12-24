# Hutter Prize `t == 0` Symmetric Mirror-Twin Reset & Strictly Blind Experimental Ladder

**Status:** `t == 0` priors, symmetric `W+/W-` hypotheses, blind opposite-polarity 2×2 fallout synthesis, Stage-0 locked experimental pre-registration, and bit-exact SHA-256-verified causal mixer/copy-pointer testbench (`certifies_zero_unknowns: false`).
**License:** [LICENSE](LICENSE) (`LicenseRef-MITNC-1.0`).

## Executive Summary (`L0` — 122 words)

Rather than assuming our last-best Hutter setup (`Stage 3D-2`: `148.82 MB` projected `enwik9` Arm A / `21.09 MB` Zero-S2 `100 MB` Arm B + `W9-4` `96.68%` 10 MB additivity bridge) scales smoothly below `115.49 MB` (`0.9239 bpb`), this repository resets cleanly to **`t == 0` (`S = 0`)** and evaluates **both polarities symmetrically**: `W+` (extended trajectory breaks `115.49 MB`) and `W-` (last-best greedy trajectory saturates above `115.49 MB` and requires an orthogonal architecture). A mutually blind, cross-family 2×2 opposite-polarity audit (`24` hard nogoods, `20` irresolvable tensions, `16` missing 1-bit observables; zero conclusions) combined with live multi-modal GPU geometry (`22/22` real layers across 5 models) collapses the next phase into one strictly blind 4-edge monotonic descent ladder (`T0 -> T1 -> T2 -> T3`).

## Key Verified Empirical Anchors Entering at `t == 0`

| Anchor | Verified Measurement | Status |
|---|---|---|
| **Hutter Record / +15% Target** | `100,424,672 B` (`0.8034 bpb`) / `115,488,372 B` (`0.9239 bpb`) on `1 GB enwik9` | Fixed external law |
| **Stage 3D-2 Arm A (`45.76M` flat-BPE TXL)** | `S2 = 18.18 MB`, unseen `100 MB S1 = 1.04516 bpb`, proj `enwik9 = 148.82 MB` (`1.1906 bpb`), blind 64 KB SHA-256 exact | Baseline `T0` (`+33.33 MB` gap) |
| **Stage 3D-2 Arm B (`33.30M` Zero-S2 TXL)** | `S2 = 0.19 MB`, `100 MB = 21.09 MB` (`1.6876 bpb`), final-20MB `1.3468 bpb` | Zero-S2 baseline |
| **W9-4 Bridge (`9.98M`, `10 MB / 100 MB`)** | XML peel **hurt** BPE (`-0.00775 bpb`); PPT `+0.16825`; Direct-RC `+0.43418`; `B=4` `+0.03767`; `96.68%` additivity; `100 MB` `23.27 MB` (FLOP vs `33.3M`) | Horizon caution |
| **W10-1 + W10-1B Live GPU (`22/22` Real Layers)** | Uniform disk control: flat 6-gon wins (`0/8` rim). Real Whisper/Flux2/Qwen3.5/Qwen2.5/DINOv3: `7-gon` **FALSIFIED** (`+62%..+99%` worse, killed in `7` groups by e-process); `8-gon matched shells` wins `22/22` (`-7.2%..-15.2%` for `0` extra bytes); cross-modal `kmeans64` wins up to `-30.0%`; outer sparse rim expands `2/8 -> 3/8 -> 4/8` with depth | `0`-byte candidate (must pass KL-vs-MSE test!) |
| **Anytime E-Process Popper-Sheaf Core** | `7/7` CPU PVF-T PASS (Ville peeking `<= alpha` vs naive `p > 25%`; arbitrary-dependence convex mix `<= alpha`; Fisher–Blackwell restraint; empirical `r*(L)`) | Causal `F_{t-1}` mixer candidate |
| **Z5 Interferometer + Dual-Brine Cascade** | `5/5` CPU tests PASS (`Z_5` Belnap 4-state router + `TelescopingSeedSpreaderCascade` `{1,3,5,12}` + Dual Brine / Inverse-Brine Truncated-SPRT + `Tap-the-Pool` concentrated noise drain + `M43` Ville rescue) | Verified frontier control law |

## Live Measured Experimental Results (`W10-2` + `W10-3` on Real `100 MB enwik8`, `2026-12-21`)

### 1. `W10-2` Blind Ladder (`RTX 3090` GPU `A1/B/C` + CPU `A2` Bit-Exact SHA-256)

- **Track A1 (Batch-Lag `B=16 -> 4 -> 1`, strictly unseen `90M..92M`, `11.41M` TXL + Direct-RC):**
  - `B=16`: `S1=2.83498 bpb` (`nn=3.53395`, `29.16s`, `4.05h/GB`)
  - `B=4`: `S1=2.71532 bpb` (`nn=3.21032`, `23.08s`, `3.21h/GB` — fastest wall-clock)
  - `B=1`: `S1=2.66562 bpb` (`nn=3.06037`, `53.58s`, `7.44h/GB` — `-0.169 bpb` `S1` / `-0.474 bpb` NN vs `B=16`)
- **Track A2 (Bit-Exact SHA-256 Distant-Copy + 4-Mixer Arena on unseen `256 KiB` `99M..99.26M`, `12/12` roundtrips SHA-256 exact):**
  - `no_distant`: `static=4.6214 | ema=3.9112 | log=4.6215 | ville=3.8273 bpb`
  - `epoch_evict_16k`: `static=4.1248 | ema=3.7312 | log=4.1248 | ville=3.6381 bpb`
  - **`persistent_distant`**: `static=3.7561 | ema=3.5599 | log=3.7559 | ville=3.4649 bpb` (`-0.865 bpb` static / `-0.362 bpb` `ville` from persistent distant copy; **`ville_eprocess` beat every mixer across all 3 memory tiers by `-0.093..-0.794 bpb`**).
- **Track B (`25 MB` Continuous Stream `65M..90M`, Quintile `Q1..Q5` PPT Survival vs Random Init):**
  - Total `S1`: `rand=2.31406 bpb` vs `ppt=2.25924 bpb` (`-0.05482 bpb` net win over `25 MB`).
  - **Monotonic Quintile Decay:** `Q1..Q5` PPT NN gain = `[+1.26165, +0.03600, +0.01443, +0.00588, +0.00315] bpb` — measured on this `25 MB` `enwik8` slice (`65M..90M`), indicating PPT is a strong cold-start warmup reducer rather than a persistent asymptotic gain on this stream.
- **Track C (`3.000 bpw` PTQ on trained `enwik8` TXL, BF16=`2.80924 bpb`, unseen `95M..97M` — `MSE != KL` Measurement):**
  - `6gon_uniform_weyl_a2`: `w_mse=0.00896` | `unseen_bpb=5.14233` (`+2.333` vs BF16) | `s2_xz=4,477,316 B` | `proj_1GB=647.33 MB`
  - **`8gon_matched_shells` (`0 B`):** `w_mse=0.00811` | **`unseen_bpb=4.71167` (`-0.431 bpb` / `-53.76 MB` better than flat `6-gon`!)** | `s2_xz=4,546,808 B` (`+69.5 KB` entropy offset) | **`proj_1GB=593.57 MB` (PTQ Winner)**
  - `kmeans64_s2_accounted` (`+512 B`): **lowest `w_mse=0.00764`**, yet **worse unseen KL (`4.89355 bpb`, `+22.74 MB` worse than `8-gon`)** — measured on this slice, showing that weight L2 MSE does not order cross-entropy KL under PTQ.

### 2. `W10-3` Fair-Matched `3.000 bpw` QAT/STE 4-Arm Arena (`RTX 3090`, 1,200 Steps on `10M..50M` — PTQ vs QAT Phase-Reversal!)

| Arm (`3.000 bpw` QAT/STE vs BF16) | Weight L2 MSE | Static Unseen (`95M..97M`) | Online `B=4` (`90M..92M`) | Real `.xz S2` | Projected `1 GB` Online `S1 + S2` |
|---|---:|---:|---:|---:|---:|
| **`bf16_control`** | `0.00000` | `1.89813 bpb` | `1.80727 bpb` | `20,472,652 B` | `246,444,594 B` |
| **`kmeans64_s2_accounted_qat` (`+512 B`)** | **`0.00626`** | **`1.91320 bpb`** (`+0.0151`) | **`1.81606 bpb`** (`+0.0088`) | `5,829,300 B` | **`232,899,992 B` (#1 Online, `-13.54 MB` vs BF16)** |
| **`6gon_uniform_weyl_a2_qat` (`0 B`)** | `0.00711` | `1.91373 bpb` (`+0.0156`) | `1.81795 bpb` (`+0.0107`) | **`5,704,844 B`** (`-124.5 KB`) | `233,011,786 B` (**#1 Static** `244.98 MB`) |
| **`8gon_matched_shells_qat` (`0 B`)** | `0.00644` | `1.91649 bpb` (`+0.0184`) | `1.81930 bpb` (`+0.0120`) | `5,828,748 B` | `233,304,440 B` (#3 under QAT) |

- **Measured Empirical Regime Split (`enwik8`, `1,200` steps, `11.41M`):** QAT/STE collapses the `3.000 bpw` KL gap vs BF16 from `+1.90 bpb` (PTQ) down to **`+0.0088 bpb` (`99.5%` recovery)** and beats full BF16 by **`-13.54 MB`** net projected `S1 + S2`. Crucially, **PTQ and QAT invert the lattice winner on this slice**: `8gon_matched_shells` wins frozen-weight PTQ (`-0.431 bpb`), whereas under QAT/STE, **`kmeans64_s2_accounted_qat`** wins online streaming (`232.90 MB`) and flat **`6gon_uniform_weyl_a2_qat`** wins `.xz S2` entropy (`-124.5 KB`) and static `S1+S2` (`244.98 MB`).

### 3. `W10-4 v2` Static PTQ Titrated Dither & Cross-Seam Error Diffusion Falsifier (`RTX 3090`, 3-Seed Verification)

- **Baseline (`BF16 = 2.45857 bpb`, unseen `95M..97M`):** Deterministic `3.000 bpw` PTQ snaps to `4.18718 bpb` (`8gon_matched_shells`, `+1.729`) and `4.18400 bpb` (`6gon_uniform_weyl_a2`, `+1.725`).
- **Arm 1 (Titrated White Dither, Philox 3-Seed Check):** Multi-seed verification killed single-seed PTQ cliff dips (`8-gon` `sigma=0.020`: mean `4.22980 bpb`, `+0.043` worse, `seeds=[4.12362, 4.29440, 4.27139]`; `6-gon` `sigma=0.020`: mean `4.31856 bpb`, `+0.135` worse, `seeds=[4.17835, 4.47490, 4.30244]`). Static PTQ noise exhibits `±0.17 bpb` cliff jitter rather than a repeatable phase-change knee.
- **Arm 2A (1D Adjacent-Pair Seam Diffusion) & Arm 2B (2D-Vector Hessian Untouched-Column Diffusion):** 1D diffusion hurt almost every sweep point (`+0.013..+0.754 bpb`); 2D Hessian untouched-column diffusion (FP64 Cholesky with adaptive ridge) yielded at most `-0.00943 bpb` on `6-gon` (`beta=+0.75`) and was flat-to-negative on `8-gon` (`+0.0015..+0.0162 bpb`), leaving `+1.72 bpb` static PTQ damage untouched compared to `+0.0088 bpb` under QAT/STE motion.

### 4. `W10-3B` In-Motion Vibrating-Sieve QAT & VL N-Gram 6-Face Cube-Map Drop Tank (`Blackwell PRO 6000`, `463.7s`)

- **Part A (In-Motion QAT/STE White-Noise Dither, 3 Seeds):** Adding isotropic weight-snap white noise inside QAT/STE motion lowered weight L2 MSE (`0.006140 -> 0.006126`) yet **hurt unseen cross-entropy KL on all 9/9 seeds** (`kmeans64` det `1.91306` vs const `0.015` `1.92060` `+0.0075`, cosine `0.025` `1.91975` `+0.0067`; `6-gon` det `1.91588` vs cosine `1.92056`), confirming `MSE != KL` even inside QAT/STE motion.
- **Part B (External VL 3-Gram $\to$ Dense `6×8×8` Cube-Map Drop Tank + UV Seam Titration + Dual-Polarity Collar Bolts):**
  - Attaching a `1,536 B` `6×8×8` Cube Map (`135` active texels, `0.052 µs/hit`, `28.55%` VL hit rate over `665,600` strictly unseen tokens `95M..97M`) dropped the lean `3.000 bpw` fuselage from `1.91286 bpb` to **`1.89950 bpb` (`-0.01336 bpb`)** — recovering `90%` of the remaining quantization gap vs BF16 (`1.89813 bpb`), with **exact O(1) jettison** back to `1.91286 bpb` (`jettison_exact_zero_drag: true`).
  - Sub-texel UV seam titration (`sigma_uv = 0.15`) beat hard nearest-texel snap on `3/3` seeds (`1.89944` `[1.89944, 1.89942, 1.89946]` vs `1.89950`, `-0.00006 bpb`).
  - **Win-Close Collar Bolt** (`tot >= 12 & purity >= 0.90`) fired `35,805` times at **`96.936%` empirical precision (`3.064%` false-win rate)**; hard-threshold Fail-Close clipping moderate-support hits (`tot < 6 | purity < 0.65`) sacrificed half the cube-map gain (`-0.00650` vs `-0.01342 bpb`), indicating on this slice that Fail-Close belongs strictly on hard invariant breaches rather than overriding calibrated cube-map texels.

### 5. `P6 v2` Multi-Architecture Cold-HBM `3.000 bpw` CUDA Kernel (`1,082 MB` Ring > Blackwell `96 MB` L2)

Real cold-HBM multi-layer ring (`12 × (4096 × 11008)` = `1,082.13 MB` FP16 vs `219.81 MB` packed `3.000 bpw` + FP16 group-64 scales = **`4.92×` VRAM weight reduction**, `0.000e+00` dequant error, `<= 4.0e-4` fused GEMV rel-L2 error) via [scripts/chemistry_3bpw_lut_gemm_hbm_v2.cu](scripts/chemistry_3bpw_lut_gemm_hbm_v2.cu):

| GPU Architecture | `M=1` cuBLAS FP16 | **`M=1` `3.000 bpw half2-SHMEM` GEMV** | **`M=4` `3.000 bpw`** | **`M=16` Layer Drop-Tank TC** | **`M=2048` Prefill Drop-Tank TC (`0.0` err)** |
|---|---:|---:|---:|---:|---:|
| **RTX 4090 (`SM89`)** | `0.0978 ms` (`922 GB/s`) | **`0.0485 ms` (`2.017×` faster)** | **`0.0657 ms` (`1.564×`)** | `0.583×` | **`1.2339 ms` (`0.905×`)** |
| **Blackwell PRO 6000 (`SM120`)** | `0.0581 ms` (`1,552 GB/s`) | **`0.0303 ms` (`1.918×` faster)** | **`0.0428 ms` (`1.329×`)** | **`1.012×` (L2-hot tank!)** | **`0.5205 ms` (`0.929×`)** |
| **RTX 3090 (`SM86`)** | `0.1212 ms` (`744 GB/s`) | **`0.0880 ms` (`1.377×` faster)** | `0.826×` | `0.478×` | **`2.7163 ms` (`0.929×`)** |
| **Tesla V100 (`SM70`)** | `0.1371 ms` (`658 GB/s`) | **`0.1028 ms` (`1.334×` faster)** | `0.804×` | `0.486×` | **`2.3304 ms` (`0.932×`)** |

- On Blackwell (`96 MB` L2), a single reusable `90.2 MB` FP16 Layer Drop-Tank stays L2-resident and beats cold-HBM cuBLAS FP16 even via Tensor Cores at `M=1` (`1.044×`), `M=4` (`1.040×`), and `M=16` (`1.012×`) with `0.0` error.

### 6. `W10-5` (`45.92M` Flagship Blackwell PRO 6000) & `P2/P3/P4` Prefill Silicon Probes (`V100`)

- **`W10-5` (`45.92M` `V=16384`, `2000` steps `10M..85M`, `784.5s`, `0 B` swap):**
  - `bf16_46m_control`: `static = 1.57334` | `online B=4 = 1.54191` | `s2_xz = 64.49 MB` | `proj_1GB_B4 = 257.37 MB`.
  - `kmeans64_46m_3bpw_qat` (`+512 B`): `static = 1.59338` | `online B=4 = 1.55363` | `s2_xz = 18.34 MB` (`-46.15 MB`) | `proj_1GB_B4 = 212.68 MB`.
  - **`6gon_46m_3bpw_qat` (`0 B`):** `static = 1.59346` | `online B=4 = 1.55441` | `online B=1 = 1.59608` | **`s2_xz = 17.89 MB` (`-452 KB` smaller than `kmeans64`)** | **`proj_1GB_B4 = 212.32 MB` (#1, `-45.04 MB` vs BF16!)**.
  - **Async CPU Chinese-Typewriter Fixed-Lag Mid-Air Refuel (`45.92M` `kmeans64`):** `99.84%` overlap (`0.709 ms` GPU bubble across `1,667.84 ms` GPU / `454.97 ms` CPU, `fixed_lag_det_sha256 = a247e20b9d28ee07`); cut static `1.59319 -> 1.58545 bpb` (`-0.00774 bpb` for `1,536 B` Cube Map). Win-Close bolt fired `47,674` times at `94.681%` precision, saving `25.25%` Step-2 compute, while showing on this slice that untrained cold loop-2 reuse perturbs logits (`+0.00041 bpb`) and requires loop-aware QAT training.
- **`P2/P3/P4` Prefill Silicon Probes (`Tesla V100`, `1.16s`):** `P2` depth-ramp `2/8 -> 3/8 -> 4/8` KV rim cut deep-4L rel-L2 error `2.58×` vs static `2/8` (`0.0790 -> 0.0306`, `cos = 0.9987`); `P3` canonical-prefix Radix split raised cache hits `0% -> 86.9%` (`2.93×` TTFT speedup); `P4` `+log(k)` multiplicity-weighted pointer dedup achieved `1.32e-6` rel-L2 invariance at `8.50×` KV compression vs `0.4865` naive corruption.

### 7. `W10-6` Stage α1 Middle-Layer Loop Falsifier (`Blackwell PRO 6000`, `337.1s`, `0 B` swap)

Directly tests trained-in-loop `8L -> 12` effective layers (`blocks 2..5` looped twice, `27.82M` params, `10.55 MB` `.xz S2` — `26%` fewer weights / `-3.71 MB` S2) vs `12L 1-pass` (`37.52M`, `14.26 MB` S2) under `3.000 bpw 6-gon` QAT/STE:
- **Exact Toggle-OFF Parity:** `toggle_off_max_abs_diff = 0.0` (`toggle_off_exact_zero_parity = true`).
- **Trained Loop-2 Fixes Cold-Loop Failure:** `sep_rmsnorm_loop2_8L_3bpw` improved Pass 1 (`1.75946`) $\to$ Pass 2 (`1.75262`, **`-0.00684 bpb`**) and beat `shared_rmsnorm_loop2_8L_3bpw` on every metric (`-0.00131` static, `16.3%` stronger loop-2 lift, `219.58` vs `219.64 MB` vs `221.34 MB` `12L 1-pass` — **`-1.77 MB` net win over `12L`** for `+6.7 KB` of separate RMSNorm parameters).
- **Win-Close Early-Exit + Async CPU Refuel Beats `37.52M` `12L` Static:** With Win-Close early-exit (`19.12%` loop-2 compute saved, `94.52%` precision) + `1,536 B` Cube-Map async CPU refuel (`99.84%` overlap, `0.694 ms` GPU bubble), the `27.82M` `8L` looped model reached **`1.73638 bpb`**, beating the `37.52M` `12L 1-pass` baseline (`1.73757 bpb`) with `26%` fewer weights and `19.12%` less loop-2 compute.

### 8. `W10-7` Stage α2 Bidirectional Collar Opcode ISA + `M43` Persistent Distant-Copy `ville_eprocess` Head (`Tesla V100`, `438.7s`, `0 B` swap)

Tests `8L` `3.000 bpw 6-gon` (`17.33M`, `6.62 MB` S2, `+25.5 KB` for 4-slot `BLEND_INIT` + Separate RMSNorm) against `8L 1-pass` (`1.85601 bpb`, `6.60 MB` S2) and `12L 1-pass` (`1.83328 bpb`, `8.72 MB` S2) on strictly unseen `enwik8` (`95M..97M`):
- **Exact Toggle-OFF Parity:** `toggle_off_max_abs_diff = 0.0`, `pass1_invariance_diff = 0.0` (`true`). Even `0x0 PASS` alone reached `1.84587 bpb` (`-0.01014` vs `8L` baseline from multi-route training).
- **Bidirectional Collar Opcodes (`99.97%` async CPU overlap, `0.78 ms` bubble / `6,858.5 ms` GPU):** `0x1 SKIP_FFN_LEAF` (zero KV hole) `1.84996`; `0x3 LOOP_SUBSET (2->4->5)` + `0x4 BLEND_INIT` `1.84299`; bidirectional + `1,536 B` Cube-Map reached **`1.82268 bpb`** (beating `12L` `1.83328` with `-2.10 MB` smaller S2; `ent >= 3.2` triggered `imply` `67.7%` vs `skip_ffn` `8.4%` $\implies$ `1.226×` of `8L` FLOPs, below `12L`'s `1.50×`, tuning threshold left for exact `<= 1.00×` zero-sum).
- **Stage α2 Top Head (`M43` Persistent Distant-Copy 5-gram + Causal `ville_eprocess` Mixer):** `175,480` hits (`78.93%` precision, `final w_ville = 0.2961`) dropped unseen static to **`1.69041 bpb` (`-0.16560` vs `8L` / `-0.14287` vs `12L`)**.

## Repository Map

- [prereg/PRIORS_T0.json](prereg/PRIORS_T0.json) — Locked `50/50` `t == 0` priors and verified baseline stats.
- [prereg/HYPOTHESES_T0.md](prereg/HYPOTHESES_T0.md) — Falsifiable `W+` and `W-` hypotheses logged prior to blind audit.
- [prereg/MTD_FALLOUT_4BIT_BOARD.md](prereg/MTD_FALLOUT_4BIT_BOARD.md) — Public synthesis of the blind 2×2 symmetric audit (`24` nogoods, `20` tensions, `16` missing 1-bit observables; zero conclusions).
- [prereg/Z5_PENTAGON_PENTAGRAM_INTERFEROMETER_FRINGES.md](prereg/Z5_PENTAGON_PENTAGRAM_INTERFEROMETER_FRINGES.md) — 5-round alternating-polarity `Z_5` Pentagon $\leftrightarrow$ Pentagram Dicke interferometer fringe table (`20/20` blind cells).
- [prereg/PREREG_HUTTER_T0_BLIND_EXP.json](prereg/PREREG_HUTTER_T0_BLIND_EXP.json) — Locked Stage-0 strictly blind experimental protocol.
- [evidence/](evidence/) — Live measured JSON evidence (`41` tracked files): `W10-2`, `W10-3`, `W10-3B`, `W10-4 v2`, `W10-5` (`45.92M`), `W10-6` (Stage α1 loop), `W10-7` (Stage α2 Collar ISA + M43 Ville head), `W10-9` / `W10-9b` (Molt-the-Bolt & precision ablation), `W10-10` (6-GPU Arms `A..F`), `W10-11` (`A`, `G`, `H`, `I`), `P2/P3/P4`, 4-GPU `P6 v2` cold-HBM CUDA runs, and Walking-the-Dogs Wave 3 / 3.5 / 4 artifacts (`WALKING_THE_DOGS_WAVE3_MASTER_SYNTHESIS.json`, `wtd_w3_g1..g9`, `wtd_w35_a..c`, `wtd_w4_*`).
- [scripts/chemistry_3bpw_lut_gemm_hbm_v2.cu](scripts/chemistry_3bpw_lut_gemm_hbm_v2.cu), [scripts/hutter_t0_blind_mixer_and_distant_copy_pilot.py](scripts/hutter_t0_blind_mixer_and_distant_copy_pilot.py), [scripts/chemistry_eprocess_sheaf_poppers.py](scripts/chemistry_eprocess_sheaf_poppers.py), [scripts/chemistry_z5_interferometer_brine_ratchet.py](scripts/chemistry_z5_interferometer_brine_ratchet.py) — Verified CUDA `3.000 bpw` kernel, causal mixers, anytime e-process poppers, `Z_5` router, and `TelescopingSeedSpreaderCascade` + `Tap-the-Pool` implementation.
- [tests/test_hutter_t0_blind_exp.py](tests/test_hutter_t0_blind_exp.py), [tests/test_chemistry_z5_interferometer_brine_ratchet.py](tests/test_chemistry_z5_interferometer_brine_ratchet.py), & [scripts/verify_hutter_repo.py](scripts/verify_hutter_repo.py) — Deterministic tests (`7/7` PASS) and repository integrity verifier.

## Verification

```bash
python3 -B -W error scripts/verify_hutter_repo.py
sha256sum -c SHA256SUMS.txt
```

## What We Cannot Say

- Full `1 GB enwik9` runs of `T0 -> T1 -> T2 -> T3` at `45M+` parameters have not yet executed; zero projected sub-`115.49 MB` claims are made here (`certifies_zero_unknowns: false`).
- `W10-3` QAT/STE measurements ran on `11.41M` parameters (`1,200` steps); scaling behavior at `45M+` parameters across full `1 GB` streams remains to be verified experimentally.
- **Historical `>4B` Policy Quarantine:** Active model/activation interventions in this repository are scoped strictly to `<= 4B` models with explicit `Toggle-OFF = 0.0` reversibility verification. The `Qwen/Qwen2.5-7B-Instruct` diagnostic entry inside [evidence/w10_11_G.json](evidence/w10_11_G.json) is quarantined as an archived pre-`<=4B`-cap historical measurement (`policy_status: archived_pre_4b_cap_historical_only`) with no active deployment or `Toggle-OFF = 0.0` claim.
