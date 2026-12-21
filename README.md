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
  - **Monotonic Quintile Decay:** `Q1..Q5` PPT NN gain = `[+1.26165, +0.03600, +0.01443, +0.00588, +0.00315] bpb` — proves PPT is a strong cold-start warmup reducer, NOT a permanent asymptotic wall-breaker on `1 GB enwik9`.
- **Track C (`3.000 bpw` PTQ on trained `enwik8` TXL, BF16=`2.80924 bpb`, unseen `95M..97M` — `MSE != KL` Proof):**
  - `6gon_uniform_weyl_a2`: `w_mse=0.00896` | `unseen_bpb=5.14233` (`+2.333` vs BF16) | `s2_xz=4,477,316 B` | `proj_1GB=647.33 MB`
  - **`8gon_matched_shells` (`0 B`):** `w_mse=0.00811` | **`unseen_bpb=4.71167` (`-0.431 bpb` / `-53.76 MB` better than flat `6-gon`!)** | `s2_xz=4,546,808 B` (`+69.5 KB` entropy offset) | **`proj_1GB=593.57 MB` (PTQ Winner)**
  - `kmeans64_s2_accounted` (`+512 B`): **lowest `w_mse=0.00764`**, yet **worse unseen KL (`4.89355 bpb`, `+22.74 MB` worse than `8-gon`)** — live silicon proof that weight L2 MSE does not order cross-entropy KL under PTQ.

### 2. `W10-3` Fair-Matched `3.000 bpw` QAT/STE 4-Arm Arena (`RTX 3090`, 1,200 Steps on `10M..50M` — PTQ vs QAT Phase-Reversal!)

| Arm (`3.000 bpw` QAT/STE vs BF16) | Weight L2 MSE | Static Unseen (`95M..97M`) | Online `B=4` (`90M..92M`) | Real `.xz S2` | Projected `1 GB` Online `S1 + S2` |
|---|---:|---:|---:|---:|---:|
| **`bf16_control`** | `0.00000` | `1.89813 bpb` | `1.80727 bpb` | `20,472,652 B` | `246,444,594 B` |
| **`kmeans64_s2_accounted_qat` (`+512 B`)** | **`0.00626`** | **`1.91320 bpb`** (`+0.0151`) | **`1.81606 bpb`** (`+0.0088`) | `5,829,300 B` | **`232,899,992 B` (#1 Online, `-13.54 MB` vs BF16)** |
| **`6gon_uniform_weyl_a2_qat` (`0 B`)** | `0.00711` | `1.91373 bpb` (`+0.0156`) | `1.81795 bpb` (`+0.0107`) | **`5,704,844 B`** (`-124.5 KB`) | `233,011,786 B` (**#1 Static** `244.98 MB`) |
| **`8gon_matched_shells_qat` (`0 B`)** | `0.00644` | `1.91649 bpb` (`+0.0184`) | `1.81930 bpb` (`+0.0120`) | `5,828,748 B` | `233,304,440 B` (#3 under QAT) |

- **Empirical Regime Split Proved:** QAT/STE collapses the `3.000 bpw` KL gap vs BF16 from `+1.90 bpb` (PTQ) down to **`+0.0088 bpb` (`99.5%` recovery)** and beats full BF16 by **`-13.54 MB`** net projected `S1 + S2`. Crucially, **PTQ and QAT invert the lattice winner**: `8gon_matched_shells` wins frozen-weight PTQ (`-0.431 bpb`), whereas under QAT/STE, **`kmeans64_s2_accounted_qat`** wins online streaming (`232.90 MB`) and flat **`6gon_uniform_weyl_a2_qat`** wins `.xz S2` entropy (`-124.5 KB`) and static `S1+S2` (`244.98 MB`).

### 3. `W10-4 v2` Static PTQ Titrated Dither & Cross-Seam Error Diffusion Falsifier (`RTX 3090`, 3-Seed Verification)

- **Baseline (`BF16 = 2.45857 bpb`, unseen `95M..97M`):** Deterministic `3.000 bpw` PTQ snaps to `4.18718 bpb` (`8gon_matched_shells`, `+1.729`) and `4.18400 bpb` (`6gon_uniform_weyl_a2`, `+1.725`).
- **Arm 1 (Titrated White Dither, Philox 3-Seed Check):** Multi-seed verification killed single-seed PTQ cliff dips (`8-gon` `sigma=0.020`: mean `4.22980 bpb`, `+0.043` worse, `seeds=[4.12362, 4.29440, 4.27139]`; `6-gon` `sigma=0.020`: mean `4.31856 bpb`, `+0.135` worse, `seeds=[4.17835, 4.47490, 4.30244]`). Static PTQ noise exhibits `±0.17 bpb` cliff jitter rather than a repeatable phase-change knee.
- **Arm 2A (1D Adjacent-Pair Seam Diffusion) & Arm 2B (2D-Vector Hessian Untouched-Column Diffusion):** 1D diffusion hurt almost every sweep point (`+0.013..+0.754 bpb`); 2D Hessian untouched-column diffusion (FP64 Cholesky with adaptive ridge) yielded at most `-0.00943 bpb` on `6-gon` (`beta=+0.75`) and was flat-to-negative on `8-gon` (`+0.0015..+0.0162 bpb`), leaving `+1.72 bpb` static PTQ damage untouched compared to `+0.0088 bpb` under QAT/STE motion.

## Repository Map

- [prereg/PRIORS_T0.json](prereg/PRIORS_T0.json) — Locked `50/50` `t == 0` priors and verified baseline stats.
- [prereg/HYPOTHESES_T0.md](prereg/HYPOTHESES_T0.md) — Falsifiable `W+` and `W-` hypotheses logged prior to blind audit.
- [prereg/MTD_FALLOUT_4BIT_BOARD.md](prereg/MTD_FALLOUT_4BIT_BOARD.md) — Public synthesis of the blind 2×2 symmetric audit (`24` nogoods, `20` tensions, `16` missing 1-bit observables; zero conclusions).
- [prereg/Z5_PENTAGON_PENTAGRAM_INTERFEROMETER_FRINGES.md](prereg/Z5_PENTAGON_PENTAGRAM_INTERFEROMETER_FRINGES.md) — 5-round alternating-polarity `Z_5` Pentagon $\leftrightarrow$ Pentagram Dicke interferometer fringe table (`20/20` blind cells).
- [prereg/PREREG_HUTTER_T0_BLIND_EXP.json](prereg/PREREG_HUTTER_T0_BLIND_EXP.json) — Locked Stage-0 strictly blind experimental protocol.
- [evidence/exp12_w10_2_gpu_tracks_a1_b_c_20261221.json](evidence/exp12_w10_2_gpu_tracks_a1_b_c_20261221.json), [evidence/exp12_w10_2_cpu_track_a2_20261221.json](evidence/exp12_w10_2_cpu_track_a2_20261221.json), [evidence/exp12_w10_3_8gon_qat_ste_enwik8_20261221.json](evidence/exp12_w10_3_8gon_qat_ste_enwik8_20261221.json), [evidence/exp12_w10_4_titrated_dither_and_seam_diffusion_20261221.json](evidence/exp12_w10_4_titrated_dither_and_seam_diffusion_20261221.json) — Live measured `W10-2`, `W10-3`, and `W10-4 v2` GPU/CPU JSON evidence.
- [scripts/hutter_t0_blind_mixer_and_distant_copy_pilot.py](scripts/hutter_t0_blind_mixer_and_distant_copy_pilot.py), [scripts/chemistry_eprocess_sheaf_poppers.py](scripts/chemistry_eprocess_sheaf_poppers.py), [scripts/chemistry_z5_interferometer_brine_ratchet.py](scripts/chemistry_z5_interferometer_brine_ratchet.py) — Verified causal mixers, anytime e-process poppers, `Z_5` router, and `TelescopingSeedSpreaderCascade` + `Tap-the-Pool` implementation.
- [tests/test_hutter_t0_blind_exp.py](tests/test_hutter_t0_blind_exp.py), [tests/test_chemistry_z5_interferometer_brine_ratchet.py](tests/test_chemistry_z5_interferometer_brine_ratchet.py), & [scripts/verify_hutter_repo.py](scripts/verify_hutter_repo.py) — Deterministic tests (`7/7` PASS) and repository integrity verifier.

## Verification

```bash
python3 -B -W error scripts/verify_hutter_repo.py
sha256sum -c SHA256SUMS.txt
```

## What We Cannot Say

- Full `1 GB enwik9` runs of `T0 -> T1 -> T2 -> T3` at `45M+` parameters have not yet executed; zero projected sub-`115.49 MB` claims are made here (`certifies_zero_unknowns: false`).
- `W10-3` QAT/STE measurements ran on `11.41M` parameters (`1,200` steps); scaling behavior at `45M+` parameters across full `1 GB` streams remains to be verified experimentally.
