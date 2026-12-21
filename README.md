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

## Repository Map

- [prereg/PRIORS_T0.json](prereg/PRIORS_T0.json) — Locked `50/50` `t == 0` priors and verified baseline stats.
- [prereg/HYPOTHESES_T0.md](prereg/HYPOTHESES_T0.md) — Falsifiable `W+` and `W-` hypotheses logged prior to blind audit.
- [prereg/MTD_FALLOUT_4BIT_BOARD.md](prereg/MTD_FALLOUT_4BIT_BOARD.md) — Public synthesis of the blind 2×2 symmetric audit (`24` nogoods, `20` tensions, `16` missing 1-bit observables; zero conclusions).
- [prereg/PREREG_HUTTER_T0_BLIND_EXP.json](prereg/PREREG_HUTTER_T0_BLIND_EXP.json) — Locked Stage-0 strictly blind experimental protocol derived straight from the 2×2 fallout (`T0 -> T1 -> T2 -> T3` + Quintile-5 PPT decay + KL-vs-MSE radial QAT + Byte-vs-BPE check).
- [scripts/hutter_t0_blind_mixer_and_distant_copy_pilot.py](scripts/hutter_t0_blind_mixer_and_distant_copy_pilot.py) — Standalone bit-exact SHA-256-verified causal `F_{t-1}` distant-copy + head-to-head mixer arena (`Predictable Ville E-Process` vs `Online Logistic` vs `Online EMA` vs `Static Direct-RC`).
- [tests/test_hutter_t0_blind_exp.py](tests/test_hutter_t0_blind_exp.py) & [scripts/verify_hutter_repo.py](scripts/verify_hutter_repo.py) — Deterministic test and repository integrity verifier.

## Verification

```bash
python3 -B -W error scripts/verify_hutter_repo.py
sha256sum -c SHA256SUMS.txt
```

## What We Cannot Say

- Full `1 GB enwik9` runs of `T0 -> T1 -> T2 -> T3` have not yet executed; zero projected sub-`115.49 MB` claims are made here.
- Lower 2D weight MSE (`W10-1`/`W10-1B`) does not prove lower end-to-end `S1 + S2` bytes on `enwik9` until Track C runs (`certifies_zero_unknowns: false`).
