# Blind 2×2 Opposite-Polarity Audit Fallout (`t == 0` Public 4-Bit Synthesis)

**Protocol:** Four mutually blind cross-family adversarial cells (`2×` `W+` + `2×` `W-`, crossed with `Nogood Flea` sparse pruners vs. `Greedy Flea` crack hunters) emitted `24` hard nogoods, `20` irresolvable tensions, and `16` missing 1-bit observables with **zero conclusions or winner picks** (`certifies_zero_unknowns: false`). Below is the clean public synthesis driving `PREREG_HUTTER_T0_BLIND_EXP.json`.

---

## 1. Six Dominant Cross-Cell Nogoods (Where Both Polarities Converged)

1. **Unquantized Floor Ceiling (`NG-A1`):** Even unquantized FP16 `45.76M` flat-BPE TXL (`mem=1536`, `Direct-RC`) already measures `~1.034–1.045 bpb` on unseen `enwik8`, well above `0.9239 bpb` (`115.49 MB`). **No weight-quantization MSE gain alone (`-8%` to `-30%`) can cross `115.49 MB` if the unquantized predictor sits above `0.9239 bpb`.**
2. **Exact `17,991,576 B` Pretrained-vs-Zero-S2 Breakeven (`NG-A2`):** Paying `18.18 MB` static `S2` (Arm A) versus `0.19 MB` Zero-S2 (Arm B) requires strictly `S1_scratch - S1_warm > 17,991,576 B` across `1 GB`; linearly extrapolating `10 MB` PPT cold-start gains (`+0.168 bpb`) onto `1 GB` fails if online updates erase PPT by Quintile 5 (`80–100 MB`).
3. **Side-Information Leak on Adaptive Outer Rims (`NG-A3`):** A deterministic decoder maps identical decoded state to one knee vector `r*(L)`; encoder-fitted per-layer knees or centroids CANNOT be "0-byte" unless universal/analytic (`8gon_matched_shells`) or derived strictly from causal `F_{t-1}` state. Otherwise every stored centroid/knee byte MUST be charged to `S2`.
4. **MSE-vs-Predictive-KL Non-Monotonicity (`NG-A4`):** Unweighted L2 weight MSE reduction (`8-gon` / `K-Means64`) can rank opposite to Hessian-weighted token KL divergence and LZMA `.xz` compressibility; only paired end-to-end `S1 + S2` bytes decide.
5. **Epoch-Rollover Erasure of Long-Range Matches (`NG-A5`):** Rolling an epoch-keyed Verified Ledger n-gram cache drops unique cross-article `6`-token matches beyond `mem=1536` unless backed by a persistent causal full-prefix copy index (charging escape, distance, length, and miss bits honestly).
6. **Strict `F_{t-1}` Causality & Non-Stationary Transition Regret (`NG-A6`):** Any E-process bet, Fisher–Blackwell threshold $\tau$, or sheaf update touching current-block statistics invalidates Ville's bound AND breaks bit-exact SHA-256 decompression; conversely, overly conservative thresholds suffer excess regret across abrupt Wikipedia article/XML boundaries (`M43` needle cliffs).

## 2. Five Core Irresolvable Tensions (Preserved Without Premature Smoothing)

| Tension | Pole A | Pole B | Decisive 1-Bit Forcing Observable |
|---|---|---|---|
| **T-1 (S2 vs. Regret)** | Pretrained `18.18 MB` `S2` starts near `1.045 bpb` at byte `0`. | Zero-S2 (`0.19 MB`) frees `17.99 MB` of `S1` budget. | Does `S1_scratch - S1_warm >= 17,991,576 B` over `1 GB`, and does PPT retain `>= 0.020 bpb` in Q5 (`80–100 MB`)? |
| **T-2 (Batch Lag vs. Wall-Clock)** | `B=1` eliminates frozen-batch gradient staleness (`TN-01-02`). | `B=16/4` saturates matrix compute inside Hutter time caps. | Does valid `B=1` beat `min(B=4, B=16)` on `S1 + S2` inside projected `1 GB` time caps? |
| **T-3 (BPE vs. Byte Alignment)** | `V=16384` BPE shortens sequence `~4×` for `mem=1536`. | Byte alignment preserves XML syntax & cross-article copies (`XML peel` hurt BPE `-0.00775 bpb`). | At matched raw history, does `S1_byte - S1_BPE < S2_BPE - S2_byte`? |
| **T-4 (Ville Conservatism vs. Regime Switches)** | Predictable `F_{t-1}` e-process / Fisher–Blackwell restraint kills peeking & overfitting. | Abrupt Wikipedia article/XML transitions reward fast online weight adaptation. | On identical causal expert traces, does E-process beat BOTH online logistic AND EMA AND unchanged Direct-RC? |
| **T-5 (L2 MSE vs. End-to-End `S1+S2`)** | Matched radial inner-core shells cut weight MSE `-8%..-30%` across `22/22` layers. | Hutter optimizes `S1` token KL + LZMA-compressed `S2` bytes. | At matched `3.000 bpw`, does `8-gon` reduce end-to-end `S1 + S2` vs. flat `6-gon`? |

## 3. Sixteen Missing 1-Bit Observables Collapsed Into Our Blind `t=0` Ladder

All `16` cell observables map directly onto **four isolated, zero-conflation experimental tracks** locked in [PREREG_HUTTER_T0_BLIND_EXP.json](PREREG_HUTTER_T0_BLIND_EXP.json):
- **Track A (`4`-Edge Monotonic Descent Chain):** `T0 (Baseline)` $\to$ `T1 (B=16 vs B=4 vs B=1)` $\to$ `T2 (+ Persistent Causal >1536 Distant Copy Pointer)` $\to$ `T3 (Head-to-Head Causal Mixer Arena: Predictable Ville E-Process vs. Online Logistic vs. Online EMA vs. Static Direct-RC on identical expert forecasts)`.
- **Track B (PPT Horizon Survival):** Paired `33.3M` Zero-S2 `PPT` vs. `Random Init` across all `5` quintiles (`0..100 MB`) measuring Q5 (`80–100 MB`) survival.
- **Track C (Radial-Shell `S1+S2` KL-vs-MSE Gate):** Paired `3.000 bpw` `flat 6-gon` vs. `0`-byte `8-gon matched shells` vs. `S2`-accounted `kmeans64` on real TXL `S1 + S2` bytes.
- **Track D (Byte-Alphabet `V=256` vs. `V=16384` BPE Accounting):** Matched raw-byte horizon comparison including full embedding/output/tokenizer `S2` delta.

## What We Cannot Say

- Zero conclusions or architecture winners are declared here; every edge in Tracks A–D is decided solely by bit-exact SHA-256-verified unseen byte measurements (`certifies_zero_unknowns: false`).
