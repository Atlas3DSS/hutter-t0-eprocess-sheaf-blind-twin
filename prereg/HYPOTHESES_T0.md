# Hypotheses Logged at `t == 0` (Strictly Pre-Run, Symmetric Both Polarities)

**Reset Rule:** At `t == 0`, we refuse to assume *either* that our last-best Hutter setup (`Stage3D2` + `W9-4`) scales smoothly below `115.49 MB` **or** that it is guaranteed to fail. We lock explicit, falsifiable hypotheses for **BOTH** worlds (`W+` and `W-`) before running the blind 2×2 opposite-polarity audit and before executing any new GPU experiment.

---

## Polarity A (`W+` — Extending the Current Trajectory With Our New Math)

- **`H-PLUS-1` (PPT + Direct-RC + `B=4` Scales at `33.3M` Zero-S2):** Removing the harmful XML peel (`P1 = -0.00775 bpb`) while transplanting unfrozen 0-byte PPT (`P2`) + C++20 Direct-RC (`P3`) + `B=4` onto the full `33.3M` (`V=16384`, `mem=1536`) Zero-S2 TXL strictly beats Stage 3D-2 Arm B (`21,094,538 B` / `1.68756 bpb` on `100 MB enwik8`, final-20MB `1.34681 bpb`).
  - *Kill Criterion:* Fails if `total_100mb_bytes >= 21,094,538 B` or if PPT warm-start gain decays to `< 0.01 bpb` by quintile 5 (proving PPT is only an early-horizon transient).
- **`H-PLUS-2` (Anytime E-Process Convex Mixing & Online LR/Match Gating):** Replacing static online LR (`1e-4`) and static Direct-RC mixing weights with **predictable Ville e-process (`ExactEProcessPopperStack`)** adaptive mixing (convex mixture across `TXL` + `Direct-RC` + `multi-order exact byte/token n-gram` + Fisher–Blackwell residual gate `I(Y;R|Z) > tau`) strictly improves `100 MB` `S1 bpb` with zero peeking instability and `< 4 KB` `S2` overhead.
  - *Kill Criterion:* Fails if online e-process gating matches or trails static logistic/EMA mixing on strictly unseen `enwik8` bytes (proving the extra switching logic adds zero conditional mutual information).
- **`H-PLUS-3` (`W10-1` `0`-Byte Radial-Shell QAT Shrinks `S2` Penalty):** Swapping Stage 3D-2 Arm A's flat `6-gon Weyl-A2` (`3.000 bpw`, `17.99 MB S2`, `qat_static = 1.0425 bpb`) to `W10-1`'s matched inner-core radial shell codebook (`8gon_matched_shells` / cross-modal `kmeans64`, `0` extra format bytes) reduces QAT quantization gap (`bf16 1.03424 -> qat 1.0425`) by `>= 30%` OR enables `2.5–2.0 bpw` compression with lower total `S1 + S2`.
  - *Kill Criterion:* Fails if lower 2D weight MSE (`-10% to -30%`) produces `< 0.002 bpb` downstream NLL improvement on `enwik8` (classic MSE-vs-KL mismatch!).

## Polarity B (`W-` — Treating Last-Best `W9-4B / Stage3D2` as the Greedy-Failed Mirror Twin)

- **`H-MINUS-1` (The `V=16384` Subword + `mem=1536` Ceiling):** Under `W-`, greedy subword BPE (`V=16384`) + short Transformer-XL cache (`mem=1536` tokens `~6 KB`) CANNOT reach `< 0.924 bpb` on `1 GB enwik9` because (a) BPE destroys sub-token byte/character regularities (XML tags, URLs, inflections, Wiki markup) that byte-level/PAQ/CMix/NNCP compressors exploit, and (b) `mem=1536` cannot see cross-article long-range Wikipedia templates and recurring entities across `1 GB`.
  - *1-Bit Test:* Compare matched compute/S2 byte-level or hybrid byte+long-range-LZ/PPM-style context mixer against `V=16384` flat-BPE TXL on identical unseen `enwik8` slices (`1 = byte/long-range hybrid dominates by >= 0.05 bpb`, `0 = V=16384 BPE holds`).
- **`H-MINUS-2` (PPT Warm-Start Transient Erasure):** Under `W-`, unfrozen 0-byte PPT helps only during the first `5–15 MB` of online training (`W9-4` was measured on `10 MB`!) and washes out completely by `100 MB–1 GB` as Adam overwrites the procedural initialization.
  - *1-Bit Test:* Measure per-quintile incremental delta `(PPT - RandomInit)` at `0–20 MB`, `20–40 MB`, `40–60 MB`, `60–80 MB`, `80–100 MB` (`1 = delta collapses <= 0.005 bpb by Q5`, `0 = gain persists`).
- **`H-MINUS-3` (Batch-Size Gradient Lag Wall `B=16 -> B=4 -> B=1`):** Under `W-`, parallel batching (`B=16` in Stage 3D-2; `B=8/B=4` in W9-4) splits the stream into independent parallel lanes that CANNOT cross-condition on each other's tokens within the batch (`B=16` loses `15/16` of contemporaneous online learning!), explaining why Stage 3D-2 online final-20MB stalled at `1.3468 bpb` vs. NNCP/CMix (`~0.80–1.05 bpb`).
  - *1-Bit Test:* Measure exact causal `S1 bpb` curve across `B = 16, 4, 1` at matched model size on strictly unseen `enwik8` (`1 = B=1 gains >= 0.08 bpb over B=16`, `0 = batch lag is minor`).
- **`H-MINUS-4` (Zero-S2 Online vs. Pretrained S2 Crossover):** Under `W-`, paying `18 MB` of static `S2` weights (`+0.144 bpb` deadweight on `1 GB enwik9`, `+1.44 bpb` on `100 MB enwik8`!) is strictly dominated at `1 GB` by a compact (`<= 2 MB S2`) online neural + rich statistical context mixer (multi-order PPM/match + byte-RNN/TXL/Mamba online SGD with `B=1`), where `S2` cost is `<= 0.016 bpb`.

## What We Cannot Say at `t == 0`

- Neither `W+` nor `W-` has been tested end-to-end on `1 GB enwik9` with our new E-Process / Radial-Shell / Sheaf primitives.
- All probabilities stay pinned at `50/50` (`S=0`) until the blind 2×2 audit completes and empirical 1-bit gates execute on strictly unseen bytes (`certifies_zero_unknowns: false`).
