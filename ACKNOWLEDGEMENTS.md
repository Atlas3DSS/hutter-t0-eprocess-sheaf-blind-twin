# Acknowledgements & Upstream Lineage

This repository resets our Hutter Prize lossless compression research to `t == 0` under `S=0` (assume nothing) and tests both polarities symmetrically via mutually blind opposite-polarity adversarial falsification before launching new experiments.

## Upstream Compression & Information-Theoretic Lineage
- **Marcus Hutter (2006–present):** The Hutter Prize for Lossless Compression of Human Knowledge (`enwik9`, `1,000,000,000` bytes; current record `100,424,672` B).
- **Matt Mahoney (2005–2024):** PAQ / context-mixing lossless compression and the Large Text Compression Benchmark.
- **Fabrice Bellard (2019–2024):** NNCP (online causal Transformer-XL / LSTM lossless compression with zero external weights).
- **Byron Knoll:** `cmix` (deep context mixing + LSTM/PPM hybrid).
- **Jarek Duda (2009) & Range Coding (`Martin 1979`, `Subbotin`):** Exact finite-state / range arithmetic coding.
- **Zihang Dai et al. (2019):** Transformer-XL segment-level recurrence.

## Statistical & Geometric Primitives Audited Here
- **Jean Ville (1939)**, **Abraham Wald (1945)**, **Glenn Shafer (2021)**, & **Aaditya Ramdas, Peter Grunwald, Vladimir Vovk, Glenn Shafer (2023):** Safe Anytime-Valid Inference (SAVI), test martingales, e-processes, optional stopping/continuation, and arbitrary-dependence convex mixtures.
- **R. A. Fisher (1922)**, **C. R. Rao (1945)**, & **David Blackwell (1947):** Minimal sufficiency and Rao-Blackwell risk dominance.
- **Jacques Tits (1974)**, **Thomas Zaslavsky (1975)**, **Justin Curry (2014)**, & **Jakob Hansen & Robert Ghrist (2019):** Gallery-connected chamber complexes, hyperplane arrangements, and cellular sheaves.
- **Matthew Moskewicz et al. (2001):** Chaff CDCL 2-watched literals and conflict-driven nogood learning.
- **Richard S. Sutton (2019):** The Bitter Lesson (compute/budget-bounded general search).
