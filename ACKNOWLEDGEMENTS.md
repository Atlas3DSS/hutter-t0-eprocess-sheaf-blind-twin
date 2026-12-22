# Acknowledgements & Upstream Lineage

This repository resets our Hutter Prize lossless compression research to `t == 0` under `S=0` (assume nothing) and tests both polarities symmetrically via mutually blind opposite-polarity adversarial falsification before launching new experiments.

## Upstream Compression & Information-Theoretic Lineage

### Present Hutter Prize Builders (Thanked for Open Artifacts & Benchmarks)
- **Marcus Hutter (2006–present):** The Hutter Prize for Lossless Compression of Human Knowledge (`enwik9`, `1,000,000,000` bytes; current record `100,424,672` B).
- **Vladimir Ivanov (2026):** `fx2-cmix-T` (`100,424,672` B, current record: 6M 3:1 linear-attention hybrid Transformer + symmetric INT4 + AVX2 INT8 inside `fx2-cmix`, plus fixes for `alloc1`, `-mrecip=none`, and `MAP_FIXED`).
- **David Freelan (2026):** `cmix-obias` (`108,521,870` B: `+76%` CPU speed campaign, 256-cell byte-LSTM, `obias` PPMd output-prior, `bitlstm32` 23 KB terminal correction head).
- **Ibrahim Marcouch & Kaido Orav (2026):** `cmix-lex` (`109,671,639` B: `payload_lex` reversible PHDA9 metadata tail transform); **Kaido Orav & Byron Knoll (2024):** `fx-cmix` / `fx2-cmix` (`110,793,128` B) & `cmix`.
- **Artemiy Margaritov (2021):** `starlit` (`115,352,938` B: similarity article sorting).
- **Fabrice Bellard (2019–2024):** `nncp` & `ts_zip` (causal online Transformer-XL / RWKV lossless compression).
- **Matt Mahoney (2005–2024):** PAQ log-odds (`stretch`/`squash`) adaptive context mixing and the Large Text Compression Benchmark.

### Foundational Ancestors (1913–2009 — Derived Older Root Words)
- **Andrey Markov (1913)** (*Eugene Onegin* letter chains), **Claude Shannon (1948, 1951)** (*Prediction and Entropy of Printed English*), **J. L. Kelly Jr. (1956)** (log-optimal rate = log-loss compression).
- **Jorma Rissanen (1976, 1978, 1984)** (Generalized Kraft / arithmetic coding & Minimum Description Length two-part `S1+S2` penalty), **A. P. Dawid (1984)** (Prequential sequential forecasting), **R. E. Krichevsky & V. K. Trofimov (1981)** (minimax sequential `(h+1/2)/(n+1)` estimator).
- **Peter Elias (1963)**, **G. N. N. Martin (1979)** (range encoding), **Jarek Duda (2009)** (Asymmetric Numeral Systems `rANS`), **John Conway & Neil Sloane (1982, 1988)** ($A_2$ hexagonal / $E_8$ lattice quantization).
- **Jacob Ziv & Abraham Lempel (1977, 1978)**, **John Cleary, Ian Witten & William Teahan (1984, 1995 `PPM*`)**, **Frans Willems, Yuri Shtarkov & Tjalling Tjalkens (1995 `CTW`)**, **Charles Bloom (1996 `LZP`)**, **Craig Nevill-Manning & Ian Witten (1997 `SEQUITUR`)**, **Roland Kuhn & Renato De Mori (1990)** (local cache language models).
- **C. F. Gauss (1821) / R. L. Plackett (1950)** (Recursive Least Squares), **Bernard Widrow & Ted Hoff (1960)** (LMS / Delta rule), **Geoffrey Hinton & David Plaut (1987)** & **Jurgen Schmidhuber (1992)** (Fast-Weight memories), **Mark Herbster & Manfred Warmuth (1998)** (*Tracking the Best Expert* / Fixed-Share non-stationary log-loss mixing).
- **Abraham Peled & Bede Liu (1974)** (Distributed Arithmetic multiplier-free LUT inner products), **R. H. Dicke (1954)**, **Paul Erdos & Richard Rado (1960)** (Sunflower Lemma), **Leo Kadanoff (1966) & Kenneth Wilson (1971)** (Renormalization Group block-spin coarsening).

## Statistical & Geometric Primitives Audited Here
- **Jean Ville (1939)**, **Abraham Wald (1945)**, **Glenn Shafer (2021)**, & **Aaditya Ramdas, Peter Grunwald, Vladimir Vovk, Glenn Shafer (2023):** Safe Anytime-Valid Inference (SAVI), test martingales, e-processes, optional stopping/continuation, and arbitrary-dependence convex mixtures.
- **R. A. Fisher (1922)**, **C. R. Rao (1945)**, & **David Blackwell (1947):** Minimal sufficiency and Rao-Blackwell risk dominance.
- **Jacques Tits (1974)**, **Thomas Zaslavsky (1975)**, **Justin Curry (2014)**, & **Jakob Hansen & Robert Ghrist (2019):** Gallery-connected chamber complexes, hyperplane arrangements, and cellular sheaves.
- **Matthew Moskewicz et al. (2001):** Chaff CDCL 2-watched literals and conflict-driven nogood learning.
- **Richard S. Sutton (2019):** The Bitter Lesson (compute/budget-bounded general search).
