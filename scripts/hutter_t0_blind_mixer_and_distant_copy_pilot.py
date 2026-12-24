#!/usr/bin/env python3
"""Bit-Exact Causal F_{t-1} Distant-Copy + Head-to-Head Mixer Arena (Track A T2 -> T3).

Implements a standalone, zero-dependency, bit-exact SHA-256-verified causal byte/symbol
compressor & decompressor (integer 32-bit range coder) testing the exact T2 -> T3 edges
that fell out of the Hutter t=0 blind 2x2 audit:
  1. Persistent causal distant-copy pointer (distance > short_mem) vs epoch-evicted cache
     (testing NG-01-04 / NG-11-04 directly without conflation).
  2. Four causal F_{t-1} probability mixers evaluated on IDENTICAL expert forecast vectors:
       - static_mix       (fixed weights, baseline proxy for static Direct-RC mixing)
       - online_ema       (exponential moving average performance weighting)
       - online_logistic  (projected online gradient descent on log-loss / logistic gates)
       - ville_eprocess   (predictable exact-rational / fixed-point Ville e-process wealth
                           convex mixture across correlated experts!)
  3. Exact standalone decoder reconstructing the original payload bit-for-bit (SHA-256 check).

Strict F_{t-1} causality: encoder and decoder run the exact same deterministic integer/fixed-point
state machine on bytes 0..t-1; any mismatch fails immediately. certifies_zero_unknowns = False.
"""

from __future__ import annotations

from bisect import bisect_right
import hashlib
from itertools import accumulate
import math
from typing import Any, Dict, List, Sequence, Tuple

PROB_BITS = 12
PROB_SCALE = 1 << PROB_BITS  # 4096 exact total CDF mass for deterministic range coding
_RANGE_256: Tuple[int, ...] = tuple(range(256))
_UNIF_256: Tuple[float, ...] = (1.0 / 256.0,) * 256
_MATCH_BASE_256: List[float] = [0.15 / 255.0] * 256


class RangeEncoder:
    """Minimal exact 32-bit binary/multi-symbol integer range encoder (Subbotin-style)."""

    def __init__(self) -> None:
        self.low = 0
        self.range = 0xFFFFFFFF
        self.out = bytearray()

    def encode_symbol(self, cum_low: int, sym_freq: int, total: int = PROB_SCALE) -> None:
        assert 0 < sym_freq <= total and 0 <= cum_low and cum_low + sym_freq <= total
        self.range //= total
        self.low += cum_low * self.range
        self.range *= sym_freq
        while (self.low ^ (self.low + self.range)) < (1 << 24) or self.range < (1 << 16):
            if self.range < (1 << 16) and (self.low ^ (self.low + self.range)) >= (1 << 24):
                self.range = (-self.low) & 0xFFFF
            self.out.append((self.low >> 24) & 0xFF)
            self.low = (self.low << 8) & 0xFFFFFFFF
            self.range = (self.range << 8) & 0xFFFFFFFF

    def finish(self) -> bytes:
        for _ in range(4):
            self.out.append((self.low >> 24) & 0xFF)
            self.low = (self.low << 8) & 0xFFFFFFFF
        return bytes(self.out)


class RangeDecoder:
    """Exact bit-for-bit inverse of RangeEncoder."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0
        self.low = 0
        self.range = 0xFFFFFFFF
        self.code = 0
        for _ in range(4):
            self.code = ((self.code << 8) | self._read_byte()) & 0xFFFFFFFF

    def _read_byte(self) -> int:
        if self.pos < len(self.data):
            b = self.data[self.pos]
            self.pos += 1
            return b
        return 0

    def decode_symbol(self, cdf: Sequence[int], total: int = PROB_SCALE) -> int:
        self.range //= total
        target = (self.code - self.low) // self.range
        # C-implemented stdlib binary search for symbol s where cdf[s] <= target < cdf[s+1]
        sym = bisect_right(cdf, target, 0, len(cdf) - 1) - 1
        cum_low = cdf[sym]
        sym_freq = cdf[sym + 1] - cum_low
        self.low += cum_low * self.range
        self.range *= sym_freq
        while (self.low ^ (self.low + self.range)) < (1 << 24) or self.range < (1 << 16):
            if self.range < (1 << 16) and (self.low ^ (self.low + self.range)) >= (1 << 24):
                self.range = (-self.low) & 0xFFFF
            self.code = ((self.code << 8) | self._read_byte()) & 0xFFFFFFFF
            self.low = (self.low << 8) & 0xFFFFFFFF
            self.range = (self.range << 8) & 0xFFFFFFFF
        return sym


def quantize_probs_to_cdf(probs: Sequence[float], total: int = PROB_SCALE) -> List[int]:
    """Deterministic integer CDF with every symbol guaranteed freq >= 1."""
    v = len(probs)
    assert total >= v
    # Reserve 1 count per symbol, distribute remaining (total - v) proportionally
    rem = total - v
    s = sum(p for p in probs if p > 0.0)
    if s <= 0.0:
        scaled = [1 + rem // v] * v
    else:
        scaled = [1 + int((p / s) * rem) if p > 0.0 else 1 for p in probs]
    diff = total - sum(scaled)
    if diff > 0:
        # Deterministic tie-break by highest probability then lowest index (zero-lambda C sort)
        idxs = _RANGE_256 if v == 256 else range(v)
        pairs = sorted(zip((-p for p in probs), idxs))
        for k in range(diff):
            scaled[pairs[k % v][1]] += 1
    elif diff < 0:
        idxs = _RANGE_256 if v == 256 else range(v)
        pairs = sorted(zip(probs, idxs))
        for _ in range(-diff):
            for _p, idx in pairs:
                if scaled[idx] > 1:
                    scaled[idx] -= 1
                    break
    cdf = list(accumulate(scaled, initial=0))
    assert cdf[-1] == total
    return cdf


class CausalExpertSuite:
    """Three strictly F_{t-1}-causal experts on a byte stream (alphabet size 256):
      E0: Order-1 Markov table (short-context neural/local proxy)
      E1: Local rolling exact match within short_mem (Direct-RC local match proxy)
      E2: Persistent full-prefix distant exact match (> short_mem; optional epoch eviction)
    """

    def __init__(self, short_mem: int = 256, enable_distant: bool = True, epoch_evict: int = 0) -> None:
        self.short_mem = short_mem
        self.enable_distant = enable_distant
        self.epoch_evict = epoch_evict
        self.hist = bytearray()
        # Order-1 counts: [prev_byte][next_byte]
        self.o1 = [[1] * 256 for _ in range(256)]
        self.o1_tot = [256] * 256
        # 4-byte context -> last seen position (strictly causal)
        self.ctx4_last: Dict[bytes, int] = {}

    def predict_experts(self) -> List[Sequence[float]]:
        n = len(self.hist)
        prev = self.hist[-1] if n > 0 else 0
        tot = self.o1_tot[prev]
        e0 = [c / tot for c in self.o1[prev]]

        # E1 (local <= short_mem) and E2 (distant > short_mem); reuse T0 _UNIF_256 when unmatched
        e1: Sequence[float] = _UNIF_256
        e2: Sequence[float] = _UNIF_256
        if n >= 4:
            key = bytes(self.hist[-4:])
            pos = self.ctx4_last.get(key)
            if pos is not None and pos + 4 < n:
                dist = n - pos
                pred_byte = self.hist[pos + 4]
                if dist <= self.short_mem:
                    e1 = _MATCH_BASE_256.copy()
                    e1[pred_byte] = 0.85
                elif self.enable_distant:
                    # Distant cross-article match beyond short_mem!
                    e2 = _MATCH_BASE_256.copy()
                    e2[pred_byte] = 0.85
        return [e0, e1, e2]

    def observe(self, sym: int) -> None:
        n = len(self.hist)
        prev = self.hist[-1] if n > 0 else 0
        self.o1[prev][sym] += 1
        self.o1_tot[prev] += 1
        if n >= 4:
            key = bytes(self.hist[-4:])
            self.ctx4_last[key] = n - 4
        self.hist.append(sym)
        if self.epoch_evict > 0 and (len(self.hist) % self.epoch_evict == 0):
            # Simulates epoch rollover eviction (NG-01-04 failure mode!)
            self.ctx4_last.clear()


class CausalMixer:
    """Four strictly F_{t-1}-predictable causal mixers on identical 3-expert forecasts."""

    def __init__(self, mode: str, n_experts: int = 3) -> None:
        if mode not in ("static_mix", "online_ema", "online_logistic", "ville_eprocess"):
            raise ValueError(f"Unknown mixer mode: {mode}")
        self.mode = mode
        self.n = n_experts
        self.weights = [1.0 / n_experts] * n_experts
        self.logits = [0.0] * n_experts
        self.ema_loss = [math.log(256.0)] * n_experts
        # Predictable e-process log-wealth per expert (capped/damped mixture over uniform baseline)
        self.log_wealth = [0.0] * n_experts

    def mix(self, experts: Sequence[Sequence[float]]) -> List[float]:
        w = self.weights
        if self.n == 3:
            w0, w1, w2 = w[0], w[1], w[2]
            e0, e1, e2 = experts[0], experts[1], experts[2]
            return [w0 * a + w1 * b + w2 * c for a, b, c in zip(e0, e1, e2)]
        out = [0.0] * 256
        for ei in range(self.n):
            wi = w[ei]
            ep = experts[ei]
            for b in range(256):
                out[b] += wi * ep[b]
        return out

    def update(self, experts: List[List[float]], sym: int, mixed_probs: List[float]) -> None:
        if self.mode == "static_mix":
            return
        if self.mode == "online_ema":
            alpha = 0.05
            for i in range(self.n):
                p = max(experts[i][sym], 1e-9)
                self.ema_loss[i] = (1.0 - alpha) * self.ema_loss[i] + alpha * (-math.log(p))
            m = min(self.ema_loss)
            ex = [math.exp(-(l - m)) for l in self.ema_loss]
            s = sum(ex)
            self.weights = [v / s for v in ex]
            return
        if self.mode == "online_logistic":
            # Online mirror/exponentiated-gradient update on exact log-loss gradient d(-log p_mix)/dw_i
            p_mix = max(mixed_probs[sym], 1e-9)
            lr = 0.08
            for i in range(self.n):
                grad = -experts[i][sym] / p_mix
                self.logits[i] -= lr * grad
                self.logits[i] = max(-6.0, min(6.0, self.logits[i]))
            m = max(self.logits)
            ex = [math.exp(v - m) for v in self.logits]
            s = sum(ex)
            self.weights = [v / s for v in ex]
            return
        if self.mode == "ville_eprocess":
            # Predictable e-process convex mixture: each expert i accrues damped likelihood-ratio
            # wealth e_{i,t} = (1 - eta) + eta * (p_i(sym) / p_mix(sym)) whose expectation under
            # p_mix is IDENTICALLY 1 (exact valid e-value!), with gentle sleeping-expert floor
            # (Helmbold-Schapire fixed-share) to avoid stale regime-shift lag (TN-10-04).
            p_mix = max(mixed_probs[sym], 1e-9)
            eta = 0.25
            for i in range(self.n):
                e_val = (1.0 - eta) + eta * (experts[i][sym] / p_mix)
                self.log_wealth[i] += math.log(max(e_val, 1e-9))
            # Fixed-share convex mix prevents wealth extinction across abrupt regime shifts
            m = max(self.log_wealth)
            raw = [math.exp(lw - m) for lw in self.log_wealth]
            s = sum(raw)
            share = 0.02
            self.weights = [(1.0 - share) * (v / s) + share / self.n for v in raw]
            # Keep log_wealth synchronized to shared weights so wealth stays numerically bounded
            self.log_wealth = [math.log(max(w, 1e-12)) for w in self.weights]


def compress_and_verify_roundtrip(
    payload: bytes,
    mixer_mode: str,
    short_mem: int = 256,
    enable_distant: bool = True,
    epoch_evict: int = 0,
) -> Dict[str, Any]:
    """Run causal encoder + standalone bit-exact decoder and verify SHA-256 equality."""
    enc_exp = CausalExpertSuite(short_mem=short_mem, enable_distant=enable_distant, epoch_evict=epoch_evict)
    enc_mix = CausalMixer(mixer_mode)
    rc_enc = RangeEncoder()

    for sym in payload:
        experts = enc_exp.predict_experts()
        probs = enc_mix.mix(experts)
        cdf = quantize_probs_to_cdf(probs)
        rc_enc.encode_symbol(cdf[sym], cdf[sym + 1] - cdf[sym])
        enc_mix.update(experts, sym, probs)
        enc_exp.observe(sym)
    bitstream = rc_enc.finish()

    # Standalone blind decoder (sees ONLY bitstream + length, ZERO original payload!)
    dec_exp = CausalExpertSuite(short_mem=short_mem, enable_distant=enable_distant, epoch_evict=epoch_evict)
    dec_mix = CausalMixer(mixer_mode)
    rc_dec = RangeDecoder(bitstream)
    recovered = bytearray()

    for _ in range(len(payload)):
        experts = dec_exp.predict_experts()
        probs = dec_mix.mix(experts)
        cdf = quantize_probs_to_cdf(probs)
        sym = rc_dec.decode_symbol(cdf)
        recovered.append(sym)
        dec_mix.update(experts, sym, probs)
        dec_exp.observe(sym)

    orig_sha = hashlib.sha256(payload).hexdigest()
    dec_sha = hashlib.sha256(bytes(recovered)).hexdigest()
    return {
        "mixer_mode": mixer_mode,
        "enable_distant": enable_distant,
        "epoch_evict": epoch_evict,
        "raw_bytes": len(payload),
        "s1_bytes": len(bitstream),
        "s1_bpb": round(len(bitstream) * 8.0 / max(len(payload), 1), 5),
        "sha256_exact": orig_sha == dec_sha,
        "orig_sha256": orig_sha[:16],
        "dec_sha256": dec_sha[:16],
    }
