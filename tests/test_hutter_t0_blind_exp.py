"""Bit-exact SHA-256 and causality tests for the Hutter t=0 blind mixer & distant-copy arena."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
import hutter_t0_blind_mixer_and_distant_copy_pilot as H


class TestHutterT0BlindPilot(unittest.TestCase):
    def _make_wiki_like_payload(self) -> bytes:
        # Structured Wikipedia-like payload with cross-article repeated templates > 256 bytes apart
        tpl = b"<page><title>Atlas_Entity</title><revision><contributor>WikiEditor</contributor><text>"
        filler_a = b"The early empirical political economy of broadcast media measured prosody and text. " * 6
        filler_b = b"Municipal bond yields react sharply to local newsroom staffing declines across counties. " * 6
        return (tpl + filler_a + b"</text></revision></page>" + tpl + filler_b + b"</text></revision></page>") * 3

    def test_all_four_causal_mixers_pass_bit_exact_sha256_roundtrip(self) -> None:
        payload = self._make_wiki_like_payload()
        results = {}
        for mode in ("static_mix", "online_ema", "online_logistic", "ville_eprocess"):
            r = H.compress_and_verify_roundtrip(payload, mode, short_mem=256, enable_distant=True, epoch_evict=0)
            self.assertTrue(r["sha256_exact"], f"SHA-256 mismatch for {mode}")
            results[mode] = r
        # Adaptive causal mixers (logistic / ville_eprocess) must strictly beat static_mix on structured repeats
        self.assertLess(results["ville_eprocess"]["s1_bytes"], results["static_mix"]["s1_bytes"])
        self.assertLess(results["online_logistic"]["s1_bytes"], results["static_mix"]["s1_bytes"])

    def test_distant_copy_pointer_beats_short_mem_and_epoch_eviction_nogood_ng0104(self) -> None:
        payload = self._make_wiki_like_payload()
        r_nodist = H.compress_and_verify_roundtrip(payload, "ville_eprocess", short_mem=256, enable_distant=False, epoch_evict=0)
        r_evict = H.compress_and_verify_roundtrip(payload, "ville_eprocess", short_mem=256, enable_distant=True, epoch_evict=600)
        r_persist = H.compress_and_verify_roundtrip(payload, "ville_eprocess", short_mem=256, enable_distant=True, epoch_evict=0)
        self.assertTrue(r_nodist["sha256_exact"] and r_evict["sha256_exact"] and r_persist["sha256_exact"])
        # Persistent distant >short_mem copy pointer strictly beats both no-distant AND epoch-evicted cache (proving NG-01-04!)
        self.assertLess(r_persist["s1_bytes"], r_nodist["s1_bytes"])
        self.assertLess(r_persist["s1_bytes"], r_evict["s1_bytes"])


if __name__ == "__main__":
    unittest.main()
