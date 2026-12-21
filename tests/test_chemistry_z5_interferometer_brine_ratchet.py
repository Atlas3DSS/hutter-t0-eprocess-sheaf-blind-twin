#!/usr/bin/env python3
"""Unit tests for Z_5 Belnap 4-State Router, Ant/Flea/Brine-Pool Explorer, and Dicke Interferometer."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
import chemistry_z5_interferometer_brine_ratchet as Z5


class TestZ5InterferometerBrineRatchet(unittest.TestCase):
    def test_belnap_4state_z5_window_of_optimality(self) -> None:
        # 00: Fisher-Blackwell flat sufficient OR zero Sutton budget -> 0 edges
        self.assertEqual(Z5.select_z5_window_of_optimality(0.01, 0.01, 0.05, 20, 5), "00")
        self.assertEqual(Z5.select_z5_window_of_optimality(0.50, 0.50, 0.05, 2, 5), "00")
        self.assertEqual(len(Z5.z5_edges_for_belnap_state("00")), 0)
        # 10: Pentagon perimeter ONLY (5 edges)
        self.assertEqual(Z5.select_z5_window_of_optimality(0.40, 0.01, 0.05, 20, 5), "10")
        self.assertEqual(len(Z5.z5_edges_for_belnap_state("10")), 5)
        # 01: Pentagram star-chord ONLY (5 edges)
        self.assertEqual(Z5.select_z5_window_of_optimality(0.01, 0.40, 0.05, 20, 5), "01")
        self.assertEqual(len(Z5.z5_edges_for_belnap_state("01")), 5)
        # 11: BOTH Pentagon + Pentagram (K_5 = 10 edges) when Sutton budget suffices; drops to stronger when tight
        self.assertEqual(Z5.select_z5_window_of_optimality(0.40, 0.50, 0.05, 10, 5), "11")
        self.assertEqual(len(Z5.z5_edges_for_belnap_state("11")), 10)
        self.assertEqual(Z5.select_z5_window_of_optimality(0.40, 0.50, 0.05, 6, 5), "01")

    def test_ant_walk_flea_excision_and_brine_pool_ville_rescue(self) -> None:
        exp = Z5.AntFleaBrineExplorer(dont_bits_to_excise=4, do_bits_to_commit=4)
        # Dead sub-shape: 30-step shape where first 12 steps emit 0 -> Ant excised early into Brine Pool!
        dead_stream = [(f"OP_{i}", 0) for i in range(30)]
        r_dead = exp.walk_ant("ant_dead", epoch_t=1, lpq=(6, "P1", "Q1"), opcode_stream=dead_stream)
        self.assertEqual(r_dead["outcome"], "EXCISED_TO_BRINE_POOL")
        self.assertGreater(r_dead["saved_steps"], 10)
        self.assertEqual(len(exp.brine_pool), 1)

        # Hidden needle-cliff rescue via lossless Ville Optional Continuation on the quarantined Brine Pool ticket!
        ticket = exp.brine_pool[0]
        r_rescue = exp.reaudit_brine_ticket(ticket, extra_flea_bits=[1] * 25)
        self.assertEqual(r_rescue["status"], "RESCUED_FROM_BRINE")
        self.assertIn("ant_dead", exp.committed_ants)

        # Good sub-shape commits DO cleanly
        good_stream = [(f"OP_{i}", 1) for i in range(30)]
        r_good = exp.walk_ant("ant_good", epoch_t=1, lpq=(6, "P1", "Q1"), opcode_stream=good_stream)
        self.assertEqual(r_good["outcome"], "COMMITTED_DO")

    def test_telescoping_seed_spreader_dual_brine_and_seam_plank(self) -> None:
        # World: only coords 5 and 12 are true DO partial-truth peaks right next to nogoods (6, 13);
        # everything else is dead nogood -> proves asymmetric handshake collapse + exact SeamPlank casting!
        truth_coords = {5, 12}

        def probe_fn(coord: int, crank_t: int) -> list[int]:
            if coord in truth_coords:
                # Needs 2 cranks to cross do_bits=4 (M_pos >= 16): stays in Inverse Brine on crank 1 (!POP), crosses on crank 2
                return [1] * 4
            # Immediate DONT pop under damped predictable Kelly (M_neg >= 2^2 = 4)
            return [0] * 5

        def greedy_verify_fn(coord: int) -> bool:
            return coord in truth_coords

        cas = Z5.TelescopingSeedSpreaderCascade(
            ant_stride_multiplier=4,
            telescoping_mesh=(1, 3, 5, 12),
            dont_bits_to_pop=2,
            do_bits_to_handshake=4,
            inverse_brine_capacity=16,
            inverse_brine_max_ttl=6,
            enable_coprime_phase_shift=True,
        )

        # Crank 1 sprays {1, 3, 5, 12}: 1 & 3 pop DONT -> Brine Pool (0 handshakes!); 5 & 12 -> Inverse Brine (!POP)
        ev1 = cas.crank_ant_step(probe_fn, greedy_verify_fn)
        self.assertEqual(ev1["brine_added"], 2)
        self.assertEqual(ev1["inverse_brine_added"], 2)
        self.assertEqual(ev1["handshakes_paid"], 0)
        self.assertEqual(cas.greedy_handshakes_paid, 0)

        # Crank 2: 5 & 12 take 1 micro-step (+1 -> 6 & 13), POP nogoods -> cast SeamPlanks (5|6) & (12|13),
        # AND cross DO threshold -> pay ONLY 2 greedy handshakes total -> commit to verified_ledger!
        ev2 = cas.crank_ant_step(probe_fn, greedy_verify_fn)
        self.assertEqual(ev2["planks_cast"], 2)
        self.assertEqual(ev2["handshakes_paid"], 2)
        self.assertEqual(ev2["verified_committed"], 2)
        plank_pairs = {(p.partial_truth_coord, p.nogood_neighbor_coord) for p in cas.seam_planks}
        self.assertEqual(plank_pairs, {(5, 6), (12, 13)})
        self.assertEqual({t.coord for t in cas.verified_ledger}, {5, 12})

        # Crank 3..6 over pure dead terrain -> 0 additional greedy handshakes paid!
        for _ in range(4):
            cas.crank_ant_step(probe_fn, greedy_verify_fn)
        self.assertEqual(cas.greedy_handshakes_paid, 2)
        self.assertGreater(cas.greedy_handshakes_skipped_brine, 10)

    def test_truncated_sprt_inverse_brine_cap_and_brine_m43_rescue(self) -> None:
        # Pure flat noise (alternating [1, 0]) stays in middle band -> must obey capacity & TTL caps (no memory leak!)
        cas = Z5.TelescopingSeedSpreaderCascade(
            ant_stride_multiplier=4,
            telescoping_mesh=(1, 3, 5, 12),
            dont_bits_to_pop=2,
            do_bits_to_handshake=4,
            inverse_brine_capacity=4,
            inverse_brine_max_ttl=2,
            enable_coprime_phase_shift=False,
        )
        for _ in range(5):
            cas.crank_ant_step(lambda c, t: [1, 0], lambda c: False)
            self.assertLessEqual(len(cas.inverse_brine_pool), 4)
        # Hitting capacity automatically tapped the pool and precipitated the [1, 0] concentrated noise!
        self.assertGreater(cas.pool_taps_triggered, 0)
        self.assertGreater(len(cas.noise_precipitate) + len(cas.evicted_truncated_sprt), 0)
        self.assertEqual(cas.greedy_handshakes_paid, 0)

        # Hidden M43 cliff initially popped into Brine Pool -> rescued by background Ville Optional Continuation!
        cas2 = Z5.TelescopingSeedSpreaderCascade(dont_bits_to_pop=2, do_bits_to_handshake=4)
        cas2.crank_ant_step(lambda c, t: [0] * 5, lambda c: c == 3)
        self.assertEqual(cas2.greedy_handshakes_paid, 0)
        self.assertIn(3, {t.coord for t in cas2.brine_pool})
        res = cas2.reaudit_brine_pool(lambda c: [1] * 18 if c == 3 else [0], lambda c: c == 3)
        self.assertEqual(res["rescued_to_verified_ledger"], 1)
        self.assertEqual({t.coord for t in cas2.verified_ledger}, {3})

    def test_tap_pool_precipitates_concentrated_noise_and_keeps_solution(self) -> None:
        # Coords divisible by 2 -> 'NOISE_CLASS' (alternating [1, 0, 1, 0]: high flip rate, flat e-value ~ 1)
        # Odd coords -> 'PARTIAL_TRUTH_CLASS' ([1, 1, 0, 1]: coherent upward drift, still below do_bits=4)
        def class_key(coord: int) -> str:
            return "NOISE_CLASS" if (coord % 2 == 0) else "PARTIAL_TRUTH_CLASS"

        def probe_fn(coord: int, crank_t: int) -> list[int]:
            if coord % 2 == 0:
                return [1, 0, 1, 0]
            return [1, 1, 1]  # M_pos climbs cleanly > 5/4 without crossing 2^4=16 on crank 1

        cas = Z5.TelescopingSeedSpreaderCascade(
            ant_stride_multiplier=2,
            telescoping_mesh=(1, 2, 4, 6),  # 1 coherent odd + 3 concentrated-noise evens per crank
            dont_bits_to_pop=2,
            do_bits_to_handshake=6,
            inverse_brine_capacity=5,
            inverse_brine_max_ttl=10,
            enable_coprime_phase_shift=False,
        )
        # Crank 1 puts 4 tickets in solution (<= cap 5 -> no tap yet)
        ev1 = cas.crank_ant_step(probe_fn, lambda c: True, class_key_fn=class_key)
        self.assertEqual(cas.pool_taps_triggered, 0)
        self.assertNotIn("tap_report", ev1)

        # Crank 2 pushes Inverse Brine past cap 5 -> automatically TAPS the pool!
        ev2 = cas.crank_ant_step(probe_fn, lambda c: True, class_key_fn=class_key)
        self.assertEqual(cas.pool_taps_triggered, 1)
        self.assertIn("tap_report", ev2)
        self.assertIn("NOISE_CLASS", ev2["tap_report"]["precipitated_classes"])
        self.assertNotIn("PARTIAL_TRUTH_CLASS", ev2["tap_report"]["precipitated_classes"])
        # All concentrated-noise evens precipitated out; coherent partial truths remain in solution!
        remaining_classes = {t.class_id for t in cas.inverse_brine_pool}
        self.assertEqual(remaining_classes, {"PARTIAL_TRUTH_CLASS"})
        self.assertGreaterEqual(len(cas.noise_precipitate), 3)
        self.assertTrue(all(t.class_id == "NOISE_CLASS" for t in cas.noise_precipitate))


if __name__ == "__main__":
    unittest.main()
