#!/usr/bin/env python3
"""Z_5 Pentagon <-> Pentagram ({5} <-> {5/2}) Belnap 4-State Router +
Ant-Walk / Poppable E-Process Flea / Brine-Pool Quarantine Frontier Explorer +
Dicke-Switching Lock-In Interferometer Ratchet.

Implements the owner's unified geometric-statistical control law:
  1. Belnap 4-State Layer/Chart Coupling over Z_5 (Pentagon stride +1, Pentagram stride +2):
       - '00' (NEITHER): stay flat at anchor when Fisher-Blackwell I(Y;R|Z)==0 OR Sutton/Monkey wall.
       - '10' (PENTAGON ONLY): local adjacent perimeter edges (v_k, v_{(k+1) mod 5}).
       - '01' (PENTAGRAM ONLY): skip-2 star chords (v_k, v_{(k+2) mod 5}).
       - '11' (BOTH / K_5): full perimeter + star chord when inside the Sutton/Monkey window of optimality.
  2. Ant-Walk + Jump-Off Poppable E-Process Flea + Quarantine Brine Pool:
       - An Ant walks an op-coded polygon path; at each step a Flea jumps off and updates an
         exact-rational Ville e-process (ExactEProcessPopperStack).
       - If DONT pops (M_neg >= 2^k, Ville false-prune <= 2^-k), the Ant disappears immediately,
         cutting out its interior sub-shape (0 further frontier FLOPs) AND quarantining a lossless
         exact-rational ticket into the Brine Pool (NEVER permanently deleted!).
       - Background/idle or epoch-drift re-audits resume quarantined Brine Pool tickets via
         Ville Optional Continuation (M_new = M_old * e_new) — rescuing any M43 needle cliffs!
  3. Dicke Lock-In Interferometer Comparator across alternating polarity (+ / - / + / - / +)
     blind 2x2 MTD rounds:
       - Constructive Fringe (Phase-Locked Invariant): nogood/damage class surviving across
         BOTH Pentagon (+1) and Pentagram (+2) strides AND both +1 / -1 polarities.
       - Destructive Fringe (Framing Mirage): class appearing only in one polarity and canceling
         under polarity inversion.

Zero external dependencies (stdlib only). certifies_zero_unknowns = False.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import json
import pathlib
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import chemistry_eprocess_sheaf_poppers as ep


def z5_edges_for_belnap_state(belnap_state: str) -> List[Tuple[int, int]]:
    """Return exact Z_5 graph edges for Belnap 4-state coupling at a given (L, T, P, Q)."""
    pentagon = [(i, (i + 1) % 5) for i in range(5)]
    pentagram = [(i, (i + 2) % 5) for i in range(5)]
    if belnap_state == "00":
        return []
    if belnap_state == "10":
        return pentagon
    if belnap_state == "01":
        return pentagram
    if belnap_state == "11":
        return pentagon + pentagram
    raise ValueError(f"Invalid Belnap state: {belnap_state}")


def select_z5_window_of_optimality(
    cmi_local_bits: float,
    cmi_chord_bits: float,
    tau_fb: float,
    sutton_budget_remaining: int,
    monkey_horizon_remaining: int,
    cost_pentagon: int = 5,
    cost_pentagram: int = 5,
) -> str:
    """Choose Belnap 4-state coupling ('00', '10', '01', '11') inside Sutton/Monkey bounds.

    Neither hardcoded Pentagon nor hardcoded Pentagram: depends strictly on Fisher-Blackwell
    residual information AND remaining Sutton compute + Monkey depth budget at (L, T, P, Q).
    """
    if monkey_horizon_remaining <= 0 or sutton_budget_remaining < min(cost_pentagon, cost_pentagram):
        return "00"
    want_local = cmi_local_bits > tau_fb
    want_chord = cmi_chord_bits > tau_fb
    if want_local and want_chord:
        if sutton_budget_remaining >= (cost_pentagon + cost_pentagram):
            return "11"
        # Inside tight Sutton budget, pick the higher-information topology
        return "10" if cmi_local_bits >= cmi_chord_bits else "01"
    if want_local and sutton_budget_remaining >= cost_pentagon:
        return "10"
    if want_chord and sutton_budget_remaining >= cost_pentagram:
        return "01"
    return "00"


@dataclass
class BrinePoolTicket:
    """Lossless quarantine ticket for an excised Ant sub-shape (resumable via Ville continuation)."""

    ant_id: str
    epoch_t: int
    lpq: Tuple[int, str, str]
    opcode_path: Tuple[str, ...]
    pruned_at_step: int
    saved_frontier_steps: int
    eprocess_snapshot: Dict[str, Any]
    status: str = "QUARANTINED"


class AntFleaBrineExplorer:
    """Cheap frontier explorer: Ants walk op-coded shapes, Fleas jump off to pop DO/DONT,
    excised Ants drop lossless tickets into the Brine Pool for later Ville continuation."""

    def __init__(
        self,
        p0_null: Fraction = Fraction(1, 3),
        p1_alt: Fraction = Fraction(2, 3),
        dont_bits_to_excise: int = 4,
        do_bits_to_commit: int = 4,
    ) -> None:
        self.p0_null = p0_null
        self.p1_alt = p1_alt
        self.dont_bits = dont_bits_to_excise
        self.do_bits = do_bits_to_commit
        self.brine_pool: List[BrinePoolTicket] = []
        self.committed_ants: List[str] = []
        self.frontier_steps_executed: int = 0
        self.frontier_steps_saved: int = 0

    def walk_ant(
        self,
        ant_id: str,
        epoch_t: int,
        lpq: Tuple[int, str, str],
        opcode_stream: Sequence[Tuple[str, int]],
    ) -> Dict[str, Any]:
        """Walk an op-coded sequence [(opcode, flea_1bit_signal), ...].

        If the jump-off Flea pops DONT (M_neg >= 2^dont_bits), the Ant vanishes immediately,
        cutting out all remaining interior steps and quarantining a Brine Pool ticket.
        """
        stack = ep.ExactEProcessPopperStack(p0_null=self.p0_null, p1_alt=self.p1_alt)
        walked_ops: List[str] = []
        total_len = len(opcode_stream)

        for idx, (op, flea_bit) in enumerate(opcode_stream, start=1):
            walked_ops.append(op)
            self.frontier_steps_executed += 1
            stack.update(flea_bit)
            if stack.dont_popped(self.dont_bits):
                saved = total_len - idx
                self.frontier_steps_saved += saved
                ticket = BrinePoolTicket(
                    ant_id=ant_id,
                    epoch_t=epoch_t,
                    lpq=lpq,
                    opcode_path=tuple(walked_ops),
                    pruned_at_step=idx,
                    saved_frontier_steps=saved,
                    eprocess_snapshot=stack.snapshot(),
                )
                self.brine_pool.append(ticket)
                return {"ant_id": ant_id, "outcome": "EXCISED_TO_BRINE_POOL", "step": idx, "saved_steps": saved}
            if stack.do_popped(self.do_bits):
                self.committed_ants.append(ant_id)
                return {"ant_id": ant_id, "outcome": "COMMITTED_DO", "step": idx, "saved_steps": 0}

        return {"ant_id": ant_id, "outcome": "INCONCLUSIVE_OPEN", "step": total_len, "saved_steps": 0}

    def reaudit_brine_ticket(self, ticket: BrinePoolTicket, extra_flea_bits: Sequence[int]) -> Dict[str, Any]:
        """Resume a quarantined Brine Pool ticket via lossless Ville Optional Continuation.

        Rescues hidden M43 needle cliffs if later observations override early pruning!
        """
        stack = ep.ExactEProcessPopperStack.restore(ticket.eprocess_snapshot)
        for b in extra_flea_bits:
            stack.update(b)
            if stack.do_popped(self.do_bits):
                ticket.status = "RESCUED_FROM_BRINE"
                self.committed_ants.append(ticket.ant_id)
                return {"ant_id": ticket.ant_id, "status": ticket.status, "total_steps": stack.steps}
        ticket.status = "CONFIRMED_NOGOOD_IN_BRINE"
        return {"ant_id": ticket.ant_id, "status": ticket.status, "total_steps": stack.steps}


def analyze_dicke_interferometer_fringes(round_specs: Sequence[Tuple[str, int, str, pathlib.Path]]) -> Dict[str, Any]:
    """Compute Constructive (Phase-Locked) vs Destructive (Polarity-Canceling) Fringes
    across alternating-polarity (+1 / -1) Pentagon/Pentagram sealed blind 2x2 MTD rounds.

    Each entry in round_specs is (round_name, polarity_sign (+1 or -1), stride ('pentagon'|'pentagram'), matrix_json_path).
    Emits ONLY objective fringe counts & visibility — zero conclusions or winner picks.
    """
    damage_by_pol: Dict[str, Dict[int, int]] = {}
    damage_by_stride: Dict[str, Dict[str, int]] = {}
    rounds_summary: List[Dict[str, Any]] = []
    total_ng, total_tn, total_ob = 0, 0, 0

    for rname, pol, stride, mpath in round_specs:
        mat = json.loads(mpath.read_text(encoding="utf-8"))
        assert mat.get("zero_conclusions_verified") is True or mat.get("conclusions") == []
        tots = mat["totals"]
        total_ng += tots["nogoods_total"]
        total_tn += tots["irresolvable_tensions_total"]
        total_ob += tots["missing_1bit_observables_total"]
        shared = mat.get("cross_cell_shared_damage_classes", {})
        for cls_name, ng_ids in shared.items():
            cnt = len(ng_ids)
            damage_by_pol.setdefault(cls_name, {+1: 0, -1: 0})[pol] += cnt
            damage_by_stride.setdefault(cls_name, {"pentagon": 0, "pentagram": 0})[stride] += cnt
        rounds_summary.append(
            {
                "round": rname,
                "polarity": pol,
                "stride": stride,
                "matrix_sha256": mat.get("freeze_manifest_sha256", "")[:16],
                "nogoods": tots["nogoods_total"],
                "tensions": tots["irresolvable_tensions_total"],
                "observables": tots["missing_1bit_observables_total"],
            }
        )

    fringes: Dict[str, Any] = {}
    for cls_name in sorted(damage_by_pol.keys()):
        p_pos = damage_by_pol[cls_name][+1]
        p_neg = damage_by_pol[cls_name][-1]
        s_pent = damage_by_stride[cls_name]["pentagon"]
        s_star = damage_by_stride[cls_name]["pentagram"]
        tot = p_pos + p_neg
        # Dicke phase-lock score: 1.0 = balanced across both polarities & both strides; 0.0 = single-polarity mirage
        pol_balance = (2.0 * min(p_pos, p_neg)) / max(tot, 1)
        stride_balance = (2.0 * min(s_pent, s_star)) / max(s_pent + s_star, 1)
        phase_locked = (p_pos > 0 and p_neg > 0 and s_pent > 0 and s_star > 0)
        fringes[cls_name] = {
            "total_nogoods": tot,
            "polarity_plus_count": p_pos,
            "polarity_minus_count": p_neg,
            "pentagon_perimeter_count": s_pent,
            "pentagram_chord_count": s_star,
            "polarity_balance": round(pol_balance, 4),
            "stride_balance": round(stride_balance, 4),
            "fringe_type": "CONSTRUCTIVE_PHASE_LOCKED" if phase_locked else "DESTRUCTIVE_POLARITY_OR_STRIDE_BIAS",
        }

    return {
        "n_rounds": len(rounds_summary),
        "totals": {"nogoods": total_ng, "tensions": total_tn, "missing_1bit_observables": total_ob},
        "rounds": rounds_summary,
        "damage_class_fringes": fringes,
        "conclusions": [],
        "certifies_zero_unknowns": False,
    }


@dataclass
class FleaTicket:
    """Lossless exact-rational state for a sprayed Flea across Dual Brine / Inverse-Brine pools."""

    ticket_id: str
    coord: int
    crank_born: int
    age_cranks: int
    eprocess_snapshot: Dict[str, Any]
    pool: str  # "INVERSE_BRINE" | "BRINE_POOL" | "VERIFIED_LEDGER" | "NOISE_PRECIPITATE" | "EVICTED_TRUNCATED_SPRT"
    class_id: str = "default"
    seam_planks_cast: int = 0
    obs_flips: int = 0
    obs_total: int = 0
    last_bit: Optional[int] = None


@dataclass
class SeamPlank:
    """Local flat-map tangent bridge cast when a surviving !POP Flea takes 1 micro-step and POPs a nogood."""

    plank_id: str
    crank_t: int
    partial_truth_coord: int
    nogood_neighbor_coord: int
    micro_step_dir: int
    source_ticket_id: str


class TelescopingSeedSpreaderCascade:
    """Two-Stage Asymmetric Verification Cascade over a Dilated Telescoping Mesh + Dual Brine Pools.

    Implements the owner's broadcast seed-spreader / truncated two-sided SPRT control law:
      - At each crank, the Ant advances by `ant_stride_multiplier` coarse units (plus an optional
        coprime Z_5 phase shift to sweep inter-node M43 gaps across successive cranks) and sprays
        ultra-cheap Fleas at dilated telescoping offsets (default `(1, 3, 5, 12)`).
      - Immediate `POP` (`DONT`, M_neg >= 2^dont_bits): drops straight into the `M03` Brine Pool
        with ZERO Plank cast and ZERO expensive greedy-verifier handshake on the hot path.
      - Surviving `!POP` (`00` Partial Truth): parks cheaply in the **Inverse Brine Pool**
        (deferred nursery bounded by `inverse_brine_capacity` and `inverse_brine_max_ttl` —
        Truncated SPRT, Anderson 1960) with ZERO premature greedy handshake.
      - Next-Step Nogood Hunt: on the following crank, each Inverse-Brine survivor takes 1 micro-step
        (`+1` Flea unit) explicitly hunting for a nogood (`POP`). If that micro-step POPs a nogood,
        it casts out a `SeamPlank` marking the exact Ridge/Hole boundary and sends the killed side
        into the Brine Pool.
      - Only candidates crossing `do_bits_to_handshake` (`DO`, M_pos >= 2^do_bits) ever pay the
        expensive greedy-verifier handshake to enter `verified_ledger`.
      - Background `reaudit_brine_pool` resumes quarantined Brine Pool tickets via lossless Ville
        Optional Continuation, rescuing any hidden M43 needle cliffs.
    """

    def __init__(
        self,
        ant_stride_multiplier: int = 4,
        telescoping_mesh: Tuple[int, ...] = (1, 3, 5, 12),
        p0_null: Fraction = Fraction(1, 3),
        p1_alt: Fraction = Fraction(2, 3),
        dont_bits_to_pop: int = 2,
        do_bits_to_handshake: int = 4,
        inverse_brine_capacity: int = 64,
        inverse_brine_max_ttl: int = 8,
        enable_coprime_phase_shift: bool = True,
    ) -> None:
        if ant_stride_multiplier <= 0 or not telescoping_mesh:
            raise ValueError("ant_stride_multiplier must be > 0 and telescoping_mesh non-empty")
        if inverse_brine_capacity <= 0 or inverse_brine_max_ttl <= 0:
            raise ValueError("Truncated SPRT bounds (capacity, max_ttl) must be > 0")
        self.ant_stride_multiplier = ant_stride_multiplier
        self.telescoping_mesh = tuple(telescoping_mesh)
        self.p0_null = p0_null
        self.p1_alt = p1_alt
        self.dont_bits_to_pop = dont_bits_to_pop
        self.do_bits_to_handshake = do_bits_to_handshake
        self.inverse_brine_capacity = inverse_brine_capacity
        self.inverse_brine_max_ttl = inverse_brine_max_ttl
        self.enable_coprime_phase_shift = enable_coprime_phase_shift

        self.crank_t: int = 0
        self.ant_pos: int = 0
        self._ticket_seq: int = 0
        self._plank_seq: int = 0

        self.brine_pool: List[FleaTicket] = []
        self.inverse_brine_pool: List[FleaTicket] = []
        self.seam_planks: List[SeamPlank] = []
        self.verified_ledger: List[FleaTicket] = []
        self.noise_precipitate: List[FleaTicket] = []
        self.evicted_truncated_sprt: List[FleaTicket] = []
        self._seen_coords: set[int] = set()

        # Accounting telemetry (proves handshake reduction, tap drainage & bounded memory honestly)
        self.flea_probes_sprayed: int = 0
        self.next_step_nogood_probes: int = 0
        self.greedy_handshakes_paid: int = 0
        self.greedy_handshakes_skipped_brine: int = 0
        self.greedy_handshakes_deferred_inverse_brine: int = 0
        self.pool_taps_triggered: int = 0
        self.wall_throws_executed: int = 0

    def _next_ticket_id(self) -> str:
        self._ticket_seq += 1
        return f"flea_{self._ticket_seq:05d}"

    def _next_plank_id(self) -> str:
        self._plank_seq += 1
        return f"plank_{self._plank_seq:05d}"

    def _run_cheap_flea_probe(
        self,
        stack: ep.ExactEProcessPopperStack,
        coord: int,
        probe_fn: Callable[[int, int], Sequence[int]],
        ticket: Optional[FleaTicket] = None,
    ) -> Tuple[int, int, Optional[int]]:
        bits = probe_fn(coord, self.crank_t)
        flips = ticket.obs_flips if ticket is not None else 0
        total = ticket.obs_total if ticket is not None else 0
        last_bit = ticket.last_bit if ticket is not None else None
        for b in bits:
            bi = int(b)
            stack.update(bi)
            if last_bit is not None and bi != last_bit:
                flips += 1
            last_bit = bi
            total += 1
        if ticket is not None:
            ticket.obs_flips = flips
            ticket.obs_total = total
            ticket.last_bit = last_bit
        return flips, total, last_bit

    def tap_pool_remove_concentrated_noise(
        self,
        min_class_size: int = 2,
        noise_evalue_ceiling: Fraction = Fraction(5, 4),
        min_flip_rate: Fraction = Fraction(1, 2),
        wall_throw_probe_fn: Optional[Callable[[int, int], Sequence[int]]] = None,
    ) -> Dict[str, Any]:
        """Tap the Inverse Brine Pool (triggered at Sutton/Monkey capacity wall or on demand).

        1. Aggregates tickets by `class_id` and computes the exact-rational arbitrary-dependence
           convex-mixed class e-value M_bar_C = (1/|C|) * sum(M_pos) (Vovk & Wang 2021) plus
           class-level step-to-step flip rate (quadratic variation proxy).
        2. Any class with flat class e-value (M_bar_C <= noise_evalue_ceiling) AND high flip rate
           (>= min_flip_rate) is genuine concentrated noise -> precipitates out in bulk into
           `noise_precipitate`, freeing pool headroom in one shot!
        3. Coherent partial-truth classes remain in solution inside `inverse_brine_pool`.
        4. If still over capacity after draining concentrated noise ("rest -> throw it at wall"),
           optional `wall_throw_probe_fn` hits remaining lowest-margin tickets with one cheap
           perturbation probe: whatever pops DONT precipitates, whatever stays in solution stays
           (up to hard Truncated-SPRT capacity cap).
        """
        self.pool_taps_triggered += 1
        by_class: Dict[str, List[FleaTicket]] = {}
        for t in self.inverse_brine_pool:
            by_class.setdefault(t.class_id, []).append(t)

        precipitated_classes: List[str] = []
        precipitated_count = 0
        kept_in_solution: List[FleaTicket] = []

        for cid, members in by_class.items():
            if len(members) >= min_class_size:
                weights = [Fraction(1, len(members))] * len(members)
                m_pos_vals = [Fraction(m.eprocess_snapshot["m_pos"]) for m in members]
                m_neg_vals = [Fraction(m.eprocess_snapshot["m_neg"]) for m in members]
                class_m_pos = ep.convex_mix_evalues(weights, m_pos_vals)
                class_m_neg = ep.convex_mix_evalues(weights, m_neg_vals)
                total_transitions = sum(max(m.obs_total - 1, 0) for m in members)
                total_flips = sum(m.obs_flips for m in members)
                flip_rate = Fraction(total_flips, total_transitions) if total_transitions > 0 else Fraction(0, 1)
                if max(class_m_pos, class_m_neg) <= noise_evalue_ceiling and flip_rate >= min_flip_rate:
                    precipitated_classes.append(cid)
                    for m in members:
                        m.pool = "NOISE_PRECIPITATE"
                        self.noise_precipitate.append(m)
                        precipitated_count += 1
                    continue
            kept_in_solution.extend(members)

        self.inverse_brine_pool = kept_in_solution

        # Optional "throw the rest at the wall" perturbation if still above capacity
        wall_dropped = 0
        if len(self.inverse_brine_pool) > self.inverse_brine_capacity and wall_throw_probe_fn is not None:
            survivors: List[FleaTicket] = []
            for t in self.inverse_brine_pool:
                self.wall_throws_executed += 1
                st = ep.ExactEProcessPopperStack.restore(t.eprocess_snapshot)
                self._run_cheap_flea_probe(st, t.coord, wall_throw_probe_fn, ticket=t)
                t.eprocess_snapshot = st.snapshot()
                if st.dont_popped(self.dont_bits_to_pop):
                    t.pool = "NOISE_PRECIPITATE"
                    self.noise_precipitate.append(t)
                    wall_dropped += 1
                else:
                    survivors.append(t)
            self.inverse_brine_pool = survivors

        return {
            "tap_number": self.pool_taps_triggered,
            "precipitated_classes": precipitated_classes,
            "precipitated_count": precipitated_count,
            "wall_throw_dropped": wall_dropped,
            "kept_in_solution": len(self.inverse_brine_pool),
        }

    def _enforce_inverse_brine_cap(
        self,
        wall_throw_probe_fn: Optional[Callable[[int, int], Sequence[int]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Truncated SPRT (Anderson 1960) Sutton/Monkey cap: hitting the limit first TAPS the pool
        to bulk-precipitate concentrated noise classes, then enforces hard capacity if still full."""
        tap_report: Optional[Dict[str, Any]] = None
        if len(self.inverse_brine_pool) > self.inverse_brine_capacity:
            tap_report = self.tap_pool_remove_concentrated_noise(wall_throw_probe_fn=wall_throw_probe_fn)
        while len(self.inverse_brine_pool) > self.inverse_brine_capacity:
            # Lowest distance from neutral wealth M_pos=1, tie-broken by oldest crank_born
            def _info_score(t: FleaTicket) -> Tuple[float, int]:
                snap = t.eprocess_snapshot
                m_pos = float(Fraction(snap["m_pos"]))
                m_neg = float(Fraction(snap["m_neg"]))
                return (max(m_pos, m_neg), -t.age_cranks)

            victim = min(self.inverse_brine_pool, key=_info_score)
            self.inverse_brine_pool.remove(victim)
            victim.pool = "EVICTED_TRUNCATED_SPRT"
            self.evicted_truncated_sprt.append(victim)
        return tap_report

    def crank_ant_step(
        self,
        probe_fn: Callable[[int, int], Sequence[int]],
        greedy_verify_fn: Callable[[int], bool],
        class_key_fn: Optional[Callable[[int], str]] = None,
        wall_throw_probe_fn: Optional[Callable[[int, int], Sequence[int]]] = None,
    ) -> Dict[str, Any]:
        """Advance Ant 1 coarse unit, run Step+1 nogood hunt on Inverse Brine survivors, then spray Fleas.

        `probe_fn(coord, crank_t)` returns a short sequence of cheap 1-bit Flea observations (in fuzz).
        `greedy_verify_fn(coord)` is the expensive greedy verifier called ONLY on DO crossings.
        """
        self.crank_t += 1
        step_events: Dict[str, Any] = {
            "crank_t": self.crank_t,
            "planks_cast": 0,
            "brine_added": 0,
            "inverse_brine_added": 0,
            "handshakes_paid": 0,
            "verified_committed": 0,
            "evicted_ttl": 0,
        }

        # Phase A: Existing Inverse-Brine (!POP partial truth) survivors take 1 micro-step hunting for nogoods
        next_inverse: List[FleaTicket] = []
        for ticket in self.inverse_brine_pool:
            ticket.age_cranks += 1
            # 1) Take 1 Flea micro-step (+1) specifically hunting for an adjacent nogood (POP -> cast SeamPlank!)
            neighbor_coord = ticket.coord + 1
            neighbor_stack = ep.ExactEProcessPopperStack(p0_null=self.p0_null, p1_alt=self.p1_alt)
            self.next_step_nogood_probes += 1
            self._run_cheap_flea_probe(neighbor_stack, neighbor_coord, probe_fn)
            if neighbor_stack.dont_popped(self.dont_bits_to_pop):
                plank = SeamPlank(
                    plank_id=self._next_plank_id(),
                    crank_t=self.crank_t,
                    partial_truth_coord=ticket.coord,
                    nogood_neighbor_coord=neighbor_coord,
                    micro_step_dir=+1,
                    source_ticket_id=ticket.ticket_id,
                )
                self.seam_planks.append(plank)
                ticket.seam_planks_cast += 1
                step_events["planks_cast"] += 1
                # Drop the killed neighbor into M03 Brine Pool with 0 greedy handshake
                if neighbor_coord not in self._seen_coords:
                    self._seen_coords.add(neighbor_coord)
                    self.brine_pool.append(
                        FleaTicket(
                            ticket_id=self._next_ticket_id(),
                            coord=neighbor_coord,
                            crank_born=self.crank_t,
                            age_cranks=0,
                            eprocess_snapshot=neighbor_stack.snapshot(),
                            pool="BRINE_POOL",
                        )
                    )
                    self.greedy_handshakes_skipped_brine += 1
                    step_events["brine_added"] += 1

            # 2) Continue accumulating cheap evidence on the partial-truth anchor itself
            anchor_stack = ep.ExactEProcessPopperStack.restore(ticket.eprocess_snapshot)
            self._run_cheap_flea_probe(anchor_stack, ticket.coord, probe_fn, ticket=ticket)
            ticket.eprocess_snapshot = anchor_stack.snapshot()

            if anchor_stack.dont_popped(self.dont_bits_to_pop):
                ticket.pool = "BRINE_POOL"
                self.brine_pool.append(ticket)
                self.greedy_handshakes_skipped_brine += 1
                step_events["brine_added"] += 1
            elif anchor_stack.do_popped(self.do_bits_to_handshake):
                # ONLY NOW pay the expensive greedy-verifier handshake!
                self.greedy_handshakes_paid += 1
                step_events["handshakes_paid"] += 1
                if greedy_verify_fn(ticket.coord):
                    ticket.pool = "VERIFIED_LEDGER"
                    self.verified_ledger.append(ticket)
                    step_events["verified_committed"] += 1
                else:
                    ticket.pool = "BRINE_POOL"
                    self.brine_pool.append(ticket)
                    step_events["brine_added"] += 1
            elif ticket.age_cranks >= self.inverse_brine_max_ttl:
                ticket.pool = "EVICTED_TRUNCATED_SPRT"
                self.evicted_truncated_sprt.append(ticket)
                step_events["evicted_ttl"] += 1
            else:
                next_inverse.append(ticket)

        self.inverse_brine_pool = next_inverse

        # Phase B: Ant advances 1 coarse step & cranks telescoping seed-spreader mesh {1, 3, 5, 12}
        phase_shift = ((self.crank_t - 1) * 2) % 5 if self.enable_coprime_phase_shift else 0
        base = self.ant_pos + phase_shift
        for offset in self.telescoping_mesh:
            coord = base + offset
            if coord in self._seen_coords:
                continue
            self._seen_coords.add(coord)
            self.flea_probes_sprayed += 1
            stack = ep.ExactEProcessPopperStack(p0_null=self.p0_null, p1_alt=self.p1_alt)
            flips, total, last_bit = self._run_cheap_flea_probe(stack, coord, probe_fn)
            tid = self._next_ticket_id()
            cid = class_key_fn(coord) if class_key_fn is not None else "default"

            if stack.dont_popped(self.dont_bits_to_pop):
                # Immediate POP (DONT) -> Brine Pool, ZERO Plank cast, ZERO greedy handshake!
                self.brine_pool.append(
                    FleaTicket(
                        ticket_id=tid,
                        coord=coord,
                        crank_born=self.crank_t,
                        age_cranks=0,
                        eprocess_snapshot=stack.snapshot(),
                        pool="BRINE_POOL",
                        class_id=cid,
                        obs_flips=flips,
                        obs_total=total,
                        last_bit=last_bit,
                    )
                )
                self.greedy_handshakes_skipped_brine += 1
                step_events["brine_added"] += 1
            elif stack.do_popped(self.do_bits_to_handshake):
                self.greedy_handshakes_paid += 1
                step_events["handshakes_paid"] += 1
                if greedy_verify_fn(coord):
                    self.verified_ledger.append(
                        FleaTicket(
                            ticket_id=tid,
                            coord=coord,
                            crank_born=self.crank_t,
                            age_cranks=0,
                            eprocess_snapshot=stack.snapshot(),
                            pool="VERIFIED_LEDGER",
                            class_id=cid,
                            obs_flips=flips,
                            obs_total=total,
                            last_bit=last_bit,
                        )
                    )
                    step_events["verified_committed"] += 1
                else:
                    self.brine_pool.append(
                        FleaTicket(
                            ticket_id=tid,
                            coord=coord,
                            crank_born=self.crank_t,
                            age_cranks=0,
                            eprocess_snapshot=stack.snapshot(),
                            pool="BRINE_POOL",
                            class_id=cid,
                            obs_flips=flips,
                            obs_total=total,
                            last_bit=last_bit,
                        )
                    )
                    step_events["brine_added"] += 1
            else:
                # !POP -> Park cheaply in Inverse Brine Pool (partial truth — check & hunt nogood next crank!)
                self.inverse_brine_pool.append(
                    FleaTicket(
                        ticket_id=tid,
                        coord=coord,
                        crank_born=self.crank_t,
                        age_cranks=0,
                        eprocess_snapshot=stack.snapshot(),
                        pool="INVERSE_BRINE",
                        class_id=cid,
                        obs_flips=flips,
                        obs_total=total,
                        last_bit=last_bit,
                    )
                )
                self.greedy_handshakes_deferred_inverse_brine += 1
                step_events["inverse_brine_added"] += 1

        tap_report = self._enforce_inverse_brine_cap(wall_throw_probe_fn=wall_throw_probe_fn)
        if tap_report is not None:
            step_events["tap_report"] = tap_report
        self.ant_pos += self.ant_stride_multiplier
        return step_events

    def reaudit_brine_pool(
        self,
        extra_probe_fn: Callable[[int], Sequence[int]],
        greedy_verify_fn: Callable[[int], bool],
        max_tickets: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Background Ville Optional Continuation pass over Brine Pool tickets to rescue M43 needle cliffs."""
        checked = 0
        rescued = 0
        remaining: List[FleaTicket] = []
        for ticket in self.brine_pool:
            if max_tickets is not None and checked >= max_tickets:
                remaining.append(ticket)
                continue
            checked += 1
            stack = ep.ExactEProcessPopperStack.restore(ticket.eprocess_snapshot)
            for b in extra_probe_fn(ticket.coord):
                stack.update(int(b))
            ticket.eprocess_snapshot = stack.snapshot()
            if stack.do_popped(self.do_bits_to_handshake):
                self.greedy_handshakes_paid += 1
                if greedy_verify_fn(ticket.coord):
                    ticket.pool = "VERIFIED_LEDGER"
                    self.verified_ledger.append(ticket)
                    rescued += 1
                    continue
            remaining.append(ticket)
        self.brine_pool = remaining
        return {"checked": checked, "rescued_to_verified_ledger": rescued, "remaining_brine": len(self.brine_pool)}

    def summary(self) -> Dict[str, Any]:
        return {
            "cranks_executed": self.crank_t,
            "ant_pos": self.ant_pos,
            "telescoping_mesh": list(self.telescoping_mesh),
            "flea_probes_sprayed": self.flea_probes_sprayed,
            "next_step_nogood_probes": self.next_step_nogood_probes,
            "seam_planks_cast": len(self.seam_planks),
            "brine_pool_count": len(self.brine_pool),
            "inverse_brine_pool_count": len(self.inverse_brine_pool),
            "verified_ledger_count": len(self.verified_ledger),
            "noise_precipitate_count": len(self.noise_precipitate),
            "evicted_truncated_sprt_count": len(self.evicted_truncated_sprt),
            "pool_taps_triggered": self.pool_taps_triggered,
            "wall_throws_executed": self.wall_throws_executed,
            "greedy_handshakes_paid": self.greedy_handshakes_paid,
            "greedy_handshakes_skipped_brine": self.greedy_handshakes_skipped_brine,
            "greedy_handshakes_deferred_inverse_brine": self.greedy_handshakes_deferred_inverse_brine,
            "certifies_zero_unknowns": False,
        }
