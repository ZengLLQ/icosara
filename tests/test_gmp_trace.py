"""Tests for ISA-88 batch state machine, PAT SVD-PCA SPC, 21 CFR Part 11 Merkle EBR, and stability."""

from __future__ import annotations

import pytest

from icosara.gmp_trace import (
    AuditRecord,
    ISA88BatchController,
    build_ebr_chain,
    compute_merkle_root,
    evaluate_cold_chain_stability,
    fit_pat_pca_model,
    run_gmp_batch_traceability,
    score_pat_batch,
    verify_ebr_chain,
)


def test_isa88_state_machine_enforces_valid_transitions() -> None:
    ctrl = ISA88BatchController(lot_id="LOT-TEST-01")
    with pytest.raises(RuntimeError):
        ctrl.execute_phase("01_Seed")
    with pytest.raises(ValueError):
        ctrl.transition("COMPLETE")  # cannot jump directly from IDLE to COMPLETE

    ctrl.transition("RUNNING", "START")
    ctrl.execute_phase("01_Seed")
    ctrl.transition("HOLDING", "ALARM")
    ctrl.transition("HELD", "PAUSED")
    ctrl.transition("RESTARTING", "QA_CLEAR")
    ctrl.transition("RUNNING", "RESUME")
    ctrl.transition("COMPLETE", "DONE")
    assert ctrl.state == "COMPLETE"


def test_ebr_sha256_hash_chain_and_merkle_tamper_detection() -> None:
    events = [
        ("01_Seed", "OP-1", "2026-12-31T01:00:00Z", {"titer": 1.0}),
        ("02_Transfect", "OP-1", "2026-12-31T02:00:00Z", {"ratio": "1:1.5:1.5"}),
        ("03_Polish", "QP-2", "2026-12-31T03:00:00Z", {"full_pct": 88.2}),
    ]
    chain = build_ebr_chain("LOT-001", events)
    assert verify_ebr_chain(chain) is True
    root1 = compute_merkle_root([r.record_hash for r in chain])
    assert len(root1) == 64

    # Tamper payload of record 2 -> verification MUST fail
    tampered = list(chain)
    tampered[1] = AuditRecord(
        sequence_id=tampered[1].sequence_id,
        lot_id=tampered[1].lot_id,
        phase=tampered[1].phase,
        operator_id=tampered[1].operator_id,
        timestamp_utc=tampered[1].timestamp_utc,
        payload={"ratio": "TAMPERED"},
        prev_hash=tampered[1].prev_hash,
        record_hash=tampered[1].record_hash,
    )
    assert verify_ebr_chain(tampered) is False


def test_pat_pca_spc_separates_nominal_from_faulted_batch() -> None:
    model = fit_pat_pca_model(n_golden_batches=50, n_components=3, seed=21)
    assert 0.5 < model.explained_variance_ratio <= 1.0
    nom = score_pat_batch(model, [7.15, 40.0, 37.0, 1.32, 1.15, 18.5, -28.0])
    bad = score_pat_batch(model, [7.15, 40.0, 37.0, 0.85, 3.80, 25.0, -9.0])
    assert nom.in_control is True
    assert bad.in_control is False
    assert bad.t2_score > nom.t2_score or bad.q_residual > nom.q_residual


def test_cold_chain_arrhenius_and_full_gmp_report() -> None:
    cryo = evaluate_cold_chain_stability(storage_temp_c=-80.0, storage_months=24.0, excursion_hours=0.0)
    warm = evaluate_cold_chain_stability(
        storage_temp_c=-20.0, storage_months=24.0, excursion_temp_c=25.0, excursion_hours=72.0
    )
    assert cryo.potency_retained_pct > 99.0
    assert cryo.cold_chain_pass is True
    assert warm.potency_retained_pct < cryo.potency_retained_pct

    rep = run_gmp_batch_traceability("LOT-AAV9-TEST")
    assert rep.chain_integrity_verified is True
    assert rep.tamper_detection_verified is True
    assert rep.pat_nominal.in_control is True
    assert rep.pat_faulted.in_control is False
    assert len(rep.dscsa_serial_samples) == 4
