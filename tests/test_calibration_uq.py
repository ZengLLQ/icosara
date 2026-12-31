"""Tests for bounded TRF+FIM calibration, Morris/Sobol global UQ, and 8-point invariant audit."""

from __future__ import annotations

from icosara.calibration_uq import (
    calibrate_packaging_kinetics_trf,
    run_eight_point_invariant_audit,
    run_global_sensitivity_uq,
)


def test_trf_fim_calibration_recovers_packaging_parameters() -> None:
    cal = calibrate_packaging_kinetics_trf(
        true_stall_pn=44.0,
        true_init_eff=0.78,
        true_mg_mm=2.0,
        noise_sigma=0.008,
        seed=9,
    )
    assert cal.converged is True
    assert cal.r_squared > 0.96
    assert cal.rmse < 0.03
    assert len(cal.estimates) == 3
    for est in cal.estimates:
        assert est.ci_low_95 < est.ci_high_95
        assert est.std_error > 0.0


def test_morris_and_sobol_global_sensitivity_bounds() -> None:
    uq = run_global_sensitivity_uq(n_sobol_base=16, n_morris_trajectories=6, seed=7)
    assert len(uq.sensitivities) == 6
    assert uq.total_model_evals > 120
    assert uq.output_p05 <= uq.output_mean <= uq.output_p95
    for entry in uq.sensitivities:
        assert 0.0 <= entry.sobol_s1 <= entry.sobol_st <= 1.0
        assert entry.morris_mu_star >= 0.0
        assert entry.morris_sigma >= 0.0
    # Sensitivities sorted descending by total-order Sobol index ST
    sts = [e.sobol_st for e in uq.sensitivities]
    assert sts == sorted(sts, reverse=True)


def test_eight_point_formal_system_invariant_audit_all_pass() -> None:
    audit = run_eight_point_invariant_audit(seed=42)
    assert audit.total_count == 8
    assert audit.passed_count == 8
    assert audit.all_passed is True
    for chk in audit.checks:
        assert chk.passed is True
