"""Tests for Svedberg parameterization, cylindrical Lamm PDE mass conservation, and c(s) NNLS."""

from __future__ import annotations

import math

import numpy as np

from icosara.auc_analytics import (
    default_aav_species_catalog,
    simulate_and_deconvolve_sv_auc,
    solve_lamm_pde,
    unmix_a260_a280,
)


def test_svedberg_species_ordering_matches_aav_biophysics() -> None:
    cat = default_aav_species_catalog(capsid_mass_kda=3717.0, full_genome_kb=4.5)
    assert 55.0 < cat["empty"].s_svedberg < 72.0
    assert 72.0 < cat["partial"].s_svedberg < 92.0
    assert 92.0 < cat["full"].s_svedberg < 112.0
    assert cat["aggregate"].s_svedberg > 125.0
    assert cat["empty"].s_svedberg < cat["partial"].s_svedberg < cat["full"].s_svedberg < cat["aggregate"].s_svedberg
    # Full capsids have much higher A260/A280 ratio than empty capsids
    ratio_e = cat["empty"].ext_260_m_inv_cm_inv / cat["empty"].ext_280_m_inv_cm_inv
    ratio_f = cat["full"].ext_260_m_inv_cm_inv / cat["full"].ext_280_m_inv_cm_inv
    assert 0.50 < ratio_e < 0.65
    assert 1.25 < ratio_f < 1.50


def test_lamm_pde_machine_precision_mass_conservation_and_positivity() -> None:
    sim = solve_lamm_pde(
        s_svedberg=102.0,
        d_cm2_s=1.65e-7,
        rpm=18000.0,
        t_end_s=4200.0,
        n_r=100,
        n_steps=80,
        n_scans=10,
        c0=1.0,
    )
    assert sim.max_relative_mass_drift < 1e-11
    assert float(np.min(sim.profiles)) >= 0.0
    # Sedimentation clears the meniscus and concentrates material toward cell bottom
    assert float(sim.profiles[-1, 0]) < 0.15
    assert float(sim.profiles[-1, -1]) > 1.5


def test_beer_lambert_a260_a280_exact_recovery() -> None:
    cat = default_aav_species_catalog()
    c_e_true, c_f_true = 3.0e-8, 7.0e-8
    a260 = c_e_true * cat["empty"].ext_260_m_inv_cm_inv + c_f_true * cat["full"].ext_260_m_inv_cm_inv
    a280 = c_e_true * cat["empty"].ext_280_m_inv_cm_inv + c_f_true * cat["full"].ext_280_m_inv_cm_inv
    full_frac, cf_nm, ce_nm = unmix_a260_a280(a260, a280, cat["empty"], cat["full"])
    assert math.isclose(full_frac, 0.70, abs_tol=1e-9)
    assert math.isclose(cf_nm, 70.0, rel_tol=1e-6)
    assert math.isclose(ce_nm, 30.0, rel_tol=1e-6)


def test_sv_auc_tikhonov_nnls_deconvolution_accuracy() -> None:
    res = simulate_and_deconvolve_sv_auc(
        empty_frac=0.28,
        partial_frac=0.10,
        full_frac=0.58,
        agg_frac=0.04,
        rpm=15000.0,
        noise_sigma=0.003,
        n_r=70,
        n_steps=70,
        n_scans=9,
        s_grid_points=40,
        seed=12,
    )
    assert res.mass_conservation_error < 1e-10
    assert float(np.min(res.c_of_s)) >= 0.0
    assert res.rmsd < 0.015
    assert abs(res.estimated_fractions["full"] - res.true_fractions["full"]) < 0.05
    assert abs(res.estimated_fractions["empty"] - res.true_fractions["empty"]) < 0.05


def test_lamm_pde_spatial_refinement_convergence() -> None:
    coarse = solve_lamm_pde(
        s_svedberg=95.0, d_cm2_s=1.65e-7, rpm=15000.0, t_end_s=2400.0, n_r=50, n_steps=40, n_scans=4
    )
    fine = solve_lamm_pde(
        s_svedberg=95.0, d_cm2_s=1.65e-7, rpm=15000.0, t_end_s=2400.0, n_r=100, n_steps=80, n_scans=4
    )
    # Interpolate coarse final scan onto fine grid (interior region) and verify close agreement
    interp_coarse = np.interp(fine.r_cm, coarse.r_cm, coarse.profiles[-1])
    interior = fine.r_cm <= 7.0
    l2_diff = float(np.sqrt(np.mean((interp_coarse[interior] - fine.profiles[-1, interior]) ** 2)))
    assert l2_diff < 0.04
    assert coarse.max_relative_mass_drift < 1e-11
    assert fine.max_relative_mass_drift < 1e-11
