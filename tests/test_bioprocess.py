"""Tests for HEK293 triple-transfection bioreactor and SMA AEX empty/full polishing PDE."""

from __future__ import annotations

import numpy as np

from icosara.bioprocess import (
    run_bioprocess_campaign,
    simulate_sma_aex_chromatography,
    simulate_triple_transfection_bioreactor,
)


def test_bioreactor_stoichiometry_and_benzonase_hcdna_digestion() -> None:
    opt = simulate_triple_transfection_bioreactor("AAV9", plasmid_ratio=(1.0, 1.5, 1.5), benzonase_u_ml=60.0)
    skew = simulate_triple_transfection_bioreactor("AAV9", plasmid_ratio=(4.0, 0.5, 0.5), benzonase_u_ml=5.0)
    assert float(opt.full_titer_vg_ml[-1]) > float(skew.full_titer_vg_ml[-1])
    assert opt.harvest_hcdna_ng_ml < skew.harvest_hcdna_ng_ml
    assert float(np.min(opt.viable_cells_1e6_ml)) >= 0.0
    assert 0.05 < opt.harvest_full_fraction < 0.90


def test_sma_aex_empty_full_separation_and_mass_balance() -> None:
    aex = simulate_sma_aex_chromatography(feed_empty_frac=0.55, feed_partial_frac=0.12, feed_full_frac=0.33)
    # Exact solute mass conservation in 1D convective-dispersive SMA PDE
    assert aex.mass_balance_error < 0.02
    # Full capsids carry higher negative charge nu_F -> elute strictly after Empty capsids
    assert aex.peak_cv_full > aex.peak_cv_empty
    assert aex.resolution_rs >= 1.0
    # Automated A260/A280 peak cut enriches Full fraction from 33% to > 80%
    assert aex.pool_full_fraction >= 0.80
    assert aex.enrichment_factor > 2.0
    assert 0.30 < aex.full_step_yield <= 1.0


def test_integrated_bioprocess_campaign_passes_usp_fda_release_gate() -> None:
    camp = run_bioprocess_campaign(serotype="AAV9", working_volume_l=200.0, genome_length_kb=4.4)
    assert camp.batch_released is True
    assert all(camp.cqa_checks.values())
    assert camp.final_full_fraction >= 0.80
    assert camp.final_hcdna_ng_per_1e14_vg <= 10.0
    assert camp.total_doses_produced > 5.0


def test_sma_aex_high_empty_feed_still_enriches_full_capsids() -> None:
    aex = simulate_sma_aex_chromatography(feed_empty_frac=0.72, feed_partial_frac=0.08, feed_full_frac=0.20)
    assert aex.mass_balance_error < 0.02
    assert aex.enrichment_factor > 3.0
    assert aex.pool_full_fraction > 0.70
