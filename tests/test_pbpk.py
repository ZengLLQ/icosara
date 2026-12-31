"""Tests for intracellular AAV transduction kinetics and whole-body gene-therapy PBPK-PD-Tox."""

from __future__ import annotations

import numpy as np
import pytest

from icosara.pbpk import (
    THERAPY_PRESETS,
    get_therapy_preset,
    simulate_gene_therapy_pbpk,
    simulate_intracellular_transduction,
)


def test_scaav_outpaces_ssaav_in_intracellular_expression() -> None:
    ss = simulate_intracellular_transduction(modality="ssAAV", moi=1.0e4)
    sc = simulate_intracellular_transduction(modality="scAAV", moi=1.0e4)
    assert sc.peak_episomes_per_cell > ss.peak_episomes_per_cell
    assert sc.transduction_efficiency > ss.transduction_efficiency
    assert float(np.max(sc.transgene_protein)) > float(np.max(ss.transgene_protein))


def test_pbpk_empty_capsids_elevate_tma_and_nab_blunts_efficacy() -> None:
    pure = simulate_gene_therapy_pbpk("sma_cns_aav9", full_capsid_fraction=0.92, baseline_nab_titer=2.0)
    impure = simulate_gene_therapy_pbpk("sma_cns_aav9", full_capsid_fraction=0.30, baseline_nab_titer=2.0)
    high_nab = simulate_gene_therapy_pbpk("sma_cns_aav9", full_capsid_fraction=0.92, baseline_nab_titer=120.0)

    # Lower full fraction injects >3x total capsid particles -> higher complement TMA risk & lower TI
    assert impure.total_capsid_dose_cp_kg > 3.0 * pure.total_capsid_dose_cp_kg
    assert impure.complement_tma_risk > pure.complement_tma_risk
    assert pure.therapeutic_index > impure.therapeutic_index

    # Pre-existing anti-AAV NAb titer severely blunts systemic IV transduction
    assert float(high_nab.target_expression_pct[-1]) < float(pure.target_expression_pct[-1])


def test_steroid_prophylaxis_mitigates_peak_alt_and_intrathecal_cns_targeting() -> None:
    with_steroid = simulate_gene_therapy_pbpk("hemophilia_b_aav8", steroid_prophylaxis=True)
    no_steroid = simulate_gene_therapy_pbpk("hemophilia_b_aav8", steroid_prophylaxis=False)
    assert with_steroid.peak_alt_ul < no_steroid.peak_alt_ul

    it_cns = simulate_gene_therapy_pbpk("cns_it_phpeb")
    assert float(np.max(it_cns.cns_vg_per_diploid_genome)) > float(np.max(it_cns.liver_vg_per_diploid_genome))
    assert it_cns.mass_balance_rel_error < 1e-4


def test_all_clinical_presets_simulate_cleanly() -> None:
    for pid in THERAPY_PRESETS:
        res = simulate_gene_therapy_pbpk(pid)
        assert float(res.target_expression_pct[-1]) > 5.0
        assert 0.0 <= res.complement_tma_risk <= 1.0
        assert 0.0 <= res.drg_axonopathy_risk <= 1.0

    with pytest.raises(ValueError):
        get_therapy_preset("unknown_preset")
