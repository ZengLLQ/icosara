"""Tests for ITR hairpin thermodynamics, confined DNA mechanics, and Rep68 packaging cliff."""

from __future__ import annotations

import math

import numpy as np
import pytest

from icosara.packaging import (
    analyze_vector_cassette,
    compute_dna_confinement_state,
    compute_itr_hairpin_thermodynamics,
    scan_packaging_cliff,
    simulate_packaging_kinetics,
)


def test_itr_hairpin_stability_and_salt_dependence() -> None:
    dg_low, tm_low = compute_itr_hairpin_thermodynamics(na_mm=50.0, mg_mm=0.2)
    dg_high, tm_high = compute_itr_hairpin_thermodynamics(na_mm=200.0, mg_mm=5.0)
    # Folded T-hairpin is thermodynamically favorable (dG < 0) and stabilized by cations
    assert dg_high < dg_low < -20.0
    assert tm_high > tm_low > 60.0


def test_cassette_profile_ssaav_vs_scaav() -> None:
    ss = analyze_vector_cassette(genome_length_kb=4.4, modality="ssAAV", cpg_depletion_factor=0.25)
    sc = analyze_vector_cassette(genome_length_kb=2.2, modality="scAAV", cpg_depletion_factor=0.80)
    assert math.isclose(ss.effective_packaged_kb, 4.4, rel_tol=1e-9)
    assert math.isclose(sc.effective_packaged_kb, 4.4, rel_tol=1e-9)
    assert sc.tlr9_risk_score > ss.tlr9_risk_score


def test_dna_confinement_monotonicity_and_mg_screening() -> None:
    s1 = compute_dna_confinement_state(2.5, mg_mm=2.0)
    s2 = compute_dna_confinement_state(4.5, mg_mm=2.0)
    s3 = compute_dna_confinement_state(5.0, mg_mm=2.0)
    assert s1.total_free_energy_kt < s2.total_free_energy_kt < s3.total_free_energy_kt
    assert s1.internal_pressure_atm < s2.internal_pressure_atm < s3.internal_pressure_atm
    assert s1.resisting_force_pn < s2.resisting_force_pn < s3.resisting_force_pn
    assert s1.strand_spacing_nm > s2.strand_spacing_nm > s3.strand_spacing_nm
    assert s1.motor_velocity_bp_s >= s2.motor_velocity_bp_s >= s3.motor_velocity_bp_s

    # Higher divalent Mg2+ screens DNA-DNA electrostatic repulsion & lowers internal pressure
    s_low_mg = compute_dna_confinement_state(4.6, mg_mm=0.2)
    s_high_mg = compute_dna_confinement_state(4.6, mg_mm=8.0)
    assert s_high_mg.electrostatic_energy_kt < s_low_mg.electrostatic_energy_kt
    assert s_high_mg.internal_pressure_atm < s_low_mg.internal_pressure_atm


def test_packaging_cliff_and_probability_conservation() -> None:
    res_nom = simulate_packaging_kinetics("AAV9", genome_length_kb=4.3, modality="ssAAV", mg_mm=2.0)
    res_over = simulate_packaging_kinetics("AAV9", genome_length_kb=5.3, modality="ssAAV", mg_mm=2.0)
    # Full + Partial + Empty sums to exactly 1.0
    for r in (res_nom, res_over):
        assert math.isclose(
            r.full_capsid_fraction + r.partial_capsid_fraction + r.empty_capsid_fraction,
            1.0,
            abs_tol=1e-9,
        )
        assert math.isclose(float(np.sum(r.truncation_probs)), 1.0, abs_tol=1e-9)
    # Packaging cliff: over-sized 5.3 kb vector suffers major drop in full fraction
    assert res_nom.full_capsid_fraction > res_over.full_capsid_fraction + 0.15

    lens, fulls, presses = scan_packaging_cliff("AAV9", lengths_kb=(3.0, 4.4, 5.2))
    assert len(lens) == 3
    assert fulls[0] > fulls[2]
    assert presses[2] > presses[0]

    with pytest.raises(ValueError):
        analyze_vector_cassette(genome_length_kb=0.1)


def test_scaav_double_strand_confinement_exceeds_ssaav_at_equal_effective_kb() -> None:
    ss_st = compute_dna_confinement_state(4.2, modality="ssAAV", mg_mm=2.0)
    sc_st = compute_dna_confinement_state(4.2, modality="scAAV", mg_mm=2.0)
    # Self-complementary duplex has higher persistence length (38 nm vs 7.8 nm) -> higher bending energy
    assert sc_st.bending_energy_kt > ss_st.bending_energy_kt
    assert sc_st.resisting_force_pn > 0.0


def test_packaging_validation_guards() -> None:
    with pytest.raises(ValueError):
        analyze_vector_cassette(genome_length_kb=4.0, modality="dsAAV")
    with pytest.raises(ValueError):
        compute_dna_confinement_state(packaged_kb=0.0)
    with pytest.raises(ValueError):
        compute_itr_hairpin_thermodynamics("ATCG")
