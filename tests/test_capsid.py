"""Unit and biophysical tests for T=1 capsid geometry, Zlotnick assembly, and NSGA-II."""

from __future__ import annotations

import math

import numpy as np
import pytest

from icosara.capsid import (
    SEROTYPE_LIBRARY,
    build_icosahedral_capsid,
    compute_debye_huckel_patch_potential,
    compute_zlotnick_assembly,
    evaluate_capsid_variant,
    fast_non_dominated_sort,
    get_serotype,
    optimize_capsid_nsga2,
)


def test_serotype_catalog_complete_and_valid() -> None:
    assert len(SEROTYPE_LIBRARY) == 8
    for name, spec in SEROTYPE_LIBRARY.items():
        assert sum(spec.stoichiometry) == 60
        assert spec.inner_radius_nm < spec.outer_radius_nm
        assert spec.pi_full < spec.pi_empty
        assert spec.capsid_mass_kda > 3500.0
        assert spec.cavity_volume_nm3 > 4000.0
        assert get_serotype(name.lower()).name == name

    with pytest.raises(ValueError):
        get_serotype("AAV99")


def test_icosahedral_t1_geometry_symmetry_and_norms() -> None:
    geom = build_icosahedral_capsid(outer_radius_nm=12.85)
    assert geom.subunit_centers_nm.shape == (60, 3)
    assert geom.five_fold_vertices_nm.shape == (12, 3)
    assert geom.three_fold_spikes_nm.shape == (20, 3)
    assert geom.two_fold_axes_nm.shape == (30, 3)
    assert math.isclose(geom.mean_radius_nm, 12.85, rel_tol=1e-9)
    assert geom.radius_std_nm < 1e-12
    assert geom.min_inter_subunit_nm > 1.5
    # Verify exact center of mass at origin by icosahedral symmetry
    assert float(np.linalg.norm(np.mean(geom.subunit_centers_nm, axis=0))) < 1e-11


def test_debye_huckel_potential_charge_and_salt_screening() -> None:
    pos_low_salt = compute_debye_huckel_patch_potential("RKRKRKR", ionic_strength_m=0.05)
    pos_high_salt = compute_debye_huckel_patch_potential("RKRKRKR", ionic_strength_m=0.50)
    neg_patch = compute_debye_huckel_patch_potential("DEDEDED", ionic_strength_m=0.15)
    assert pos_low_salt > pos_high_salt > 0.0
    assert neg_patch < 0.0


def test_zlotnick_assembly_mass_conservation_and_melting() -> None:
    spec = get_serotype("AAV9")
    low_vp = compute_zlotnick_assembly(spec, total_vp_um=0.05)
    high_vp = compute_zlotnick_assembly(spec, total_vp_um=25.0)
    # Exact subunit mass conservation: free_monomer + 60 * [capsid] == total_vp
    for res, total in ((low_vp, 0.05), (high_vp, 25.0)):
        reconstructed = res.monomer_free_um + 60.0 * (res.capsid_conc_nm * 1e-3)
        assert math.isclose(reconstructed, total, rel_tol=1e-6)
    # Higher subunit concentration yields strictly higher equilibrium assembly
    assert high_vp.assembly_yield > low_vp.assembly_yield
    # Unfolded fraction crosses 0.50 accurately near T_m
    idx_tm = int(np.argmin(np.abs(high_vp.dsf_temperatures_c - spec.tm_celsius)))
    assert abs(float(high_vp.dsf_unfolded_fraction[idx_tm]) - 0.50) < 0.08


def test_evaluate_variant_and_nsga2_pareto_non_dominance() -> None:
    spec = get_serotype("AAV9")
    v_bbb = evaluate_capsid_variant(spec, "TLAVPFK", "SQNQATN", target_tissue="cns_bbb")
    v_poor = evaluate_capsid_variant(spec, "CCCCCCC", "PPPPPPP", target_tissue="cns_bbb")
    assert v_bbb.tropism_score > v_poor.tropism_score
    assert v_bbb.stability_score > v_poor.stability_score

    design = optimize_capsid_nsga2("AAV9", "cns_bbb", generations=8, population_size=16, seed=11)
    assert len(design.pareto_front) >= 2
    assert 0.0 < design.hypervolume_proxy <= 1.0
    # Verify strict mutual non-dominance among rank-0 Pareto front members
    objs = [(v.tropism_score, v.immune_evasion_score, v.stability_score) for v in design.pareto_front]
    fronts = fast_non_dominated_sort(objs)
    assert len(fronts[0]) == len(design.pareto_front)


@pytest.mark.parametrize("target", ["cns_bbb", "liver", "cardiac_muscle", "retina"])
def test_capsid_nsga2_supports_all_target_tissues(target: str) -> None:
    res = optimize_capsid_nsga2("AAV8", target_tissue=target, generations=3, population_size=10, seed=5)
    assert res.target_tissue == target
    assert res.best_balanced.tropism_score > 0.25
    assert res.best_balanced.stability_score > 0.25


def test_capsid_validation_guards() -> None:
    spec = get_serotype("AAV2")
    with pytest.raises(ValueError):
        build_icosahedral_capsid(outer_radius_nm=0.0)
    with pytest.raises(ValueError):
        compute_debye_huckel_patch_potential("RGDLGLS", ionic_strength_m=0.0)
    with pytest.raises(ValueError):
        evaluate_capsid_variant(spec, "ABC", "DEFGH", target_tissue="cns_bbb")
    with pytest.raises(ValueError):
        evaluate_capsid_variant(spec, "TLAVPFK", "GQNQQTL", target_tissue="unknown")
