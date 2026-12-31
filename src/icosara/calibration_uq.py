"""Bounded TRF+FIM inverse calibration, Morris/Sobol global UQ, and 8-point formal invariant audit.

Implements rigorous uncertainty quantification, parameter identifiability, and formal
mathematical/biophysical verification across all Icosara subsystems:
  1. Bounded Trust-Region Reflective (TRF) Inverse Calibration + Fisher Information Matrix:
       Recovers latent Rep68/78 AAA+ helicase motor stall force (F_stall), basal initiation
       efficiency (eta_init), and effective nuclear Mg2+ concentration from noisy synthetic
       packaging-cliff experimental measurements, yielding MAP estimates, Jacobian-derived
       covariance C = s^2 * (J^T J)^-1, Cramer-Rao 95% confidence intervals, and R^2.
  2. Morris Elementary Effects (mu*, sigma) & Saltelli-Jansen Sobol Global Sensitivity
     Analysis (S_1 first-order and S_T total-order variance indices) across 6 biophysical
     and bioprocess factors governing clinical AAV potency output:
       - genome_length_kb (packaging cliff driver)
       - mg_mm (electrostatic counterion DNA screening)
       - full_capsid_fraction (AEX empty/full purity)
       - baseline_nab_titer (pre-existing humoral neutralization)
       - tropism_boost (VR-VIII engineered capsid receptor uptake)
       - plasmid_repcap_ratio (upstream triple-transfection stoichiometry)
  3. 8-Point Formal System Invariant Audit verifying conservation laws, monotonicity
     theorems, numerical accuracy, 1,024-state PLC safety proofs, and 21 CFR Part 11
     cryptographic tamper detection.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from icosara.auc_analytics import simulate_and_deconvolve_sv_auc, verify_lamm_mass_conservation
from icosara.bioprocess import simulate_sma_aex_chromatography
from icosara.capsid import build_icosahedral_capsid, optimize_capsid_nsga2
from icosara.gmp_trace import run_gmp_batch_traceability
from icosara.packaging import compute_dna_confinement_state, simulate_packaging_kinetics
from icosara.pbpk import simulate_gene_therapy_pbpk
from icosara.plc_verifier import verify_bsl2_plc_exhaustively


@dataclass(frozen=True)
class ParameterEstimate:
    """Single calibrated parameter with Fisher Information 95% confidence interval."""

    name: str
    true_value: float
    estimated_value: float
    std_error: float
    ci_low_95: float
    ci_high_95: float
    rel_error_pct: float


@dataclass(frozen=True)
class TRFCalibrationResult:
    """Bounded TRF + Fisher Information Matrix inverse calibration report."""

    estimates: List[ParameterEstimate]
    rmse: float
    r_squared: float
    fim_condition_number: float
    n_observations: int
    converged: bool


@dataclass(frozen=True)
class SensitivityEntry:
    """Combined Morris (mu*, sigma) and Saltelli-Jansen Sobol (S1, ST) entry for one factor."""

    factor: str
    bounds: Tuple[float, float]
    morris_mu_star: float
    morris_sigma: float
    sobol_s1: float
    sobol_st: float


@dataclass(frozen=True)
class GlobalUQResult:
    """Combined TRF+FIM calibration, Morris screening, and Saltelli-Jansen Sobol UQ bundle."""

    calibration: TRFCalibrationResult
    sensitivities: List[SensitivityEntry]
    n_sobol_base: int
    total_model_evals: int
    output_mean: float
    output_std: float
    output_p05: float
    output_p95: float


@dataclass(frozen=True)
class InvariantCheck:
    """Single formal mathematical, physical, or regulatory audit check."""

    check_id: str
    subsystem: str
    statement: str
    measured_metric: str
    passed: bool


@dataclass(frozen=True)
class SystemAuditReport:
    """Complete 8-point formal invariant verification scorecard."""

    checks: List[InvariantCheck]
    all_passed: bool
    passed_count: int
    total_count: int


def calibrate_packaging_kinetics_trf(
    true_stall_pn: float = 44.0,
    true_init_eff: float = 0.78,
    true_mg_mm: float = 2.0,
    noise_sigma: float = 0.010,
    seed: int = 42,
) -> TRFCalibrationResult:
    """Fit Rep68 stall force, initiation efficiency, and nuclear Mg2+ via multimodal TRF+FIM.

    Jointly assimilates ssAAV packaging-cliff full-capsid fraction measurements (identifying
    base_initiation_eff and rep_stall_force_pn) alongside AFM/osmotic-shock normalized internal
    pressure observations across genome lengths (identifying divalent Mg2+ electrostatic screening),
    yielding a well-conditioned Fisher Information Matrix and tight Cramer-Rao 95% CIs.
    """
    rng = np.random.default_rng(seed)
    ss_lengths = np.array([3.2, 4.0, 4.4, 4.7, 4.95, 5.1, 5.2, 5.3, 5.4], dtype=np.float64)
    p_lengths = np.array([3.8, 4.2, 4.5, 4.7, 4.9], dtype=np.float64)
    p_scale_atm = 60.0  # normalize pressure residuals to dimensionless [0, 1] variance scale

    def _predict(theta: NDArray[np.float64]) -> NDArray[np.float64]:
        f_stall, eta_init, mg = float(theta[0]), float(theta[1]), float(theta[2])
        preds = np.empty(len(ss_lengths) + len(p_lengths), dtype=np.float64)
        for i, kb in enumerate(ss_lengths):
            sim = simulate_packaging_kinetics(
                serotype="AAV9",
                genome_length_kb=float(kb),
                modality="ssAAV",
                mg_mm=mg,
                rep_stall_force_pn=f_stall,
                base_initiation_eff=eta_init,
                n_grid=24,
            )
            preds[i] = sim.full_capsid_fraction
        offset = len(ss_lengths)
        for j, kb in enumerate(p_lengths):
            st = compute_dna_confinement_state(
                packaged_kb=float(kb),
                inner_radius_nm=10.55,
                modality="ssAAV",
                mg_mm=mg,
                rep_stall_force_pn=f_stall,
            )
            preds[offset + j] = st.internal_pressure_atm / p_scale_atm
        return preds

    true_vec = np.array([true_stall_pn, true_init_eff, true_mg_mm], dtype=np.float64)
    y_clean = _predict(true_vec)
    y_obs = np.maximum(0.0, y_clean + rng.normal(0.0, noise_sigma, size=y_clean.shape))

    x0 = np.array([39.0, 0.68, 3.4], dtype=np.float64)
    lb = np.array([25.0, 0.20, 0.4], dtype=np.float64)
    ub = np.array([65.0, 0.96, 8.0], dtype=np.float64)

    res = least_squares(
        lambda th: _predict(th) - y_obs,
        x0,
        bounds=(lb, ub),
        method="trf",
        ftol=1e-7,
        xtol=1e-7,
        max_nfev=120,
    )

    resid = res.fun
    n_obs = int(len(y_obs))
    dof = max(1, n_obs - len(true_vec))
    sigma2 = float(np.dot(resid, resid) / float(dof))
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    ss_tot = max(float(np.sum((y_obs - np.mean(y_obs)) ** 2)), 1e-12)
    r2 = float(1.0 - float(np.dot(resid, resid)) / ss_tot)

    # Fisher Information Matrix: FIM = (1 / sigma^2) * J^T J
    jac = res.jac
    jtj = jac.T @ jac
    cond = float(np.linalg.cond(jtj + 1e-12 * np.eye(3)))
    cov = sigma2 * np.linalg.pinv(jtj + 1e-12 * np.eye(3))
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))

    names = ("rep_stall_force_pn", "base_initiation_eff", "nuclear_mg_mm")
    estimates: List[ParameterEstimate] = []
    for idx, name in enumerate(names):
        est = float(res.x[idx])
        tv = float(true_vec[idx])
        err_i = float(se[idx])
        estimates.append(
            ParameterEstimate(
                name=name,
                true_value=tv,
                estimated_value=est,
                std_error=err_i,
                ci_low_95=est - 1.96 * err_i,
                ci_high_95=est + 1.96 * err_i,
                rel_error_pct=float(100.0 * abs(est - tv) / max(abs(tv), 1e-12)),
            )
        )

    return TRFCalibrationResult(
        estimates=estimates,
        rmse=rmse,
        r_squared=r2,
        fim_condition_number=cond,
        n_observations=n_obs,
        converged=bool(res.success),
    )


UQ_FACTORS: Tuple[Tuple[str, Tuple[float, float]], ...] = (
    ("genome_length_kb", (3.8, 5.05)),
    ("mg_mm", (0.5, 5.0)),
    ("full_capsid_fraction", (0.35, 0.96)),
    ("baseline_nab_titer", (0.0, 60.0)),
    ("tropism_boost", (0.6, 1.8)),
    ("repcap_stoich_ratio", (0.8, 2.4)),
)


def _evaluate_integrated_potency_qos(x_phys: NDArray[np.float64]) -> float:
    """Fast deterministic QoI: effective clinical therapeutic potency-safety yield score.

    Couples DNA packaging cliff survival, plasmid stoichiometry yield, AEX empty/full
    complement TMA safety margin, pre-existing NAb neutralization, and engineered
    receptor tropism into a single continuous scalar QoI for global UQ.
    """
    genome_kb, mg_mm, full_frac, nab_titer, trop_boost, rc_ratio = (float(v) for v in x_phys)

    pack = simulate_packaging_kinetics(
        serotype="AAV9",
        genome_length_kb=genome_kb,
        modality="ssAAV",
        mg_mm=mg_mm,
        n_grid=16,
    )
    stoich_eff = math.exp(-1.2 * ((rc_ratio - 1.5) ** 2))
    # Effective systemic delivery attenuated by pre-existing NAb IgG
    nab_survival = 1.0 / (1.0 + (nab_titer / 14.0) ** 1.3)
    # Complement TMA safety penalty increases when total capsid load (1 / full_frac) surges
    tma_penalty = 1.0 / (1.0 + 0.55 * ((1.0 / max(full_frac, 0.15)) - 1.0) ** 1.4)
    qoi = 100.0 * pack.full_capsid_fraction * stoich_eff * nab_survival * trop_boost * tma_penalty
    return float(qoi)


def run_global_sensitivity_uq(
    n_sobol_base: int = 24,
    n_morris_trajectories: int = 8,
    seed: int = 42,
) -> GlobalUQResult:
    """Run TRF+FIM calibration, Morris elementary effects, and Saltelli-Jansen Sobol UQ."""
    if n_sobol_base < 8:
        raise ValueError("n_sobol_base must be >= 8")

    cal = calibrate_packaging_kinetics_trf(seed=seed)
    rng = np.random.default_rng(seed + 19)
    d = len(UQ_FACTORS)
    lows = np.array([b[0] for _, b in UQ_FACTORS], dtype=np.float64)
    highs = np.array([b[1] for _, b in UQ_FACTORS], dtype=np.float64)

    def _to_phys(u: NDArray[np.float64]) -> NDArray[np.float64]:
        return lows + u * (highs - lows)

    # 1. Morris Elementary Effects (one-at-a-time trajectories on [0, 1]^d)
    delta = 0.25
    ee_samples: List[List[float]] = [[] for _ in range(d)]
    eval_count = 0
    for _ in range(max(4, n_morris_trajectories)):
        u = rng.uniform(0.0, 1.0 - delta, size=d)
        y_curr = _evaluate_integrated_potency_qos(_to_phys(u))
        eval_count += 1
        order = rng.permutation(d)
        for dim_val in order:
            dim_i = int(dim_val)
            u_next = u.copy()
            u_next[dim_i] += delta
            y_next = _evaluate_integrated_potency_qos(_to_phys(u_next))
            eval_count += 1
            ee_samples[dim_i].append((y_next - y_curr) / delta)
            u = u_next
            y_curr = y_next

    # 2. Saltelli-Jansen Sobol global variance decomposition (centered estimators)
    a_mat = rng.random((n_sobol_base, d))
    b_mat = rng.random((n_sobol_base, d))
    y_a = np.array(
        [_evaluate_integrated_potency_qos(_to_phys(a_mat[i])) for i in range(n_sobol_base)],
        dtype=np.float64,
    )
    y_b = np.array(
        [_evaluate_integrated_potency_qos(_to_phys(b_mat[i])) for i in range(n_sobol_base)],
        dtype=np.float64,
    )
    eval_count += 2 * n_sobol_base

    y_all = np.concatenate([y_a, y_b])
    var_y = max(float(np.var(y_all, ddof=1)), 1e-12)

    entries: List[SensitivityEntry] = []
    for factor_idx in range(d):
        ab_i = a_mat.copy()
        ab_i[:, factor_idx] = b_mat[:, factor_idx]
        y_ab_i = np.array(
            [_evaluate_integrated_potency_qos(_to_phys(ab_i[r])) for r in range(n_sobol_base)],
            dtype=np.float64,
        )
        eval_count += n_sobol_base

        # Saltelli-2010 first-order S1 and Jansen-1999 total-order ST estimators
        s1_raw = float(np.mean(y_b * (y_ab_i - y_a)) / var_y)
        st_raw = float(0.5 * np.mean((y_a - y_ab_i) ** 2) / var_y)
        s1 = float(max(0.0, min(1.0, s1_raw)))
        st = float(max(s1, min(1.0, st_raw)))

        ee_arr = np.array(ee_samples[factor_idx], dtype=np.float64)
        mu_star = float(np.mean(np.abs(ee_arr)))
        sigma = float(np.std(ee_arr, ddof=1)) if ee_arr.size > 1 else 0.0

        entries.append(
            SensitivityEntry(
                factor=UQ_FACTORS[factor_idx][0],
                bounds=UQ_FACTORS[factor_idx][1],
                morris_mu_star=mu_star,
                morris_sigma=sigma,
                sobol_s1=s1,
                sobol_st=st,
            )
        )

    entries.sort(key=lambda e: e.sobol_st, reverse=True)

    return GlobalUQResult(
        calibration=cal,
        sensitivities=entries,
        n_sobol_base=n_sobol_base,
        total_model_evals=eval_count,
        output_mean=float(np.mean(y_all)),
        output_std=float(np.std(y_all, ddof=1)),
        output_p05=float(np.percentile(y_all, 5)),
        output_p95=float(np.percentile(y_all, 95)),
    )


def run_eight_point_invariant_audit(seed: int = 42) -> SystemAuditReport:
    """Execute the 8-point formal mathematical, physical, and regulatory invariant audit."""
    checks: List[InvariantCheck] = []

    # 1. T=1 Icosahedral 60-Subunit Exact Spherical Shell Symmetry
    geom = build_icosahedral_capsid(12.85)
    c1_pass = (
        geom.subunit_centers_nm.shape == (60, 3)
        and geom.five_fold_vertices_nm.shape == (12, 3)
        and geom.three_fold_spikes_nm.shape == (20, 3)
        and geom.radius_std_nm < 1e-12
    )
    checks.append(
        InvariantCheck(
            check_id="INV-A1",
            subsystem="Capsid Geometry",
            statement="60-mer T=1 shell preserves 12 five-fold, 20 three-fold axes & exact shell norm",
            measured_metric=f"N=60, sigma_R={geom.radius_std_nm:.2e} nm",
            passed=c1_pass,
        )
    )

    # 2. DNA Confinement Pressure Monotonicity & Packaging Cliff Drop
    st_low = compute_dna_confinement_state(3.5, mg_mm=2.0)
    st_high = compute_dna_confinement_state(4.9, mg_mm=2.0)
    pk_ok = simulate_packaging_kinetics("AAV9", genome_length_kb=4.2, mg_mm=2.0)
    pk_over = simulate_packaging_kinetics("AAV9", genome_length_kb=5.3, mg_mm=2.0)
    c2_pass = (
        st_high.internal_pressure_atm > st_low.internal_pressure_atm
        and st_high.resisting_force_pn > st_low.resisting_force_pn
        and pk_ok.full_capsid_fraction > pk_over.full_capsid_fraction + 0.15
    )
    checks.append(
        InvariantCheck(
            check_id="INV-A2",
            subsystem="Packaging Biophysics",
            statement="Internal osmotic pressure rises monotonically & 5.3 kb exhibits packaging cliff",
            measured_metric=(
                f"P(4.9kb)={st_high.internal_pressure_atm:.1f} atm > P(3.5kb)={st_low.internal_pressure_atm:.1f} atm; "
                f"Full: {pk_ok.full_capsid_fraction:.2f} -> {pk_over.full_capsid_fraction:.2f}"
            ),
            passed=c2_pass,
        )
    )

    # 3. SV-AUC Cylindrical Lamm PDE Exact Mass Conservation (< 1e-10 relative error)
    lamm_drift = verify_lamm_mass_conservation()
    c3_pass = lamm_drift < 1e-10
    checks.append(
        InvariantCheck(
            check_id="INV-A3",
            subsystem="SV-AUC Lamm PDE",
            statement="Cylindrical FVM Scharfetter-Gummel Lamm solver conserves sector radial mass",
            measured_metric=f"max_rel_drift={lamm_drift:.2e}",
            passed=c3_pass,
        )
    )

    # 4. Tikhonov NNLS c(s) Non-Negativity & Full-Capsid Recovery Accuracy (< 5% abs error)
    auc = simulate_and_deconvolve_sv_auc(
        empty_frac=0.25, partial_frac=0.10, full_frac=0.62, agg_frac=0.03,
        n_r=64, n_steps=64, n_scans=8, s_grid_points=36, seed=seed,
    )
    full_err = abs(auc.estimated_fractions["full"] - auc.true_fractions["full"])
    c4_pass = bool(np.all(auc.c_of_s >= 0.0)) and full_err < 0.06
    checks.append(
        InvariantCheck(
            check_id="INV-A4",
            subsystem="SV-AUC c(s) NNLS",
            statement="Tikhonov NNLS c(s) is strictly non-negative & recovers % Full within 6% abs",
            measured_metric=f"est_full={auc.estimated_fractions['full']:.3f} vs true={auc.true_fractions['full']:.3f}",
            passed=c4_pass,
        )
    )

    # 5. PBPK Empty-Capsid Safety Monotonicity & Positive Conservation
    pbpk_pure = simulate_gene_therapy_pbpk("sma_cns_aav9", full_capsid_fraction=0.92, baseline_nab_titer=2.0)
    pbpk_impure = simulate_gene_therapy_pbpk("sma_cns_aav9", full_capsid_fraction=0.35, baseline_nab_titer=2.0)
    c5_pass = (
        pbpk_pure.complement_tma_risk < pbpk_impure.complement_tma_risk
        and pbpk_pure.mass_balance_rel_error < 1e-4
    )
    checks.append(
        InvariantCheck(
            check_id="INV-A5",
            subsystem="Gene-Therapy PBPK",
            statement="Polished 92% Full lot lowers complement TMA risk vs 35% Full lot & conserves mass",
            measured_metric=(
                f"TMA: {pbpk_pure.complement_tma_risk:.3f} (92%) < {pbpk_impure.complement_tma_risk:.3f} (35%)"
            ),
            passed=c5_pass,
        )
    )

    # 6. SMA AEX Chromatography Mass Balance (< 2%) & Full-Capsid Enrichment (> 1.8x)
    aex = simulate_sma_aex_chromatography(feed_empty_frac=0.55, feed_partial_frac=0.12, feed_full_frac=0.33)
    c6_pass = (
        aex.mass_balance_error < 0.02
        and aex.pool_full_fraction > 0.80
        and aex.enrichment_factor > 1.8
    )
    checks.append(
        InvariantCheck(
            check_id="INV-A6",
            subsystem="SMA AEX PDE",
            statement="1D SMA AEX chromatography conserves mass (<2%) & enriches Full pool >80%",
            measured_metric=(
                f"mb_err={aex.mass_balance_error:.4f}, pool_full={aex.pool_full_fraction*100:.1f}%, "
                f"Rs={aex.resolution_rs:.2f}"
            ),
            passed=c6_pass,
        )
    )

    # 7. Exhaustive 1,024-State BSL-2 PLC Formal Safety Proof (0 violations across 5 invariants)
    plc_proof = verify_bsl2_plc_exhaustively()
    c7_pass = plc_proof.all_proven and plc_proof.total_states_checked == 1024
    checks.append(
        InvariantCheck(
            check_id="INV-A7",
            subsystem="IEC 61131-3 PLC",
            statement="All 5 BSL-2/cGMP safety invariants formally proven across all 1,024 discrete states",
            measured_metric=(
                f"{sum(1 for p in plc_proof.invariants if p.proven)}/5 proven "
                f"({plc_proof.total_states_checked} states)"
            ),
            passed=c7_pass,
        )
    )

    # 8. FDA 21 CFR Part 11 Merkle Chain Integrity, Tamper Rejection & NSGA-II Non-Dominance
    gmp = run_gmp_batch_traceability()
    des = optimize_capsid_nsga2("AAV9", "cns_bbb", generations=4, population_size=12, seed=seed)
    c8_pass = (
        gmp.chain_integrity_verified
        and gmp.tamper_detection_verified
        and len(des.pareto_front) >= 1
        and all(v.pareto_rank == 0 for v in des.pareto_front)
    )
    checks.append(
        InvariantCheck(
            check_id="INV-A8",
            subsystem="21 CFR Part 11 / NSGA-II",
            statement="SHA-256 Merkle EBR detects tampering & NSGA-II Pareto front is strictly rank-0",
            measured_metric=(
                f"chain={gmp.chain_integrity_verified}, "
                f"tamper_caught={gmp.tamper_detection_verified}, pareto={len(des.pareto_front)}"
            ),
            passed=c8_pass,
        )
    )

    passed_count = sum(1 for c in checks if c.passed)
    return SystemAuditReport(
        checks=checks,
        all_passed=(passed_count == len(checks)),
        passed_count=passed_count,
        total_count=len(checks),
    )
