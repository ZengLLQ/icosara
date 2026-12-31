"""Pure 7-bit ASCII terminal visualizers for Icosara biophysical, AUC, PBPK, and PLC outputs.

Strictly emits printable 7-bit ASCII characters (codes 32-126 plus newline) so Windows
cp1252 consoles and headless CI runners under PYTHONIOENCODING=ascii never encounter
UnicodeEncodeError.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
from numpy.typing import NDArray

from icosara.auc_analytics import AUCDeconvolutionResult
from icosara.bioprocess import BioprocessCampaignResult
from icosara.calibration_uq import GlobalUQResult, SystemAuditReport
from icosara.capsid import CapsidDesignResult
from icosara.gmp_trace import GMPBatchReport
from icosara.packaging import PackagingSimulationResult
from icosara.pbpk import PBPKSimulationResult
from icosara.plc_verifier import PLCSuiteAuditResult


def _ascii_bar(value: float, max_value: float, width: int = 28, fill: str = "#") -> str:
    """Render a fixed-width 7-bit ASCII horizontal progress bar."""
    ratio = 0.0 if max_value <= 0.0 else max(0.0, min(1.0, value / max_value))
    n_fill = int(round(ratio * width))
    return "[" + (fill * n_fill) + ("." * (width - n_fill)) + "]"


def _ascii_xy_plot(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    title: str,
    x_label: str,
    y_label: str,
    width: int = 58,
    height: int = 11,
    marker: str = "*",
) -> str:
    """Render a clean 7-bit ASCII line/scatter plot onto a character canvas."""
    canvas = [[" " for _ in range(width)] for _ in range(height)]
    x_min, x_max = float(np.min(x)), float(np.max(x))
    y_min, y_max = float(np.min(y)), float(np.max(y))
    x_span = max(x_max - x_min, 1e-12)
    y_span = max(y_max - y_min, 1e-12)

    for xv, yv in zip(x, y):
        col = int(round(((float(xv) - x_min) / x_span) * (width - 1)))
        row = int(round((1.0 - (float(yv) - y_min) / y_span) * (height - 1)))
        col = max(0, min(width - 1, col))
        row = max(0, min(height - 1, row))
        canvas[row][col] = marker

    lines: List[str] = [f"=== {title} ==="]
    for r in range(height):
        y_tick = y_max - (float(r) / max(1, height - 1)) * y_span
        prefix = f"{y_tick:7.2f} |" if r in (0, height // 2, height - 1) else "        |"
        lines.append(prefix + "".join(canvas[r]))
    lines.append("        +" + ("-" * width))
    axis_footer = f"         {x_min:<10.2f} {x_label:^{max(10, width - 22)}} {x_max:>10.2f}  ({y_label})"
    lines.append(axis_footer)
    return "\n".join(lines)


def render_capsid_design_report(res: CapsidDesignResult) -> str:
    """Render 7-bit ASCII NSGA-II capsid Pareto frontier and T=1 geometry summary."""
    lines: List[str] = [
        "=" * 78,
        f"ICOSARA CAPSID ENGINEERING | Parent: {res.parent_serotype.name} | Target: {res.target_tissue}",
        "=" * 78,
        (
            f"T=1 60-mer Shell: R_out={res.geometry.mean_radius_nm:.2f} nm "
            f"(sigma_R={res.geometry.radius_std_nm:.1e} nm, min_sep={res.geometry.min_inter_subunit_nm:.2f} nm)"
        ),
        (
            f"WT Zlotnick Assembly: Kd_pseudo={res.baseline_assembly.kd_pseudo_um:.2f} uM | "
            f"Yield={res.baseline_assembly.assembly_yield * 100:.1f}% | "
            f"Tm={res.baseline_assembly.tm_celsius:.1f} C | HV3D={res.hypervolume_proxy:.3f}"
        ),
        "-" * 78,
        "ID      | VR-VIII  | VR-IV    | Trop  | Evas  | Stab  | Tm(C) | dG(kcal) | Psi(mV)",
        "-" * 78,
    ]
    for v in res.pareto_front[:8]:
        mark = "*" if v.variant_id == res.best_balanced.variant_id else " "
        lines.append(
            f"{v.variant_id:<6s}{mark} | {v.vr8_insertion:<8s} | {v.vr4_mutation:<8s} | "
            f"{v.tropism_score:5.3f} | {v.immune_evasion_score:5.3f} | {v.stability_score:5.3f} | "
            f"{v.tm_celsius:5.1f} | {v.dg_bind_kcal:8.2f} | {v.surface_potential_mv:7.2f}"
        )
    lines.append("-" * 78)
    b = res.best_balanced
    lines.append(
        f"Best Balanced (*): {b.variant_id} (VR-VIII={b.vr8_insertion}, VR-IV={b.vr4_mutation}) "
        f"Trop={b.tropism_score:.3f}, Evas={b.immune_evasion_score:.3f}, Stab={b.stability_score:.3f}"
    )
    return "\n".join(lines)


def render_packaging_report(res: PackagingSimulationResult) -> str:
    """Render 7-bit ASCII DNA confinement pressure curve & packaging population summary."""
    lines: List[str] = [
        "=" * 78,
        (
            f"ICOSARA PACKAGING BIOPHYSICS | {res.serotype.name} | "
            f"{res.cassette.modality} {res.cassette.genome_length_kb:.2f} kb "
            f"(eff={res.cassette.effective_packaged_kb:.2f} kb)"
        ),
        "=" * 78,
        (
            f"ITR Hairpin: dG={res.cassette.itr_hairpin_dg_kcal:.2f} kcal/mol, "
            f"Tm={res.cassette.itr_tm_celsius:.1f} C | CpG O/E={res.cassette.cpg_obs_exp:.2f} | "
            f"TLR9 Risk={res.cassette.tlr9_risk_score:.3f}"
        ),
        (
            f"Terminal State: phi={res.terminal_state.packing_fraction:.3f} | "
            f"d_s={res.terminal_state.strand_spacing_nm:.2f} nm | "
            f"F_res={res.terminal_state.resisting_force_pn:.2f} pN | "
            f"P_int={res.terminal_state.internal_pressure_atm:.2f} atm | "
            f"t_pack={res.packaging_time_s:.1f} s"
        ),
        (
            f"Capsid Fractions: Full={res.full_capsid_fraction * 100:5.1f}%  "
            f"Partial={res.partial_capsid_fraction * 100:5.1f}%  "
            f"Empty={res.empty_capsid_fraction * 100:5.1f}%  "
            f"(Mean DNA={res.mean_packaged_kb:.2f} kb)"
        ),
        "",
        _ascii_xy_plot(
            res.length_grid_kb,
            res.pressure_curve_atm,
            title="Internal Osmotic Packaging Pressure P_int(L)",
            x_label="Packaged Length (kb)",
            y_label="atm",
            marker="^",
        ),
    ]
    return "\n".join(lines)


def render_auc_report(res: AUCDeconvolutionResult) -> str:
    """Render 7-bit ASCII SV-AUC c(s) distribution spectrum and recovery comparison."""
    lines: List[str] = [
        "=" * 78,
        "ICOSARA SV-AUC LAMM PDE & TIKHONOV c(s) DECONVOLUTION",
        "=" * 78,
        (
            f"Fit RMSD={res.rmsd:.5f} OD | Lamm Mass Drift={res.mass_conservation_error:.2e} | "
            f"A260/A280={res.a260_a280_ratio:.3f} (UV Full Est={res.uv_estimated_full_fraction * 100:.1f}%)"
        ),
        "-" * 78,
        "Species    | True (%) | c(s) Est (%) | Abs Error (%) | Spectrum Bar",
        "-" * 78,
    ]
    for sp in ("empty", "partial", "full", "aggregate"):
        tv = res.true_fractions[sp] * 100.0
        ev = res.estimated_fractions[sp] * 100.0
        bar = _ascii_bar(ev, 100.0, width=24, fill="#")
        lines.append(f"{sp:<10s} | {tv:8.2f} | {ev:12.2f} | {abs(ev - tv):13.2f} | {bar}")
    lines.append("")
    lines.append(
        _ascii_xy_plot(
            res.s_grid_svedberg,
            res.c_of_s,
            title="Deconvolved c(s) Sedimentation Distribution",
            x_label="s_20,w (Svedbergs)",
            y_label="c(s)",
            marker="#",
        )
    )
    return "\n".join(lines)


def render_pbpk_report(res: PBPKSimulationResult) -> str:
    """Render 7-bit ASCII gene-therapy PBPK biodistribution, transgene curve, and safety metrics."""
    lines: List[str] = [
        "=" * 78,
        f"ICOSARA GENE-THERAPY PBPK | {res.preset.preset_id} ({res.serotype.name}, {res.preset.route.upper()})",
        "=" * 78,
        f"Indication: {res.preset.indication}",
        (
            f"Dose: {res.dose_vg_kg:.2e} vg/kg | Full={res.full_capsid_fraction * 100:.1f}% | "
            f"Total Capsid Load={res.total_capsid_dose_cp_kg:.2e} cp/kg | NAb=1:{res.baseline_nab_titer:.0f}"
        ),
        (
            f"Day-120 Expression: {float(res.target_expression_pct[-1]):5.1f}% normal "
            f"(Target >= {res.preset.therapeutic_threshold_pct:.0f}%) | "
            f"TI={res.therapeutic_index:.2f}"
        ),
        (
            f"Safety Biomarkers: Peak ALT={res.peak_alt_ul:5.1f} U/L | "
            f"Complement TMA Risk={res.complement_tma_risk:.3f} | "
            f"DRG Risk={res.drg_axonopathy_risk:.3f}"
        ),
        (
            f"Peak Organ vg/dg: Liver={float(np.max(res.liver_vg_per_diploid_genome)):.2f} | "
            f"CNS={float(np.max(res.cns_vg_per_diploid_genome)):.2f} | "
            f"Muscle={float(np.max(res.muscle_vg_per_diploid_genome)):.2f} | "
            f"DRG={float(np.max(res.drg_vg_per_diploid_genome)):.2f}"
        ),
        "",
        _ascii_xy_plot(
            res.days,
            res.target_expression_pct,
            title="Target Organ Transgene Expression (% Normal)",
            x_label="Time Post-Dosing (days)",
            y_label="% normal",
            marker="+",
        ),
    ]
    return "\n".join(lines)


def render_bioprocess_report(res: BioprocessCampaignResult) -> str:
    """Render 7-bit ASCII bioreactor + SMA AEX chromatogram and USP/FDA CQA scorecard."""
    lines: List[str] = [
        "=" * 78,
        (
            f"ICOSARA BIOPROCESS & SMA AEX POLISHING | "
            f"{res.bioreactor.serotype.name} ({res.bioreactor.working_volume_l:.0f} L)"
        ),
        "=" * 78,
        (
            f"Upstream Harvest: {float(res.bioreactor.full_titer_vg_ml[-1]):.2e} vg/mL | "
            f"Harvest Full={res.bioreactor.harvest_full_fraction * 100:.1f}% | "
            f"Spec Prod={res.bioreactor.specific_productivity_vg_cell:.1e} vg/cell"
        ),
        (
            f"AEX Polishing: Peak_E={res.aex.peak_cv_empty:.2f} CV | Peak_F={res.aex.peak_cv_full:.2f} CV | "
            f"Rs={res.aex.resolution_rs:.2f} | Pool Full={res.aex.pool_full_fraction * 100:.1f}% "
            f"({res.aex.enrichment_factor:.2f}x)"
        ),
        (
            f"Final DP: {res.final_titer_vg_ml:.2e} vg/mL | Doses(1e14vg)={res.total_doses_produced:.1f} | "
            f"hcDNA={res.final_hcdna_ng_per_1e14_vg:.2f} ng/dose | "
            f"HCP={res.final_hcp_ng_per_1e14_vg:.1f} ng/dose | "
            f"RELEASE={'PASS' if res.batch_released else 'HOLD'}"
        ),
        "",
        _ascii_xy_plot(
            res.aex.cv_grid,
            res.aex.uv260_profile,
            title="AEX Anion-Exchange UV260 Elution Chromatogram",
            x_label="Column Volumes (CV)",
            y_label="mAU",
            marker="*",
        ),
        "-" * 78,
        "USP / FDA CQA Release Checklist:",
    ]
    for k, ok in res.cqa_checks.items():
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    return "\n".join(lines)


def render_plc_audit_report(res: PLCSuiteAuditResult) -> str:
    """Render 7-bit ASCII IEC 61131-3 Ladder Logic diagram, 1,024-state proof & fault table."""
    fp = res.formal_proof
    lines: List[str] = [
        "=" * 78,
        f"ICOSARA IEC 61131-3 BSL-2 PLC FORMAL VERIFICATION ({fp.total_states_checked} STATES)",
        "=" * 78,
        "Hardwired Ladder Safety Interlock Rungs (LD):",
    ]
    for rung in res.ladder_rungs:
        b_strs: List[str] = []
        for br in rung.branches:
            c_txt = "--".join(
                f"[{'/' if c.normally_closed else ' '}{c.var_name}]" for c in br
            )
            b_strs.append(c_txt)
        coil = f"({rung.action[0]}:{rung.coil_var})"
        lines.append(f"  |{rung.rung_id}|--{' + '.join(b_strs)}--{coil}|")
    lines.append("-" * 78)
    lines.append("Exhaustive 1,024-State Formal Safety Proofs:")
    for inv in fp.invariants:
        status = "PROVEN" if inv.proven else f"FAIL({inv.violations})"
        lines.append(f"  [{status:6s}] {inv.invariant_id:<34s} | {inv.description}")
    lines.append("-" * 78)
    lines.append("Fault Injection Mode     | Safe? | Latency(ms) | Peak Room dP | Peak Bio P | Peak AEX dP")
    lines.append("-" * 78)
    for rec in res.fault_campaign:
        lines.append(
            f"{rec.fault_mode:<24s} | {'YES' if rec.safe_state_achieved else 'NO ':^5s} | "
            f"{rec.response_latency_ms:11.1f} | {rec.peak_room_dp_pa:9.1f} Pa | "
            f"{rec.peak_bio_pressure_bar:6.2f} bar | {rec.peak_aex_dp_bar:7.2f} bar"
        )
    return "\n".join(lines)


def render_gmp_batch_report(res: GMPBatchReport) -> str:
    """Render 7-bit ASCII 21 CFR Part 11 Merkle EBR, PAT SPC, DSCSA, and cold-chain report."""
    lines: List[str] = [
        "=" * 78,
        f"ICOSARA GMP 21 CFR PART 11 TRACEABILITY | Lot: {res.lot_id}",
        "=" * 78,
        f"ISA-88 State: {res.isa88_final_state} ({res.phases_completed}/8 phases completed)",
        f"SHA-256 Merkle Root: {res.merkle_root}",
        (
            f"Audit Integrity: Chain={'VALID' if res.chain_integrity_verified else 'BROKEN'} | "
            f"Tamper Rejection={'PASS' if res.tamper_detection_verified else 'FAIL'}"
        ),
        "-" * 78,
        (
            f"PAT SVD-PCA Nominal Batch: T2={res.pat_nominal.t2_score:6.2f} (lim {res.pat_nominal.t2_limit_99:.2f}) | "
            f"Q={res.pat_nominal.q_residual:6.2f} (lim {res.pat_nominal.q_limit_99:.2f}) | "
            f"Status={'IN-CONTROL' if res.pat_nominal.in_control else 'ALARM'}"
        ),
        (
            f"PAT SVD-PCA Faulted Batch: T2={res.pat_faulted.t2_score:6.2f} (lim {res.pat_faulted.t2_limit_99:.2f}) | "
            f"Q={res.pat_faulted.q_residual:6.2f} (lim {res.pat_faulted.q_limit_99:.2f}) | "
            f"Top Sensor={res.pat_faulted.top_contributing_sensor}"
        ),
        "-" * 78,
        (
            f"Cold-Chain ({res.stability.storage_temp_c:.0f} C x {res.stability.storage_months:.0f} mo + "
            f"{res.stability.excursion_temp_c:+.0f} C x {res.stability.excursion_hours:.0f} h): "
            f"Potency={res.stability.potency_retained_pct:.2f}% | "
            f"Shelf-Life(90%)={res.stability.shelf_life_months_90pct:.1f} mo | "
            f"{'PASS' if res.stability.cold_chain_pass else 'FAIL'}"
        ),
        "DSCSA 2D-GS1 Vial Serial Samples:",
    ]
    for s in res.dscsa_serial_samples:
        lines.append(f"  {s}")
    return "\n".join(lines)


def render_uq_and_audit_report(uq: GlobalUQResult, audit: SystemAuditReport | None = None) -> str:
    """Render 7-bit ASCII TRF+FIM calibration, Sobol tornado chart, and 8-point audit table."""
    lines: List[str] = [
        "=" * 78,
        f"ICOSARA TRF+FIM CALIBRATION & SALTELLI-SOBOL GLOBAL UQ (Evals={uq.total_model_evals})",
        "=" * 78,
        (
            f"TRF Fit: R^2={uq.calibration.r_squared:.4f} | RMSE={uq.calibration.rmse:.4f} | "
            f"FIM Cond={uq.calibration.fim_condition_number:.1e}"
        ),
        "Parameter           | True   | Est    | 95% CI               | RelErr%",
        "-" * 78,
    ]
    for est in uq.calibration.estimates:
        lines.append(
            f"{est.name:<19s} | {est.true_value:6.3f} | {est.estimated_value:6.3f} | "
            f"[{est.ci_low_95:6.3f}, {est.ci_high_95:6.3f}]     | {est.rel_error_pct:6.2f}%"
        )
    lines.append("-" * 78)
    lines.append(
        f"QoI Distribution: mean={uq.output_mean:.2f}, std={uq.output_std:.2f}, "
        f"P05={uq.output_p05:.2f}, P95={uq.output_p95:.2f}"
    )
    lines.append("Factor               | Morris mu* | Sobol S1 | Sobol ST | ST Tornado")
    lines.append("-" * 78)
    max_st = max((e.sobol_st for e in uq.sensitivities), default=1.0)
    for e in uq.sensitivities:
        bar = _ascii_bar(e.sobol_st, max(max_st, 1e-6), width=20, fill="=")
        lines.append(
            f"{e.factor:<20s} | {e.morris_mu_star:10.2f} | {e.sobol_s1:8.3f} | {e.sobol_st:8.3f} | {bar}"
        )

    if audit is not None:
        lines.append("=" * 78)
        lines.append(f"8-POINT FORMAL INVARIANT AUDIT: {audit.passed_count}/{audit.total_count} PASSED")
        lines.append("-" * 78)
        for chk in audit.checks:
            tag = "PASS" if chk.passed else "FAIL"
            lines.append(f"  [{tag}] {chk.check_id} ({chk.subsystem:<22s}): {chk.measured_metric}")
    return "\n".join(lines)


def assert_strict_ascii(texts: Sequence[str]) -> bool:
    """Verify every string contains strictly 7-bit ASCII characters (0 <= ord <= 127)."""
    for txt in texts:
        for ch in txt:
            if ord(ch) > 127:
                return False
    return True
