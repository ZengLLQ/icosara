"""End-to-end integrated AAV vector engineering, analytics, PBPK, bioprocess & PLC pipeline.

Connects all 8 computational subsystems of Icosara into a unified drug-development
digital thread:
  1. NSGA-II Capsid Engineering (VR-VIII/VR-IV loop optimization)
  2. ITR & Confined DNA Packaging Biophysics (Rep68 motor stall & partial capsid spectrum)
  3. SV-AUC Lamm PDE Deconvolution & A260/A280 Spectral Unmixing
  4. Whole-Body AAV Gene-Therapy PBPK-PD-Toxicity Simulation
  5. Upstream Triple-Transfection Bioreactor & Downstream SMA AEX Empty/Full Polishing
  6. IEC 61131-3 ST/LD PLC 1,024-State Formal BSL-2 Safety Proof & Fault Injection
  7. ISA-88 Batch Execution, PAT SVD-PCA SPC, 21 CFR Part 11 Merkle EBR & Cold-Chain
  8. Bounded TRF+FIM Calibration, Morris/Sobol Global UQ & 8-Point Invariant Audit
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from icosara.auc_analytics import AUCDeconvolutionResult, simulate_and_deconvolve_sv_auc
from icosara.bioprocess import BioprocessCampaignResult, run_bioprocess_campaign
from icosara.calibration_uq import (
    GlobalUQResult,
    SystemAuditReport,
    run_eight_point_invariant_audit,
    run_global_sensitivity_uq,
)
from icosara.capsid import CapsidDesignResult, optimize_capsid_nsga2
from icosara.gmp_trace import GMPBatchReport, run_gmp_batch_traceability
from icosara.packaging import PackagingSimulationResult, simulate_packaging_kinetics
from icosara.pbpk import PBPKSimulationResult, get_therapy_preset, simulate_gene_therapy_pbpk
from icosara.plc_verifier import PLCSuiteAuditResult, run_complete_plc_audit


@dataclass(frozen=True)
class IntegratedCampaignResult:
    """Complete end-to-end Icosara viral-vector discovery-to-GMP digital thread output."""

    preset_id: str
    capsid_design: CapsidDesignResult
    packaging: PackagingSimulationResult
    bioprocess: BioprocessCampaignResult
    auc: AUCDeconvolutionResult
    pbpk: PBPKSimulationResult
    plc_audit: PLCSuiteAuditResult
    gmp_batch: GMPBatchReport
    uq: GlobalUQResult
    system_audit: SystemAuditReport

    def to_summary_dict(self) -> Dict[str, object]:
        """Serialize headline numerical and regulatory metrics to JSON-safe dictionary."""
        return {
            "preset_id": self.preset_id,
            "serotype": self.capsid_design.parent_serotype.name,
            "best_variant": {
                "variant_id": self.capsid_design.best_balanced.variant_id,
                "vr8_insertion": self.capsid_design.best_balanced.vr8_insertion,
                "vr4_mutation": self.capsid_design.best_balanced.vr4_mutation,
                "tropism_score": round(self.capsid_design.best_balanced.tropism_score, 4),
                "immune_evasion_score": round(self.capsid_design.best_balanced.immune_evasion_score, 4),
                "stability_score": round(self.capsid_design.best_balanced.stability_score, 4),
                "tm_celsius": round(self.capsid_design.best_balanced.tm_celsius, 2),
            },
            "packaging": {
                "modality": self.packaging.cassette.modality,
                "effective_kb": round(self.packaging.cassette.effective_packaged_kb, 3),
                "internal_pressure_atm": round(self.packaging.terminal_state.internal_pressure_atm, 2),
                "resisting_force_pn": round(self.packaging.terminal_state.resisting_force_pn, 2),
                "full_capsid_fraction": round(self.packaging.full_capsid_fraction, 4),
            },
            "bioprocess": {
                "harvest_titer_vg_ml": float(self.bioprocess.bioreactor.full_titer_vg_ml[-1]),
                "aex_resolution_rs": round(self.bioprocess.aex.resolution_rs, 3),
                "polished_full_pct": round(self.bioprocess.final_full_fraction * 100.0, 2),
                "batch_released": self.bioprocess.batch_released,
                "total_doses_1e14vg": round(self.bioprocess.total_doses_produced, 2),
            },
            "sv_auc": {
                "estimated_full_pct": round(self.auc.estimated_fractions["full"] * 100.0, 2),
                "a260_a280_ratio": round(self.auc.a260_a280_ratio, 3),
                "lamm_mass_drift": self.auc.mass_conservation_error,
            },
            "pbpk": {
                "plateau_expression_pct": round(float(self.pbpk.target_expression_pct[-1]), 2),
                "peak_alt_ul": round(self.pbpk.peak_alt_ul, 2),
                "complement_tma_risk": round(self.pbpk.complement_tma_risk, 4),
                "drg_axonopathy_risk": round(self.pbpk.drg_axonopathy_risk, 4),
                "therapeutic_index": round(self.pbpk.therapeutic_index, 3),
            },
            "plc_formal_verification": {
                "states_checked": self.plc_audit.formal_proof.total_states_checked,
                "all_invariants_proven": self.plc_audit.formal_proof.all_proven,
                "all_faults_mitigated": self.plc_audit.all_faults_mitigated,
            },
            "gmp_traceability": {
                "lot_id": self.gmp_batch.lot_id,
                "merkle_root": self.gmp_batch.merkle_root,
                "chain_verified": self.gmp_batch.chain_integrity_verified,
                "tamper_detected": self.gmp_batch.tamper_detection_verified,
                "cold_chain_potency_pct": round(self.gmp_batch.stability.potency_retained_pct, 2),
            },
            "uq_and_audit": {
                "calibration_r2": round(self.uq.calibration.r_squared, 4),
                "top_sobol_driver": self.uq.sensitivities[0].factor,
                "audit_passed": f"{self.system_audit.passed_count}/{self.system_audit.total_count}",
                "all_invariants_passed": self.system_audit.all_passed,
            },
        }


def run_integrated_campaign(
    preset_id: str = "sma_cns_aav9",
    genome_length_kb: float | None = None,
    working_volume_l: float = 200.0,
    generations: int = 8,
    population_size: int = 16,
    sobol_samples: int = 12,
    seed: int = 42,
) -> IntegratedCampaignResult:
    """Execute the full coupled AAV discovery-to-GMP digital thread."""
    preset = get_therapy_preset(preset_id)
    target_map = {"cns": "cns_bbb", "liver": "liver", "muscle": "cardiac_muscle"}
    target_tissue = target_map.get(preset.target_organ, "cns_bbb")
    default_kb = 2.25 if preset.modality == "scAAV" else 4.5
    kb = default_kb if genome_length_kb is None else genome_length_kb

    design = optimize_capsid_nsga2(
        serotype=preset.serotype,
        target_tissue=target_tissue,
        generations=generations,
        population_size=population_size,
        seed=seed,
    )
    packaging = simulate_packaging_kinetics(
        serotype=preset.serotype,
        genome_length_kb=kb,
        modality=preset.modality,
    )
    bioprocess = run_bioprocess_campaign(
        serotype=preset.serotype,
        working_volume_l=working_volume_l,
        genome_length_kb=kb,
        modality=preset.modality,
    )
    # Characterize the AEX-polished drug substance by SV-AUC Lamm PDE deconvolution
    agg_frac = 0.02
    scale_monomer = 1.0 - agg_frac
    auc = simulate_and_deconvolve_sv_auc(
        empty_frac=bioprocess.aex.pool_empty_fraction * scale_monomer,
        partial_frac=bioprocess.aex.pool_partial_fraction * scale_monomer,
        full_frac=bioprocess.aex.pool_full_fraction * scale_monomer,
        agg_frac=agg_frac,
        n_r=64,
        n_steps=64,
        n_scans=8,
        s_grid_points=36,
        seed=seed,
    )
    # Feed engineered capsid tropism boost and polished % Full directly into clinical PBPK!
    trop_boost = 0.8 + 0.6 * design.best_balanced.tropism_score
    pbpk = simulate_gene_therapy_pbpk(
        preset_id=preset_id,
        full_capsid_fraction=max(0.15, min(0.99, bioprocess.final_full_fraction)),
        tropism_boost=trop_boost,
    )
    plc_audit = run_complete_plc_audit(steps=60, active_fault="hepa_exhaust_loss")
    gmp_batch = run_gmp_batch_traceability(
        lot_id=f"LOT-{preset.serotype.upper().replace('.', '')}-2026-001",
        full_capsid_pct=bioprocess.final_full_fraction * 100.0,
        titer_vg_ml=bioprocess.final_titer_vg_ml,
    )
    uq = run_global_sensitivity_uq(n_sobol_base=sobol_samples, n_morris_trajectories=6, seed=seed)
    audit = run_eight_point_invariant_audit(seed=seed)

    return IntegratedCampaignResult(
        preset_id=preset_id,
        capsid_design=design,
        packaging=packaging,
        bioprocess=bioprocess,
        auc=auc,
        pbpk=pbpk,
        plc_audit=plc_audit,
        gmp_batch=gmp_batch,
        uq=uq,
        system_audit=audit,
    )
