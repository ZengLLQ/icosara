"""Command-line interface for Icosara AAV gene-therapy biophysics & bioprocess simulator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from icosara.ascii_viz import (
    render_auc_report,
    render_bioprocess_report,
    render_capsid_design_report,
    render_gmp_batch_report,
    render_packaging_report,
    render_pbpk_report,
    render_plc_audit_report,
    render_uq_and_audit_report,
)
from icosara.auc_analytics import simulate_and_deconvolve_sv_auc
from icosara.bioprocess import run_bioprocess_campaign
from icosara.calibration_uq import run_eight_point_invariant_audit, run_global_sensitivity_uq
from icosara.capsid import optimize_capsid_nsga2
from icosara.gmp_trace import run_gmp_batch_traceability
from icosara.packaging import simulate_packaging_kinetics
from icosara.pbpk import simulate_gene_therapy_pbpk
from icosara.pipeline import run_integrated_campaign
from icosara.plc_verifier import run_complete_plc_audit


def build_parser() -> argparse.ArgumentParser:
    """Construct the multi-subcommand argparse CLI parser."""
    parser = argparse.ArgumentParser(
        prog="icosara",
        description=(
            "Adeno-associated virus capsid biophysics, genome packaging mechanics, "
            "SV-AUC Lamm PDE deconvolution, gene-therapy PBPK, and automated BSL-2 PLC simulator."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. design
    p_des = sub.add_parser("design", help="Run 3-objective NSGA-II AAV capsid engineering")
    p_des.add_argument("--serotype", default="AAV9", help="Parent AAV serotype (default: AAV9)")
    p_des.add_argument("--target", default="cns_bbb", help="Target tissue (cns_bbb, liver, cardiac_muscle, retina)")
    p_des.add_argument("--generations", type=int, default=12, help="NSGA-II generations")
    p_des.add_argument("--pop-size", type=int, default=20, help="Population size per generation")
    p_des.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")

    # 2. package
    p_pkg = sub.add_parser("package", help="Simulate ITR thermodynamics, DNA confinement & Rep68 stall")
    p_pkg.add_argument("--serotype", default="AAV9", help="AAV serotype")
    p_pkg.add_argument("--genome-kb", type=float, default=4.5, help="Construct genome length (kb)")
    p_pkg.add_argument("--modality", default="ssAAV", choices=("ssAAV", "scAAV"), help="Vector genome modality")
    p_pkg.add_argument("--mg-mm", type=float, default=2.0, help="Nuclear/buffer Mg2+ concentration (mM)")

    # 3. auc
    p_auc = sub.add_parser("auc", help="Run cylindrical Lamm PDE SV-AUC & Tikhonov c(s) deconvolution")
    p_auc.add_argument("--empty-frac", type=float, default=0.25, help="True empty capsid fraction")
    p_auc.add_argument("--partial-frac", type=float, default=0.10, help="True partial capsid fraction")
    p_auc.add_argument("--full-frac", type=float, default=0.62, help="True full capsid fraction")
    p_auc.add_argument("--agg-frac", type=float, default=0.03, help="True aggregate fraction")
    p_auc.add_argument("--rpm", type=float, default=15000.0, help="Ultracentrifuge rotor speed (RPM)")
    p_auc.add_argument("--seed", type=int, default=42, help="Noise RNG seed")

    # 4. pbpk
    p_pb = sub.add_parser("pbpk", help="Simulate whole-body AAV gene-therapy PBPK-PD-Toxicity")
    p_pb.add_argument("--preset", default="sma_cns_aav9", help="Clinical preset id")
    p_pb.add_argument("--dose-vg-kg", type=float, default=None, help="Vector genome dose (vg/kg)")
    p_pb.add_argument("--full-frac", type=float, default=0.85, help="Drug product full capsid fraction")
    p_pb.add_argument("--nab-titer", type=float, default=5.0, help="Baseline patient anti-AAV NAb titer")

    # 5. bioprocess
    p_bio = sub.add_parser("bioprocess", help="Run HEK293 bioreactor + SMA AEX empty/full polishing")
    p_bio.add_argument("--serotype", default="AAV9", help="AAV serotype")
    p_bio.add_argument("--volume-l", type=float, default=200.0, help="Bioreactor working volume (L)")
    p_bio.add_argument("--genome-kb", type=float, default=4.5, help="Construct genome length (kb)")
    p_bio.add_argument("--modality", default="ssAAV", choices=("ssAAV", "scAAV"), help="Vector modality")

    # 6. plc-audit
    p_plc = sub.add_parser("plc-audit", help="Run 1,024-state BSL-2 PLC formal proof & fault injection")
    p_plc.add_argument("--steps", type=int, default=80, help="Scan-cycle simulation steps")
    p_plc.add_argument("--inject-fault", default="hepa_exhaust_loss", help="Highlighted fault mode")

    # 7. gmp-batch
    p_gmp = sub.add_parser("gmp-batch", help="Run ISA-88 lifecycle, PAT PCA SPC, Merkle EBR & cold chain")
    p_gmp.add_argument("--lot-id", default="LOT-AAV9-2026-001", help="GMP lot identifier")
    p_gmp.add_argument("--full-pct", type=float, default=86.5, help="Lot full-capsid purity (percent)")
    p_gmp.add_argument("--storage-c", type=float, default=-80.0, help="Cryostorage temperature (deg C)")
    p_gmp.add_argument("--excursion-c", type=float, default=4.0, help="Thermal excursion temperature (deg C)")
    p_gmp.add_argument("--excursion-h", type=float, default=6.0, help="Thermal excursion duration (hours)")

    # 8. uq
    p_uq = sub.add_parser("uq", help="Run TRF+FIM calibration, Morris/Sobol UQ & 8-point invariant audit")
    p_uq.add_argument("--samples", type=int, default=16, help="Base Saltelli-Sobol sample count")
    p_uq.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")

    # 9. demo
    p_demo = sub.add_parser("demo", help="Run full integrated AAV discovery-to-GMP digital thread")
    p_demo.add_argument("--preset", default="sma_cns_aav9", help="Clinical therapy preset id")
    p_demo.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p_demo.add_argument("--json-out", default="", help="Optional path to export JSON telemetry summary")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Execute the Icosara CLI and return process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "design":
        res = optimize_capsid_nsga2(
            serotype=args.serotype,
            target_tissue=args.target,
            generations=args.generations,
            population_size=args.pop_size,
            seed=args.seed,
        )
        print(render_capsid_design_report(res))
        return 0

    if args.command == "package":
        res_pkg = simulate_packaging_kinetics(
            serotype=args.serotype,
            genome_length_kb=args.genome_kb,
            modality=args.modality,
            mg_mm=args.mg_mm,
        )
        print(render_packaging_report(res_pkg))
        return 0

    if args.command == "auc":
        res_auc = simulate_and_deconvolve_sv_auc(
            empty_frac=args.empty_frac,
            partial_frac=args.partial_frac,
            full_frac=args.full_frac,
            agg_frac=args.agg_frac,
            rpm=args.rpm,
            seed=args.seed,
        )
        print(render_auc_report(res_auc))
        return 0

    if args.command == "pbpk":
        res_pb = simulate_gene_therapy_pbpk(
            preset_id=args.preset,
            dose_vg_kg=args.dose_vg_kg,
            full_capsid_fraction=args.full_frac,
            baseline_nab_titer=args.nab_titer,
        )
        print(render_pbpk_report(res_pb))
        return 0

    if args.command == "bioprocess":
        res_bio = run_bioprocess_campaign(
            serotype=args.serotype,
            working_volume_l=args.volume_l,
            genome_length_kb=args.genome_kb,
            modality=args.modality,
        )
        print(render_bioprocess_report(res_bio))
        return 0

    if args.command == "plc-audit":
        res_plc = run_complete_plc_audit(steps=args.steps, active_fault=args.inject_fault)
        print(render_plc_audit_report(res_plc))
        return 0

    if args.command == "gmp-batch":
        res_gmp = run_gmp_batch_traceability(
            lot_id=args.lot_id,
            full_capsid_pct=args.full_pct,
            storage_temp_c=args.storage_c,
            excursion_temp_c=args.excursion_c,
            excursion_hours=args.excursion_h,
        )
        print(render_gmp_batch_report(res_gmp))
        return 0

    if args.command == "uq":
        res_uq = run_global_sensitivity_uq(n_sobol_base=args.samples, seed=args.seed)
        audit = run_eight_point_invariant_audit(seed=args.seed)
        print(render_uq_and_audit_report(res_uq, audit=audit))
        return 0

    if args.command == "demo":
        camp = run_integrated_campaign(preset_id=args.preset, seed=args.seed)
        print(render_capsid_design_report(camp.capsid_design))
        print()
        print(render_packaging_report(camp.packaging))
        print()
        print(render_bioprocess_report(camp.bioprocess))
        print()
        print(render_auc_report(camp.auc))
        print()
        print(render_pbpk_report(camp.pbpk))
        print()
        print(render_plc_audit_report(camp.plc_audit))
        print()
        print(render_gmp_batch_report(camp.gmp_batch))
        print()
        print(render_uq_and_audit_report(camp.uq, audit=camp.system_audit))
        if args.json_out:
            out_path = Path(args.json_out)
            out_path.write_text(json.dumps(camp.to_summary_dict(), indent=2), encoding="utf-8")
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
