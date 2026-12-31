"""Example 3: Upstream bioreactor, SMA AEX empty/full PDE, 1,024-state PLC proof & GMP EBR."""

from __future__ import annotations

from icosara.ascii_viz import (
    render_bioprocess_report,
    render_gmp_batch_report,
    render_plc_audit_report,
)
from icosara.bioprocess import run_bioprocess_campaign
from icosara.gmp_trace import run_gmp_batch_traceability
from icosara.plc_verifier import run_complete_plc_audit


def main() -> None:
    print(">>> Running 200 L HEK293 Triple-Transfection + SMA AEX Empty/Full Campaign...")
    camp = run_bioprocess_campaign(
        serotype="AAV9",
        working_volume_l=200.0,
        genome_length_kb=4.4,
        modality="ssAAV",
    )
    print(render_bioprocess_report(camp))

    print("\n>>> Executing 1,024-State Exhaustive BSL-2 PLC Safety Proof & 6-Fault Campaign...")
    plc = run_complete_plc_audit(steps=60, active_fault="hepa_exhaust_loss")
    print(render_plc_audit_report(plc))

    print("\n>>> Generating ISA-88 + PAT SVD-PCA + FDA 21 CFR Part 11 Merkle Batch Record...")
    gmp = run_gmp_batch_traceability(
        lot_id="LOT-AAV9-2026-088",
        full_capsid_pct=camp.final_full_fraction * 100.0,
        titer_vg_ml=camp.final_titer_vg_ml,
        storage_temp_c=-80.0,
        excursion_temp_c=4.0,
        excursion_hours=6.0,
    )
    print(render_gmp_batch_report(gmp))


if __name__ == "__main__":
    main()
