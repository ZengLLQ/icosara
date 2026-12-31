"""Example 2: SV-AUC Lamm PDE c(s) deconvolution and clinical empty-capsid PBPK safety analysis."""

from __future__ import annotations

from icosara.ascii_viz import render_auc_report, render_pbpk_report
from icosara.auc_analytics import simulate_and_deconvolve_sv_auc
from icosara.pbpk import simulate_gene_therapy_pbpk


def main() -> None:
    print(">>> Running Cylindrical Lamm PDE SV-AUC & Tikhonov c(s) Deconvolution...")
    auc = simulate_and_deconvolve_sv_auc(
        empty_frac=0.22,
        partial_frac=0.11,
        full_frac=0.64,
        agg_frac=0.03,
        rpm=15000.0,
        noise_sigma=0.004,
        seed=42,
    )
    print(render_auc_report(auc))

    print("\n>>> Comparing Polished (90% Full) vs Unpolished (35% Full) SMA AAV9 Clinical PBPK...")
    pure = simulate_gene_therapy_pbpk("sma_cns_aav9", full_capsid_fraction=0.90, baseline_nab_titer=3.0)
    impure = simulate_gene_therapy_pbpk("sma_cns_aav9", full_capsid_fraction=0.35, baseline_nab_titer=3.0)
    print(render_pbpk_report(pure))

    print("\n>>> Clinical Safety Impact of Downstream Empty/Full Polishing:")
    print(
        f"  Polished (90% Full): Total Capsids={pure.total_capsid_dose_cp_kg:.2e} cp/kg | "
        f"TMA Risk={pure.complement_tma_risk:.3f} | Peak ALT={pure.peak_alt_ul:.1f} U/L | "
        f"TI={pure.therapeutic_index:.2f}"
    )
    print(
        f"  Crude    (35% Full): Total Capsids={impure.total_capsid_dose_cp_kg:.2e} cp/kg | "
        f"TMA Risk={impure.complement_tma_risk:.3f} | Peak ALT={impure.peak_alt_ul:.1f} U/L | "
        f"TI={impure.therapeutic_index:.2f}"
    )


if __name__ == "__main__":
    main()
