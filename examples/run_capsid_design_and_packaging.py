"""Example 1: NSGA-II AAV9 CNS capsid engineering and DNA packaging cliff mechanics."""

from __future__ import annotations

from icosara.ascii_viz import render_capsid_design_report, render_packaging_report
from icosara.capsid import optimize_capsid_nsga2
from icosara.packaging import scan_packaging_cliff, simulate_packaging_kinetics


def main() -> None:
    print(">>> Running NSGA-II AAV9 BBB/CNS Capsid Engineering Campaign...")
    design = optimize_capsid_nsga2(
        serotype="AAV9",
        target_tissue="cns_bbb",
        generations=10,
        population_size=18,
        seed=42,
    )
    print(render_capsid_design_report(design))

    print("\n>>> Simulating Rep68/78 Genome Packaging Biophysics (4.5 kb ssAAV)...")
    pkg = simulate_packaging_kinetics(
        serotype="AAV9",
        genome_length_kb=4.5,
        modality="ssAAV",
        mg_mm=2.0,
    )
    print(render_packaging_report(pkg))

    print("\n>>> Sweeping the 4.7-5.0 kb AAV Packaging Cliff:")
    lengths, fulls, pressures = scan_packaging_cliff(
        serotype="AAV9",
        lengths_kb=(3.0, 4.0, 4.5, 4.7, 4.9, 5.1, 5.4),
        modality="ssAAV",
        mg_mm=2.0,
    )
    print("Length (kb) | Full Capsid (%) | Internal Pressure (atm)")
    print("-" * 58)
    for kb, ff, pa in zip(lengths, fulls, pressures):
        print(f"{float(kb):11.2f} | {float(ff) * 100.0:15.1f} | {float(pa):23.2f}")


if __name__ == "__main__":
    main()
