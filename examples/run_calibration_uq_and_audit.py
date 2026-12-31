"""Example 4: Bounded TRF+FIM calibration, Morris/Sobol global UQ, and 8-point invariant audit."""

from __future__ import annotations

from icosara.ascii_viz import render_uq_and_audit_report
from icosara.calibration_uq import run_eight_point_invariant_audit, run_global_sensitivity_uq


def main() -> None:
    print(">>> Running Bounded TRF+FIM Inverse Calibration & Saltelli-Jansen Sobol UQ...")
    uq = run_global_sensitivity_uq(n_sobol_base=20, n_morris_trajectories=8, seed=42)

    print(">>> Running 8-Point Formal Mathematical, Physical & Regulatory Invariant Audit...")
    audit = run_eight_point_invariant_audit(seed=42)

    print(render_uq_and_audit_report(uq, audit=audit))
    if not audit.all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
