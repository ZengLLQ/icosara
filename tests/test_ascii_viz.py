"""Tests guaranteeing strict 7-bit ASCII safety across all terminal visualizers."""

from __future__ import annotations

from icosara.ascii_viz import (
    assert_strict_ascii,
    render_auc_report,
    render_bioprocess_report,
    render_capsid_design_report,
    render_gmp_batch_report,
    render_packaging_report,
    render_pbpk_report,
    render_plc_audit_report,
    render_uq_and_audit_report,
)
from icosara.pipeline import run_integrated_campaign


def test_all_ascii_visualizers_strictly_7bit_ascii() -> None:
    camp = run_integrated_campaign(
        preset_id="hemophilia_b_aav8",
        generations=4,
        population_size=10,
        sobol_samples=10,
        seed=5,
    )
    rendered = [
        render_capsid_design_report(camp.capsid_design),
        render_packaging_report(camp.packaging),
        render_bioprocess_report(camp.bioprocess),
        render_auc_report(camp.auc),
        render_pbpk_report(camp.pbpk),
        render_plc_audit_report(camp.plc_audit),
        render_gmp_batch_report(camp.gmp_batch),
        render_uq_and_audit_report(camp.uq, audit=camp.system_audit),
    ]
    assert assert_strict_ascii(rendered) is True
    for txt in rendered:
        assert len(txt) > 150
        # Verify encoding strictly as ascii never raises UnicodeEncodeError
        txt.encode("ascii")
