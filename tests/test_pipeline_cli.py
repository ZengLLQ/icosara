"""Integration tests covering the full pipeline orchestrator and all 9 CLI subcommands."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from icosara.cli import main as cli_main
from icosara.pipeline import run_integrated_campaign


def test_integrated_campaign_digital_thread_and_json_export() -> None:
    camp = run_integrated_campaign(
        preset_id="sma_cns_aav9",
        generations=4,
        population_size=10,
        sobol_samples=10,
        seed=7,
    )
    assert camp.system_audit.all_passed is True
    assert camp.plc_audit.formal_proof.all_proven is True
    assert camp.gmp_batch.chain_integrity_verified is True
    assert camp.bioprocess.batch_released is True

    summary = camp.to_summary_dict()
    encoded = json.dumps(summary)
    decoded = json.loads(encoded)
    assert decoded["preset_id"] == "sma_cns_aav9"
    assert decoded["plc_formal_verification"]["states_checked"] == 1024
    assert decoded["uq_and_audit"]["all_invariants_passed"] is True


@pytest.mark.parametrize(
    "argv",
    [
        ["design", "--serotype", "AAV9", "--target", "cns_bbb", "--generations", "3", "--pop-size", "8", "--seed", "3"],
        ["package", "--serotype", "AAV8", "--genome-kb", "4.4", "--modality", "ssAAV"],
        ["auc", "--empty-frac", "0.3", "--partial-frac", "0.1", "--full-frac", "0.57", "--agg-frac", "0.03"],
        ["pbpk", "--preset", "hemophilia_b_aav8", "--full-frac", "0.88"],
        ["bioprocess", "--serotype", "AAV9", "--volume-l", "100", "--genome-kb", "4.4"],
        ["plc-audit", "--steps", "40", "--inject-fault", "aex_column_fouling_dp"],
        ["gmp-batch", "--lot-id", "LOT-CI-001", "--storage-c", "-80"],
        ["uq", "--samples", "10", "--seed", "3"],
    ],
)
def test_cli_subcommands_execute_cleanly(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(argv)
    assert rc == 0
    captured = capsys.readouterr()
    assert len(captured.out) > 80
    captured.out.encode("ascii")


def test_cli_demo_exports_json_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_file = tmp_path / "campaign_summary.json"
    rc = cli_main(["demo", "--preset", "cns_it_phpeb", "--seed", "3", "--json-out", str(out_file)])
    assert rc == 0
    assert out_file.exists()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["preset_id"] == "cns_it_phpeb"
    assert data["plc_formal_verification"]["all_invariants_proven"] is True
    captured = capsys.readouterr()
    captured.out.encode("ascii")
