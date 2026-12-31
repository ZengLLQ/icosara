"""Tests for IEC 61131-3 ST/LD compiler, function blocks, 1,024-state BSL-2 formal prover, and faults."""

from __future__ import annotations

import pytest

from icosara.plc_verifier import (
    BSL2_SAFETY_LADDER_RUNGS,
    BSL2_SUITE_ST_SOURCE,
    CounterCTU,
    DiscretePID,
    TimerTON,
    compile_structured_text,
    execute_st_program,
    run_complete_plc_audit,
    run_plc_fault_injection,
    verify_bsl2_plc_exhaustively,
)


def test_st_compiler_parses_and_executes_expressions() -> None:
    src = """
    // Test ST arithmetic and branching
    a := 10.0 + 2.5 * 4.0;
    IF a > 15.0 AND NOT fault THEN
        pump_cmd := TRUE;
    ELSE
        pump_cmd := FALSE;
    END_IF;
    """
    prog = compile_structured_text(src)
    env: dict[str, bool | float] = {"fault": False}
    execute_st_program(prog, env)
    assert env["a"] == 20.0
    assert env["pump_cmd"] is True

    env["fault"] = True
    execute_st_program(prog, env)
    assert env["pump_cmd"] is False

    with pytest.raises(SyntaxError):
        compile_structured_text("IF a THEN b := 1")


def test_iec_function_blocks_ton_ctu_pid() -> None:
    ton = TimerTON(pt_s=0.3)
    assert ton.step(True, 0.1) is False
    assert ton.step(True, 0.1) is False
    assert ton.step(True, 0.15) is True
    assert ton.step(False, 0.1) is False

    ctu = CounterCTU(pv=2)
    assert ctu.step(True) is False
    assert ctu.step(True) is False  # same rising edge does not recount
    assert ctu.step(False) is False
    assert ctu.step(True) is True
    assert ctu.cv == 2

    pid = DiscretePID(kp=2.0, ki=0.5, kd=0.1, out_min=0.0, out_max=100.0)
    out = pid.step(setpoint=40.0, process_value=25.0, dt_s=0.1)
    assert 0.0 < out <= 100.0
    assert pid.step(setpoint=40.0, process_value=25.0, dt_s=0.1, enable=False) == 0.0


def test_exhaustive_1024_state_bsl2_formal_proof() -> None:
    report = verify_bsl2_plc_exhaustively(BSL2_SUITE_ST_SOURCE, BSL2_SAFETY_LADDER_RUNGS)
    assert report.total_states_checked == 1024
    assert report.all_proven is True
    assert len(report.invariants) == 5
    for inv in report.invariants:
        assert inv.proven is True
        assert inv.violations == 0
        assert inv.counterexample is None


def test_formal_prover_catches_buggy_interlock_with_counterexample() -> None:
    # Deliberately introduce a broken ST rule where CIP and transfer can both open
    buggy_st = """
    sparge_valve_open := FALSE;
    emergency_hepa_vent_open := TRUE;
    harvest_pump_run := FALSE;
    product_transfer_valve_open := product_transfer_req;
    aex_gradient_pump_run := FALSE;
    product_diverter_to_pool := FALSE;
    cip_chemical_valve_open := cip_chemical_valve_req;
    """
    report = verify_bsl2_plc_exhaustively(buggy_st, rungs=())
    assert report.all_proven is False
    inv5 = next(i for i in report.invariants if i.invariant_id == "INV-5_cip_product_mutual_exclusion")
    assert inv5.proven is False
    assert inv5.violations > 0
    assert inv5.counterexample is not None
    assert inv5.counterexample["cip_chemical_valve_req"] is True
    assert inv5.counterexample["product_transfer_req"] is True


def test_six_mode_fault_injection_campaign_all_mitigated() -> None:
    audit = run_complete_plc_audit(steps=50, active_fault="bioreactor_overpressure")
    assert audit.formal_proof.all_proven is True
    assert audit.all_faults_mitigated is True
    assert len(audit.fault_campaign) == 6
    for rec in audit.fault_campaign:
        assert rec.safe_state_achieved is True
        assert rec.response_latency_ms <= 800.0

    norm = run_plc_fault_injection("normal_run", steps=40)
    assert norm.safe_state_achieved is True
    assert norm.alarm_count == 0


@pytest.mark.parametrize(
    "mode",
    [
        "hepa_exhaust_loss",
        "airlock_double_breach",
        "bioreactor_overpressure",
        "aex_column_fouling_dp",
        "cip_transfer_conflict",
        "estop_hard_trip",
    ],
)
def test_individual_fault_modes_trigger_safe_state(mode: str) -> None:
    rec = run_plc_fault_injection(mode, steps=45)
    assert rec.safe_state_achieved is True
    assert rec.safe_state_step >= rec.fault_injected_step


def test_plc_unknown_fault_mode_raises() -> None:
    with pytest.raises(ValueError):
        run_plc_fault_injection("nonexistent_fault")
