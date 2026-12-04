"""Offline closed-loop view changes; fixtures are not flight or recognition evidence."""

import asyncio
import time
from copy import deepcopy
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from test_camera import _capture, _output
from test_execution_integrity import _record
from test_payload_transition import _modules

import dronedream_agent_core.observation as observation
from dronedream_agent_core.contracts import CompletionAssessment, RuntimeActionExecutionReceipt
from dronedream_agent_core.execution import (
    PreparedMissionBindingError,
    _load_runtime_action_receipts,
    _validate_completion_observations,
)
from dronedream_agent_core.hashing import sha256_json
from dronedream_agent_core.model_harness.model_port import StructuredCallResult
from dronedream_agent_core.native_pose import native_attitude_enu_flu
from dronedream_agent_core.recording import completion_observation_evidence


def _fixture(tmp_path, monkeypatch, verdicts, *, can_turn=True, safety_rejects=False):
    executor, step, record = _capture(tmp_path, monkeypatch)
    base, _ = _modules()
    step.parameters["observation"] = observation.ObservationRequirement(
        objective="去大礼堂外面看看，完了回来", target_node=step.target_node,
    ).model_dump(mode="json")
    step.timeout_seconds = 16.
    monkeypatch.setenv("DRONEDREAM_OBSERVATION_MAP_SHA256", "a" * 64)
    monkeypatch.setenv("DRONEDREAM_OBSERVATION_FLIGHT_ID", "flight-test")
    template = _output(executor, step)
    calls, commands, sources, closes = [], [], [], []
    client = SimpleNamespace(heading=0., observation_provider="offline",
                             observation_turn_authorized=can_turn)

    async def heading(_timeout):
        return client.heading

    async def position(_timeout):
        return SimpleNamespace(north_m=0., east_m=0., down_m=-2.,
                               north_m_s=getattr(client, "speed", 0.),
                               east_m_s=0., down_m_s=0.)

    async def forbidden_send(_setpoint):
        raise AssertionError("the observation driver cannot send around the safety owner")

    client.sample_heading_deg = heading
    client.sample_position_velocity_ned = position
    client.set_position_ned = forbidden_send

    async def refresh(setpoint):
        commands.append((time.monotonic(), setpoint))
        assert (setpoint.north_m, setpoint.east_m, setpoint.down_m) == (0., 0., -2.)
        if safety_rejects and setpoint.yaw_deg > 0.:
            raise base.ExternalSafetyAbort("offline safety veto", world_paused=False)
        client.heading = setpoint.yaw_deg
        return setpoint

    def capture(_parameters, *, minimum_sample_monotonic_seconds):
        # A new frame must follow the settled view even on a coarse Windows clock.
        deadline = time.perf_counter() + 1.
        now = time.monotonic()
        while now <= minimum_sample_monotonic_seconds:
            assert time.perf_counter() < deadline, "capture clock did not advance"
            time.sleep(.001)
            now = time.monotonic()
        unix_ms = int(time.time() * 1000)
        output = deepcopy(template)
        current = record.model_dump(mode="json")
        current.update(recorded_at_unix_ms=unix_ms,
                       recorded_at_monotonic_seconds=now, rgb_sample_monotonic_seconds=now)
        current["sensor_snapshot"]["captured_at_monotonic_seconds"] = now
        pose = current["state"]["rgb_pose_binding"]
        pose.update(rgb_sample_monotonic_seconds=now, source_unix_ms=unix_ms,
                    orientation_world_from_body=native_attitude_enu_flu(
                        0., 0., client.heading).model_dump(mode="json"))
        current.pop("record_sha256")
        current["record_sha256"] = sha256_json(current)
        output.update(capture_record=current, capture_verified_at_unix_ms=unix_ms)
        sources.append((now, client.heading))
        # Use the executor's capture shape, binding all separately copied hashes too.
        for key, value in list(output.items()):
            if value == record.record_sha256:
                output[key] = current["record_sha256"]
        return output

    class Port:
        supports_image_input = True

        def call(self, **kwargs):
            artifact = kwargs["input_artifact"]
            assert kwargs["multimodal"][0]["content_bytes"].startswith(b"\x89PNG")
            calls.append(artifact)
            verdict = verdicts[min(len(calls) - 1, len(verdicts) - 1)]
            action, viewpoint = (verdict if isinstance(verdict, tuple)
                                 else (verdict, "right" if verdict == "reobserve" else None))
            result = observation.ObservationAssessment(
                request_sha256=artifact["request_sha256"], action=action,
                target_node=artifact["requirement"]["target_node"],
                target_match="supported" if action == "accept" else "uncertain",
                image_quality="usable", objective_status=(
                    "sufficient" if action == "accept" else "uncertain"),
                identity_evidence="离线替身的目标匹配说明，不代表真实识别。",
                viewpoint_id=viewpoint,
                findings="离线测试替身：视图判断。", limitations="不代表真实目标识别。",
            )
            return StructuredCallResult(artifact=result, record=_record(
                result, "execution_monitor", artifact))

        def close(self):
            closes.append(True)

    monkeypatch.setattr(observation, "StructuredModelPort", lambda *a, **k: Port())
    monkeypatch.setattr(executor, "_verified_simulation_onboard_rgb_capture", capture)
    args = dict(base=base, client=client, setpoint=base.Setpoint(0., 0., -2., 0.),
                step=step, abort_file=tmp_path / "abort.json", rate_hz=50.,
                runtime_interrupt_probe=None, setpoint_refresh=refresh, run_dir=tmp_path)
    return executor, args, calls, commands, sources, closes


@pytest.mark.parametrize("coarse_clock", [False, True])
def test_model_turns_then_reviews_new_settled_frame_and_accepts(
    tmp_path, monkeypatch, coarse_clock,
):
    if coarse_clock:
        monotonic = time.monotonic
        monkeypatch.setattr(time, "monotonic", lambda: int(monotonic() * 64) / 64)
    executor, args, calls, commands, sources, closes = _fixture(
        tmp_path, monkeypatch, ["reobserve", "accept"])
    output, interruption = asyncio.run(executor._await_runtime_action_while_holding(**args))
    assert interruption is None
    assert len(calls) == 2 and len(sources) == 2 and closes == [True]
    assert sources[1][0] > sources[0][0] and abs(sources[1][1] - 20.) <= 3.
    assert calls[1]["previous_reviews"][0]["action"] == "reobserve"
    measured = calls[1]["view_change"]
    assert measured["requested_yaw_offset_deg"] == 20.
    assert measured["stable_duration_seconds"] >= .4
    assert sources[1][0] > measured["settled_at_monotonic_seconds"]
    assert measured["position_ned_m"] == [0., 0., -2.]
    assert observation.observation_review_confirmed(output)
    assert not args["client"]._observation_heading_active
    assert abs(args["client"].heading) <= 3.
    for (_, before), (_, after) in zip(commands, commands[1:], strict=False):
        assert abs(after.yaw_deg - before.yaw_deg) <= 1.001  # 10 deg/s, 0.1 s stall cap.
    assert len(list((tmp_path / "runtime-actions/observations").glob("*.received.json"))) == 2
    assert len(list((tmp_path / "runtime-actions/observations").glob("*.view.json"))) == 1
    assert output["observation_review"]["restoration"]["requested_yaw_offset_deg"] == 0.


def test_blurred_view_can_settle_and_resample_without_turning(tmp_path, monkeypatch):
    executor, args, calls, commands, sources, _ = _fixture(
        tmp_path, monkeypatch, [("reobserve", "hold"), "accept"])
    output, _ = asyncio.run(executor._await_runtime_action_while_holding(**args))
    assert observation.observation_review_confirmed(output)
    assert len(calls) == len(sources) == 2
    assert all(sp.yaw_deg == 0. for _, sp in commands)
    change = calls[1]["view_change"]
    assert change["requested_yaw_offset_deg"] == 0.
    assert sources[1][0] > change["settled_at_monotonic_seconds"]
    assert output["observation_review"]["restoration"] is None


@pytest.mark.parametrize(("field", "value"), [
    ("target_match", "uncertain"), ("target_match", "different"),
    ("target_match", "not-visible"), ("image_quality", "unclear"),
    ("objective_status", "insufficient"), ("objective_status", "uncertain"),
])
def test_accept_needs_target_quality_and_observation_purpose(tmp_path, monkeypatch, field, value):
    executor, args, calls, commands, sources, _ = _fixture(tmp_path, monkeypatch, ["accept"])
    port = observation.StructuredModelPort()
    original = port.call

    def incomplete(**kwargs):
        result = original(**kwargs)
        setattr(result.artifact, field, value)
        result.record.output_sha256 = sha256_json(result.artifact)
        return result

    port.call = incomplete
    monkeypatch.setattr(observation, "StructuredModelPort", lambda *a, **k: port)
    output, _ = asyncio.run(executor._await_runtime_action_while_holding(**args))
    assert len(calls) == len(sources) == 1
    assert all(sp.yaw_deg == 0. for _, sp in commands)
    assert output["observation_review"]["issue_code"] == "OBSERVATION_CRITERIA_UNCONFIRMED"
    assert output["observation_review"]["rounds"][0]["assessment"]["action"] == "accept"
    assert not observation.observation_review_confirmed(output)


@pytest.mark.parametrize("action", ["accept", "reobserve"])
def test_review_of_old_target_cannot_authorize_new_turn(tmp_path, monkeypatch, action):
    executor, args, _, commands, sources, _ = _fixture(tmp_path, monkeypatch, [action])
    port = observation.StructuredModelPort()
    original = port.call

    def old_target(**kwargs):
        result = original(**kwargs)
        result.artifact.target_node = "superseded-target"
        result.record.output_sha256 = sha256_json(result.artifact)
        return result

    port.call = old_target
    monkeypatch.setattr(observation, "StructuredModelPort", lambda *a, **k: port)
    output, _ = asyncio.run(executor._await_runtime_action_while_holding(**args))
    assert len(sources) == 1 and all(sp.yaw_deg == 0. for _, sp in commands)
    assert output["observation_review"]["issue_code"] == "OBSERVATION_REVIEW_BINDING_INVALID"


@pytest.mark.parametrize("legacy_context", [False, True])
def test_current_target_reaches_final_review_and_receipt_binding(
    tmp_path, monkeypatch, legacy_context,
):
    from test_execution_receipts import _prepared_with_one_runtime_action

    executor, args, _, _, _, _ = _fixture(tmp_path, monkeypatch, ["accept"])
    step = args["step"]
    requirement = observation.ObservationRequirement.model_validate(step.parameters["observation"])
    step.target_node = "new-hall-exterior"
    step.parameters["observation"] = requirement.for_target(step.target_node).model_dump(
        mode="json")
    if legacy_context:
        for field in ("original_target_node", "target_label", "target_aliases"):
            step.parameters["observation"].pop(field)
    started = datetime.now(UTC)
    output, _ = asyncio.run(executor._await_runtime_action_while_holding(**args))
    prepared = _prepared_with_one_runtime_action()
    prepared.runtime_actions.steps = [step]
    receipt = RuntimeActionExecutionReceipt(
        execution_contract_sha256=sha256_json(prepared.runtime_actions),
        step_sha256=sha256_json(step), step_id=step.step_id, task_id=step.task_id,
        action=step.action, adapter_id=step.adapter_id, runtime_executor=step.runtime_executor,
        status="accepted", attempts=1, started_at=started, completed_at=datetime.now(UTC),
        output=output, observed_success_evidence=step.required_success_evidence,
        deterministic_gates={"driver_confirmed": True},
    )
    path = tmp_path / "runtime-actions/receipts/action-001.receipt.json"
    path.parent.mkdir(parents=True)
    path.write_text(receipt.model_dump_json(), encoding="utf-8")
    receipts, _ = _load_runtime_action_receipts(prepared, tmp_path)
    scope, _ = completion_observation_evidence(
        receipts, dataset_root=tmp_path / "dataset", semantic_sha256="a" * 64,
        flight_id="flight-test", supports_image_input=True,
    )
    assert scope["issue_codes"] == []
    target = scope["frames"][0]["inflight_observation"]["requirement"]
    assert target["target_node"] == "new-hall-exterior"
    assert target["original_target_node"] == (None if legacy_context else "hall-exterior")
    if legacy_context:
        assert "target_label" not in step.parameters["observation"]
    receipt.output["observation_review"]["requirement"]["target_node"] = "hall-exterior"
    path.write_text(receipt.model_dump_json(), encoding="utf-8")
    with pytest.raises(PreparedMissionBindingError, match="observation_lifecycle_present"):
        _load_runtime_action_receipts(prepared, tmp_path)


def test_unstable_hover_cannot_supply_a_second_view(tmp_path, monkeypatch):
    executor, args, calls, _, sources, _ = _fixture(
        tmp_path, monkeypatch, [("reobserve", "hold"), "accept"])
    port = observation.StructuredModelPort()
    original = port.call

    def drift_after_first_image(**kwargs):
        result = original(**kwargs)
        args["client"].speed = 1.
        return result

    port.call = drift_after_first_image
    monkeypatch.setattr(observation, "StructuredModelPort", lambda *a, **k: port)
    args["step"].timeout_seconds = .8
    with pytest.raises(TimeoutError):
        asyncio.run(executor._await_runtime_action_while_holding(**args))
    assert len(calls) == len(sources) == 1


def test_repeated_source_is_not_reviewed_as_a_fresh_view(tmp_path, monkeypatch):
    executor, args, calls, _, _, _ = _fixture(
        tmp_path, monkeypatch, [("reobserve", "hold"), "accept"])
    original = executor._verified_simulation_onboard_rgb_capture
    first = []

    def replay(*a, **kwargs):
        if not first:
            first.append(original(*a, **kwargs))
        return deepcopy(first[0])

    monkeypatch.setattr(executor, "_verified_simulation_onboard_rgb_capture", replay)
    output, _ = asyncio.run(executor._await_runtime_action_while_holding(**args))
    assert len(calls) == 1
    assert output["observation_review"]["issue_code"] == "OBSERVATION_NEW_SOURCE_FRAME_REQUIRED"
    assert not observation.observation_review_confirmed(output)


def test_slow_view_receipt_write_does_not_block_hold_or_user_amendment(tmp_path, monkeypatch):
    import threading

    executor, args, calls, commands, sources, _ = _fixture(
        tmp_path, monkeypatch, [("reobserve", "hold"), "accept"])
    original = observation.publish_runtime_json
    entered, release, stop = threading.Event(), threading.Event(), threading.Event()
    interruption = executor.RuntimeInterruptDetected(
        SimpleNamespace(message_id="runtime-msg-offline"), tmp_path / "claimed.json",
        datetime.now(UTC),
    )
    args["runtime_interrupt_probe"] = lambda: interruption if stop.is_set() else None

    def blocked(path, payload):
        if path.name.endswith(".view.json"):
            entered.set()
            assert release.wait(2.)
        original(path, payload)

    monkeypatch.setattr(observation, "publish_runtime_json", blocked)

    async def run():
        task = asyncio.create_task(executor._await_runtime_action_while_holding(**args))
        assert await asyncio.to_thread(entered.wait, 1.5)
        previous_count = len(commands)
        await asyncio.sleep(.1)
        assert len(commands) > previous_count
        stop.set()
        with pytest.raises(executor.RuntimeInterruptDetected):
            await asyncio.wait_for(task, .5)
        count = len(commands)
        release.set()
        await asyncio.sleep(.1)
        assert len(commands) == count

    try:
        asyncio.run(run())
    finally:
        release.set()
    assert len(calls) == len(sources) == 1


@pytest.mark.parametrize("field", ["earlier_review", "measured_change", "source_order"])
def test_final_accept_cannot_hide_a_broken_observation_chain(tmp_path, monkeypatch, field):
    executor, args, _, _, _, _ = _fixture(
        tmp_path, monkeypatch, [("reobserve", "hold"), "accept"])
    output, _ = asyncio.run(executor._await_runtime_action_while_holding(**args))
    assert observation.observation_review_confirmed(output)
    rounds = output["observation_review"]["rounds"]
    if field == "earlier_review":
        rounds[0]["record"]["input_sha256"] = "f" * 64
    else:
        request = rounds[1]["request"]
        if field == "measured_change":
            request["view_change"]["measured_heading_ned_deg"] = 90.
        else:
            request["observation_evidence_scope"]["frames"][0]["pose"][
                "rgb_sample_monotonic_seconds"] = request["view_change"][
                    "settled_at_monotonic_seconds"]
        # Keep the call envelope consistent so this exercises measured facts,
        # not just a generic content-hash failure.
        request.pop("request_sha256")
        request["request_sha256"] = sha256_json(request)
        rounds[1]["assessment"]["request_sha256"] = request["request_sha256"]
        rounds[1]["record"]["input_sha256"] = sha256_json(request)
        rounds[1]["record"]["output_sha256"] = sha256_json(rounds[1]["assessment"])
    assert not observation.observation_review_confirmed(output)


def test_view_turn_wraps_heading_without_long_rotation(tmp_path, monkeypatch):
    executor, args, _, commands, sources, _ = _fixture(
        tmp_path, monkeypatch, ["reobserve", "accept"])
    args["setpoint"] = args["base"].Setpoint(0., 0., -2., 179.)
    args["client"].heading = 179.
    output, _ = asyncio.run(executor._await_runtime_action_while_holding(**args))
    assert observation.observation_review_confirmed(output)
    assert abs((sources[1][1] - 199. + 180.) % 360. - 180.) <= 3.
    for (_, before), (_, after) in zip(commands, commands[1:], strict=False):
        assert abs((after.yaw_deg - before.yaw_deg + 180.) % 360. - 180.) <= 1.001


@pytest.mark.parametrize("can_turn", [False, True])
def test_reobservation_budget_cannot_pass_uncertain_goal(tmp_path, monkeypatch, can_turn):
    executor, args, calls, commands, sources, _ = _fixture(
        tmp_path, monkeypatch, ["reobserve"], can_turn=can_turn)
    output, _ = asyncio.run(executor._await_runtime_action_while_holding(**args))
    assert len(calls) == (3 if can_turn else 1)
    assert output["confirmed"] is True  # Actual camera acquisition remains a fact.
    assert not observation.observation_review_confirmed(output)
    assert output["observation_review"]["status"] == "unconfirmed"
    if not can_turn:
        assert len(sources) == 1 and all(sp.yaw_deg == 0. for _, sp in commands)
    with pytest.raises(PreparedMissionBindingError, match="GOAL_UNCONFIRMED"):
        _validate_completion_observations(CompletionAssessment(accepted=True), {
            "observation_evidence_scope": {"issue_codes": ["INFLIGHT_OBSERVATION_UNCONFIRMED"]},
        })


def test_safety_veto_cancels_turn_without_second_capture(tmp_path, monkeypatch):
    executor, args, calls, _, sources, closes = _fixture(
        tmp_path, monkeypatch, ["reobserve", "accept"], safety_rejects=True)
    with pytest.raises(args["base"].ExternalSafetyAbort):
        asyncio.run(executor._await_runtime_action_while_holding(**args))
    assert len(calls) == len(sources) == 1 and closes == [True]
    assert not args["client"]._observation_heading_active


@pytest.mark.parametrize("decision", ["accept", "reobserve"])
def test_user_amendment_retires_observation_before_adoption(tmp_path, monkeypatch, decision):
    executor, args, calls, commands, sources, closes = _fixture(
        tmp_path, monkeypatch, [decision])
    interruption = executor.RuntimeInterruptDetected(
        SimpleNamespace(message_id="runtime-msg-offline"), tmp_path / "claimed.json",
        datetime.now(UTC),
    )
    args["runtime_interrupt_probe"] = lambda: interruption if calls else None
    with pytest.raises(executor.RuntimeInterruptDetected):
        asyncio.run(executor._await_runtime_action_while_holding(**args))
    assert len(sources) == 1 and closes == [True]
    assert all(sp.yaw_deg == 0. for _, sp in commands)
    assert not args["client"]._observation_heading_active


@pytest.mark.parametrize("timeout", [False, True])
def test_late_model_after_cancellation_cannot_turn_or_complete(tmp_path, monkeypatch, timeout):
    import threading

    executor, args, calls, commands, sources, closes = _fixture(
        tmp_path, monkeypatch, ["accept"])
    port = observation.StructuredModelPort()
    real_call = port.call
    entered, release = threading.Event(), threading.Event()

    def delayed(**kwargs):
        entered.set()
        assert release.wait(2.)
        return real_call(**kwargs)

    port.call = delayed
    monkeypatch.setattr(observation, "StructuredModelPort", lambda *a, **k: port)
    if timeout:
        args["step"].timeout_seconds = .7

    async def run():
        task = asyncio.create_task(executor._await_runtime_action_while_holding(**args))
        assert await asyncio.to_thread(entered.wait, 1.)
        if not timeout:
            task.cancel()
        with pytest.raises(TimeoutError if timeout else asyncio.CancelledError):
            await task
        count = len(commands)
        release.set()
        await asyncio.sleep(.1)
        assert len(commands) == count

    try:
        asyncio.run(run())
    finally:
        release.set()
    assert closes == [True] and len(sources) == 1
    assert all(sp.yaw_deg == 0. for _, sp in commands)
    assert not args["client"]._observation_heading_active


def test_review_binding_rejects_wrong_input_hash(tmp_path, monkeypatch):
    executor, args, _, commands, _, _ = _fixture(tmp_path, monkeypatch, ["accept"])
    port = observation.StructuredModelPort()
    original = port.call

    def corrupt(**kwargs):
        result = original(**kwargs)
        result.record.input_sha256 = "f" * 64
        return result

    port.call = corrupt
    monkeypatch.setattr(observation, "StructuredModelPort", lambda *a, **k: port)
    output, _ = asyncio.run(executor._await_runtime_action_while_holding(**args))
    assert not observation.observation_review_confirmed(output)
    assert output["observation_review"]["issue_code"] == "OBSERVATION_REVIEW_BINDING_INVALID"
    assert all(sp.yaw_deg == 0. for _, sp in commands)


def _direct_review(tmp_path, monkeypatch, verdicts):
    executor, args, calls, _, sources, _ = _fixture(tmp_path, monkeypatch, verdicts)
    changes = []

    async def capture():
        return executor._verified_simulation_onboard_rgb_capture(
            args["step"].parameters, minimum_sample_monotonic_seconds=time.monotonic())

    async def change(offset):
        changes.append(offset)
        args["client"].heading = offset
        return dict(requested_yaw_offset_deg=offset, origin_heading_ned_deg=0.,
                    target_heading_ned_deg=offset, measured_heading_ned_deg=offset,
                    position_ned_m=[0., 0., -2.], position_error_m=0., speed_mps=0.,
                    stable_duration_seconds=.4, settled_at_monotonic_seconds=time.monotonic())

    kwargs = dict(step=args["step"], capture=capture, change_view=change, provider="offline",
                  run_dir=tmp_path, dataset_root=tmp_path / "dataset",
                  semantic_sha256="a" * 64, flight_id="flight-test")
    return kwargs, calls, sources, changes


def _rebind_reviews(output):
    previous = []
    for item in output["observation_review"]["rounds"]:
        request = item["request"]
        request["previous_reviews"] = deepcopy(previous)
        request.pop("request_sha256")
        request["request_sha256"] = sha256_json(request)
        item["assessment"]["request_sha256"] = request["request_sha256"]
        item["record"]["input_sha256"] = sha256_json(request)
        item["record"]["output_sha256"] = sha256_json(item["assessment"])
        previous.append(deepcopy(item["assessment"]))


def test_other_model_role_cannot_authorize_an_observation_turn(tmp_path, monkeypatch):
    kwargs, calls, sources, changes = _direct_review(tmp_path, monkeypatch, ["reobserve", "accept"])
    port = observation.StructuredModelPort()
    original = port.call

    def wrong_role(**args):
        result = original(**args)
        result.record.role = "completion_verifier"
        return result

    port.call = wrong_role
    monkeypatch.setattr(observation, "StructuredModelPort", lambda *a, **k: port)
    output = asyncio.run(observation.observe_camera_action(**kwargs))
    assert output["observation_review"]["status"] == "unconfirmed"
    assert len(calls) == len(sources) == 1 and all(offset == 0 for offset in changes)


def test_observation_target_must_match_its_action_before_capture(tmp_path, monkeypatch):
    kwargs, calls, sources, _ = _direct_review(tmp_path, monkeypatch, ["accept"])
    kwargs["step"].parameters["observation"]["target_node"] = "another-building"
    with pytest.raises(ValueError, match="TARGET"):
        asyncio.run(observation.observe_camera_action(**kwargs))
    assert calls == sources == []


def test_view_receipt_must_match_the_selected_offset_before_resampling(tmp_path, monkeypatch):
    kwargs, _, sources, _ = _direct_review(tmp_path, monkeypatch, ["reobserve", "accept"])
    original = kwargs["change_view"]

    async def wrong_view(offset):
        return await original(40. if offset else 0.)

    kwargs["change_view"] = wrong_view
    with pytest.raises(RuntimeError, match="VIEWPOINT"):
        asyncio.run(observation.observe_camera_action(**kwargs))
    assert len(sources) == 1


def test_new_timestamp_cannot_hide_an_image_facing_the_old_direction(tmp_path, monkeypatch):
    kwargs, calls, sources, _ = _direct_review(tmp_path, monkeypatch, ["reobserve", "accept"])
    original = kwargs["capture"]

    async def wrong_pose():
        output = await original()
        record = output["capture_record"]
        record["state"]["rgb_pose_binding"]["orientation_world_from_body"] = (
            native_attitude_enu_flu(0., 0., 0.).model_dump(mode="json"))
        record.pop("record_sha256")
        record["record_sha256"] = sha256_json(record)
        output["record_sha256"] = record["record_sha256"]
        return output

    kwargs["capture"] = wrong_pose
    output = asyncio.run(observation.observe_camera_action(**kwargs))
    assert output["observation_review"]["status"] == "unconfirmed"
    assert len(calls) == 1 and len(sources) == 2


@pytest.mark.parametrize("field", ["pose", "flight_id", "semantic_map_sha256"])
def test_final_image_metadata_must_match_the_capture_record(tmp_path, monkeypatch, field):
    kwargs, _, _, _ = _direct_review(tmp_path, monkeypatch, ["accept"])
    output = asyncio.run(observation.observe_camera_action(**kwargs))
    frame = output["observation_review"]["rounds"][0]["request"][
        "observation_evidence_scope"]["frames"][0]
    if field == "pose":
        frame["pose"]["position_world_enu_m"]["x"] += 500.
    else:
        frame[field] = "other-flight" if field == "flight_id" else "f" * 64
    _rebind_reviews(output)
    assert not observation.observation_review_confirmed(output)


def test_final_review_respects_the_prepared_view_budget(tmp_path, monkeypatch):
    kwargs, _, _, _ = _direct_review(tmp_path, monkeypatch, [("reobserve", "hold"), "accept"])
    output = asyncio.run(observation.observe_camera_action(**kwargs))
    review = output["observation_review"]
    review["requirement"]["maximum_views"] = 1
    for item in review["rounds"]:
        item["request"]["requirement"]["maximum_views"] = 1
    _rebind_reviews(output)
    assert not observation.observation_review_confirmed(output)


@pytest.mark.parametrize("fault", ["missing", "wrong-origin"])
def test_final_review_requires_a_bound_heading_restoration(tmp_path, monkeypatch, fault):
    kwargs, _, _, _ = _direct_review(tmp_path, monkeypatch, ["reobserve", "accept"])
    output = asyncio.run(observation.observe_camera_action(**kwargs))
    if fault == "missing":
        output["observation_review"]["restoration"] = None
    else:
        restoration = output["observation_review"]["restoration"]
        for key in ("origin_heading_ned_deg", "target_heading_ned_deg", "measured_heading_ned_deg"):
            restoration[key] += 30.
    assert not observation.observation_review_confirmed(output)


def test_malformed_review_is_unconfirmed_without_crashing_completion(tmp_path, monkeypatch):
    from test_camera import _observation_input, _observation_receipt

    receipt = _observation_receipt(tmp_path, monkeypatch)
    receipt.output["observation_review"] = {"status": "verified", "rounds": None}
    scope, _ = _observation_input(tmp_path, [receipt])
    assert "INFLIGHT_OBSERVATION_UNCONFIRMED" in scope["issue_codes"]


def test_initial_view_waits_for_a_stable_aircraft(tmp_path, monkeypatch):
    executor, args, calls, _, sources, _ = _fixture(tmp_path, monkeypatch, ["accept"])
    args["client"].speed = 1.
    args["step"].timeout_seconds = .15
    with pytest.raises(TimeoutError):
        asyncio.run(executor._await_runtime_action_while_holding(**args))
    assert calls == sources == []


def test_amendment_after_refresh_cancels_observation_immediately(tmp_path, monkeypatch):
    executor, args, _, _, _, _ = _fixture(tmp_path, monkeypatch, ["accept"])
    interruption = executor.RuntimeInterruptDetected(
        SimpleNamespace(message_id="runtime-msg-offline"), tmp_path / "claimed.json",
        datetime.now(UTC))
    probes, effects = [], []

    def probe():
        probes.append(True)
        return interruption if len(probes) == 3 else None

    async def delayed(**kwargs):
        await asyncio.sleep(.15)
        effects.append("old-observation-continued")
        return {"confirmed": True}

    args["runtime_interrupt_probe"] = probe
    monkeypatch.setattr(executor, "_invoke_runtime_action_driver", delayed)
    with pytest.raises(executor.RuntimeInterruptDetected):
        asyncio.run(executor._await_runtime_action_while_holding(**args))
    assert effects == []
