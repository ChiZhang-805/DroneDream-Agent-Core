"""Capture provenance and real execution boundaries; no visual recognition is simulated."""

import asyncio
import hashlib
from copy import deepcopy
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from test_execution_receipts import _prepared_with_one_runtime_action
from test_payload_transition import _color_png, _modules
from test_recording import _frame, _snapshot

from dronedream_agent_core.contracts import (
    CompletionAssessment,
    CompletionObservationAssessment,
    RuntimeActionExecutionReceipt,
    RuntimeActionExecutionStep,
)
from dronedream_agent_core.execution import (
    PreparedMissionBindingError,
    _load_runtime_action_receipts,
    _validate_completion_observations,
)
from dronedream_agent_core.hashing import sha256_json
from dronedream_agent_core.recording import (
    RuntimeMultimodalDatasetRecorder,
    bind_rgb_capture_pose,
    completion_observation_evidence,
    rgb_capture_success_evidence,
)
from dronedream_agent_core.sensor_contracts import (
    RuntimeSensorStatus,
    oakd_lite_depth_sensor_contract,
)


def _rgb_mount():
    return oakd_lite_depth_sensor_contract().model_copy(update={
        "sensor_id": "oakd-lite-forward-rgb", "minimum_range_m": .1, "maximum_range_m": 100.})


def _capture(tmp_path, monkeypatch, rgb=None):
    _, executor = _modules()
    step = RuntimeActionExecutionStep(
        step_id="action-001", task_id="observe-hall", action="inspection.capture-rgb",
        target_node="hall-exterior", trigger="checkpoint", checkpoint_id="checkpoint-001",
        runtime_executor="native.sensor.capture-rgb", adapter_id="runtime.camera",
        driver="mavsdk-camera", parameters={"command": "take_photo", "component_id": 100},
        required_success_evidence=["image captured", "pose bound", "timestamp bound"],
        max_attempts=1, fallback="hold", timeout_seconds=1.0, authority="simulate",
    )
    pose = {
        "sensor_id": "oakd-lite-forward-rgb", "rgb_sample_monotonic_seconds": 10.0,
        "source_unix_ms": 10000, "alignment_clock": "source", "receive_skew_ms": 10,
        "position_world_enu_m": {"x": 1., "y": 2., "z": 3.},
        "orientation_world_from_body": {"w": 1., "x": 0., "y": 0., "z": 0.},
        "covariance_m2": .01, "native_pose_binding_sha256": "f" * 64,
        "optical_mount": _rgb_mount().model_dump(mode="json"),
    }
    snapshot = _snapshot()
    snapshot.statuses.append(RuntimeSensorStatus(
        sensor_id=pose["sensor_id"], modality="rgb-camera", required_for_motion=False,
        latest_sequence=1, sample_age_seconds=.01, health="healthy"))
    snapshot.active_sensor_ids.append(pose["sensor_id"])
    recorder = RuntimeMultimodalDatasetRecorder(tmp_path / "dataset", flight_id="flight-test",
                                               map_sha256="a" * 64)
    record = recorder.record(rgb_png=_color_png() if rgb is None else rgb, frame=_frame(),
        sensor_snapshot=snapshot, recorded_at_unix_ms=10010,
        recorded_at_monotonic_seconds=10.01, rgb_sample_monotonic_seconds=10.0,
        state={"rgb_pose_binding": pose})
    monkeypatch.setenv("DRONEDREAM_SIMULATION_ONBOARD_RGB_DATASET", str(tmp_path / "dataset"))
    return executor, step, record


def _output(executor, step):
    result = executor._verified_simulation_onboard_rgb_capture(step.parameters, now_unix_ms=10100)
    result["action_step_sha256"] = sha256_json(step)
    return result


@pytest.mark.parametrize("minimum_source", [10.0, 10.1])
def test_capture_rejects_prior_frame_and_preserves_pose(tmp_path, monkeypatch, minimum_source):
    executor, step, _ = _capture(tmp_path, monkeypatch)
    assert executor._verified_simulation_onboard_rgb_capture(step.parameters,
        now_unix_ms=10100, minimum_sample_monotonic_seconds=minimum_source) is None
    assert executor._verified_simulation_onboard_rgb_capture(step.parameters,
        now_unix_ms=10100, minimum_sample_monotonic_seconds=9.9) is not None
    result = _output(executor, step)
    assert rgb_capture_success_evidence(result, step_sha256=sha256_json(step),
        started_at_unix_ms=9900, completed_at_unix_ms=10200) == step.required_success_evidence
    assert result["capture_record"]["state"]["rgb_pose_binding"]["position_world_enu_m"]["x"] == 1.


def _observation_receipt(tmp_path, monkeypatch):
    executor, step, _ = _capture(tmp_path, monkeypatch)
    return RuntimeActionExecutionReceipt(
        execution_contract_sha256="a" * 64, step_sha256=sha256_json(step),
        step_id=step.step_id, task_id=step.task_id, action=step.action, adapter_id=step.adapter_id,
        runtime_executor=step.runtime_executor, status="accepted", attempts=1,
        started_at=datetime.fromtimestamp(9.9, UTC), completed_at=datetime.fromtimestamp(10.2, UTC),
        output=_output(executor, step), observed_success_evidence=step.required_success_evidence,
        deterministic_gates={"driver_confirmed": True, "required_evidence_observed": True},
    )


def _observation_input(tmp_path, receipts, **overrides):
    kwargs = dict(dataset_root=tmp_path / "dataset", semantic_sha256="a" * 64,
                  flight_id="flight-test", supports_image_input=True)
    return completion_observation_evidence(receipts, **{**kwargs, **overrides})


def test_corrupt_png_does_not_crash_completion(tmp_path, monkeypatch):
    receipt = _observation_receipt(tmp_path, monkeypatch)
    output = receipt.output
    record = output["capture_record"]
    content = bytearray((tmp_path / "dataset" / record["rgb_relative_path"]).read_bytes())
    chunk = content.index(b"IDAT")
    length = int.from_bytes(content[chunk - 4:chunk], "big")
    content[chunk + 4 + length] ^= 1  # Keep valid PNG structure, corrupt the chunk CRC.
    digest = hashlib.sha256(content).hexdigest()
    record["rgb_sha256"], record["rgb_relative_path"] = digest, f"rgb/{digest}.png"
    record.pop("record_sha256")
    record["record_sha256"] = sha256_json(record)
    output.update(frame_sha256=digest, record_sha256=record["record_sha256"])
    (tmp_path / "dataset" / record["rgb_relative_path"]).write_bytes(content)
    scope, media = _observation_input(tmp_path, [receipt])
    assert media == [] and scope["unreviewed_action_count"] == 1


@pytest.mark.parametrize("health", ["healthy", "degraded"])
def test_capture_uses_the_recorded_sensor(tmp_path, monkeypatch, health):
    executor, step, record = _capture(tmp_path, monkeypatch)
    other = record.sensor_snapshot.statuses[-1].model_copy(update={
        "sensor_id": "optional-side-camera", "health": health}, deep=True)
    record.sensor_snapshot.statuses.insert(0, other)
    record.sensor_snapshot.active_sensor_ids.append(other.sensor_id)
    value = record.model_dump(mode="json")
    value.pop("record_sha256")
    value["record_sha256"] = sha256_json(value)
    import json
    (tmp_path / "dataset/records.jsonl").write_text(json.dumps(value) + "\n", encoding="utf-8")
    output = _output(executor, step)
    assert output["sensor_id"] == "oakd-lite-forward-rgb"
    assert rgb_capture_success_evidence(output, step_sha256=sha256_json(step))


def test_completion_freezes_real_pixels_and_capture_pose(tmp_path, monkeypatch):
    from dronedream_agent_core.model_harness.model_port import StructuredModelPort

    receipt = _observation_receipt(tmp_path, monkeypatch)
    scope, media = _observation_input(tmp_path, [receipt])
    frame = scope["frames"][0]
    assert scope["image_pixels_supplied_to_this_review"]
    assert scope["unreviewed_action_count"] == 0
    assert frame["receipt_sha256"] == sha256_json(receipt)
    assert frame["pose"]["position_world_enu_m"] == {"x": 1., "y": 2., "z": 3.}
    assert frame["image_sha256"] == hashlib.sha256(media[0]["content_bytes"]).hexdigest()
    # Exercise the real wire encoder: a media descriptor alone is not transmission evidence.
    assert StructuredModelPort._media_data_url(media[0]).startswith("data:image/png;base64,")
    path = tmp_path / "dataset" / receipt.output["capture_record"]["rgb_relative_path"]
    frozen = media[0]["content_bytes"]
    path.write_bytes(b"changed after input freeze")
    assert media[0]["content_bytes"] == frozen
    later_scope, later_media = _observation_input(tmp_path, [receipt])
    assert later_scope["unreviewed_action_count"] == 1
    assert not later_media


@pytest.mark.parametrize("change", [
    "missing", "bytes", "flight", "map", "ack", "clock", "nonimage", "text-only", "budget",
])
def test_completion_cannot_see_missing_or_unbound_images(tmp_path, monkeypatch, change):
    import dronedream_agent_core.recording as dataset

    receipt = _observation_receipt(tmp_path, monkeypatch)
    record = receipt.output["capture_record"]
    path = tmp_path / "dataset" / record["rgb_relative_path"]
    overrides = {}
    if change == "missing":
        path.unlink()  # Only this test's generated PNG, never project assets.
    elif change == "bytes":
        path.write_bytes(b"changed")
    elif change == "flight":
        overrides["flight_id"] = "another-flight"
    elif change == "map":
        overrides["semantic_sha256"] = "b" * 64
    elif change == "ack":
        receipt.output = {"confirmed": True, "transport": "mavsdk-camera"}
    elif change == "clock":
        receipt.started_at = datetime.fromtimestamp(10.1, UTC)
    elif change == "text-only":
        overrides["supports_image_input"] = False
    elif change == "budget":
        monkeypatch.setattr(dataset, "COMPLETION_OBSERVATION_MAX_BYTES", 1)
    else:
        content = b"not an image"
        digest = hashlib.sha256(content).hexdigest()
        record["rgb_sha256"] = receipt.output["frame_sha256"] = digest
        record["rgb_relative_path"] = f"rgb/{digest}.png"
        (tmp_path / "dataset" / record["rgb_relative_path"]).write_bytes(content)
        record.pop("record_sha256")
        record["record_sha256"] = sha256_json(record)
        receipt.output["record_sha256"] = record["record_sha256"]
    scope, media = _observation_input(tmp_path, [receipt], **overrides)
    assert not media
    assert not scope["image_pixels_supplied_to_this_review"]
    assert scope["capture_action_count"] == scope["unreviewed_action_count"] == 1
    assert scope["issue_codes"]
    with pytest.raises(PreparedMissionBindingError, match="GOAL_UNCONFIRMED"):
        _validate_completion_observations(
            CompletionAssessment(accepted=True), {"observation_evidence_scope": scope})


def test_completion_bounds_capture_review_and_deduplicates_pixels(tmp_path, monkeypatch):
    receipt = _observation_receipt(tmp_path, monkeypatch)
    receipts = [receipt.model_copy(deep=True, update={"step_id": f"action-{index}"})
                for index in range(9)]
    scope, media = _observation_input(tmp_path, receipts)
    assert len(scope["frames"]) == 8
    assert len(media) == 1
    assert scope["unreviewed_action_count"] == 1
    assert scope["issue_codes"] == ["COMPLETION_OBSERVATION_BUDGET_EXCEEDED"]


@pytest.mark.parametrize("case", ["sufficient", "uncertain", "missing", "duplicate", "invented"])
def test_completion_observation_must_cite_supplied_evidence(tmp_path, monkeypatch, case):
    receipt = _observation_receipt(tmp_path, monkeypatch)
    scope, _ = _observation_input(tmp_path, [receipt])
    frame = scope["frames"][0]
    observation = CompletionObservationAssessment(
        step_id=frame["step_id"], record_sha256=frame["record_sha256"],
        image_sha256=frame["image_sha256"],
        status="uncertain" if case == "uncertain" else "sufficient",
        findings="Offline fixture only: a color image is present.",
        limitations="No real recognition.",
    )
    if case == "invented":
        observation.image_sha256 = "c" * 64
    observations = [] if case == "missing" else [observation] * (2 if case == "duplicate" else 1)
    assessment = CompletionAssessment(accepted=True, observations=observations)
    if case == "sufficient":
        _validate_completion_observations(assessment, {"observation_evidence_scope": scope})
    else:
        with pytest.raises(PreparedMissionBindingError, match="COMPLETION_OBSERVATION"):
            _validate_completion_observations(assessment, {"observation_evidence_scope": scope})
    if case == "uncertain":
        assessment.accepted = False
        _validate_completion_observations(assessment, {"observation_evidence_scope": scope})


@pytest.mark.parametrize("verdict", ["sufficient", "uncertain", "invented"])
def test_completion_model_receives_pixels_and_records_its_visual_assessment(
    tmp_path, monkeypatch, verdict,
):
    from test_execution_integrity import _record

    import dronedream_agent_core.execution as execution
    from dronedream_agent_core.context import ContextStore
    from dronedream_agent_core.evidence import EvidenceChain
    from dronedream_agent_core.model_harness.model_port import (
        StructuredCallResult,
        StructuredModelPort,
    )

    receipt = _observation_receipt(tmp_path, monkeypatch)
    scope, media = _observation_input(tmp_path, [receipt])
    artifact = {"observation_evidence_scope": scope}
    closed = []

    class Port:
        def call(self, **kwargs):
            assert kwargs["multimodal"][0]["content_bytes"] == media[0]["content_bytes"]
            assert StructuredModelPort._media_data_url(kwargs["multimodal"][0]).startswith(
                "data:image/png;base64,")
            frame = kwargs["input_artifact"]["observation_evidence_scope"]["frames"][0]
            assessment = CompletionAssessment(
                accepted=verdict != "uncertain", observations=[CompletionObservationAssessment(
                    step_id=frame["step_id"], record_sha256=frame["record_sha256"],
                    image_sha256="b" * 64 if verdict == "invented" else frame["image_sha256"],
                    status="uncertain" if verdict == "uncertain" else "sufficient",
                    findings="Offline fixture: color frame received.",
                    limitations="No semantic recognition tested.",
                )])
            return StructuredCallResult(artifact=assessment, record=_record(
                assessment, "completion_verifier", kwargs["input_artifact"]))

        def close(self):
            closed.append(True)

    monkeypatch.setattr(execution, "StructuredModelPort", lambda *args, **kwargs: Port())
    chain = EvidenceChain(tmp_path / "visual-completion.jsonl")
    context = ContextStore(tmp_path / "visual-context.sqlite")
    kwargs = dict(provider="offline", timeout_seconds=1, instructions="Offline fixture.",
                  artifact=artifact, multimodal=media, context_id="test-visual",
                  conversation_id="test-visual", chain=chain, context_store=context)
    try:
        if verdict == "invented":
            with pytest.raises(PreparedMissionBindingError, match="REFERENCE_INVALID"):
                execution._invoke_completion_verifier(**kwargs)
        else:
            result = execution._invoke_completion_verifier(**kwargs)
            assert result.artifact.accepted is (verdict == "sufficient")
            assert result.artifact.observations[0].status == verdict
        assert chain.read()[0].event_type == "model.completion_verifier.received"
        assert closed == [True]
    finally:
        context.close()


@pytest.mark.parametrize("change", [
    "ack", "step", "hash", "pose", "mount", "clock", "old", "future", "unhealthy",
])
def test_capture_evidence_cannot_be_relabelled_as_success(tmp_path, monkeypatch, change):
    executor, step, _ = _capture(tmp_path, monkeypatch)
    output = _output(executor, step)
    started, completed = 9900, 10200
    if change == "ack":
        output = {"confirmed": True, "transport": "mavsdk-camera"}
    elif change == "step":
        output["action_step_sha256"] = "0" * 64
    elif change == "hash":
        output["capture_record"]["state"]["rgb_pose_binding"]["source_unix_ms"] = 9000
    elif change in {"pose", "mount", "clock", "unhealthy"}:
        record = output["capture_record"]
        if change == "pose":
            record["state"]["rgb_pose_binding"]["rgb_sample_monotonic_seconds"] = 9.0
        elif change == "mount":
            record["state"]["rgb_pose_binding"]["optical_mount"]["sensor_id"] = "depth"
        elif change == "clock":
            record["recorded_at_unix_ms"] += 50
        else:
            record["sensor_snapshot"]["ready_for_motion"] = False
        record.pop("record_sha256")
        record["record_sha256"] = sha256_json(record)
        output["record_sha256"] = record["record_sha256"]
    elif change == "old":
        started = 10001
    elif change == "future":
        completed = 10050
    assert not rgb_capture_success_evidence(output, step_sha256=sha256_json(step),
        started_at_unix_ms=started, completed_at_unix_ms=completed)


def test_capture_rejects_nonimage_even_when_hash_matches(tmp_path, monkeypatch):
    executor, step, _ = _capture(tmp_path, monkeypatch, rgb=b"not a PNG")
    with pytest.raises(RuntimeError, match="capture failed"):
        _output(executor, step)


@pytest.mark.parametrize("ack_only", [False, True])
def test_completion_rechecks_camera_facts_instead_of_evidence_labels(
    tmp_path, monkeypatch, ack_only,
):
    executor, step, _ = _capture(tmp_path, monkeypatch)
    prepared = _prepared_with_one_runtime_action()
    prepared.runtime_actions.steps = [step]
    receipt = RuntimeActionExecutionReceipt(
        execution_contract_sha256=sha256_json(prepared.runtime_actions),
        step_sha256=sha256_json(step), step_id=step.step_id, task_id=step.task_id,
        action=step.action, adapter_id=step.adapter_id, runtime_executor=step.runtime_executor,
        status="accepted", attempts=1, started_at=datetime.fromtimestamp(9.9, UTC),
        completed_at=datetime.fromtimestamp(10.2, UTC),
        output={"confirmed": True, "transport": "mavsdk-camera"} if ack_only
        else _output(executor, step), observed_success_evidence=step.required_success_evidence,
        deterministic_gates={"driver_confirmed": True, "required_evidence_observed": True},
    )
    path = tmp_path / "runtime-actions" / "receipts"
    path.mkdir(parents=True)
    (path / "action-001.receipt.json").write_text(receipt.model_dump_json(), encoding="utf-8")
    if ack_only:
        with pytest.raises(RuntimeError, match="camera_capture_evidence"):
            _load_runtime_action_receipts(prepared, tmp_path)
    else:
        assert _load_runtime_action_receipts(prepared, tmp_path)[0] == [receipt]


def test_capture_driver_waits_for_new_pose_bound_frame_and_is_cancellable(tmp_path, monkeypatch):
    executor, step, _ = _capture(tmp_path, monkeypatch)
    output = _output(executor, step)
    calls = []

    def latest(parameters, **kwargs):
        calls.append(kwargs["minimum_sample_monotonic_seconds"])
        return None if len(calls) == 1 else deepcopy(output)

    monkeypatch.setattr(executor, "_verified_simulation_onboard_rgb_capture", latest)
    kwargs = dict(base=None, client=None, setpoint=None, step=step, rate_hz=20.,
                  runtime_interrupt_probe=None)

    async def run():
        result = await asyncio.wait_for(executor._invoke_runtime_action_driver(**kwargs), .5)
        assert result["frame_sha256"] == output["frame_sha256"]
        assert len(calls) == 2 and calls[0] == calls[1]
        monkeypatch.setattr(executor, "_verified_simulation_onboard_rgb_capture",
                            lambda *a, **k: None)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(executor._invoke_runtime_action_driver(**kwargs), .06)

    asyncio.run(run())


def test_rgb_pose_uses_source_timestamp_without_fallback():
    calls = []
    class Buffer:
        def align_source_image(self, **kwargs):
            calls.append(kwargs)
            raise ValueError("source pose unavailable")

        def align_image(self, **kwargs):
            pytest.fail("source alignment must not silently fall back to receive time")

    assert bind_rgb_capture_pose(buffer=Buffer(),
        frame_time=SimpleNamespace(source_unix_ns=10000000000, simulation_ns=7000000,
                                   sample_monotonic_seconds=10.),
        mount=_rgb_mount(), now_unix_ms=10010, now_monotonic=10.01,
        maximum_acceleration_mps2=2., source_clock_domain="sim") is None
    assert calls[0]["image_timestamp_ns"] == 7000000
    assert calls[0]["image_received_at_unix_ms"] == 10000


def test_missing_rgb_calibration_cannot_borrow_depth_mount():
    assert bind_rgb_capture_pose(buffer=None, frame_time=object(), mount=None,
        now_unix_ms=10010, now_monotonic=10.01, maximum_acceleration_mps2=2.) is None


@pytest.mark.parametrize("source_clock", [None, "sim"])
def test_rgb_pose_binding_retains_estimator_pose_and_camera_mount(source_clock):
    from dronedream_agent_core.contracts import QuaternionWxyz, Vector3

    pose = SimpleNamespace(position_world_enu_m=Vector3(x=4., y=2., z=1.),
        orientation_world_from_body=QuaternionWxyz(w=1., x=0., y=0., z=0.),
        binding_sha256="c" * 64)
    calls = []

    def align(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(pose=pose, receive_skew_ms=12, conservative_variance_m2=.03)

    mount = _rgb_mount()
    result = bind_rgb_capture_pose(
        buffer=SimpleNamespace(align_image=align, align_source_image=align),
        frame_time=SimpleNamespace(source_unix_ns=10000000000, simulation_ns=7000000,
                                   sample_monotonic_seconds=10.),
        mount=mount, now_unix_ms=10010, now_monotonic=10.01,
        maximum_acceleration_mps2=2., source_clock_domain=source_clock,
    )
    assert result["position_world_enu_m"] == pose.position_world_enu_m.model_dump()
    assert result["optical_mount"] == mount.model_dump()
    assert result["receive_skew_ms"] == 12
    assert result["covariance_m2"] == .03
    assert result["native_pose_binding_sha256"] == "c" * 64
    assert result["alignment_clock"] == ("source" if source_clock else "receive")
    assert ("image_timestamp_ns" in calls[0]) == (source_clock is not None)
