"""CPU regression tests: readable logs must not throttle navigation safety."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def logging_env(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/euler/07_locomotion"))
    from online_verifier import OnlineVerifier

    from envs.euler.g1_vision_nav.command_bridge import CommandLimiter
    from envs.euler.g1_vision_nav.config import CameraConfig, NavigationConfig
    from envs.euler.g1_vision_nav.g1_camera_stream_env import G1CameraStreamEnv
    from envs.euler.g1_vision_nav.g1_vision_nav_env import G1VisionNavEnv

    parent_steps = []
    monkeypatch.setattr(G1CameraStreamEnv, "verify_step", lambda self, step, verifier: parent_steps.append(step))

    class LoggingEnv(G1VisionNavEnv):
        def __init__(self):
            # No simulator connection: only the state source and camera hook are fixtures.
            self.navigation_config = NavigationConfig()
            self.camera_config = CameraConfig()
            self.command_limiter = CommandLimiter()
            self.goal_xy_world = np.array([4.7, 0.0])
            self._navigation_stride = 1
            self._startup_steps = 100
            self._initial_distance_m = None
            self._minimum_distance_m = np.inf
            self._goal_reached = False
            self._emergency_stop = False
            self._unsafe_collision = None
            self._latest_frame = SimpleNamespace(index=1)
            self.height = 0.75
            self.distance = 5.0
            self.reads = 0

        @property
        def camera_motion_ready(self):
            return True

        def _read_planar_state(self):
            self.reads += 1
            return {
                "pelvis_position_world": np.array([4.7, -self.distance, self.height]),
                "goal_xy_robot_m": np.array([self.distance, 0.0]),
                "goal_bearing_rad": 0.0,
                "base_yaw_world_rad": np.pi / 2,
                "pitch_rad": 0.0,
                "roll_rad": 0.0,
            }

    return LoggingEnv(), OnlineVerifier("navigation logging", report_dir=str(tmp_path)), parent_steps


def test_navigation_summary_is_chinese_and_prints_every_100_steps(logging_env, capsys):
    env, verifier, parent_steps = logging_env
    for step in range(101):
        env.verify_step(step, verifier)

    summaries = [item for item in verifier.observations if item["name"].startswith("navigation_state_")]
    assert [item["name"] for item in summaries] == ["navigation_state_0", "navigation_state_100"]
    assert env.reads == 101
    assert parent_steps == list(range(101))
    checks = [item for item in verifier.checks if item["name"].startswith("navigation_safe_")]
    assert len(checks) == 3  # Keep the existing check cadence, independently of summaries.
    output = capsys.readouterr().out
    assert "距目标" in output and "朝向" in output
    assert "前进" in output and "转向" in output and "rad/s" in output
    assert "position=" not in output


def test_emergency_is_reported_immediately_between_summaries(logging_env, capsys):
    env, verifier, _ = logging_env
    env.verify_step(0, verifier)
    capsys.readouterr()
    env.height = 0.4
    env.verify_step(1, verifier)
    output = capsys.readouterr().out
    assert "急停" in output
    assert "下一控制周期" in output
    assert not env._requested_command(101).walk_enabled
    env.verify_step(2, verifier)
    assert "急停" not in capsys.readouterr().out


def test_final_report_does_not_claim_collision_free_when_check_disabled(logging_env, capsys):
    env, verifier, _ = logging_env
    env.verify_step(0, verifier)
    capsys.readouterr()
    env.verify_final(verifier)
    output = capsys.readouterr().out
    assert "碰撞急停未启用" in output
    assert "未发生非足部环境碰撞" not in output


@pytest.fixture
def camera_logging_env(monkeypatch, tmp_path):
    import time

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/euler/07_locomotion"))
    from online_verifier import OnlineVerifier

    from envs.euler.g1_vision_nav.camera_stream import CameraFrame, CameraNotReadyError
    from envs.euler.g1_vision_nav.config import CameraConfig
    from envs.euler.g1_vision_nav.g1_camera_stream_env import G1CameraStreamEnv
    from envs.euler.g1_vision_nav.g1_pick_locomotion_env import G1PickLocomotionEnv

    parent_steps = []
    monkeypatch.setattr(G1PickLocomotionEnv, "verify_step", lambda self, step, verifier: parent_steps.append(step))

    class Stream:
        available = True
        reads = 0

        def get_rgb(self):
            self.reads += 1
            if not self.available:
                raise CameraNotReadyError("waiting for first frame")
            image = np.zeros((24, 32, 3), dtype=np.uint8)
            image[:12] = 255
            return CameraFrame(image, self.reads, time.monotonic())

    stream = Stream()

    class CameraLoggingEnv(G1CameraStreamEnv):
        def __init__(self):
            self.camera_config = CameraConfig()
            self._first_frame_index = -1
            self._latest_frame = None
            self._camera_wait_started = time.monotonic()
            self._last_camera_wait_log_step = None
            self._camera_streams = stream

    return CameraLoggingEnv(), OnlineVerifier("camera logging", report_dir=str(tmp_path)), stream, parent_steps


def test_camera_status_is_quiet_but_frames_are_read_every_step(camera_logging_env, capsys):
    env, verifier, stream, parent_steps = camera_logging_env
    for step in range(501):
        env.verify_step(step, verifier)
    checks = [item for item in verifier.checks if item["name"].startswith("rgb_frame_fresh_")]
    assert len(checks) == 3  # At 0, 250 and 500, rather than every 25 steps.
    assert stream.reads == 501
    assert parent_steps == list(range(501))
    assert env.camera_motion_ready
    output = capsys.readouterr().out
    assert "[相机] 已收到画面" in output
    assert "[相机] 图像正常" in output
    assert "fresh decoded RGB" not in output


def test_camera_waiting_reminder_is_throttled(camera_logging_env, capsys):
    env, verifier, stream, _ = camera_logging_env
    stream.available = False
    for step in range(501):
        env.verify_step(step, verifier)
    assert capsys.readouterr().out.count("[相机] 等待图像") == 3
    assert stream.reads == 501
    assert not env.camera_motion_ready


def test_camera_outage_and_recovery_are_reported_without_waiting(camera_logging_env, capsys):
    env, verifier, stream, _ = camera_logging_env
    env.verify_step(248, verifier)
    capsys.readouterr()
    stream.available = False
    env.verify_step(249, verifier)
    assert "[相机] 图像中断" in capsys.readouterr().out
    assert not env.camera_motion_ready
    env.verify_step(250, verifier)
    assert capsys.readouterr().out == ""
    stream.available = True
    env.verify_step(251, verifier)
    assert "[相机] 图像已恢复" in capsys.readouterr().out
    assert env.camera_motion_ready
    env.verify_step(252, verifier)
    assert capsys.readouterr().out == ""
    stream.available = False
    env.verify_step(253, verifier)
    assert "[相机] 图像中断" in capsys.readouterr().out


def test_demo_entry_keeps_rgb_options_without_browser_options(monkeypatch):
    from examples.euler.g1_vision_nav.run_green_table_crossing import parse_args

    monkeypatch.setattr("sys.argv", ["run_green_table_crossing.py"])
    args = parse_args()
    assert args.actor_name == "g1"
    assert args.rgb_port == 7070
    assert not hasattr(args, "camera_window")
    assert not hasattr(args, "camera_window_port")


@pytest.mark.parametrize("option", ["--camera-window", "--no-camera-window", "--camera-window-port=8765"])
def test_demo_entry_rejects_removed_browser_options(monkeypatch, option):
    from examples.euler.g1_vision_nav.run_green_table_crossing import parse_args

    monkeypatch.setattr("sys.argv", ["run_green_table_crossing.py", option])
    with pytest.raises(SystemExit) as exc:
        parse_args()
    assert exc.value.code == 2


@pytest.mark.parametrize("owns_capture", [False, True])
@pytest.mark.parametrize("receiver_fails", [False, True])
def test_camera_cleanup_without_browser_preserves_capture_ownership(
    camera_logging_env, monkeypatch, owns_capture, receiver_fails,
):
    from envs.euler.g1_vision_nav.g1_pick_locomotion_env import G1PickLocomotionEnv

    env, _, stream, _ = camera_logging_env
    env._owns_capture = owns_capture
    env._streaming_camera_name = "head_registered_uuid"
    events = []

    def stop_receiver():
        events.append("receiver")
        if receiver_fails:
            raise RuntimeError("receiver shutdown failed")

    monkeypatch.setattr(stream, "stop", stop_receiver, raising=False)
    manager = SimpleNamespace(set_streaming_enabled=lambda name, enabled: events.append("capture"))
    monkeypatch.setattr(env, "get_recorder_manager", lambda: manager)
    monkeypatch.setattr(G1PickLocomotionEnv, "close", lambda self: events.append("environment"))
    if receiver_fails:
        with pytest.raises(RuntimeError, match="receiver shutdown failed"):
            env.close()
    else:
        env.close()
    assert events == (["receiver", "capture", "environment"] if owns_capture else ["receiver", "environment"])


@pytest.mark.parametrize("already_streaming", [False, True])
def test_camera_start_uses_registered_stream_without_legacy_recording(camera_logging_env, monkeypatch, already_streaming):
    env, verifier, _, _ = camera_logging_env
    props = SimpleNamespace(color_port=7070, capture_rgb=True, streaming_enabled=already_streaming)
    events = []
    manager = SimpleNamespace(
        get_camera_names=lambda: ["head_registered_uuid"],
        get_camera_properties=lambda name: props,
        set_streaming_enabled=lambda name, enabled: events.append((name, enabled)),
    )
    monkeypatch.setattr(env, "get_recorder_manager", lambda: manager)
    monkeypatch.setattr(env, "get_current_frame", lambda: pytest.fail("removed frame-index RPC was used"))
    monkeypatch.setattr(env, "begin_save_video", lambda *a, **k: pytest.fail("removed recording RPC was used"))
    env._owns_capture = False
    env._start_capture(verifier)
    assert events == ([] if already_streaming else [("head_registered_uuid", True)])
    assert env._owns_capture is (not already_streaming)


@pytest.mark.parametrize("ports,enabled", [([7072], True), ([7070], False), ([7070, 7070], True)])
def test_camera_start_rejects_missing_disabled_or_ambiguous_rgb(camera_logging_env, monkeypatch, ports, enabled):
    env, verifier, _, _ = camera_logging_env
    props = {str(i): SimpleNamespace(color_port=p, capture_rgb=enabled, streaming_enabled=False)
             for i, p in enumerate(ports)}
    manager = SimpleNamespace(
        get_camera_names=lambda: list(props), get_camera_properties=props.__getitem__,
        set_streaming_enabled=lambda *a: pytest.fail("invalid camera must not be enabled"),
    )
    monkeypatch.setattr(env, "get_recorder_manager", lambda: manager)
    monkeypatch.setattr(env, "get_current_frame", lambda: pytest.fail("removed frame-index RPC was used"))
    with pytest.raises(ValueError, match="7070"):
        env._start_capture(verifier)


def test_camera_start_ignores_disabled_cameras_sharing_default_port(camera_logging_env, monkeypatch):
    env, verifier, _, _ = camera_logging_env
    props = {
        "head_cam": SimpleNamespace(color_port=7070, capture_rgb=True, streaming_enabled=False),
        "camera_left": SimpleNamespace(color_port=7070, capture_rgb=False, streaming_enabled=False),
        "camera_right": SimpleNamespace(color_port=7070, capture_rgb=False, streaming_enabled=False),
    }
    events = []
    manager = SimpleNamespace(
        get_camera_names=lambda: list(props),
        get_camera_properties=props.__getitem__,
        set_streaming_enabled=lambda name, enabled: events.append((name, enabled)),
    )
    monkeypatch.setattr(env, "get_recorder_manager", lambda: manager)
    env._owns_capture = False
    env._start_capture(verifier)
    assert env._streaming_camera_name == "head_cam"
    assert env._owns_capture is True
    assert events == [("head_cam", True)]


def test_camera_receiver_strips_new_timestamp_and_simulate_index_header(monkeypatch):
    import asyncio
    import struct

    from envs.euler.g1_vision_nav import camera_stream

    receiver = camera_stream.CameraReceiver("head", 7070)
    payload = b"\x00\x00\x00\x01\x67h264_payload"
    parsed = []

    class Socket:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def recv(self):
            receiver._stop.set()
            return struct.pack("<Qi", 123456789, 500) + payload

    decoder = SimpleNamespace(parse=lambda data: parsed.append(data) or [])
    monkeypatch.setattr(camera_stream.websockets, "connect", lambda *a, **k: Socket())
    monkeypatch.setattr(camera_stream, "av", SimpleNamespace(
        CodecContext=SimpleNamespace(create=lambda *a: decoder), error=camera_stream.av.error,
    ))
    asyncio.run(receiver._receive())
    assert parsed == [payload]


def test_camera_photo_still_saved_without_browser(camera_logging_env, tmp_path):
    from PIL import Image

    env, verifier, _, _ = camera_logging_env
    env.sample_path = tmp_path / "inspection.png"
    env.verify_step(0, verifier)
    env.after_loop(verifier)
    with Image.open(env.sample_path) as photo:
        assert photo.size == (32, 24)
        assert photo.mode == "RGB"


def test_g1_pose_consumers_use_named_query_api(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/euler/07_locomotion"))
    from g1_base_env import G1BaseEnv
    from locomotion_env import LocomotionEnv
    from online_verifier import OnlineVerifier
    from envs.euler.g1_vision_nav.g1_vision_nav_env import G1VisionNavEnv

    pelvis = {"xpos": np.array([4.7, -7.0, .78]), "xmat": np.eye(3), "xquat": np.array([1., 0., 0., 0.])}
    env = SimpleNamespace(
        agent_name="g1", goal_xy_world=np.array([4.7, 0.]),
        query_body_xpos_xmat_xquat=lambda names: {name: pelvis for name in names},
        # New get_* returns flattened arrays; it cannot be indexed by body name.
        get_body_xpos_xmat_xquat=lambda names: (pelvis["xpos"], pelvis["xmat"].ravel(), pelvis["xquat"]),
        query_joint_qpos=lambda names: {name: np.zeros(1) for name in names},
        query_joint_qvel=lambda names: {name: np.zeros(6) for name in names},
        _torque_total_count=0, _policy_action_finite=True,
    )
    np.testing.assert_allclose(G1BaseEnv._get_obs(env)["pelvis_xpos"], pelvis["xpos"])
    np.testing.assert_allclose(G1VisionNavEnv._read_planar_state(env)["goal_xy_robot_m"], [0., 7.])
    verifier = OnlineVerifier("pose API", report_dir=str(tmp_path))
    LocomotionEnv.verify_step(env, 0, verifier)
    assert all(check["passed"] for check in verifier.checks)
