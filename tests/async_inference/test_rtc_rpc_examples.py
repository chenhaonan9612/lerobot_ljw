from __future__ import annotations

import pickle
import threading
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("grpc")

from examples.rtc import rtc_rpc_client as client_mod
from examples.rtc import rtc_rpc_server as server_mod
from lerobot.async_inference.helpers import TimedObservation
from lerobot.transport import services_pb2


def test_rtc_rpc_server_get_actions_timeout_returns_empty_actions():
    server = server_mod.RTCRPCServer(server_mod.RTCRPCServerConfig(obs_queue_timeout=0.0))

    response = server.GetActions(services_pb2.Empty(), context=None)

    assert isinstance(response, services_pb2.Actions)
    assert response.data == b""


def test_rtc_rpc_server_get_actions_exception_returns_empty_actions():
    server = server_mod.RTCRPCServer(server_mod.RTCRPCServerConfig(obs_queue_timeout=0.0))

    def _raise(*_args, **_kwargs):
        raise RuntimeError("boom")

    server.observation_queue = SimpleNamespace(get=_raise)

    response = server.GetActions(services_pb2.Empty(), context=None)

    assert isinstance(response, services_pb2.Actions)
    assert response.data == b""


def test_obs_sender_uses_shared_timestep_counter(monkeypatch):
    cfg = client_mod.RTCRPCClientConfig(
        policy_type="pi05",
        pretrained_name_or_path="dummy",
        robot=None,
        rtc_enabled=True,
    )

    action_buffer = client_mod.SimpleActionBuffer()
    shutdown_event = threading.Event()
    timestep_counter = [42]
    must_go_event = threading.Event()
    must_go_event.set()
    captured: dict[str, int] = {}

    class _FakeRobot:
        def get_observation(self):
            return {"joint_1": 0.0}

    class _FakeStub:
        def SendObservations(self, _request_iter):
            shutdown_event.set()
            return services_pb2.Empty()

    def _fake_dumps(obj):
        captured["timestep"] = obj.get_timestep()
        return b"obs"

    monkeypatch.setattr(client_mod.pickle, "dumps", _fake_dumps)
    monkeypatch.setattr(
        client_mod,
        "send_bytes_in_chunks",
        lambda *_args, **_kwargs: [services_pb2.Observation(data=b"obs")],
    )

    client_mod.obs_sender_thread_fn(
        _FakeRobot(),
        action_buffer,
        shutdown_event,
        cfg,
        _FakeStub(),
        timestep_counter,
        must_go_event,
    )

    assert captured["timestep"] == 42


def test_actor_thread_applies_robot_action_processor():
    cfg = client_mod.RTCRPCClientConfig(
        policy_type="pi05",
        pretrained_name_or_path="dummy",
        robot=None,
        fps=1000,
    )

    action_buffer = client_mod.SimpleActionBuffer()
    action_buffer.replace([torch.tensor([1.0, 2.0])])
    shutdown_event = threading.Event()
    timestep_counter = [0]
    seen = {}

    class _FakeRobot:
        def action_features(self):
            return ["joint_1", "joint_2"]

        def send_action(self, action):
            seen["sent"] = action
            shutdown_event.set()

    def _robot_action_processor(action_and_obs):
        seen["processor_input"] = action_and_obs
        return {"processed": True}

    client_mod.actor_thread_fn(
        _FakeRobot(),
        action_buffer,
        shutdown_event,
        cfg,
        timestep_counter,
        _robot_action_processor,
    )

    assert seen["processor_input"][0] == {"joint_1": 1.0, "joint_2": 2.0}
    assert seen["processor_input"][1] is None
    assert seen["sent"] == {"processed": True}
    assert timestep_counter[0] == 1


def test_send_observations_keeps_old_item_when_new_obs_filtered(monkeypatch):
    server = server_mod.RTCRPCServer(server_mod.RTCRPCServerConfig())

    old_obs = TimedObservation(timestamp=1.0, observation={"joint_1": 0.0}, timestep=1, must_go=False)
    new_obs = TimedObservation(timestamp=2.0, observation={"joint_1": 0.1}, timestep=2, must_go=False)

    server.last_processed_obs = old_obs
    server.observation_queue.put(old_obs)
    monkeypatch.setattr(server, "_obs_ok", lambda _obs: False)
    monkeypatch.setattr(server_mod, "receive_bytes_in_chunks", lambda *_args, **_kwargs: pickle.dumps(new_obs))

    server.SendObservations(iter([]), context=None)

    assert server.observation_queue.qsize() == 1
    kept = server.observation_queue.get_nowait()
    assert kept.get_timestep() == 1


def test_obs_sender_respects_threshold_before_sending(monkeypatch):
    cfg = client_mod.RTCRPCClientConfig(
        policy_type="pi05",
        pretrained_name_or_path="dummy",
        robot=None,
        rtc_enabled=True,
        action_queue_size_to_get_new_actions=0,
    )
    action_buffer = client_mod.SimpleActionBuffer()
    action_buffer.replace([torch.tensor([1.0])])  # qsize=1 > threshold=0
    shutdown_event = threading.Event()
    timestep_counter = [0]
    must_go_event = threading.Event()
    must_go_event.set()
    sent_calls = {"count": 0}

    class _FakeRobot:
        def get_observation(self):
            return {"joint_1": 0.0}

    class _FakeStub:
        def SendObservations(self, _request_iter):
            sent_calls["count"] += 1
            shutdown_event.set()
            return services_pb2.Empty()

    monkeypatch.setattr(client_mod.time, "sleep", lambda _s: shutdown_event.set())

    client_mod.obs_sender_thread_fn(
        _FakeRobot(),
        action_buffer,
        shutdown_event,
        cfg,
        _FakeStub(),
        timestep_counter,
        must_go_event,
    )

    assert sent_calls["count"] == 0


def test_obs_sender_must_go_is_one_shot_until_rearmed(monkeypatch):
    cfg = client_mod.RTCRPCClientConfig(
        policy_type="pi05",
        pretrained_name_or_path="dummy",
        robot=None,
        rtc_enabled=True,
    )
    action_buffer = client_mod.SimpleActionBuffer()
    shutdown_event = threading.Event()
    timestep_counter = [0]
    must_go_event = threading.Event()
    must_go_event.set()
    captured: dict[str, list[bool]] = {"must_go": []}

    class _FakeRobot:
        def get_observation(self):
            return {"joint_1": 0.0}

    class _FakeStub:
        def __init__(self):
            self.calls = 0

        def SendObservations(self, _request_iter):
            self.calls += 1
            if self.calls >= 2:
                shutdown_event.set()
            return services_pb2.Empty()

    def _fake_dumps(obj):
        captured["must_go"].append(obj.must_go)
        return b"obs"

    monkeypatch.setattr(client_mod.pickle, "dumps", _fake_dumps)
    monkeypatch.setattr(
        client_mod,
        "send_bytes_in_chunks",
        lambda *_args, **_kwargs: [services_pb2.Observation(data=b"obs")],
    )

    client_mod.obs_sender_thread_fn(
        _FakeRobot(),
        action_buffer,
        shutdown_event,
        cfg,
        _FakeStub(),
        timestep_counter,
        must_go_event,
    )

    assert captured["must_go"][:2] == [True, False]
    assert must_go_event.is_set() is False


def test_action_receiver_rearms_must_go_event_on_actions():
    cfg = client_mod.RTCRPCClientConfig(
        policy_type="pi05",
        pretrained_name_or_path="dummy",
        robot=None,
        rtc_enabled=True,
    )
    action_buffer = client_mod.SimpleActionBuffer()
    shutdown_event = threading.Event()
    must_go_event = threading.Event()
    payload = {"actions": [torch.tensor([1.0])], "rtc_enabled": True, "real_delay": 0}

    class _FakeStub:
        def __init__(self):
            self.called = False

        def GetActions(self, _request):
            if not self.called:
                self.called = True
                shutdown_event.set()
                return SimpleNamespace(data=pickle.dumps(payload))
            return SimpleNamespace(data=b"")

    client_mod.action_receiver_thread_fn(
        action_buffer,
        shutdown_event,
        cfg,
        _FakeStub(),
        must_go_event,
    )

    assert must_go_event.is_set() is True
    assert action_buffer.qsize() == 1


def test_get_actions_throttle_subtracts_elapsed_time(monkeypatch):
    server = server_mod.RTCRPCServer(
        server_mod.RTCRPCServerConfig(
            inference_latency=0.2,
            obs_queue_timeout=0.0,
        )
    )
    obs = TimedObservation(timestamp=1.0, observation={"joint_1": 0.0}, timestep=1, must_go=False)
    server.observation_queue.put(obs)

    monkeypatch.setattr(server, "_predict_action_chunk", lambda _obs: {"actions": []})
    monkeypatch.setattr(server_mod.pickle, "dumps", lambda _obj: b"serialized")

    perf_values = iter([10.0, 10.05])
    monkeypatch.setattr(server_mod.time, "perf_counter", lambda: next(perf_values))

    sleep_calls: list[float] = []
    monkeypatch.setattr(server_mod.time, "sleep", lambda duration: sleep_calls.append(duration))

    response = server.GetActions(services_pb2.Empty(), context=None)

    assert isinstance(response, services_pb2.Actions)
    assert response.data == b"serialized"
    assert sleep_calls[0] == pytest.approx(0.15, abs=1e-6)
