from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("grpc")

from examples.rtc import rtc_rpc_client as client_mod
from examples.rtc import rtc_rpc_server as server_mod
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


def test_inference_thread_uses_shared_timestep_counter(monkeypatch):
    cfg = client_mod.RTCRPCClientConfig(
        policy_type="pi05",
        pretrained_name_or_path="dummy",
        robot=None,
        rtc_enabled=True,
    )

    action_buffer = client_mod.SimpleActionBuffer()
    shutdown_event = threading.Event()
    timestep_counter = [42]
    captured: dict[str, int] = {}

    class _FakeRobot:
        def get_observation(self):
            return {"joint_1": 0.0}

    class _FakeStub:
        def SendObservations(self, _request_iter):
            return services_pb2.Empty()

        def GetActions(self, _request):
            shutdown_event.set()
            return SimpleNamespace(data=b"")

    def _fake_dumps(obj):
        captured["timestep"] = obj.get_timestep()
        return b"obs"

    monkeypatch.setattr(client_mod.pickle, "dumps", _fake_dumps)
    monkeypatch.setattr(
        client_mod,
        "send_bytes_in_chunks",
        lambda *_args, **_kwargs: [services_pb2.Observation(data=b"obs")],
    )

    client_mod.inference_thread(
        _FakeRobot(),
        action_buffer,
        shutdown_event,
        cfg,
        _FakeStub(),
        timestep_counter,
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

    client_mod.actor_thread(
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
