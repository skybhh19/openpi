"""Hardware-free regressions for the Ethernet collection-state reset."""

import importlib.util
import json
from pathlib import Path
import sys
import types

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent


@pytest.fixture
def client_module(monkeypatch):
    robot_module = types.ModuleType("droid.robot_env")
    robot_module.RobotEnv = None
    monkeypatch.setitem(sys.modules, "droid", types.ModuleType("droid"))
    monkeypatch.setitem(sys.modules, "droid.robot_env", robot_module)
    spec = importlib.util.spec_from_file_location(
        "ethernet_client_under_test", HERE / "main_ethernet_joint_position.py"
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_collection_state_before_first_and_repeated_rollouts(client_module, monkeypatch, tmp_path):
    client = client_module
    provenance = json.loads((HERE / "initial_state.json").read_text())
    expected_q = np.asarray(provenance["reset_joint_position"])
    start = provenance["selected_episode"]
    assert start["kept_first_gripper_command"] == provenance["reset_gripper_command"] == 0.0
    assert start["kept_first_gripper_observation"] == 1.0
    events, requests, resets, commands = [], [], [], []

    class Robot:
        def __init__(self, **kwargs):
            assert kwargs == {"action_space": "joint_position", "gripper_action_space": "position", "do_reset": False}
            events.append("robot_created")
            self.reset_joints = np.zeros(7)
            self.q = None
            self.gripper = None

        def reset(self):
            np.testing.assert_array_equal(self.reset_joints, expected_q)
            events.append("collection_reset")
            resets.append(self.reset_joints.copy())
            self.q = self.reset_joints.copy()
            self.gripper = start["kept_first_gripper_observation"]

        def get_observation(self):
            assert self.q is not None, "Observation requested before blocking reset completed"
            image = np.zeros((180, 320, 4), dtype=np.uint8)
            return {
                "image": {"23404442_left": image, "17471093_left": image, "31078156_left": image},
                "robot_state": {
                    "joint_positions": self.q.copy(),
                    "gripper_position": self.gripper,
                    "cartesian_position": np.zeros(6),
                },
            }

        def step(self, action):
            events.append("step")
            commands.append(action.copy())
            self.q = action[:7].copy()
            self.gripper = 1.0 - float(action[7])

    class Policy:
        def __init__(self, host, port):
            assert (host, port) == ("127.0.0.1", 8123)
            events.append("policy_connected")

        def get_server_metadata(self):
            return {"action_space": "joint_position"}

        def infer(self, request):
            events.append("infer")
            requests.append(request)
            # Start open and end closed so the next rollout has to reset the gripper.
            gripper = start["kept_first_gripper_command"] if len(requests) % 2 else 1.0
            target = np.r_[request["observation/joint_position"] + 0.01, gripper].astype(np.float32)
            return {"actions": np.repeat(target[None, :], 16, axis=0)}

    monkeypatch.setattr(client, "RobotEnv", Robot)
    monkeypatch.setattr(client.websocket_client_policy, "WebsocketClientPolicy", Policy)
    monkeypatch.setattr(client.tqdm, "tqdm", lambda values: values)
    monkeypatch.setattr(client.time, "sleep", lambda seconds: None)
    answers = iter(["y", "y", "n", "n"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    monkeypatch.chdir(tmp_path)
    client.main(client.Args(remote_host="127.0.0.1", max_timesteps=9, render_video=False))

    assert events[:4] == ["policy_connected", "robot_created", "collection_reset", "infer"]
    assert len(resets) == 2
    assert len(commands) == 18
    assert [action[7] for action in commands] == ([0.0] * 8 + [1.0]) * 2
    assert len(requests) == 4  # Two queries per nine-step rollout with an eight-action execution horizon.
    for first_request in (requests[0], requests[2]):
        np.testing.assert_array_equal(first_request["observation/joint_position"], expected_q)
        np.testing.assert_array_equal(first_request["observation/gripper_position"], [1.0])
        assert first_request["prompt"] == "Insert the Ethernet cable into the port"
    assert len(list((tmp_path / "results").glob("eval_ethernet_joint_position_*.csv"))) == 1


def test_connection_failure_does_not_construct_robot(client_module, monkeypatch):
    client = client_module
    robot_calls = []

    def unavailable_policy(host, port):
        raise TypeError("connection failed")

    monkeypatch.setattr(client.websocket_client_policy, "WebsocketClientPolicy", unavailable_policy)
    monkeypatch.setattr(client, "RobotEnv", lambda **kwargs: robot_calls.append(kwargs))
    with pytest.raises(TypeError, match="connection failed"):
        client.main(client.Args())
    assert robot_calls == []
