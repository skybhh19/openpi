import numpy as np
import pytest

from openpi_client import msgpack_numpy
from openpi_client import websocket_client_policy


@pytest.mark.parametrize("supports_keepalive", [False, True])
def test_connect_keepalive_compatibility(monkeypatch, supports_keepalive):
    metadata = {"action_space": "joint_position"}
    actions = np.zeros((16, 8), dtype=np.float32)
    responses = iter([msgpack_numpy.packb(metadata), msgpack_numpy.packb({"actions": actions})])
    sent = []
    calls = []

    class Connection:
        def recv(self):
            return next(responses)

        def send(self, message):
            sent.append(msgpack_numpy.unpackb(message))

    def legacy_connect(uri, *, compression, max_size, additional_headers, **kwargs):
        # Older sync clients forward unknown kwargs to the socket API, where ping_interval fails.
        assert kwargs == {}
        calls.append((uri, compression, max_size, additional_headers))
        return Connection()

    def modern_connect(uri, *, compression, max_size, additional_headers, ping_interval=20, **kwargs):
        assert ping_interval is None
        return legacy_connect(
            uri, compression=compression, max_size=max_size, additional_headers=additional_headers, **kwargs
        )

    monkeypatch.setattr(
        websocket_client_policy.websockets.sync.client,
        "connect",
        modern_connect if supports_keepalive else legacy_connect,
    )
    client = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", 8123, api_key="test-key")
    assert calls == [("ws://127.0.0.1:8123", None, None, {"Authorization": "Api-Key test-key"})]
    assert client.get_server_metadata() == metadata
    np.testing.assert_array_equal(
        client.infer({"prompt": "Insert the Ethernet cable into the port"})["actions"], actions
    )
    assert sent == [{"prompt": "Insert the Ethernet cable into the port"}]


def test_unrelated_connect_type_error_is_not_swallowed(monkeypatch):
    def connect(uri, **kwargs):
        raise TypeError("unrelated connection failure")

    monkeypatch.setattr(websocket_client_policy.websockets.sync.client, "connect", connect)
    with pytest.raises(TypeError, match="unrelated connection failure"):
        websocket_client_policy.WebsocketClientPolicy("127.0.0.1", 8123)
