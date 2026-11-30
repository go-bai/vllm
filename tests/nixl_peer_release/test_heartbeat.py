"""Behavior tests for the ported idle-peer heartbeat (vLLM PR #60268).

Run inside a pod that has the installed vLLM + NIXL, with the patched
base_worker.py copied over the installed one.
"""

import threading

from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker as bw
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)

assert bw.nixlRemoteDisconnectError is not None, "NIXL has no disconnect error"


# The native exception may refuse plain construction; subclassing keeps
# isinstance() true while allowing instantiation.
class FakeDisconnect(bw.nixlRemoteDisconnectError):
    def __init__(self, *args, **kwargs):
        Exception.__init__(self, *args)


class SendNotifStub:
    def __init__(self, exc=None):
        self.exc = exc
        self.calls = []

    def send_notif(self, agent_name, notif_msg=None):
        self.calls.append((agent_name, notif_msg))
        if self.exc is not None:
            raise self.exc


def make_worker(interval=5.0, next_hb=0.0, wrapper=None):
    w = NixlBaseConnectorWorker.__new__(NixlBaseConnectorWorker)
    w._TRANSFER_MODE = "pull"
    w._handshake_lock = threading.Lock()
    w._remote_agents = {}
    w._engine_last_heartbeat = {}
    w._engine_heartbeat_interval = interval
    w._next_engine_heartbeat = next_hb
    w._invalid_remote_engines = set()
    w._disconnected_remote_engines = set()
    w._failed_remote_engines = set()
    w._invalid_engine_backoff = {}
    w._engine_by_address = {}
    w._handshake_futures = {}
    w._recving_metadata = {}
    w._reqs_to_send = {}
    w._lease_extension = 10.0
    w.nixl_wrapper = wrapper if wrapper is not None else SendNotifStub()
    return w


def test_disconnect_marks_engine():
    w = make_worker(wrapper=SendNotifStub(FakeDisconnect("disconnected")))
    w._remote_agents = {"e1": {0: "agentA"}}
    w._heartbeat_remote_engines()
    assert "e1" in w._disconnected_remote_engines, w._disconnected_remote_engines
    assert "e1" in w._failed_remote_engines, w._failed_remote_engines
    print("PASS test_disconnect_marks_engine")
    return w, w.nixl_wrapper


def test_disconnected_engine_is_released(w):
    released = []
    w._cleanup_remote_engine = lambda engine_id, **kw: released.append(engine_id)
    w._engines_with_inflight_transfers = lambda: set()
    w._engine_by_address = {("h", 1): "e1"}  # e1 is NOT "replaced"
    w._handshake_futures = {}
    w._recving_metadata = {}
    w._cleanup_remote_engines()
    assert released == ["e1"], released
    assert w._disconnected_remote_engines == set(), w._disconnected_remote_engines
    print("PASS test_disconnected_engine_is_released")


def test_heartbeat_success_refreshes():
    stub = SendNotifStub()
    w = make_worker(wrapper=stub)
    w._remote_agents = {"e1": {0: "agentA"}}
    w._heartbeat_remote_engines()
    assert len(stub.calls) == 1, stub.calls
    assert stub.calls[0][1] == b"HB:", stub.calls
    assert "e1" not in w._disconnected_remote_engines
    assert "e1" in w._engine_last_heartbeat, w._engine_last_heartbeat
    print("PASS test_heartbeat_success_refreshes")


def test_not_due_no_send():
    stub = SendNotifStub()
    w = make_worker(next_hb=float("inf"), wrapper=stub)
    w._remote_agents = {"e1": {0: "agentA"}}
    w._heartbeat_remote_engines()
    assert stub.calls == [], stub.calls
    print("PASS test_not_due_no_send")


def test_interval_zero_disabled():
    stub = SendNotifStub()
    w = make_worker(interval=0.0, wrapper=stub)
    w._remote_agents = {"e1": {0: "agentA"}}
    w._heartbeat_remote_engines()
    assert stub.calls == [], stub.calls
    print("PASS test_interval_zero_disabled")


def test_empty_heartbeat_payload_noop():
    w = make_worker()
    w._reqs_to_send = {"r": 1.0}
    w._lease_extension = 10.0
    w._handle_heartbeat("")
    assert w._reqs_to_send == {"r": 1.0}, w._reqs_to_send
    print("PASS test_empty_heartbeat_payload_noop")


def test_non_disconnect_error_ignored():
    w = make_worker(wrapper=SendNotifStub(RuntimeError("transient")))
    w._remote_agents = {"e1": {0: "agentA"}}
    w._heartbeat_remote_engines()
    assert "e1" not in w._disconnected_remote_engines
    assert "e1" not in w._failed_remote_engines
    print("PASS test_non_disconnect_error_ignored")


if __name__ == "__main__":
    w, _ = test_disconnect_marks_engine()
    test_disconnected_engine_is_released(w)
    test_heartbeat_success_refreshes()
    test_not_due_no_send()
    test_interval_zero_disabled()
    test_empty_heartbeat_payload_noop()
    test_non_disconnect_error_ignored()
    print("ALL PASS")
