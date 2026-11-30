"""Behavior tests for the idle-time peer watchdog.

`_heartbeat_remote_engines()` and `_cleanup_remote_engines()` used to run only
from `get_transfer_results()`, i.e. only while the engine steps. The watchdog
runs them while the engine is idle, on the same maintenance lock.

Run inside a pod that has the installed vLLM + NIXL, with the patched
base_worker.py copied over the installed one.
"""

import threading
import time

from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker as bw
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)

assert bw.nixlRemoteDisconnectError is not None, "NIXL has no disconnect error"

INTERVAL = 0.05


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


class StubRecorder:
    def __init__(self):
        self.calls = []

    def heartbeat(self, **kwargs):
        self.calls.append("heartbeat")

    def cleanup(self, **kwargs):
        self.calls.append("cleanup")


def stub_maintenance(w, rec):
    w._heartbeat_remote_engines = rec.heartbeat
    w._cleanup_remote_engines = rec.cleanup


def make_worker(interval=INTERVAL):
    w = NixlBaseConnectorWorker.__new__(NixlBaseConnectorWorker)
    w._TRANSFER_MODE = "pull"
    w._engine_heartbeat_interval = interval
    w._peer_maintenance_lock = threading.Lock()
    w._last_peer_maintenance = time.perf_counter()
    w._peer_watchdog_stop = threading.Event()
    w._peer_watchdog = None
    return w


def wait_for(predicate, timeout=1.0):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_watchdog_runs_when_idle():
    w = make_worker()
    rec = StubRecorder()
    stub_maintenance(w, rec)
    w._last_peer_maintenance = time.perf_counter() - 10
    w._start_peer_watchdog()
    assert wait_for(lambda: len(rec.calls) >= 2), rec.calls
    assert rec.calls[:2] == ["heartbeat", "cleanup"], rec.calls
    w._stop_peer_watchdog()
    assert not w._peer_watchdog.is_alive(), w._peer_watchdog
    print("PASS test_watchdog_runs_when_idle")


def test_watchdog_skips_when_main_active():
    w = make_worker()
    rec = StubRecorder()
    stub_maintenance(w, rec)
    stop_refresh = threading.Event()

    def refresh():
        while not stop_refresh.is_set():
            w._last_peer_maintenance = time.perf_counter()
            time.sleep(0.01)

    refresher = threading.Thread(target=refresh)
    refresher.start()
    try:
        w._start_peer_watchdog()
        time.sleep(0.5)
    finally:
        stop_refresh.set()
        refresher.join()
        w._stop_peer_watchdog()
    assert rec.calls == [], rec.calls
    print("PASS test_watchdog_skips_when_main_active")


def test_watchdog_skips_when_lock_held():
    w = make_worker()
    rec = StubRecorder()
    stub_maintenance(w, rec)
    w._last_peer_maintenance = time.perf_counter() - 10
    w._start_peer_watchdog()
    assert w._peer_maintenance_lock.acquire()
    try:
        time.sleep(0.5)
        assert rec.calls == [], rec.calls
    finally:
        w._peer_maintenance_lock.release()
    assert wait_for(lambda: bool(rec.calls)), rec.calls
    w._stop_peer_watchdog()
    print("PASS test_watchdog_skips_when_lock_held")


def test_interval_zero_no_thread():
    w = make_worker(interval=0.0)
    w._start_peer_watchdog()
    assert w._peer_watchdog is None, w._peer_watchdog
    print("PASS test_interval_zero_no_thread")


def test_end_to_end_idle_release():
    w = make_worker()
    w._handshake_lock = threading.Lock()
    w._remote_agents = {"e1": {0: "agentA"}}
    w._engine_last_heartbeat = {}
    w._next_engine_heartbeat = 0.0
    w._invalid_remote_engines = set()
    w._disconnected_remote_engines = set()
    w._failed_remote_engines = set()
    w._invalid_engine_backoff = {}
    w._engine_by_address = {("h", 1): "e1"}
    w._handshake_futures = {}
    w._recving_metadata = {}
    w._reqs_to_send = {}
    w._lease_extension = 10.0
    w.nixl_wrapper = SendNotifStub(FakeDisconnect("disconnected"))
    released = []
    w._cleanup_remote_engine = lambda engine_id, **kw: released.append(engine_id)
    w._engines_with_inflight_transfers = lambda: set()
    w._last_peer_maintenance = time.perf_counter() - 10
    w._start_peer_watchdog()
    assert wait_for(lambda: "e1" in released), released
    w._stop_peer_watchdog()
    assert released == ["e1"], released
    print("PASS test_end_to_end_idle_release")


def test_shutdown_stops_watchdog():
    w = make_worker()
    rec = StubRecorder()
    stub_maintenance(w, rec)
    w._start_peer_watchdog()
    thread = w._peer_watchdog
    assert thread is not None and thread.is_alive(), thread
    w._stop_peer_watchdog()
    assert not thread.is_alive(), thread
    print("PASS test_shutdown_stops_watchdog")


if __name__ == "__main__":
    test_watchdog_runs_when_idle()
    test_watchdog_skips_when_main_active()
    test_watchdog_skips_when_lock_held()
    test_interval_zero_no_thread()
    test_end_to_end_idle_release()
    test_shutdown_stops_watchdog()
    print("ALL PASS")
