"""Behavior tests for the idle-time peer watchdog.

`_heartbeat_remote_engines()` and `_cleanup_remote_engines()` used to run only
from `get_transfer_results()`, i.e. only while the engine steps. The watchdog
runs them while the engine is idle, on the same maintenance lock.

Run inside a pod that has the installed vLLM + NIXL, with the patched
base_worker.py copied over the installed one.
"""

import gc
import logging
import threading
import time

from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker as bw
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)

assert bw.nixlRemoteDisconnectError is not None, "NIXL has no disconnect error"

INTERVAL = 0.05
# Generous timeout for "eventually happens" checks, so a loaded CI box cannot
# turn scheduling jitter into a failure.
WAIT_TIMEOUT = 2.0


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


class LogCapture(logging.Handler):
    """Collects records emitted through the module logger."""

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.records = []

    def emit(self, record):
        self.records.append(record)


class NixlWrapperRecorder:
    """Records the NIXL calls `_cleanup_remote_engine` makes."""

    def __init__(self):
        self.released = []
        self.removed = []
        self.deregistered = []
        self.registered = []

    def release_dlist_handle(self, handle):
        self.released.append(handle)

    def remove_remote_agent(self, agent_name):
        self.removed.append(agent_name)

    def deregister_memory(self, descs):
        self.deregistered.append(descs)

    def register_memory(self, descs, backends=None):
        self.registered.append(descs)


class FakeStage:
    def __init__(self, *handles):
        self.xfer_side_handles = {i: h for i, h in enumerate(handles)}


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
    w._handshake_lock = threading.RLock()
    w._handshake_futures = {}
    return w


def wait_for(predicate, timeout=WAIT_TIMEOUT):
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
            time.sleep(0.005)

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
    # Hold the lock before the thread exists, so the first pass is guaranteed
    # to see it taken.
    assert w._peer_maintenance_lock.acquire()
    try:
        w._start_peer_watchdog()
        time.sleep(0.5)
        assert rec.calls == [], rec.calls
    finally:
        w._peer_maintenance_lock.release()
    assert wait_for(lambda: bool(rec.calls)), rec.calls
    w._stop_peer_watchdog()
    print("PASS test_watchdog_skips_when_lock_held")


def test_watchdog_skips_during_handshake():
    """Concurrent NIXL use: no maintenance while the handshake thread works."""
    w = make_worker()
    rec = StubRecorder()
    stub_maintenance(w, rec)
    w._last_peer_maintenance = time.perf_counter() - 10
    w._handshake_futures = {"x": object()}
    w._start_peer_watchdog()
    time.sleep(0.5)
    assert rec.calls == [], rec.calls
    with w._handshake_lock:
        w._handshake_futures.clear()
    assert wait_for(lambda: bool(rec.calls)), rec.calls
    w._stop_peer_watchdog()
    print("PASS test_watchdog_skips_during_handshake")


def test_interval_zero_no_thread():
    w = make_worker(interval=0.0)
    w._start_peer_watchdog()
    assert w._peer_watchdog is None, w._peer_watchdog
    print("PASS test_interval_zero_no_thread")


def test_cleanup_remote_engine_idempotent():
    """Two racing cleanups release the NIXL agents exactly once."""
    w = make_worker()
    w._remote_agents = {"e1": {0: "agentA", 1: "agentB"}}
    w._remote_stages = {"e1": {0: FakeStage("handle0")}}
    w._engine_last_heartbeat = {"e1": 0.0}
    w._engine_by_address = {("h", 1): "e1"}
    w._failed_remote_engines = set()
    w._disconnected_remote_engines = set()
    w._invalid_remote_engines = set()
    w.kv_caches_base_addr = {}
    w.dst_num_blocks = {}
    w.tp_mappings = {}
    w.draft_tp_mappings = {}
    w.transfer_topo = None
    w._engine_clock_offset = {}
    w._engine_last_active = {}
    w.nixl_wrapper = NixlWrapperRecorder()
    errors = []
    barrier = threading.Barrier(2)

    def call():
        barrier.wait()
        try:
            w._cleanup_remote_engine("e1", log_eviction=False)
        except BaseException as exc:  # noqa: BLE001 - report whatever escapes
            errors.append(exc)

    threads = [threading.Thread(target=call) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=WAIT_TIMEOUT)
        assert not thread.is_alive(), "cleanup deadlocked"
    assert errors == [], errors
    assert sorted(w.nixl_wrapper.removed) == ["agentA", "agentB"], (
        w.nixl_wrapper.removed
    )
    assert "e1" not in w._remote_agents
    print("PASS test_cleanup_remote_engine_idempotent")


def test_unregister_kv_caches_holds_lock():
    """Sleep/wake unregister must not race the watchdog's cleanup."""
    w = make_worker()
    w.nixl_wrapper = NixlWrapperRecorder()
    w._kv_unregistered = False
    w._registered_descs = ["desc0", "desc1"]
    w._remote_agents = {"e1": {0: "agentA"}}
    cleaned = []
    w._release_local_xfer_handles = lambda: None
    w._cleanup_remote_engine = lambda engine_id, **kw: cleaned.append(engine_id)

    done = threading.Event()

    def call():
        w.unregister_kv_caches()
        done.set()

    assert w._peer_maintenance_lock.acquire()
    thread = threading.Thread(target=call)
    thread.start()
    try:
        assert not done.wait(timeout=0.3), "unregister_kv_caches ignored the lock"
    finally:
        w._peer_maintenance_lock.release()
    thread.join(timeout=WAIT_TIMEOUT)
    assert done.is_set(), "unregister_kv_caches did not resume after the lock"
    assert cleaned == ["e1"], cleaned
    assert w.nixl_wrapper.deregistered == ["desc0", "desc1"], (
        w.nixl_wrapper.deregistered
    )
    assert w._kv_unregistered is True
    print("PASS test_unregister_kv_caches_holds_lock")


def test_end_to_end_idle_release():
    w = make_worker()
    w._remote_agents = {"e1": {0: "agentA"}}
    w._engine_last_heartbeat = {}
    w._next_engine_heartbeat = 0.0
    w._invalid_remote_engines = set()
    w._disconnected_remote_engines = set()
    w._failed_remote_engines = set()
    w._invalid_engine_backoff = {}
    w._engine_by_address = {("h", 1): "e1"}
    w._recving_metadata = {}
    w._reqs_to_send = {}
    w._lease_extension = 10.0
    w.nixl_wrapper = SendNotifStub(FakeDisconnect("disconnected"))
    released = []

    def cleanup(engine_id, **kw):
        if w._remote_agents.pop(engine_id, None) is not None:
            released.append(engine_id)

    w._cleanup_remote_engine = cleanup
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


def test_watchdog_exits_when_worker_collected():
    """The thread must not keep the worker (and its GPU memory) alive."""
    w = make_worker()
    passes = []
    w._heartbeat_remote_engines = lambda: passes.append(1)
    w._cleanup_remote_engines = lambda: None
    w._last_peer_maintenance = time.perf_counter() - 10
    w._start_peer_watchdog()
    thread = w._peer_watchdog
    assert thread is not None and thread.is_alive(), thread
    # Let several passes run first: the worker used to stay bound across the
    # wait, so only a worker dropped before the first tick could be collected.
    assert wait_for(lambda: len(passes) >= 3), passes
    del w
    gc.collect()
    thread.join(timeout=WAIT_TIMEOUT)
    assert not thread.is_alive(), thread
    print("PASS test_watchdog_exits_when_worker_collected")


def test_stop_from_watchdog_thread_does_not_join_self():
    """The last reference may be dropped on the watchdog thread.

    __del__ -> shutdown() -> _stop_peer_watchdog() then runs on that very
    thread; joining itself would raise into the pass and be logged.
    """
    w = make_worker()
    errors = []
    capture = LogCapture()
    thread = None

    def maintenance():
        try:
            w._stop_peer_watchdog()
        except BaseException as exc:  # noqa: BLE001 - report whatever escapes
            errors.append(exc)

    w._heartbeat_remote_engines = maintenance
    w._cleanup_remote_engines = lambda: None
    w._last_peer_maintenance = time.perf_counter() - 10
    bw.logger.addHandler(capture)
    try:
        w._start_peer_watchdog()
        thread = w._peer_watchdog
        assert thread is not None, w._peer_watchdog
        thread.join(timeout=WAIT_TIMEOUT)
    finally:
        bw.logger.removeHandler(capture)
    assert not thread.is_alive(), thread
    assert errors == [], errors
    assert capture.records == [], [record.getMessage() for record in capture.records]
    print("PASS test_stop_from_watchdog_thread_does_not_join_self")


if __name__ == "__main__":
    test_watchdog_runs_when_idle()
    test_watchdog_skips_when_main_active()
    test_watchdog_skips_when_lock_held()
    test_watchdog_skips_during_handshake()
    test_interval_zero_no_thread()
    test_cleanup_remote_engine_idempotent()
    test_unregister_kv_caches_holds_lock()
    test_end_to_end_idle_release()
    test_shutdown_stops_watchdog()
    test_watchdog_exits_when_worker_collected()
    test_stop_from_watchdog_thread_does_not_join_self()
    print("ALL PASS")
