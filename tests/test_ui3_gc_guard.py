"""The cyclic GC must never finalize Qt objects on a worker thread.

Regression for the EXC_BAD_ACCESS in ``QCoreApplication::sendEvent`` from
``QTimerInfoList::activateTimers``: CPython collected a reference cycle holding
a QObject + QTimer on a WorkerBridge ThreadPool worker, the QObject could not
unregister its timer off-thread, and the GUI thread fired it at freed memory.
``ui3.gc_guard`` moves every cyclic collection onto a GUI-thread QTimer.
"""
from __future__ import annotations

import gc
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest


@pytest.fixture(scope="module")
def qapp():
    from ui3.app import build_app
    return build_app([])


class _Sentinel:
    """Records the thread its finalizer ran on."""

    def __init__(self, log: list) -> None:
        self.log = log

    def __del__(self) -> None:
        self.log.append(threading.get_ident())


def _churn_on_worker() -> int:
    """Leave cyclic garbage far past gen-0's threshold on a ThreadPool
    worker, the way a driver job does (tracebacks, closures). Free-on-refcount
    churn would not do: CPython un-counts objects as they die. Returns the
    worker's thread id."""
    def job():
        for _ in range(5 * max(gc.get_threshold()[0], 700)):
            junk = []
            junk.append(junk)
        return threading.get_ident()

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(job).result()


def _pump_until(app, cond, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return cond()


@pytest.fixture
def gc_threads():
    """Thread ids of every collection that starts while the test runs."""
    seen: list = []

    def cb(phase, info):
        if phase == "start":
            seen.append(threading.get_ident())

    gc.callbacks.append(cb)
    try:
        yield seen
    finally:
        gc.callbacks.remove(cb)


def test_build_app_and_bridge_install_the_gui_thread_collector(qapp):
    from ui3.bridge import WorkerBridge
    from ui3.gc_guard import current_guard

    guard = current_guard()
    assert guard is not None and guard.active
    assert not gc.isenabled(), "automatic GC must be off: it runs on any thread"
    # No guard.thread() / qapp.thread() here: wrapping the main QThread is
    # what made the interpreter crash at exit (see ui3/gc_guard.py).

    bridge = WorkerBridge()          # idempotent: same guard, still active
    assert current_guard() is guard and guard.active
    bridge.shutdown()


def test_qtimer_cycle_is_finalized_on_gui_thread_not_worker(qapp, gc_threads):
    """The crash shape: a QObject with a live QTimer in a self-cycle, dropped
    while a worker job allocates heavily."""
    from PySide6.QtCore import QObject, QTimer
    from ui3.bridge import WorkerBridge

    WorkerBridge().shutdown()        # the product path that installs the guard
    main = threading.get_ident()
    finalized_on: list = []

    class Toast(QObject):
        def __init__(self):
            super().__init__()
            self.timer = QTimer(self)
            self.timer.setInterval(5)
            self.timer.timeout.connect(self._poke)
            # A closure over self kept on self: a cycle only the cyclic GC
            # can free. (A lambda *connected* to a signal is different: PySide
            # holds it from C++, so the object leaks instead of being
            # collected, which is harmless here.)
            self._on_close = lambda: self.objectName()
            self.timer.start()
            self.sentinel = _Sentinel(finalized_on)

        def _poke(self):
            self.objectName()

    toast = Toast()
    qapp.processEvents()
    del toast                        # unreachable now, kept alive by the cycle

    worker = _churn_on_worker()
    assert worker != main
    assert worker not in gc_threads, "a collection ran on the worker thread"
    assert finalized_on == [], "the cycle was finalized on the worker thread"

    # The GUI-thread timer picks it up within a tick or two.
    assert _pump_until(qapp, lambda: bool(finalized_on)), (
        "the GUI-thread collector never collected the cycle")
    assert finalized_on == [main]
    assert set(gc_threads) == {main}
    # And the timer that belonged to the dead object does not fire into it.
    qapp.processEvents()


def test_without_the_guard_the_worker_finalizes_the_cycle(qapp, gc_threads):
    """Control: proves the test above can see the bug. Pure-Python cycle only,
    so a worker-thread finalization here cannot touch Qt."""
    from ui3.gc_guard import install_gui_thread_gc, uninstall_gui_thread_gc

    install_gui_thread_gc()
    uninstall_gui_thread_gc()
    try:
        gc.enable()
        gc.collect()                 # start from a clean slate, on this thread
        finalized_on: list = []
        a, b = [], _Sentinel(finalized_on)
        a.append(b)
        b.cycle = a
        del a, b

        worker = _churn_on_worker()
        assert finalized_on == [worker]
        assert worker in gc_threads
    finally:
        install_gui_thread_gc()
    assert not gc.isenabled()
