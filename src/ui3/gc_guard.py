"""Run Python's cyclic garbage collector on the GUI thread only.

Why this exists
---------------
ui3 runs Python on several non-GUI threads: the ``WorkerBridge`` drivers'
``ThreadPoolExecutor`` workers, the camera ``AcquisitionThread``, and the AI and
timelapse ``QThread`` workers. CPython runs an automatic cyclic collection on
whichever thread happens to trip the allocation threshold. If that is a worker
thread, every Qt wrapper sitting in a reference cycle (a widget that keeps a
closure over ``self``, a toast's ``QTimer``) is finalized *there*. A QObject
destroyed off its own thread cannot unregister its timers ("QObject::killTimer:
Timers cannot be stopped from another thread"), so the GUI thread's next
``processEvents()`` fires a timer at freed memory: EXC_BAD_ACCESS in
``QCoreApplication::sendEvent`` from ``QTimerInfoList::activateTimers``.

The fix takes the decision of *where* a collection runs away from the
allocator: automatic collection is disabled and a ``QTimer`` on the GUI thread
collects on the same generational thresholds CPython would have used. Cyclic
garbage made on a worker thread waits (at most one tick) and is then finalized
on the GUI thread, the only thread allowed to destroy a GUI-thread QObject.
Reference counting is untouched, so non-cyclic objects are still freed the
moment their last reference dies, on whatever thread that happens.

The same pattern is ``pyqtgraph.util.garbage_collector.GarbageCollector``; this
version is idempotent, thread-checked and can be uninstalled for tests.

Do not use ``QThread.currentThread()`` / ``app.thread()`` here: creating Python
wrappers for the main thread's ``QThread`` made the interpreter SIGSEGV in
QtCore's static destructors at ``exit()`` after a full pytest run (bisected
2026-11-17, PySide6 6.10.2 / CPython 3.13). The GUI thread is the thread that
created the QApplication, which for ui3 is always Python's main thread.
"""
from __future__ import annotations

import atexit
import gc
import threading
from typing import Optional

from PySide6.QtCore import QCoreApplication, QObject, QTimer

#: Tick interval of the GUI-thread collector, in milliseconds.
DEFAULT_INTERVAL_MS = 1000


class GuiThreadGC(QObject):
    """Owns the GUI-thread collection timer while automatic GC is disabled."""

    def __init__(self, app: QCoreApplication,
                 interval_ms: int = DEFAULT_INTERVAL_MS) -> None:
        super().__init__(app)
        self._was_enabled = gc.isenabled()
        # Read before disabling: these are the thresholds the interpreter
        # would have collected at, and tick() honours them.
        self._threshold = gc.get_threshold()
        self.collections = 0
        self._timer = QTimer(self)
        self._timer.setInterval(int(interval_ms))
        self._timer.timeout.connect(self.tick)
        gc.disable()
        self._timer.start()

    @property
    def active(self) -> bool:
        return self._timer.isActive()

    def tick(self) -> int:
        """Collect what the automatic collector would have, on this thread.

        Generational, like CPython: gen 0 when its count passes threshold 0,
        escalating to gen 1 / gen 2 when theirs pass too. Cheap when there is
        nothing to do (one ``get_count`` call). Returns objects found
        unreachable.
        """
        t0, t1, t2 = self._threshold
        c0, c1, c2 = gc.get_count()
        if c0 <= t0:
            return 0
        if t1 and c1 > t1 and t2 and c2 > t2:
            gen = 2
        elif t1 and c1 > t1:
            gen = 1
        else:
            gen = 0
        self.collections += 1
        return gc.collect(gen)

    def uninstall(self) -> None:
        """Stop the timer and give collection back to the interpreter."""
        self._timer.stop()
        if self._was_enabled:
            gc.enable()


_guard: Optional[GuiThreadGC] = None
_atexit_registered = False


def _restore_at_exit() -> None:
    """Finalize the interpreter with automatic GC as it found it.

    atexit handlers run on the main thread after non-daemon threads are
    joined, so shutdown then proceeds exactly as it would without the guard.
    """
    if _guard is not None:
        _guard.uninstall()


def install_gui_thread_gc(
        interval_ms: int = DEFAULT_INTERVAL_MS) -> Optional[GuiThreadGC]:
    """Move all cyclic collection onto the GUI thread (idempotent).

    Returns the active guard, or ``None`` when it cannot be installed: no
    ``QCoreApplication`` yet, or called off the main thread (the timer must
    live on the GUI thread to be useful).
    """
    global _guard, _atexit_registered
    app = QCoreApplication.instance()
    if app is None or threading.current_thread() is not threading.main_thread():
        return None
    if _guard is not None and _guard.active:
        return _guard
    if not _atexit_registered:
        atexit.register(_restore_at_exit)
        _atexit_registered = True
    _guard = GuiThreadGC(app, interval_ms)
    return _guard


def uninstall_gui_thread_gc() -> None:
    """Undo :func:`install_gui_thread_gc` (tests only)."""
    global _guard
    if _guard is not None:
        _guard.uninstall()
        _guard.deleteLater()
        _guard = None


def current_guard() -> Optional[GuiThreadGC]:
    return _guard
