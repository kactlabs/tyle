"""Prefetch driven by `exec_order_index` (requirements A3), and page-cache helpers for cold-start measurements.

A TYLE file written with FLAG_EXEC_ORDER stores tensors in execution order, so the weights of the next few steps
are one contiguous byte range. `Prefetcher` runs a background thread that keeps read-ahead a window of `window`
steps ahead of the consumer: the consumer calls `begin(step)` when it starts a step, and the thread advises every
step up to `step + window` that it has not advised yet, in order. Advice only asks the kernel to start reading; it
never writes to tensor memory and never blocks the consumer.

Two read-ahead methods:

    "rdadvise"  fcntl(F_RDADVISE) on the file: macOS's asynchronous read-ahead. On an Apple M4 it brings a cold
                108 MiB file into the page cache in about 17 ms (the SSD's sequential speed).
    "willneed"  madvise(MADV_WILLNEED) on the mapping, the Linux technique. On macOS it has no measurable effect
                for file mappings (the same file takes about 150 ms, as with plain page faults).

"rdadvise" is the default; it is implemented for macOS only.

With `release_behind=True` (requirements A6, models larger than RAM) the thread also drops every finished step
from memory once the consumer has moved past it, with msync(MS_INVALIDATE), so the resident part of the model stays
about one window wide instead of filling RAM. A Prefetcher covers one pass over the model, in step order; use a new
one for the next pass (the next token).

`evict_page_cache` and `resident_fraction` make and verify a cold start without root: on macOS,
msync(MS_INVALIDATE) on a read-only shared mapping drops the file's clean pages from the page cache, and mincore
reports how many pages are still resident. Both are implemented for macOS only.
"""

import ctypes
import fcntl
import mmap
import os
import struct
import sys
import threading
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np

from .types import TyleFile

PAGE_SIZE = mmap.PAGESIZE  # 16 KiB on Apple silicon


@dataclass(frozen=True)
class Step:
    """One exec_order_index value: its tensors and the page-aligned byte range they occupy in the mapping."""

    index: int
    tensors: Tuple[str, ...]
    start: int  # page-aligned offset into the mapping
    end: int    # page-aligned end (exclusive), clipped to the mapping size


def _base_address(mapping) -> int:
    return np.frombuffer(mapping, dtype=np.uint8, count=1).ctypes.data


def exec_order_steps(tf: TyleFile) -> List[Step]:
    """Group the tensors of a loaded file by exec_order_index, in increasing order, with their byte ranges."""
    if tf.mapping is None:
        raise ValueError("TyleFile has no mapping: load it with tyle.load")
    base = _base_address(tf.mapping)
    size = len(tf.mapping)
    groups = {}
    for t in tf.tensors:
        data = np.asarray(t.data)
        start = data.ctypes.data - base
        if not 0 <= start <= size - data.nbytes:
            raise ValueError(f"tensor {t.name!r} is not a view of this file's mapping")
        lo, hi, names = groups.get(t.exec_order_index, (start, start + data.nbytes, []))
        names.append(t.name)
        groups[t.exec_order_index] = (min(lo, start), max(hi, start + data.nbytes), names)
    steps = []
    for index in sorted(groups):
        lo, hi, names = groups[index]
        aligned_lo = lo // PAGE_SIZE * PAGE_SIZE
        aligned_hi = min(-(-hi // PAGE_SIZE) * PAGE_SIZE, size)
        steps.append(Step(index, tuple(names), aligned_lo, aligned_hi))
    return steps


F_RDADVISE = 44  # <sys/fcntl.h> on Darwin: issue an asynchronous advisory read
RDADVISE_CHUNK = 256 << 20  # radvisory.ra_count is an int, so large ranges are advised in pieces
METHODS = ("rdadvise", "willneed")


def rdadvise(fd: int, offset: int, length: int) -> None:
    """Ask macOS to read [offset, offset + length) of the file into the page cache, asynchronously."""
    _require_macos()
    end = offset + length
    while offset < end:
        count = min(RDADVISE_CHUNK, end - offset)
        fcntl.fcntl(fd, F_RDADVISE, struct.pack("qi4x", offset, count))  # struct radvisory {off_t; int}
        offset += count


class Prefetcher:
    """Keep read-ahead `window` steps ahead of the consumer, in exec_order_index order.

    Use as a context manager. Steps are positions in `exec_order_steps(tf)` (0, 1, 2, ...), not raw
    exec_order_index values. `method` is "rdadvise" (default, macOS) or "willneed". `advise`, if given, replaces
    the method and is called as advise(start, length) with byte offsets into the file; tests pass a recorder.
    """

    def __init__(self, tf: TyleFile, window: int, method: str = "rdadvise",
                 advise: Optional[Callable[[int, int], None]] = None, release_behind: bool = False,
                 release: Optional[Callable[[int, int], None]] = None):
        if window < 0:
            raise ValueError(f"window must be >= 0, got {window}")
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        self.steps = exec_order_steps(tf)
        self.window = window
        self.method = method
        self.release_behind = release_behind
        self.released_bytes = 0
        self._fd: Optional[int] = None
        if release_behind and release is None:
            mapping = tf.mapping
            release = lambda start, length: release_range(mapping, start, length)  # noqa: E731
        self._release = release
        if advise is None:
            if method == "willneed":
                mapping = tf.mapping
                advise = lambda start, length: mapping.madvise(mmap.MADV_WILLNEED, start, length)  # noqa: E731
            else:
                _require_macos()
                if tf.path is None:
                    raise ValueError("TyleFile has no path: load it with tyle.load")
                self._fd = os.open(tf.path, os.O_RDONLY)
                fd = self._fd
                advise = lambda start, length: rdadvise(fd, start, length)  # noqa: E731
        self._advise = advise
        self._cond = threading.Condition()
        self._target = -1      # highest step position the consumer wants advised
        self._advised = -1     # highest step position advised so far
        self._current = -1     # step position the consumer is in (begin was called with it)
        self._released = 0     # steps [0, _released) have been released (release_behind only)
        self._stop = False
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._run, name="tyle-prefetch", daemon=True)

    def __enter__(self) -> "Prefetcher":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    def begin(self, step: int) -> None:
        """The consumer is starting step `step`: advise up to `step + window`. Never blocks on I/O."""
        if not 0 <= step < len(self.steps):
            raise IndexError(f"step {step} outside 0..{len(self.steps) - 1}")
        with self._cond:
            self._target = max(self._target, min(step + self.window, len(self.steps) - 1))
            self._current = step
            self._cond.notify()

    def wait_advised(self, step: int, timeout: float = 5.0) -> bool:
        """Block until step `step` has been advised (for tests and diagnostics). Returns False on timeout."""
        with self._cond:
            return self._cond.wait_for(lambda: self._advised >= step or self._error is not None, timeout)

    def wait_released(self, steps: int, timeout: float = 5.0) -> bool:
        """Block until the first `steps` steps have been released (release_behind only). False on timeout."""
        with self._cond:
            return self._cond.wait_for(lambda: self._released >= steps or self._error is not None, timeout)

    def _pending_release(self) -> bool:
        return self.release_behind and self._released < self._current

    @property
    def advised_through(self) -> int:
        """Highest step position advised so far (-1 if none)."""
        with self._cond:
            return self._advised

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify()
        if self._thread.is_alive():
            self._thread.join()
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        if self._error is not None:
            raise RuntimeError("prefetch thread failed") from self._error

    def _run(self) -> None:
        try:
            while True:
                with self._cond:
                    self._cond.wait_for(
                        lambda: self._stop or self._advised < self._target or self._pending_release()
                    )
                    if self._stop:
                        return
                    advise_next = self._advised < self._target  # read-ahead first: it is on the critical path
                    position = self._advised + 1 if advise_next else None
                    release_upto = self._current
                if advise_next:
                    step = self.steps[position]
                    if step.end > step.start:
                        self._advise(step.start, step.end - step.start)
                    with self._cond:
                        self._advised = position
                        self._cond.notify_all()
                    continue
                # Release finished steps: whole pages from the first unreleased step up to the current step's
                # page-aligned start, so a page shared with the current step is never dropped.
                start = self.steps[self._released].start
                end = self.steps[release_upto].start
                if end > start:
                    self._release(start, end - start)
                    self.released_bytes += end - start
                with self._cond:
                    self._released = release_upto
                    self._cond.notify_all()
        except BaseException as e:  # surfaced by close()
            with self._cond:
                self._error = e
                self._cond.notify_all()


# ---- page cache (macOS) ---------------------------------------------------------------------------------

MS_INVALIDATE = 0x2  # <sys/mman.h> on Darwin


def _require_macos() -> None:
    if sys.platform != "darwin":
        raise NotImplementedError("page-cache eviction and residency are implemented for macOS only")


def _libc():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    return libc


def _map(path: str) -> mmap.mmap:
    with open(path, "rb") as f:
        return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)


def release_range(mapping, start: int, length: int) -> None:
    """Drop [start, start + length) of a read-only file mapping from memory and the page cache (macOS).

    msync(MS_INVALIDATE) on a page-aligned range removes exactly those pages; madvise(MADV_DONTNEED) and
    MADV_FREE have no effect on file pages on macOS, and MADV_PAGEOUT is not supported. Raises OSError on failure.
    """
    _require_macos()
    if start % PAGE_SIZE:
        raise ValueError(f"start {start} is not a multiple of the page size {PAGE_SIZE}")
    if _libc().msync(_base_address(mapping) + start, length, MS_INVALIDATE) != 0:
        raise OSError(ctypes.get_errno(), f"msync(MS_INVALIDATE) failed at offset {start}")


def evict_page_cache(path: str) -> None:
    """Drop the file's clean pages from the page cache (macOS, no root needed). Raises OSError on failure."""
    _require_macos()
    mapping = _map(path)
    try:
        if _libc().msync(_base_address(mapping), len(mapping), MS_INVALIDATE) != 0:
            raise OSError(ctypes.get_errno(), f"msync(MS_INVALIDATE) failed for {path}")
    finally:
        mapping.close()


def resident_fraction(path: str) -> float:
    """Fraction of the file's pages currently in memory, from mincore (macOS). Raises OSError on failure."""
    _require_macos()
    mapping = _map(path)
    try:
        pages = -(-len(mapping) // PAGE_SIZE)
        vec = ctypes.create_string_buffer(pages)
        if _libc().mincore(_base_address(mapping), len(mapping), vec) != 0:
            raise OSError(ctypes.get_errno(), f"mincore failed for {path}")
        return sum(b & 1 for b in vec.raw) / pages
    finally:
        mapping.close()
