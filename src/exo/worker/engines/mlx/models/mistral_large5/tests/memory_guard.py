"""Sample macOS host and optional worker counters for the two-Mac test."""

import ctypes
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace

_MAX_SWAP_BYTES = 16 * 1024 * 1024
_MIN_HEADROOM = 2_000_000_000


@dataclass(frozen=True)
class Sample:
    page_size: int
    available: int
    pressure: int
    swapouts: int  # Host pages since boot.
    worker_swapins: int | None  # Task ledger bytes since launch.


def _parse_host(raw: str, pressure: int) -> Sample:
    pages = [int(m[1]) for m in re.finditer(r"page size of (\d+) bytes", raw)]
    if len(pages) != 1 or pages[0] not in (4096, 16384):
        raise RuntimeError("Unknown vm_stat page size")
    page = pages[0]

    def counter(name: str) -> int:
        values = list(
            re.finditer(rf"^{re.escape(name)}:[ \t]+(\d+)\.[ \t]*$", raw, re.M)
        )
        if len(values) != 1:
            raise RuntimeError(f"Missing or ambiguous vm_stat counter {name}")
        return int(values[0][1])

    available = page * sum(
        counter(name) for name in ("Pages free", "File-backed pages", "Pages purgeable")
    )
    return Sample(page, available, pressure, counter("Swapouts"), None)


def _decode_task(data: bytes, page_size: int) -> int:
    if len(data) != 356 or int.from_bytes(data[12:16], "little") != page_size:
        raise RuntimeError("Task size or page size mismatch")
    return int.from_bytes(data[348:356], "little", signed=True)


def _task_swapins(page_size: int) -> int:
    # XNU mach/task_info.h, TASK_VM_INFO flavor 22. Ask only for the 4-byte
    # packed revision 6 prefix (89 natural_t words), not the latest SDK size.
    # This is a count of logical bytes credited to this process. It cannot
    # identify an outgoing page's owner or attribute a page to model weights.
    if sys.platform != "darwin" or sys.byteorder != "little":
        raise RuntimeError("Worker accounting requires little-endian macOS")
    lib = ctypes.CDLL(None)
    task = ctypes.c_uint32.in_dll(lib, "mach_task_self_")
    get_info = lib.task_info
    get_info.restype = ctypes.c_int
    get_info.argtypes = [
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    words = ctypes.c_uint32(89)
    buf = ctypes.create_string_buffer(89 * 4)
    if get_info(task, 22, buf, ctypes.byref(words)) != 0 or words.value != 89:
        raise RuntimeError("TASK_VM_INFO revision 6 unavailable")
    return _decode_task(buf.raw, page_size)


def _sample(process: bool) -> Sample:
    raw = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=3)
    pressure = subprocess.check_output(
        ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
        text=True,
        timeout=3,
    )
    host = _parse_host(raw, int(pressure))
    if process:
        return replace(host, worker_swapins=_task_swapins(host.page_size))
    return host


class MemoryGuard:
    """One baseline per rank, shared by loading and all prompts."""

    def __init__(
        self, mode: str = "strict", *, read: Callable[[], Sample] | None = None
    ) -> None:
        if mode not in ("strict", "process"):
            raise ValueError("Unknown memory guard")
        self.mode = mode
        self._read = read or (lambda: _sample(mode == "process"))
        self._inference = False
        self._events = 0
        self._initial = self._snapshot()
        self._last: Sample = self._initial
        self._minimum = self._initial.available
        if self._minimum < 28_500_000_000:
            raise MemoryError(f"Insufficient startup memory: {self._minimum:,} bytes")

    def _snapshot(self) -> Sample:
        try:
            state = self._read()
        except (OSError, ValueError, subprocess.SubprocessError, AttributeError) as exc:
            raise RuntimeError("Cannot read macOS memory counters") from exc
        worker = state.worker_swapins
        if (
            state.page_size not in (4096, 16384)
            or state.swapouts < 0
            or state.available < 0
            or (self.mode == "process" and worker is None)
            or (worker is not None and worker < 0)
        ):
            raise RuntimeError("Invalid memory counters")
        if state.pressure != 1:
            raise MemoryError(f"Stopped at elevated or unknown pressure: {state}")
        return state

    def begin_inference(self) -> None:
        if self._inference:
            raise RuntimeError("Inference already started")
        self.check()
        self._inference = True
        self._check_headroom(self._last)

    def _check_headroom(self, state: Sample) -> None:
        if (
            self.mode == "process"
            and self._inference
            and state.available < _MIN_HEADROOM
        ):
            raise MemoryError(f"Low inference headroom: {state}")

    def check(self) -> None:
        state = self._snapshot()
        if (
            state.page_size != self._last.page_size
            or state.swapouts < self._last.swapouts
            or (state.worker_swapins or 0) < (self._last.worker_swapins or 0)
        ):
            raise RuntimeError("Memory counters changed units or regressed")
        self._check_headroom(state)
        if (
            self.mode == "process"
            and state.worker_swapins != self._initial.worker_swapins
        ):
            raise MemoryError(
                f"Worker swap-in bytes rose from {self._initial.worker_swapins}: {state}"
            )
        if state.swapouts > self._last.swapouts:
            self._events += 1
            total = (state.swapouts - self._initial.swapouts) * state.page_size
            message = (
                f"System swapouts {self._initial.swapouts} -> {state.swapouts}, "
                f"{total:,} bytes in {self._events} sample intervals, "
                f"{state.available:,} available bytes, pressure {state.pressure}, "
                f"worker swap-in counter {state.worker_swapins}"
            )
            if (
                not self._inference
                or self.mode == "strict"
                or total > _MAX_SWAP_BYTES
                or self._events >= 3
            ):
                raise MemoryError(message)
            print(message, flush=True)
        self._last = state
        self._minimum = min(self._minimum, state.available)

    def metrics(self) -> dict[str, int | str | None]:
        pages = self._last.swapouts - self._initial.swapouts
        worker = self._last.worker_swapins
        return {
            "memory_guard": self.mode,
            "swapouts": pages,
            "page_size": self._last.page_size,
            "system_swapout_bytes": pages * self._last.page_size,
            "worker_swapin_bytes": (
                None if worker is None else worker - (self._initial.worker_swapins or 0)
            ),
            "swap_events": self._events,
            "minimum_available_bytes": self._minimum,
        }
