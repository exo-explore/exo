"""Deterministic bridge memory checks with no host or model dependencies."""

from collections.abc import Callable

import pytest

from exo.worker.engines.mlx.models.mistral_large5.tests.memory_guard import (
    MemoryGuard,
    Sample,
    _decode_task,  # pyright: ignore[reportPrivateUsage]
    _parse_host,  # pyright: ignore[reportPrivateUsage]
)

_START = 28_500_000_000
_FLOOR = 2_000_000_000
_LIMIT = 16 * 1024**2
_VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                      10.
Pages active:                   900.
File-backed pages:               20.
Pages purgeable:                  3.
Swapouts:                        42.
"""


def _read(*samples: Sample) -> Callable[[], Sample]:
    return iter(samples).__next__


def _sample(
    swaps: int = 100,
    *,
    page: int = 16384,
    available: int = _START,
    pressure: int = 1,
    worker: int | None = 16384,
) -> Sample:
    return Sample(page, available, pressure, swaps, worker)


def test_parse_host_uses_only_reclaimable_pages() -> None:
    assert _parse_host(_VM_STAT, 2) == Sample(16384, 33 * 16384, 2, 42, None)


def test_task_vm_info_rev6_uses_full_ledger_and_validates_layout() -> None:
    raw = bytearray(356)
    raw[12:16] = (16384).to_bytes(4, "little")
    raw[344:348] = (19).to_bytes(4, "little")  # Decompressions are independent.
    raw[348:356] = (2**34 + 16384).to_bytes(8, "little")
    assert _decode_task(bytes(raw), 16384) == 2**34 + 16384
    with pytest.raises(RuntimeError):
        _decode_task(bytes(raw[:348]), 16384)
    with pytest.raises(RuntimeError):
        _decode_task(bytes(raw), 4096)


@pytest.mark.parametrize("pages", [96, 4, 576])
def test_isolated_host_swapout_after_load(pages: int) -> None:
    guard = MemoryGuard(
        "process", read=_read(_sample(), _sample(), _sample(100 + pages))
    )
    guard.begin_inference()
    guard.check()
    assert guard.metrics()["system_swapout_bytes"] == pages * 16384
    assert guard.metrics()["worker_swapin_bytes"] == 0
    with pytest.raises(RuntimeError):
        guard.begin_inference()


@pytest.mark.parametrize(
    "raw",
    [
        _VM_STAT.replace("page size", "unknown"),
        _VM_STAT.replace("16384", "8192"),
        _VM_STAT.replace("42.", "-1."),
        _VM_STAT.replace("Pages purgeable", "Missing"),
        _VM_STAT + "Swapouts: 42.\n",
    ],
)
def test_malformed_host_sample(raw: str) -> None:
    with pytest.raises(RuntimeError):
        _parse_host(raw, 1)


def test_invalid_mode() -> None:
    with pytest.raises(ValueError):
        MemoryGuard("disabled", read=_read(_sample()))


def test_failed_sample_stops_the_run() -> None:
    def unavailable() -> Sample:
        raise OSError("no reading")

    with pytest.raises(RuntimeError):
        MemoryGuard(read=unavailable)


@pytest.mark.parametrize("mode", ["strict", "process"])
def test_startup_and_pressure_checks(mode: str) -> None:
    with pytest.raises(MemoryError):
        MemoryGuard(mode, read=_read(_sample(available=_START - 1)))
    with pytest.raises(MemoryError):
        MemoryGuard(mode, read=_read(_sample(pressure=2)))
    guard = MemoryGuard(mode, read=_read(_sample(), _sample(), _sample(pressure=2)))
    guard.begin_inference()
    with pytest.raises(MemoryError):
        guard.check()


def test_strict_is_default_and_never_allows_new_swapouts() -> None:
    base = _sample(worker=None)
    guard = MemoryGuard(read=_read(base, base, _sample(101, worker=None)))
    guard.begin_inference()
    assert guard.metrics()["memory_guard"] == "strict"
    assert guard.metrics()["worker_swapin_bytes"] is None
    with pytest.raises(MemoryError):
        guard.check()


@pytest.mark.parametrize(
    ("mode", "bad"),
    [
        ("strict", _sample(101)),
        ("process", _sample(101)),
        ("process", _sample(worker=16385)),
    ],
)
def test_stays_strict_through_last_load_sample(mode: str, bad: Sample) -> None:
    guard = MemoryGuard(mode, read=_read(_sample(), bad))
    with pytest.raises(MemoryError):
        guard.check()
    guard = MemoryGuard(mode, read=_read(_sample(), bad))
    with pytest.raises(MemoryError):
        guard.begin_inference()


def test_headroom_is_checked_at_inference_start() -> None:
    guard = MemoryGuard("process", read=_read(_sample(), _sample(available=_FLOOR - 1)))
    with pytest.raises(MemoryError):
        guard.begin_inference()


@pytest.mark.parametrize("page", [4096, 16384])
def test_cumulative_swapout_bytes(page: int) -> None:
    pages = _LIMIT // page
    base = _sample(page=page)
    loaded = _sample(page=page, available=_FLOOR)
    limit = _sample(100 + pages, page=page, available=_FLOOR + 1)
    guard = MemoryGuard(
        "process", read=_read(base, loaded, limit, _sample(101 + pages, page=page))
    )
    guard.begin_inference()
    guard.check()
    assert guard.metrics() == {
        "memory_guard": "process",
        "page_size": page,
        "swapouts": pages,
        "system_swapout_bytes": _LIMIT,
        "worker_swapin_bytes": 0,
        "swap_events": 1,
        "minimum_available_bytes": _FLOOR,
    }
    with pytest.raises(MemoryError):
        guard.check()


def test_third_positive_interval_stops_even_after_quiet_samples() -> None:
    guard = MemoryGuard(
        "process", read=_read(*map(_sample, (100, 100, 102, 102, 103, 103, 104)))
    )
    guard.begin_inference()
    for _ in range(4):
        guard.check()
    assert guard.metrics()["swap_events"] == 2
    with pytest.raises(MemoryError):
        guard.check()


def test_counter_regression_above_baseline_still_fails() -> None:
    guard = MemoryGuard(
        "process", read=_read(_sample(), _sample(), _sample(103), _sample(102))
    )
    guard.begin_inference()
    guard.check()
    with pytest.raises(RuntimeError):
        guard.check()


@pytest.mark.parametrize("bad", [_sample(worker=16385), _sample(available=_FLOOR - 1)])
def test_process_mode_stops_on_worker_swapin_or_low_headroom(bad: Sample) -> None:
    guard = MemoryGuard("process", read=_read(_sample(), _sample(), bad))
    guard.begin_inference()
    with pytest.raises(MemoryError):
        guard.check()


@pytest.mark.parametrize(
    "bad",
    [
        _sample(page=8192),
        _sample(page=4096),
        _sample(available=-1),
        _sample(-1),
        _sample(99),
        _sample(worker=None),
        _sample(worker=-1),
        _sample(worker=16383),
    ],
)
def test_process_mode_rejects_invalid_or_regressing_counters(bad: Sample) -> None:
    guard = MemoryGuard("process", read=_read(_sample(), _sample(), bad))
    guard.begin_inference()
    with pytest.raises(RuntimeError):
        guard.check()
