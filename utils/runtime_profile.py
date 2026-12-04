"""Small, dependency-light wall-time and PyTorch CUDA allocator profiler.

The reported CUDA values are allocator peaks from ``torch.cuda``.  They do not
include CUDA driver/context memory or allocations made by other libraries, so
they must not be compared directly with total process memory from nvidia-smi.
"""
from __future__ import annotations

import copy
import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable


_MIB = 1024.0 * 1024.0


class RuntimeProfiler:
    """Collect serial phase timings and CUDA allocator peaks.

    ``torch_module`` is injectable so the helper can be unit-tested without a
    CUDA device.  CPU RSS is intentionally not estimated: CPU-memory fields are
    always null rather than implying an unreliable measurement.
    """

    SCHEMA_VERSION = 1
    MEMORY_SEMANTICS = (
        "PyTorch CUDA allocator peaks only (torch.cuda.max_memory_*); excludes "
        "CUDA driver/context, other libraries, and total nvidia-smi process memory"
    )

    def __init__(
        self,
        device: Any,
        *,
        torch_module: Any = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if torch_module is None:
            try:
                import torch as torch_module  # type: ignore[no-redef]
            except ImportError:
                torch_module = None
        self.torch = torch_module
        self.clock = clock
        self.device = str(device)
        self.cuda_enabled = bool(
            torch_module is not None
            and self.device.startswith("cuda")
            and torch_module.cuda.is_available()
        )
        self.payload: dict[str, Any] = {
            "schema_version": self.SCHEMA_VERSION,
            "device": self.device,
            "memory_semantics": self.MEMORY_SEMANTICS,
            "cpu_memory_measured": False,
            "phases": {},
        }

    def _sync(self) -> None:
        if self.cuda_enabled:
            self.torch.cuda.synchronize(self.device)

    def _prepare(self, *, reset_cuda_peak: bool, empty_cuda_cache: bool) -> None:
        if not self.cuda_enabled:
            return
        self._sync()
        if empty_cuda_cache:
            self.torch.cuda.empty_cache()
            self._sync()
        if reset_cuda_peak:
            self.torch.cuda.reset_peak_memory_stats(self.device)

    def _memory(self) -> dict[str, Any]:
        if not self.cuda_enabled:
            allocated = reserved = None
        else:
            allocated = int(self.torch.cuda.max_memory_allocated(self.device))
            reserved = int(self.torch.cuda.max_memory_reserved(self.device))
        return {
            "peak_cuda_allocated_bytes": allocated,
            "peak_cuda_allocated_mib": None if allocated is None else allocated / _MIB,
            "peak_cuda_reserved_bytes": reserved,
            "peak_cuda_reserved_mib": None if reserved is None else reserved / _MIB,
            "peak_cpu_memory_bytes": None,
            "peak_cpu_memory_mib": None,
        }

    def _finish_failed_record(
        self, record: dict[str, Any], started: float, exc: BaseException
    ) -> None:
        """Best-effort failure accounting that cannot replace ``exc``."""
        profiling_errors = []
        try:
            self._sync()
        except BaseException as profile_exc:  # preserve the measured exception
            profiling_errors.append(f"synchronize:{type(profile_exc).__name__}")
        try:
            memory = self._memory()
        except BaseException as profile_exc:  # preserve the measured exception
            profiling_errors.append(f"memory:{type(profile_exc).__name__}")
            memory = {
                "peak_cuda_allocated_bytes": None,
                "peak_cuda_allocated_mib": None,
                "peak_cuda_reserved_bytes": None,
                "peak_cuda_reserved_mib": None,
                "peak_cpu_memory_bytes": None,
                "peak_cpu_memory_mib": None,
            }
        record.update({
            "status": "failed",
            "wall_time_seconds": float(self.clock() - started),
            "error_type": type(exc).__name__,
            **memory,
        })
        if profiling_errors:
            record["profiling_errors"] = profiling_errors

    @contextmanager
    def phase(
        self,
        name: str,
        *,
        reset_cuda_peak: bool = False,
        empty_cuda_cache: bool = False,
        metadata: dict[str, Any] | None = None,
    ):
        """Measure a phase, mark failures, and always re-raise original errors."""
        self._prepare(
            reset_cuda_peak=reset_cuda_peak,
            empty_cuda_cache=empty_cuda_cache,
        )
        self._sync()
        started = self.clock()
        record: dict[str, Any] = {
            "status": "running",
            "device": self.device,
        }
        if metadata:
            record.update(copy.deepcopy(metadata))
        self.payload["phases"][name] = record
        try:
            yield record
        except BaseException as exc:
            self._finish_failed_record(record, started, exc)
            raise
        else:
            self._sync()
            record.update({
                "status": "complete",
                "wall_time_seconds": float(self.clock() - started),
                **self._memory(),
            })

    @contextmanager
    def child_timer(self, parent: dict[str, Any], collection: str, metadata=None):
        """Time a nested operation without resetting or attributing CUDA peaks."""
        self._sync()
        started = self.clock()
        record = {
            "status": "running",
            "device": self.device,
            **copy.deepcopy(metadata or {}),
        }
        parent.setdefault(collection, []).append(record)
        try:
            yield record
        except BaseException as exc:
            profiling_errors = []
            try:
                self._sync()
            except BaseException as profile_exc:
                profiling_errors.append(
                    f"synchronize:{type(profile_exc).__name__}"
                )
            record.update({
                "status": "failed",
                "wall_time_seconds": float(self.clock() - started),
                "error_type": type(exc).__name__,
            })
            if profiling_errors:
                record["profiling_errors"] = profiling_errors
            raise
        else:
            self._sync()
            record.update({
                "status": "complete",
                "wall_time_seconds": float(self.clock() - started),
            })

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(self.payload)

    def compose_phase(
        self,
        name: str,
        components: list[str] | tuple[str, ...],
        *,
        epochs_from: str | None = None,
    ) -> dict[str, Any]:
        """Create a non-overlapping aggregate from already measured phases."""
        missing_components = [
            item for item in components if item not in self.payload["phases"]
        ]
        records = [
            self.payload["phases"][item]
            for item in components
            if item in self.payload["phases"]
        ]
        statuses = [record.get("status") for record in records]
        status = (
            "failed" if "failed" in statuses
            else "complete" if (
                records and not missing_components
                and all(v == "complete" for v in statuses)
            )
            else "incomplete"
        )

        def peak(field):
            values = [record.get(field) for record in records]
            values = [value for value in values if value is not None]
            return max(values) if values else None

        allocated = peak("peak_cuda_allocated_bytes")
        reserved = peak("peak_cuda_reserved_bytes")
        record = {
            "status": status,
            "device": self.device,
            "wall_time_seconds": float(sum(
                float(item.get("wall_time_seconds", 0.0)) for item in records
            )),
            "components": list(components),
            "missing_components": missing_components,
            "peak_cuda_allocated_bytes": allocated,
            "peak_cuda_allocated_mib": None if allocated is None else allocated / _MIB,
            "peak_cuda_reserved_bytes": reserved,
            "peak_cuda_reserved_mib": None if reserved is None else reserved / _MIB,
            "peak_cpu_memory_bytes": None,
            "peak_cpu_memory_mib": None,
        }
        if epochs_from and epochs_from in self.payload["phases"]:
            record["epochs"] = copy.deepcopy(
                self.payload["phases"][epochs_from].get("epochs", [])
            )
        self.payload["phases"][name] = record
        return record

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(self.payload, handle, indent=2, ensure_ascii=False)


def attach_runtime_profile(result_path: str | Path, profile: dict[str, Any]) -> None:
    """Add profiling to an existing result JSON without touching other fields."""
    path = Path(result_path)
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    payload["runtime_profile"] = copy.deepcopy(profile)
    if isinstance(payload.get("reproducibility"), dict):
        payload["reproducibility"]["runtime_profile"] = copy.deepcopy(profile)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def log_profile(logger, name: str, record: dict[str, Any]) -> None:
    """Emit one concise, stable profile line."""
    seconds = record.get("wall_time_seconds")
    allocated = record.get("peak_cuda_allocated_mib")
    reserved = record.get("peak_cuda_reserved_mib")
    logger.info(
        "[profile:%s] status=%s wall=%.3fs peak_cuda_allocated=%sMiB "
        "peak_cuda_reserved=%sMiB",
        name,
        record.get("status", "unknown"),
        float(seconds or 0.0),
        "null" if allocated is None else f"{allocated:.2f}",
        "null" if reserved is None else f"{reserved:.2f}",
    )
