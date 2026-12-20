"""Low-overhead resource monitoring for isolated optimization benchmarks.

Uses only the Python standard library plus the system NVML DLL. No project
data, participant identifiers, or paths are recorded.
"""
from __future__ import annotations

import ctypes
import threading
import time
from ctypes import wintypes
from typing import Any


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


class _Nvml:
    def __init__(self) -> None:
        self._library = None
        self._handle = ctypes.c_void_p()
        try:
            self._library = ctypes.WinDLL("nvml.dll")
            init = getattr(self._library, "nvmlInit_v2", None)
            if init is None:
                init = self._library.nvmlInit
            if int(init()) != 0:
                self._library = None
                return
            getter = getattr(
                self._library, "nvmlDeviceGetHandleByIndex_v2", None
            )
            if getter is None:
                getter = self._library.nvmlDeviceGetHandleByIndex
            if int(getter(0, ctypes.byref(self._handle))) != 0:
                self.close()
        except (OSError, AttributeError, ValueError):
            self._library = None
            self._handle = ctypes.c_void_p()

    @property
    def available(self) -> bool:
        return self._library is not None and bool(self._handle)

    def sample(self) -> dict[str, Any] | None:
        if not self.available:
            return None
        memory = _NvmlMemory()
        utilization = _NvmlUtilization()
        temperature = ctypes.c_uint()
        try:
            if int(
                self._library.nvmlDeviceGetMemoryInfo(
                    self._handle, ctypes.byref(memory)
                )
            ) != 0:
                return None
            if int(
                self._library.nvmlDeviceGetUtilizationRates(
                    self._handle, ctypes.byref(utilization)
                )
            ) != 0:
                return None
            if int(
                self._library.nvmlDeviceGetTemperature(
                    self._handle, 0, ctypes.byref(temperature)
                )
            ) != 0:
                return None
        except (OSError, AttributeError):
            return None
        return {
            "memory_total_gib": memory.total / (1024 ** 3),
            "memory_used_gib": memory.used / (1024 ** 3),
            "memory_free_gib": memory.free / (1024 ** 3),
            "utilization_gpu_pct": int(utilization.gpu),
            "utilization_memory_pct": int(utilization.memory),
            "temperature_c": int(temperature.value),
        }

    def close(self) -> None:
        if self._library is not None:
            try:
                self._library.nvmlShutdown()
            except (OSError, AttributeError):
                pass
        self._library = None
        self._handle = ctypes.c_void_p()


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def system_memory_sample() -> dict[str, float] | None:
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        total_gib = status.ullTotalPhys / (1024 ** 3)
        available_gib = status.ullAvailPhys / (1024 ** 3)
        return {
            "total_gib": total_gib,
            "available_gib": available_gib,
            "used_gib": total_gib - available_gib,
        }
    except (OSError, AttributeError):
        return None


class ResourceMonitor:
    """Sample GPU and system memory while a stage subprocess runs."""

    def __init__(self, interval_seconds: float = 0.25) -> None:
        self.interval_seconds = max(0.05, float(interval_seconds))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml = _Nvml()
        self._samples: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._started_at = 0.0
        self._stopped_at = 0.0

    def _record(self) -> None:
        sample = {
            "time_seconds": time.perf_counter() - self._started_at,
            "gpu": self._nvml.sample(),
            "system_memory": system_memory_sample(),
        }
        with self._lock:
            self._samples.append(sample)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._record()

    def start(self) -> None:
        self._started_at = time.perf_counter()
        self._record()
        self._thread = threading.Thread(
            target=self._run,
            name="optimization-lab-monitor",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._record()
        self._stopped_at = time.perf_counter()
        self._nvml.close()
        return self.summary()

    def summary(self) -> dict[str, Any]:
        with self._lock:
            samples = list(self._samples)
        gpu_samples = [s["gpu"] for s in samples if s.get("gpu")]
        memory_samples = [
            s["system_memory"] for s in samples if s.get("system_memory")
        ]

        def _aggregate(values: list[float]) -> dict[str, float] | None:
            if not values:
                return None
            return {
                "min": min(values),
                "max": max(values),
                "mean": sum(values) / len(values),
                "first": values[0],
                "last": values[-1],
            }

        summary: dict[str, Any] = {
            "duration_seconds": self._stopped_at - self._started_at
            if self._stopped_at
            else 0.0,
            "sample_count": len(samples),
            "gpu_available": bool(gpu_samples),
        }
        if gpu_samples:
            summary["gpu"] = {
                "memory_total_gib": gpu_samples[0]["memory_total_gib"],
                "memory_used_gib": _aggregate(
                    [s["memory_used_gib"] for s in gpu_samples]
                ),
                "memory_free_gib": _aggregate(
                    [s["memory_free_gib"] for s in gpu_samples]
                ),
                "utilization_gpu_pct": _aggregate(
                    [float(s["utilization_gpu_pct"]) for s in gpu_samples]
                ),
                "temperature_c": _aggregate(
                    [float(s["temperature_c"]) for s in gpu_samples]
                ),
            }
        if memory_samples:
            summary["system_memory"] = {
                "total_gib": memory_samples[0]["total_gib"],
                "used_gib": _aggregate(
                    [s["used_gib"] for s in memory_samples]
                ),
                "available_gib": _aggregate(
                    [s["available_gib"] for s in memory_samples]
                ),
            }
        return summary
