"""Hardware telemetry sources. Missing readings are None (never zero) and mark the sample invalid.

* MockTelemetry   - deterministic, scenario-driven (thermal ramp, injected invalid windows)
* NvmlTelemetry   - discrete NVIDIA GPUs (RTX 4090/5090) via nvidia-ml-py, optional import
* parse_tegrastats - Jetson line parser; uses the VDD_IN total-input rail only (no rail summing)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

MB = 1024 * 1024


@dataclass
class TelemetryReading:
    memory_total_bytes: int | None
    memory_used_bytes: int | None
    temperature_c: float | None
    power_mw: float | None
    valid: bool
    source: str

    @property
    def memory_available_bytes(self) -> int | None:
        if self.memory_total_bytes is None or self.memory_used_bytes is None:
            return None
        return self.memory_total_bytes - self.memory_used_bytes


class MockTelemetry:
    def __init__(self, total_bytes: int, used_bytes: int, temperature_fn: Callable[[int], float | None],
                 invalid_fn: Callable[[int], bool]) -> None:
        self.total = total_bytes
        self.used = used_bytes
        self.temperature_fn = temperature_fn
        self.invalid_fn = invalid_fn

    def read(self, now_ns: int) -> TelemetryReading:
        if self.invalid_fn(now_ns):
            return TelemetryReading(self.total, self.used, None, None, False, "mock")
        return TelemetryReading(self.total, self.used, self.temperature_fn(now_ns), None, True, "mock")


class NvmlTelemetry:
    def __init__(self, device_index: int = 0) -> None:
        import pynvml  # provided by nvidia-ml-py; optional dependency

        self._nv = pynvml
        pynvml.nvmlInit()
        self._h = pynvml.nvmlDeviceGetHandleByIndex(device_index)

    def read(self, now_ns: int) -> TelemetryReading:
        nv = self._nv
        try:
            mem = nv.nvmlDeviceGetMemoryInfo(self._h)
            temp = float(nv.nvmlDeviceGetTemperature(self._h, nv.NVML_TEMPERATURE_GPU))
            power = float(nv.nvmlDeviceGetPowerUsage(self._h))  # mW
            return TelemetryReading(int(mem.total), int(mem.used), temp, power, True, "nvml")
        except Exception:  # noqa: BLE001 - any NVML failure => invalid sample, never zeros
            return TelemetryReading(None, None, None, None, False, "nvml")


_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
_TEMP = re.compile(r"(?:GPU|gpu)@([\d.]+)C")
_VDD_IN = re.compile(r"VDD_IN (\d+)mW")


def parse_tegrastats(line: str) -> TelemetryReading:
    """Parse one tegrastats line. Jetson memory is unified (CPU+GPU share RAM)."""
    ram, temp, vin = _RAM.search(line), _TEMP.search(line), _VDD_IN.search(line)
    used = int(ram.group(1)) * MB if ram else None
    total = int(ram.group(2)) * MB if ram else None
    t = float(temp.group(1)) if temp else None
    p = float(vin.group(1)) if vin else None
    return TelemetryReading(total, used, t, p, ram is not None and temp is not None, "tegrastats")
