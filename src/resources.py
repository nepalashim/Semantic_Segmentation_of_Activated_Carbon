"""Resource cost of a model: parameters, FLOPs, latency, memory and GPU energy.

FLOPs come from torch's built-in FlopCounterMode (1 multiply-add = 2 FLOPs), so no extra
dependency is needed. GPU energy is read from the driver's cumulative energy counter (NVML).

One-thread CPU latency is measured pinned to the fastest logical CPU. The laptop's Core Ultra 9 185H
mixes performance, efficiency and low-power cores (a fixed convolution takes 2.5, 6 and 9.5 ms on
them), and unpinned one-thread timings jumped ~2x depending on where Windows put the thread.
"""

import functools
import statistics
import time
from contextlib import contextmanager

import psutil
import torch
from torch.utils.flop_counter import FlopCounterMode

FULL_IMAGE = (1, 1, 896, 1280)  # one databar-cropped image at native resolution


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def count_flops(model: torch.nn.Module, input_shape=FULL_IMAGE) -> int:
    device = next(model.parameters()).device
    counter = FlopCounterMode(display=False)
    with counter:
        model.eval()(torch.zeros(input_shape, device=device))
    return counter.get_total_flops()


@torch.no_grad()
def latency_ms(model: torch.nn.Module, input_shape=FULL_IMAGE, device="cpu", threads: int | None = None,
               warmup: int = 3, repeats: int = 10) -> float:
    """Median forward-pass time in ms. `threads` limits CPU threads (None = torch default)."""
    previous_threads = torch.get_num_threads()
    if threads is not None:
        torch.set_num_threads(threads)
    try:
        model = model.to(device).eval()
        x = torch.zeros(input_shape, device=device)
        times = []
        for i in range(warmup + repeats):
            if device != "cpu":
                torch.cuda.synchronize()
            start = time.perf_counter()
            model(x)
            if device != "cpu":
                torch.cuda.synchronize()
            if i >= warmup:
                times.append(1000 * (time.perf_counter() - start))
        return statistics.median(times)
    finally:
        torch.set_num_threads(previous_threads)


@torch.no_grad()
def peak_gpu_memory_mb(model: torch.nn.Module, input_shape=FULL_IMAGE) -> float:
    model = model.to("cuda").eval()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model(torch.zeros(input_shape, device="cuda"))
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2**20


@contextmanager
def gpu_energy():
    """Measure GPU energy and wall time of a block: `with gpu_energy() as e: ...; e["wh"]`.

    e["wh"] stays None if NVML or the energy counter is unavailable.
    """
    result = {"wh": None, "seconds": None}
    handle = None
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        start_mj = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
    except Exception:
        handle = None
    start = time.perf_counter()
    try:
        yield result
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        result["seconds"] = time.perf_counter() - start
        if handle is not None:
            result["wh"] = (pynvml.nvmlDeviceGetTotalEnergyConsumption(handle) - start_mj) / 3.6e6


def on_ac_power() -> bool:
    """True when plugged in (or on a machine without a battery). On battery, clocks and timings drop."""
    battery = psutil.sensors_battery()
    return battery is None or battery.power_plugged


def wait_for_ac_power(poll_seconds: float = 60):
    """Block until the machine is plugged in, so a measured job never starts on battery."""
    if not on_ac_power():
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] on battery: waiting for AC power", flush=True)
        while not on_ac_power():
            time.sleep(poll_seconds)
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] AC power back", flush=True)


@contextmanager
def pinned(cpus: list[int] | None):
    """Restricts this process to `cpus` (None = no change), restoring the previous affinity after."""
    process = psutil.Process()
    previous = process.cpu_affinity()
    if cpus is not None:
        process.cpu_affinity(cpus)
    try:
        yield
    finally:
        process.cpu_affinity(previous)


@functools.lru_cache(maxsize=1)
def fastest_cpu() -> int:
    """The logical CPU that runs a fixed one-thread convolution fastest (a performance core)."""
    conv, x = torch.nn.Conv2d(32, 32, 3, padding=1).eval(), torch.randn(1, 32, 128, 128)
    times = {}
    for cpu in range(psutil.cpu_count()):
        with pinned([cpu]):
            times[cpu] = latency_ms(conv, tuple(x.shape), "cpu", threads=1, warmup=3, repeats=15)
    return min(times, key=times.get)


def cpu_latency_ms(model: torch.nn.Module, input_shape=FULL_IMAGE, threads: int | None = None) -> float:
    """CPU latency; a one-thread run is pinned to the fastest core, a multi-thread run is not pinned."""
    with pinned([fastest_cpu()] if threads == 1 else None):
        return latency_ms(model, input_shape, "cpu", threads)


def profile(model: torch.nn.Module, input_shape=FULL_IMAGE, cpu_threads=(1, None)) -> dict:
    """All inference-cost numbers for one model at one input size."""
    stats = {"params": count_params(model), "gflops": count_flops(model.cpu(), input_shape) / 1e9}
    for threads in cpu_threads:
        stats[f"cpu_ms_{threads or 'all'}threads"] = cpu_latency_ms(model, input_shape, threads)
    if torch.cuda.is_available():
        stats["gpu_ms"] = latency_ms(model, input_shape, "cuda")
        stats["gpu_peak_mb"] = peak_gpu_memory_mb(model, input_shape)
        model.cpu()
    return stats
