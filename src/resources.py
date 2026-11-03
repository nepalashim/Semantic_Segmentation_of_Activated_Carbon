"""Resource cost of a model: parameters, FLOPs, latency, memory and GPU energy.

FLOPs come from torch's built-in FlopCounterMode (1 multiply-add = 2 FLOPs), so no extra
dependency is needed. GPU energy is read from the driver's cumulative energy counter (NVML).
"""

import statistics
import time
from contextlib import contextmanager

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


def profile(model: torch.nn.Module, input_shape=FULL_IMAGE, cpu_threads=(1, None)) -> dict:
    """All inference-cost numbers for one model at one input size."""
    stats = {"params": count_params(model), "gflops": count_flops(model.cpu(), input_shape) / 1e9}
    for threads in cpu_threads:
        stats[f"cpu_ms_{threads or 'all'}threads"] = latency_ms(model, input_shape, "cpu", threads)
    if torch.cuda.is_available():
        stats["gpu_ms"] = latency_ms(model, input_shape, "cuda")
        stats["gpu_peak_mb"] = peak_gpu_memory_mb(model, input_shape)
        model.cpu()
    return stats
