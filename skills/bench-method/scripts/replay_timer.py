#!/usr/bin/env python3
"""Cold, single-launch timing of GPU operators: one-call CUDA graphs, L2 flushed before every
replay, replays spaced out, kernels interleaved with a rotating start, times from CUPTI.

Library use:
    from replay_timer import make_flush_buffer, summarize, time_replays
    flush = make_flush_buffer()
    times = time_replays({"base": fn_a, "cand": fn_b}, flush, replays=10, gap_s=1.0)
    print(summarize(times, baseline="base"))

Each callable takes no arguments and launches the whole operator once (all of its kernels). A
replay's time is first kernel start to last kernel end of the kernels CUPTI attributes to that
graph launch (same correlation id), in microseconds.

Demo on a GPU:
    python3 replay_timer.py --demo
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import tempfile
import time

import torch
from torch.profiler import ProfilerActivity, profile


def make_flush_buffer(l2_mult: float = 3.0, device: str = "cuda") -> torch.Tensor:
    """float32 buffer of ``l2_mult`` x L2. Summing it evicts L2 with reads only; an int32 sum would
    first write an int64 copy of the whole buffer."""
    l2 = torch.cuda.get_device_properties(device).L2_cache_size
    return torch.ones(int(l2_mult * l2) // 4, dtype=torch.float32, device=device)


def capture_one_call(fn) -> torch.cuda.CUDAGraph:
    """A CUDA graph holding one call of ``fn``, warmed up once on a side stream."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def graph_launch_spans(trace_path: str) -> list[tuple[float, float]]:
    """(start, end) in us of every cudaGraphLaunch in launch order: first start and last end of the
    kernels with that launch's correlation id."""
    with open(trace_path) as f:
        ev = json.load(f)["traceEvents"]
    launches = sorted(
        (e["ts"], e["args"]["correlation"])
        for e in ev
        if e.get("cat") == "cuda_runtime" and e.get("name", "").startswith("cudaGraphLaunch")
    )
    spans: dict[int, list[float]] = {}
    for e in ev:
        if e.get("cat") != "kernel":
            continue
        c = e.get("args", {}).get("correlation")
        t0, t1 = float(e["ts"]), float(e["ts"]) + float(e["dur"])
        if c in spans:
            spans[c] = [min(spans[c][0], t0), max(spans[c][1], t1)]
        else:
            spans[c] = [t0, t1]
    missing = [c for _, c in launches if c not in spans]
    if missing:
        raise RuntimeError(f"{len(missing)} graph launches without kernel records (CUPTI correlation)")
    return [tuple(spans[c]) for _, c in launches]


def time_replays(fns: dict, flush_buf: torch.Tensor, replays: int = 10, gap_s: float = 1.0,
                 after=None) -> dict[str, list[float]]:
    """Per-replay device time (us) of each callable. Round r runs callable (r + j) % n in position j;
    every replay is preceded by an L2 flush (untimed) and followed by ``gap_s`` of idle.
    ``after(name, j)``, if given, runs once replay j of ``name`` has finished (e.g. to copy out an
    instrumentation buffer)."""
    names = list(fns)
    graphs = {n: capture_one_call(f) for n, f in fns.items()}
    order: list[str] = []
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for r in range(replays):
            for j in range(len(names)):
                name = names[(r + j) % len(names)]
                flush_buf.sum()
                graphs[name].replay()
                torch.cuda.synchronize()
                if after is not None:
                    after(name, r)
                order.append(name)
                time.sleep(gap_s)
    del graphs
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "trace.json")
        prof.export_chrome_trace(path)
        spans = graph_launch_spans(path)
    if len(spans) != len(order):
        raise RuntimeError(f"{len(spans)} graph launches traced for {len(order)} replays")
    times: dict[str, list[float]] = {n: [] for n in names}
    for name, (t0, t1) in zip(order, spans):
        times[name].append(t1 - t0)
    return times


def summarize(times: dict[str, list[float]], baseline: str | None = None) -> str:
    """One line per callable: min / median / max (us) and the median ratio to ``baseline``."""
    lines = []
    base = statistics.median(times[baseline]) if baseline else None
    for name, ts in times.items():
        med = statistics.median(ts)
        ratio = f"  {med / base:.3f}x {baseline}" if base else ""
        lines.append(f"{name:>16s}: {min(ts):9.2f} / {med:9.2f} / {max(ts):9.2f} us (min / median / max)"
                     f"{ratio}")
    return "\n".join(lines)


def _demo(args) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(0)
    n = args.n
    a = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    out = torch.empty(n, n, device=dev, dtype=torch.bfloat16)
    half = n // 2

    def full():
        torch.matmul(a, b, out=out)

    def half_k():
        torch.matmul(a[:, :half], b[:half], out=out)

    flush = make_flush_buffer()
    print(f"# {torch.cuda.get_device_name()}: bf16 matmul {n}^3 vs K = {half}, "
          f"{args.replays} replays {args.gap} s apart, L2 flushed", flush=True)
    times = time_replays({"full": full, "half_k": half_k}, flush, args.replays, args.gap)
    print(summarize(times, baseline="full"))
    for name, k in (("full", n), ("half_k", half)):
        tf = 2.0 * n * n * k / (statistics.median(times[name]) * 1e-6) / 1e12
        print(f"{name:>16s}: {tf:.0f} TFLOPS")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--demo", action="store_true", help="time two bf16 matmuls")
    p.add_argument("--n", type=int, default=8192)
    p.add_argument("--replays", type=int, default=10)
    p.add_argument("--gap", type=float, default=1.0)
    args = p.parse_args()
    if not args.demo:
        p.error("import this module, or run --demo on a GPU")
    _demo(args)


if __name__ == "__main__":
    main()
