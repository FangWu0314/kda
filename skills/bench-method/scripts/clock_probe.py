#!/usr/bin/env python3
"""SM clock right before, during and right after a GPU operator, from a one-warp probe kernel.

The probe samples (%globaltimer, %clock64) about every ``gap_cycles`` cycles; the clock over a time
window is the least-squares slope of clock64 over globaltimer, so launch overhead does not enter it.
  seq:  graph [probe] -> operator -> [probe]: the clock in the last / first ``window_us`` next to it.
  conc: graph forks [probe] || operator: the probe (one warp on one SM) runs beside the operator and
        the clock is taken over the samples inside the operator's CUPTI interval. The operator's time
        in this layout shows how much the probe disturbed it.
Operator times come from CUPTI kernel records; the L2 is flushed before every replay.

Library use:
    from clock_probe import clock_around
    r = clock_around(fn, flush_buf)        # dict of per-replay lists, see clock_around()

Demo on a GPU:
    python3 clock_probe.py --demo
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time

import torch
import triton
import triton.language as tl
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_timer import make_flush_buffer, time_replays  # noqa: E402


@triton.jit
def _clock_probe(out_ptr, dummy, N_SAMPLES: tl.constexpr, GAP_CYCLES: tl.constexpr):
    for i in range(N_SAMPLES):
        t = tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,r", [dummy],
                                      dtype=tl.int64, is_pure=False, pack=1)
        c = tl.inline_asm_elementwise("mov.u64 $0, %clock64;", "=l,r", [dummy],
                                      dtype=tl.int64, is_pure=False, pack=1)
        tl.store(out_ptr + 2 * i, t)
        tl.store(out_ptr + 2 * i + 1, c)
        c1 = c
        while c1 - c < GAP_CYCLES:
            c1 = tl.inline_asm_elementwise("mov.u64 $0, %clock64;", "=l,r", [dummy],
                                           dtype=tl.int64, is_pure=False, pack=1)


def _mhz(samples: torch.Tensor, lo_ns: float, hi_ns: float) -> float:
    """Clock (MHz) over the samples whose time since the first sample is in [lo_ns, hi_ns]."""
    t = samples[0::2].double()
    c = samples[1::2].double()
    rel = t - t[0]
    idx = ((rel >= lo_ns) & (rel <= hi_ns)).nonzero().flatten()
    if idx.numel() < 2 or rel[idx[-1]] - rel[idx[0]] < 1000:
        return float("nan")
    tt, cc = t[idx] - t[idx].mean(), c[idx] - c[idx].mean()
    return float((tt * cc).sum() / (tt * tt).sum() * 1000.0)


def _graph(fn, bufs, n_samples: int, gap_cycles: int, layout: str) -> torch.cuda.CUDAGraph:
    def probe(buf):
        _clock_probe[(1,)](buf, 0, N_SAMPLES=n_samples, GAP_CYCLES=gap_cycles, num_warps=1)

    for _ in range(2):  # compile and warm both kernels outside the graph
        probe(bufs[0])
        fn()
    torch.cuda.synchronize()
    side = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        if layout == "seq":
            probe(bufs[0])
            fn()
            probe(bufs[1])
        else:
            main = torch.cuda.current_stream()
            side.wait_stream(main)
            with torch.cuda.stream(side):
                probe(bufs[0])
            fn()
            main.wait_stream(side)
    torch.cuda.synchronize()
    return g


def _launch_kernels(trace_path: str) -> list[list[tuple[float, float, str]]]:
    """Kernels (start us, duration us, name) of every cudaGraphLaunch, in launch order."""
    with open(trace_path) as f:
        ev = json.load(f)["traceEvents"]
    launches = sorted(
        (e["ts"], e["args"]["correlation"])
        for e in ev
        if e.get("cat") == "cuda_runtime" and e.get("name", "").startswith("cudaGraphLaunch")
    )
    by_corr: dict[int, list] = {}
    for e in ev:
        if e.get("cat") == "kernel":
            by_corr.setdefault(e.get("args", {}).get("correlation"), []).append(
                (float(e["ts"]), float(e["dur"]), e["name"]))
    return [sorted(by_corr.get(c, [])) for _, c in launches]


def clock_around(fn, flush_buf: torch.Tensor, replays: int = 5, gap_s: float = 1.0,
                 gap_cycles: int = 200, window_us: float = 10.0, samples: int | None = None) -> dict:
    """Per-replay lists: ``op_us`` (operator alone), ``op_us_with_probe`` (beside the probe),
    ``before_mhz`` / ``after_mhz`` (last / first ``window_us`` next to the operator), ``during_mhz``
    (over the operator's interval), ``samples`` (probe samples per launch)."""
    alone = time_replays({"op": fn}, flush_buf, replays, gap_s)["op"]
    if samples is None:  # about 100-130 ns per sample; cover twice the operator
        samples = max(256, int(statistics.median(alone) * 1000.0 * 2 / 100.0) + 256)
    out = {"op_us": alone, "samples": samples, "before_mhz": [], "after_mhz": [], "during_mhz": [],
           "op_us_with_probe": []}
    w = window_us * 1000.0
    for layout in ("seq", "conc"):
        bufs = [torch.zeros(2 * samples, dtype=torch.int64, device="cuda") for _ in range(2)]
        g = _graph(fn, bufs, samples, gap_cycles, layout)
        kept = []
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(replays):
                flush_buf.sum()
                g.replay()
                torch.cuda.synchronize()
                kept.append([b.cpu() for b in bufs])
                time.sleep(gap_s)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "trace.json")
            prof.export_chrome_trace(path)
            per_launch = _launch_kernels(path)
        assert len(per_launch) == replays, (len(per_launch), replays)
        for (b0, b1), ks in zip(kept, per_launch):
            probes = [k for k in ks if "_clock_probe" in k[2]]
            ops = [k for k in ks if "_clock_probe" not in k[2]]
            g0, g1 = ops[0][0], max(t + d for t, d, _ in ops)
            if layout == "seq":
                span = float(b0[-2] - b0[0])
                out["before_mhz"].append(_mhz(b0, span - w, span))
                out["after_mhz"].append(_mhz(b1, 0.0, w))
            else:
                p0 = probes[0][0]
                out["during_mhz"].append(_mhz(b0, (g0 - p0) * 1000.0, (g1 - p0) * 1000.0))
                out["op_us_with_probe"].append(g1 - g0)
    return out


def per_clock(tflops: float, mhz: float, num_sms: int) -> float:
    """FLOP per clock per SM at a measured clock."""
    return tflops * 1e12 / (num_sms * mhz * 1e6)


def _fmt(xs) -> str:
    xs = [x for x in xs if x == x]
    return f"{min(xs):.0f}/{statistics.median(xs):.0f}/{max(xs):.0f}" if xs else "n/a"


def _demo(args) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(0)
    n = args.n
    a = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    out = torch.empty(n, n, device=dev, dtype=torch.bfloat16)
    props = torch.cuda.get_device_properties(dev)
    r = clock_around(lambda: torch.matmul(a, b, out=out), make_flush_buffer(), args.replays, args.gap)
    op = statistics.median(r["op_us"])
    tf = 2.0 * n ** 3 / (op * 1e-6) / 1e12
    during = statistics.median([x for x in r["during_mhz"] if x == x])
    print(f"# {props.name}, {props.multi_processor_count} SMs: bf16 matmul {n}^3, {args.replays} replays "
          f"{args.gap} s apart, L2 flushed, {r['samples']} probe samples")
    print(f"operator {op:.1f} us alone, {statistics.median(r['op_us_with_probe']):.1f} us beside the probe; "
          f"{tf:.0f} TFLOPS")
    print(f"clock MHz (min/median/max): before {_fmt(r['before_mhz'])}, during {_fmt(r['during_mhz'])}, "
          f"after {_fmt(r['after_mhz'])}")
    print(f"{per_clock(tf, during, props.multi_processor_count):.0f} FLOP per clock per SM at {during:.0f} MHz")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--demo", action="store_true", help="clock around a bf16 matmul")
    p.add_argument("--n", type=int, default=8192)
    p.add_argument("--replays", type=int, default=5)
    p.add_argument("--gap", type=float, default=1.0)
    args = p.parse_args()
    if not args.demo:
        p.error("import this module, or run --demo on a GPU")
    _demo(args)


if __name__ == "__main__":
    main()
