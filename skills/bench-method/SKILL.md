---
name: bench-method
description: Timing protocol for GPU kernel A/B comparisons and for reading the SM clock while a kernel runs. Use when comparing a candidate kernel with a baseline, when a speedup is a few percent, when results disagree between runs or methods, or when a throughput number needs to be judged against the hardware peak (per-clock utilization, power-cap downclock).
---

# Bench Method

Measure a kernel the way it runs in production (cold caches, single launch,
no thermal or power build-up), compare candidates inside one process, and
report utilization against the clock the kernel actually ran at.

`SKILL_DIR` below is the directory that contains this file.

## Protocol

1. **Write the contract first.** Fix the shapes, the inputs (the same tensors
   for every kernel), the correctness check (bitwise or tolerance) and the
   promotion rule before timing anything. A number from a method nobody wrote
   down cannot be compared with the next one.
2. **One call per CUDA graph.** Capture a graph holding exactly one call of the
   operator under test (all its kernels, e.g. attention + split combine).
   Graph replay removes host launch jitter without batching calls together.
3. **Cold L2 before every replay.** Read a buffer of 3x the L2 size right
   before the replay, outside the timed interval. Use a float32 sum: an int32
   sum first writes an int64 copy of the buffer (see pitfalls).
4. **Few replays, spaced out.** 10 replays with 1 s of idle after each. Long
   back-to-back loops push the GPU into its power cap and measure the
   throttled clock instead of the kernel.
5. **Time from CUPTI kernel records, not CUDA events.** A replay's time is
   first kernel start to last kernel end of the kernels CUPTI attributes to
   that graph launch. CUDA events can tick in microseconds (2.048 us on B300).
6. **Interleave the kernels and rotate the start.** Round r times kernel
   `(r + j) % n` in position j. The kernel timed later in a round can read
   slower (1-6% measured), so a fixed order biases the comparison.
7. **Report the median and the spread** (min / median / max over replays),
   and the ratio to the baseline from the same process. Repeat the whole run
   before trusting a difference smaller than about 2%.
8. **Check outputs in the same run.** Compare every candidate's output with
   the baseline's (bitwise when the arithmetic is meant to be unchanged).

`scripts/replay_timer.py` implements steps 2-7 for any set of Python
callables:

```python
import sys; sys.path.insert(0, f"{SKILL_DIR}/scripts")
from replay_timer import make_flush_buffer, summarize, time_replays

flush = make_flush_buffer()                      # 3 x L2, float32
times = time_replays({"base": run_base, "cand": run_cand}, flush, replays=10, gap_s=1.0)
print(summarize(times, baseline="base"))         # median, min, max, ratio per kernel
```

Run `python3 "$SKILL_DIR/scripts/replay_timer.py" --demo` on a GPU to see the
output format on two matmuls.

## Clock and Utilization

The SM clock changes within microseconds of a heavy kernel starting, and
differs between kernels: a 2.5 ms dense GEMM can run 25% below the idle clock
while a lighter kernel loses less. Throughput alone therefore mixes two
effects. Measure the clock during the kernel and report both:

1. **Clock during the kernel.** `scripts/clock_probe.py` runs a one-warp probe
   kernel beside the target (same CUDA graph, forked stream). The probe samples
   `%globaltimer` and `%clock64`; the clock is the least-squares slope over the
   samples inside the target's CUPTI interval. It also reports the clock right
   before and after. Check that the probe barely changes the target's time
   (the script prints both).

   ```bash
   python3 "$SKILL_DIR/scripts/clock_probe.py" --demo
   ```

2. **Per-clock utilization.**
   `FLOP per clock per SM = TFLOPS * 1e12 / (num_SMs * MHz * 1e6)`, divided by
   the per-SM peak of the instruction kind. Take the per-SM peak from the
   architecture documentation, or calibrate it: a large dense GEMM of the same
   precision measured with this script gives a lower bound (record how it was
   obtained). A vendor "peak TFLOPS" quoted at one clock is not the per-clock
   peak.
3. **Say which work is counted.** Executed MMA work (including padding rows or
   masked keys) is what compares with a GEMM; useful work is what the model
   needs. Report both when they differ.
4. **Steady state versus whole kernel.** For loop-shaped kernels, separate the
   per-iteration rate from the fixed part (launch, prologue, pipeline fill and
   drain, epilogue, follow-up kernels): either fit `time = fixed + per_iter *
   iters` over several problem sizes, or stamp two iterations inside the loop
   (IKET skill, lightweight mode). The two should agree within about 1%.

## Pitfalls

Read [pitfalls](references/pitfalls.md) before the first measurement of a new
kernel or machine. Each entry lists the symptom, the cause and the fix.

## Deliverables

- The contract: shapes, inputs, correctness check, promotion rule, method.
- Per kernel and shape: median and min / max over replays, ratio to the
  baseline, output check result.
- For utilization claims: the clock during the kernel, the work counted, the
  per-SM peak used and where it came from.
- Machine state: GPU model, other jobs on the host (snapshot before and after),
  driver and library versions.
