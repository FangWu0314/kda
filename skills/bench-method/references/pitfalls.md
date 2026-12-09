# Measurement Pitfalls

Each entry: what you see, why, what to do. The example numbers were measured
on NVIDIA B300 (148 SMs, 2026-12) while optimizing an MLA decode kernel; they
show the size of the effect, not a property of every GPU.

## 1. Back-to-back loops measure the power cap

- **Symptom:** a compute-bound kernel is slower, and candidates rank
  differently, in a loop of many replays than in a few spaced replays.
- **Cause:** a long burst drives board power to its cap and the SM clock down.
  Example: 200 back-to-back replays of a 250 us kernel ran at about 1560 MHz
  (idle clock 2032 MHz), with the power-cap throttle reason set in most
  nvidia-smi samples; the same kernel timed 300 us there and 246 us in spaced
  replays. A candidate that looked 3% slower than the baseline was 8% faster.
- **Fix:** few replays (e.g. 10) with idle gaps (e.g. 1 s), one call per graph.
  If a loop is unavoidable, record clocks and throttle reasons with it.

## 2. CUDA events are coarse

- **Symptom:** every time is a multiple of the same step; small kernels tie.
- **Cause:** event timestamps can have microsecond granularity. Example: all
  medians were integer multiples of 2.048 us, i.e. 3-10% of a 20-60 us kernel.
- **Fix:** take kernel start / end from CUPTI records (torch.profiler or
  Nsight Systems). `scripts/replay_timer.py` groups the records by graph launch.

## 3. The L2 flush must not write

- **Symptom:** an extra elementwise kernel next to the flush in the trace.
- **Cause:** `int32_tensor.sum()` accumulates in int64 and first writes an
  int64 copy of the buffer (twice its size), leaving dirty lines behind.
- **Fix:** flush with a float32 sum over 3x L2, outside the timed interval.

## 4. Fixed timing order is biased

- **Symptom:** two copies of the same kernel differ by 1-6% depending on
  which runs second in a round.
- **Fix:** rotate the start of every round, interleave candidates, and
  re-run before trusting differences under about 2%.

## 5. The clock drops within microseconds and differs per kernel

- **Symptom:** a kernel reaches a lower fraction of the "peak TFLOPS" than its
  instruction mix suggests; nvidia-smi shows the idle clock.
- **Cause:** the clock adapts to the load within microseconds; nvidia-smi
  samples every tens of milliseconds and misses short kernels. Example: a
  10 us GEMM ran at about 1890 MHz, a 2.5 ms 16k^3 GEMM at about 1490 MHz, a
  lighter attention kernel at about 1750 MHz; all started from 2032 MHz.
- **Fix:** measure the clock during the kernel (`scripts/clock_probe.py`) and
  report per-clock utilization next to TFLOPS.

## 6. A quoted peak is not a per-clock peak

- **Symptom:** "utilization" above 100% after scaling a peak by the clock.
- **Cause:** a throughput benchmark quoted at one clock may itself be below
  the per-clock hardware rate. Example: a 4580 TFLOPS MMA benchmark at
  2032 MHz is 15,229 FLOP/clk/SM, while a 16k^3 GEMM reached 15,912 FLOP/clk/SM
  at its own measured clock.
- **Fix:** compare FLOP per clock per SM against a per-SM peak from the
  documentation or from a calibrated large GEMM, and state which.

## 7. Different methods give different numbers

- **Symptom:** the same kernel times 246, 250-266 and 300 us in three scripts.
- **Cause:** cache state, burst length, instrumentation and timer differ.
- **Fix:** name the method next to every number; diagnose (traces, ablations)
  under the same method used for the final comparison.

## 8. Diagnosis taken under another regime misleads

- **Symptom:** optimizations aimed at a traced bottleneck do not move the
  benchmark.
- **Cause:** the trace was taken in a different regime (warm L2, eager calls,
  throttled clock) from the benchmark.
- **Fix:** trace under the benchmark's protocol: same graph replay, same flush,
  same spacing. Report the instrumented time next to the plain one.

## 9. Probes and stamps disturb the kernel

- **Fix:** always report the operator's time with and without the probe or
  instrumentation (`clock_probe.py` prints both), and use uninstrumented runs
  for final numbers.

## 10. Other jobs on the host

- **Fix:** snapshot every GPU's utilization, memory and power before and after
  the run and keep it with the results. Compare ratios measured inside one
  process rather than absolute times across runs.
