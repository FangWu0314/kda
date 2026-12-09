# Lightweight Stamps

A lighter alternative to the event recorder when the full recorder changes the
kernel too much, or when the question only needs a few timestamps per
iteration. It trades spans, Perfetto export and drop counters for a fixed
table of 32-bit timestamps and small analysis scripts.

## 1. When to Use It Instead of the Recorder

| Situation | Use |
|---|---|
| The question needs dependency structure across stages, a Perfetto view, or begin/end pairs recorded by different warps | Event recorder |
| The recorder visibly slows the kernel (compare plain vs instrumented time first) | Lightweight stamps |
| Per-iteration timing over hundreds of iterations on every CTA | Lightweight stamps |
| Only the steady-state rate of a loop is needed | Two-stamp mode (section 4) |

Example: a warp-specialized 16-warp CuTe DSL kernel (per-role register
budgets set with `setmaxnreg`) took 491 us per launch under the full recorder
and 266 us without it, even with only item-level ranges enabled. The same
kernel with lightweight stamps slowed by 5-16%, and by 2.5% with two stamps
per CTA.

## 2. Design

- **Buffer:** one int32 array `[cta][slot][iter % ITERS]` in device memory,
  zeroed before the launch. A slot is one fixed point in the code, for example
  "QK issuer before the K wait" or "softmax warp w, body end".
- **Value:** `%globaltimer_lo` (32 bit, nanosecond scale, ticks of 32 ns on
  the GPUs we used). Differences are taken modulo 2^32 on the host.
- **Writer:** one lane per warp, a plain global store. No counter, no span,
  no fence beyond what the kernel already has.
- **Slot map:** keep it in one comment block of the instrumented copy and in
  the analysis script; derive per-warp slots from the warp index
  (`base + 3 * warp + k`).
- **Instrumented copy, not an edited kernel:** generate the stamped source
  from the current kernel with a script (anchored text insertions, failing if
  an anchor is missing) and load it next to the original. Regenerate it after
  every kernel change; never hand-edit the copy.

```python
# CuTe DSL: the driver sets STAMP_PTR to buffer.data_ptr() before the first compile.
from cutlass._mlir.dialects import nvvm as _nvvm
from cutlass.cutlass_dsl import T as _T

STAMP_PTR = 0
SLOTS, ITERS = 64, 256  # ITERS a power of two


@cute.jit
def stamp_lane(slot, it: Int32) -> None:
    """One stamp from the calling lane. Use inside regions where one elected lane runs."""
    bx, _, _ = cute.arch.block_idx()
    idx = (Int32(bx) * Int32(SLOTS) + Int32(slot)) * Int32(ITERS) + (it & Int32(ITERS - 1))
    st_global_u32(Int64(STAMP_PTR) + Int64(idx) * 4,
                  Int32(_nvvm.read_ptx_sreg_globaltimer_lo(_T.i32())))


@cute.jit
def stamp(slot, it: Int32) -> None:
    """One stamp per warp, for code that all 32 lanes run."""
    if elect_one():
        stamp_lane(slot, it)
```

```cpp
// CUDA C++
__device__ __forceinline__ void stamp(uint32_t* buf, int slot, int it) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%globaltimer_lo;" : "=r"(t) :: "memory");
  buf[(blockIdx.x * SLOTS + slot) * ITERS + (it & (ITERS - 1))] = t;  // one lane calls this
}
```

## 3. Analysis Patterns

Load the buffer as int64 and take every difference modulo 2^32.

```python
st = np.load("stamps.npy").astype(np.int64)            # [cta, slot, iter]
M = 1 << 32
wait = (st[c, after_wait, k] - st[c, before_wait, k]) % M   # ns this wait blocked
period = np.diff(st[c, loop_head, k0:k1]) % M               # ns per iteration
```

- **Waits per barrier:** stamp before and after each existing wait of an issuer
  in a fixed order; each difference is the time spent on that barrier after
  the previous one returned. With 32 ns ticks, readings up to about 96 ns mean
  "did not block"; report the mean and the share of iterations that blocked.
- **Warp skew:** per warp, body start / end relative to the earliest warp of
  its group. Group the result by `warp % 4` (the scheduler partition): a slow
  partition that moves when a role moves to another warp index points at issue
  contention on that partition.
- **Loop decomposition:** for a ring of depth D, stamp "stage freed", "load
  issued" and "data seen by the consumer"; their sum over D iterations shows
  which leg sets the period.
- **Phases:** first and last stamp per CTA give prologue, steady loop and tail,
  and the spread of finishing times across CTAs (tail imbalance). Compare two
  runs: if the slow CTAs differ, the imbalance is not data-driven.
- **Exactness:** an interval is exact only where the observer blocked. If the
  consumer arrived after the data, its stamp is an upper bound for arrival.

## 4. Two-Stamp Mode for Steady State

To measure the steady-state rate of a loop without the prologue, pipeline fill
and drain, and epilogue, stamp one loop head at iteration K0 and at iteration
`n - K0` (one lane, two stores per CTA):

```python
if (k == K0) | (k == num_iters - K0):
    stamp_lane(0 if k == K0 else 1, k)
```

- CTA (or cluster) period `p_c = (t1 - t0) / (n - 2 * K0)`.
- With all CTAs running at once, the kernel's steady throughput is
  `sum_c work_per_iteration_c / p_c`.
- Cross-check without instrumentation: time two or more problem sizes and fit
  `time = fixed + per_iter * iters`; the two estimates should agree within
  about 1%.

Example: two stamps per cluster at iteration 16 and n - 16 slowed a 230 us
kernel by 2.5% and gave a steady rate within 1% of the two-size fit.

## 5. Pitfalls

- **Do not elect inside an elected region.** Where only one elected lane runs
  (for example an MMA issue loop), call the lane variant. Calling `elect`
  there waits for lanes that never arrive and hangs the kernel; put a timeout
  around instrumented runs.
- **Ring wrap:** iterations beyond `ITERS` overwrite earlier ones. Size
  `ITERS` for the loop, or analyze only the last `ITERS` iterations.
- **Overhead differs by placement:** stamps inside the critical warp's loop
  cost more than stamps in waiting warps. Measure plain vs stamped time for
  every capture and keep both.
- **Same protocol as the benchmark:** capture under the benchmark's graph
  replay, cache flush and spacing; a trace from eager back-to-back calls can
  describe a different regime.
- **Outputs:** check that the stamped kernel's outputs equal the plain
  kernel's; a stamp must not change results.
