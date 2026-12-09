# Agent Flow

Kernel Design Agents is a repeatable loop for agent-driven implementation work. The loop is useful when a task needs both exploration and evidence-based promotion decisions.

## Principle

Keep the reusable workflow separate from the task workspace. This repository explains the flow. The task workspace owns code, tests, datasets, benchmark scripts, private rules, and generated artifacts.

MLSys-style benchmark work is one possible application of this loop. The same flow can also be used for compiler passes, runtime kernels, infrastructure changes, or other performance-sensitive tasks.

## Minimal Loop

1. Define the task contract.
2. Let the agent inspect the local workspace.
3. Make the agent write `docs/draft.md`.
4. Convert the draft into an executable plan.
5. Implement the first candidate.
6. Validate correctness.
7. Measure the target metric when applicable.
8. Record evidence and decide whether to keep, revise, or reject the candidate.
9. Repeat until the promotion criteria are met or the remaining blockers are explicit.

## Gathering Evidence

Before implementing a candidate, measure how much it can gain.

- **Ablation bound.** Write an ablation that removes the work the candidate
  would shrink: skip a load, a mask, an arithmetic phase, a follow-up kernel.
  Its output is wrong; only its time matters. Time it against the baseline in
  the same process, with the task's measurement protocol. The gain of the
  ablation bounds the gain of any candidate aimed at that work.
- **Decide from the bound.** Implement a candidate only when its bound clearly
  exceeds the promotion threshold. Record the bound with the candidate and,
  later, the gain it reached. A small bound stops a line of work early; a
  candidate that reaches most of its bound is done.
- **Read bounds with care.** Removing work also removes what it shared: cache
  and memory traffic, power and clock, issue slots of other warps. When two
  loops limit the same pipeline, removing one shows only the slack before the
  other binds; ablate both to see the joint bound.
- **Localize first when the bound is unclear.** Use a profiler or in-kernel
  timestamps (IKET skill; its lightweight mode for tightly scheduled
  warp-specialized kernels) under the same protocol as the benchmark, and an
  instruction count of the phase in the compiled code to size it before
  ablating it.

## Validating a Candidate

Keep the checked-in source as the baseline and express every candidate and
ablation as a source variant.

- **Variants as edits.** A named edit is a list of [old, new] text pairs, each
  matching exactly once, applied to the current baseline
  ([`scripts/source_variants.py`](../scripts/source_variants.py)). Variants
  compose by name (`base+edit_a+edit_b`) and are written into `runs/`, never
  over the baseline. An edit that no longer applies fails loudly instead of
  silently testing something else.
- **Same-process A/B.** Build the baseline and all variants in one process,
  feed them the same inputs, check each candidate's output against the
  baseline (bitwise when the arithmetic is meant to be unchanged, otherwise
  the contract's tolerance), and time them interleaved (bench-method skill).
  Ablations are timed, not checked.
- **Promote the tested file.** Copy the variant source that passed into the
  tree verbatim (formatting changes only), rerun the validation command on the
  promoted tree, and, when the toolchain allows, compare its compiled code with
  the tested variant's. Then retire or rewrite the edits written against the
  old text.

## Task Contract

Each task should state:

- Objective.
- Inputs and outputs.
- Correctness requirements.
- Constraints on implementation language, dependencies, APIs, or deployment.
- Validation command.
- Evaluation command, if different from validation.
- Promotion criteria.

## Evidence Records

Use simple files in the task workspace:

- `docs/draft.md` for the first plan draft.
- `docs/plan.md` for the executable plan.
- `benchmark.csv` or another tabular log for measurable results.
- `candidates.jsonl` for candidate names, parent links, and status.
- `profile/` for profiler output or report summaries.
- `runs/` or `outputs/` for generated artifacts.

The exact format is less important than consistency. A future reader should be able to reconstruct what changed, what was measured, and why a candidate was promoted.

## Promotion Rule

Promote a candidate only when it satisfies the task contract and has evidence that it improves or preserves the target metric. If a candidate is rejected, record the reason instead of silently discarding it.
