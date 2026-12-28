---
name: debugging-systematically
description: Debugs by classifying the failure first (code, data or LLM output), then following that layer's procedure to a proven root cause before any fix. Use when something fails, raises an exception, returns wrong results, or a model's output is wrong or invalid, and before changing code to "try a fix".
---

# Debugging systematically

Guessing and editing burns tokens and hides the real cause. Classify, reproduce, prove the cause, then fix.
`run`, `rmap`, `vf` and `nt` are the short names in AGENTS.md.

| Layer | Looks like | First move |
|---|---|---|
| **code** | exception, traceback, wrong logic with correct inputs | reproduce, then write a failing test |
| **data** | right code, wrong result on some inputs; schema, count or encoding drift | look at the real inputs |
| **llm** | model output is wrong, off-format, hallucinated or fails validation | capture the prompt and the raw output |

Unsure → start with **data** (cheapest to rule out), then code. Common causes per layer: [reference/layers.md](reference/layers.md).
Seen before? `git log --oneline --grep="<keyword>"` and `notes/knowledge.md` first.

## code
1. `run -- <repro>`: exit code and traceback, full log saved.
2. `rmap --zone-from-log .agentkit/logs/<log>`: the files that can matter; read only the failing function.
3. Write a **failing** test that reproduces it; see it fail for the right reason.
4. Fix the cause, not the symptom. The new test passes and `vf` exits 0.

## data
1. Inspect the real inputs **before touching code**: schema, row counts, null and duplicate counts, 3-5 samples including the failing one, encoding. Print a summary, never the dataset.
2. Compare with what the code assumes (types, ranges, languages, id formats). Confirm each mismatch with the failing row.
3. Fix where the assumption lives: validate or clean at the loader, with a test that uses the bad row. Fix the data only if it is wrong at the source.

## llm
1. Save verbatim: the exact prompt sent, the raw output, the validation that failed.
2. Add the failure as a test case to the project's prompt tests, if it has them.
3. Change the **prompt** (clearer instruction, an example of the failure, output schema). Never "fix" it by loosening the parser or validator.
4. The new case passes and the old ones still pass.

## Rules
- Cannot reproduce → say so and ask for the input.
- One hypothesis at a time, tested by an observation (print, assert, test), not by editing code.
- After 3 rejected hypotheses, stop: re-read the evidence or ask the user, and list what was ruled out.
- Never loosen or delete a test to get green.
- The fix commit's body states the **root cause** in one line (`Cause: …`). "Fixed" or "works now" is not a cause. A cause that lies in the environment or a tool also gets a line in `notes/knowledge.md`.
