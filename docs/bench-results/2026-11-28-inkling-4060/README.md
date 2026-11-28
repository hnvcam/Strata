# Final Inkling 2 Mini SQ-10 setup, 2026-11-28

The final launcher is running at http://127.0.0.1:1234 on the **RTX 4060 only**.
It uses **eight CPU workers, drafting off, 131,072 context capacity and one request
at a time**. The SQ-10 model, full expert computation, K8V8 K/V, host offload,
temperature 1.0 and low reasoning effort are retained. Turbo and expert skipping
are off. Testing was stopped when the user requested the final configuration.

## Measurements already completed

After the user authorized stopping hey-gpt GPU workers 945283 and 945286, both
were stopped. The 5070 Ti service was left running. Inkling was restarted to
resize its expert cache for the freed 4060.

| Free RTX 4060, temperature 1.0 | Requests | Median decode tokens/s |
| --- | ---: | ---: |
| Original: drafting on, 10 workers | 3 | 13.1 |
| Selected: drafting off, 8 workers | 3 | 26.2 |

The measured ratio is 2.00x on these three prompts. Requests generated 192
tokens each, with seed 12345 and reasoning effort `none` for comparable answer
generation. Normal requests still use low reasoning effort. These are measured
workloads, not a claim of an absolute optimum or a universal speedup.
[Baseline](baseline-exclusive.json), [selected run](draftoff8-exclusive.json).

Earlier shared-GPU runs, with about 1.6 GB occupied by hey-gpt, measured 7.5
versus 22.35 tokens/s in the final repeated shared-load comparison. Those raw
records remain separately labeled `shared`. The first worker-option experiment
was ineffective because upstream ignored `--cpu-threads`; its four samples are
under `discarded/` and excluded from comparisons.

## Completed checks

The earlier selected configuration passed a 5,409-token checksum retrieval and
a follow-up that reused 5,413 tokens and completed in 1.56 seconds. Both answers
were correct. Default-sampling arithmetic and a live tool-call proposal also
passed. These checks were performed during the shared-GPU phase; no additional
model tests were run after the user requested testing stop.
[Long-context responses](shared-long-context-validation.json),
[default request](shared-final-default-api.json), [tool request](shared-final-tool-api.json).
This was not a full-128K stress test.

Upstream was merged on `main` as `0ed77f19e`. Fix `bf44c85a9` makes the advertised
`--cpu-threads` option reach the hybrid worker pool. CUDA and CPU builds passed.
The updated engine is installed atomically, with its local component manifest
and hashes updated. The launcher also handles upstream's `terminal/` runtime
migration; both layouts passed mocked launch checks. Its GPU UUID pin is unchanged.

[Original config](baseline-config.json), [final config](optimized-config.json),
[original launcher](baseline-launcher.sh), [final launcher](optimized-launcher.sh).
The active files are `/home/hnvcam/Workplace/Strata/strata-inkling2-sq10.json` and
`/home/hnvcam/Workplace/llama-cli/inkling2.sh`. Copy the original config back to
restore the previous tuning. Other Qwen configs, model files and all 248,320
custom draft token IDs were preserved. A verified rollback runtime and the
`mtp_enhanced` baseline remain under `engine/.runtime-backups/`.

## Build and regression records

See [the merge report](../../../patches/2026-11-28-upstream-v0.2.23.md) and
`engine/.build-records/upstream-v0.2.23-20261128/`.

- CPU CTest: 180 passed, four skipped. GPU snapshot fixture: 4,669 checks on
  one GPU and on two GPUs, before the later 4060-only tuning instruction.
- Focused Inkling Terminal: 223 passed. Focused Inkling/server: 697 passed,
  one skipped. Setup/config/migration: 88 passed.
- Host app: 2,278 passed, 146 skipped; typecheck and production build passed.
- Full Terminal: 4,276 passed, 75 skipped, 19 failed in the task environment.
  All 19 observed failures passed targeted reruns with appropriate fixtures:
  modern-terminal UI under `/tmp`, color tests without `NO_COLOR`, and private
  key/feed fixtures outside synthetic `/tmp/.git`. Combining all fixtures under
  `/dev/shm` is inappropriate because the UI rejects it as a model folder.
- Full server: 2,463 passed, 27 skipped, one IPv6 localhost timeout. The timeout
  also reproduced on pristine upstream. The configured IPv4 API passed live checks.
- HIP, SYCL, Metal, Windows and new Qwen inference benchmarks were not run.

Hardware: i5-13500, RTX 4060 8 GB, 64 GB RAM, Linux, CUDA 13.0.88.
Temporary builds were removed. The final server's log and PID record are in the
local build-record directory. No benchmark helper is left running.
