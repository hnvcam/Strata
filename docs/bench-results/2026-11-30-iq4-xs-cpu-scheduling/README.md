# Local Qwen IQ4_XS CPU scheduling, 2026-11-30

The tested scheduler settings were applied on November 30 in the repository-root
[strata-iq4_xs.json](../../../strata-iq4_xs.json), which is now tracked at the
owner's explicit request. It retains this machine's original paths, GPU order,
five-layer 4060 split, model, memory budget and all 248,320 draft token IDs.

| Same two-GPU setup, 40 GiB RAM expert cache | Short decode |
| --- | ---: |
| Default static scheduling, nine workers | 33.88 tok/s |
| Dynamic two-phase scheduling, thirteen workers plus host | 37.26 tok/s |
| Independent run of the selected settings | 37.34 tok/s |

Six requests per row: English, code and Vietnamese twice, 384 output tokens each.
The selected settings improved the matched short aggregate by 10.0% and reduced
logged CPU expert time per output token by 28.4%. The six short responses matched
exactly. The separate 9,842-token prompt produced different long responses; it
is not evidence of identical-output speed or broad quality equivalence.

Hardware: i5-13500, 64 GB RAM, RTX 4060 8 GB on PCIe 3.0 x4 and RTX 5070 Ti 16 GB
on PCIe 4.0 x16. Installed Strata engine 0.1.70, Qwen3.8-Flash-Next UD-IQ4_XS,
Q2 MTP/full vocabulary, context capacity 131,072. These are local measurements,
not new upstream defaults. The 4060 actually cached 2,126 of its 2,560 experts;
the placement was kept unchanged in every arm.

The November 30 config set `STRATA_L3_PF=0`, `STRATA_POOL_STATIC=0`, `STRATA_POOL_DEP=0` and
`--pool-workers 13`. The baseline auto-enabled static slices even though actual
L3 prefetch was disabled for the two-GPU split, matching the activation mechanism
reported in [issue #7154](https://github.com/Niko1221/Strata/issues/7154).

See [the full report](report.txt), [summary](evidence/summary.json),
[matched baseline](evidence/baseline-confirm-results.json) and
[selected confirmation](evidence/all-cores-confirm-results.json). The remaining
screening arms and supporting logs are in [evidence](evidence/). Machine paths
were replaced and trailing log whitespace trimmed; measurements are unchanged. Profile seeds
and telemetry remain local, with seed hashes in the results. The root config
keeps its exact local paths as requested.

The [harness](scheduling.py) reads the local config and uses independent expert
profile copies on localhost port 1236. Run it with a variant and a unique label;
it removes the applied scheduler overrides before choosing each variant.
`summarize.py` summarizes saved records. Benchmark suffix lookup was disabled in
all arms; production suffix behavior was retained when applying the settings.

Validation: all seven starts completed; production config, executable, expert
profile and draft vocabulary hashes stayed unchanged throughout measurement.
The config was applied only after approval. No engine source changed, no build
or installation was needed, and no server was restarted during application.
The measured benefit applies to these workloads; file I/O varies, and full-128K
performance and broad quality equivalence were not tested.

## December 4 recheck and rollback

The recheck used the same engine 0.1.70, Qwen3.8-Flash-Next UD-IQ4_XS, GPU split,
35.5 GiB expert RAM budget and all 248,320 draft tokens in both arms. The current
settings at the time used 13 workers and dynamic two-phase scheduling. The prior
settings used the engine defaults, which selected nine workers and static row
slices on this machine. The test used copies of the same expert profile and
kept suffix lookup enabled. It ran without the disk prefix cache.

| Workload | Prior settings | 13-worker settings |
| --- | ---: | ---: |
| Short replies | 25.32 tok/s | 27.66 tok/s |
| Fresh 40K prompt | 26.8 tok/s | 28.1 tok/s |
| Cached 40K follow-up | 23.2 tok/s | 20.7 tok/s |
| Fresh 96K prompt | 25.4 tok/s | 22.2 tok/s |
| Cached 96K follow-up | 27.0 tok/s | 24.4 tok/s |

The three short replies matched exactly. The long replies differed, and the
40K follow-up with 13 workers took more draft verification rounds. With 13
workers, the fresh 96K request also read 293.1 GB from storage versus 24.0 GB
with the prior settings. Prompt processing took 201.9 seconds versus 110.6
seconds. The 96K follow-up read 6.25 GB versus 1.84 GB. The output and storage
differences limit what these timings establish about the scheduler itself.
The detailed measurements are saved locally in
`engine/.build-records/cpu-scheduling-recheck-20261204/measurements.json`.

At the owner's request, the four scheduling overrides were removed. The
restored config matches the saved pre-change config byte for byte. It takes
effect at the next normal start.
