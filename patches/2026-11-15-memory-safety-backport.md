# Memory safety backport, 2026-11-15

This update starts from local `main` at
`12472f536fae5df7b6427f32aab39d2b251f6bb1`, preserved by the annotated
`mtp_enhanced` tag. It backports only the following upstream fixes:

| Upstream commit | Fix |
| --- | --- |
| `f225844d19eec380cab7c3083cc644ec37e972c5` | Size Flash-Next and peer prompt MMQ row tables for the kernel's complete tile reads. |
| `d7f7d9677b9eb0f2895a1bc2f23fe18651408ad6` | Apply the same margin to Qwen3.6's MMQ row table. |
| `14dd746f6ac1c799e91150a9506dc1e4e37236e8` | Apply the margin to the optional HIP dense MMQ scratch table. |
| `697b6d67a7d3cde6c78d0122841c6b241cdc0da3` | Apply the margin to the MTP prompt pass and account for its larger scratch table. |
| `8c71c492780f48819434803b58c30647247cdb05` | Return freed parked-conversation RAM to the system before checking physical RAM again. |

The bounds fix keeps allocation, memory estimates and identity initialization
on the same table size. It uses upstream's checked sizing helper, with the
128-column tile bound verified against this checkout's ggml source. The
Flash-Next and Qwen3.6 edits are adapted to the older source layout. The
helper, bounds test, cache header and heap regression test match their
upstream versions. The CMake test entries are placed in this checkout's
existing test section.

On glibc, explicit cache eviction calls `malloc_trim(0)`. A physical-memory
admission failure also tries returning already freed heap pages before
evicting a parked conversation. Normal budget eviction in `make_room()`
keeps the memory available for the incoming snapshot to reuse. Other C
libraries keep upstream's no-op behavior for the trim helper.

This is not the full upstream update. No newer drafting defaults, DFlash2
changes or ggml update are imported. The fork's disk cache, per-card
reserves, dense trimming and Qwen3.6 Q8 KV remain. No model or configuration
is changed. The larger MMQ scratch allocation can affect available cache
room; no claim of identical expert capacity or generated tokens is made.

## Validation

Tests and the build use `/tmp/strata-memory-backport`, outside the installed
runtime. The existing local `third_party/llama.cpp` supplies ggml; no new
model or dependency download is needed. The engine is not loaded with a
model for these checks.

### Passed

- Nine focused CPU CTest entries: `mmq_ids_margin_test`,
  `conversation_heap_test`, `conversation_cache_test`,
  `conversation_split_failure_test`, `conversation_memory_test`,
  `chunk_cache_disk_test`, `conversation_file_test`,
  `session_save_reclaim_test` and `stage_reserve_test`.
- The bounds test checks complete tile reads on 2,000 randomized layouts,
  late and empty experts, and arithmetic overflow refusals.
- Local RAM regression on the i5-13500, 64 GB RAM, Linux/glibc:
  three 512 MiB parked conversations, evicting the oldest, returned
  about 511 MiB (RSS 1,539 to 1,027 MiB). The standalone test passed.
- `git diff --check`.

The CPU suite was configured with:

```sh
cmake -S . -B /tmp/strata-memory-backport/cpu \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_BUILD_TESTS=ON \
  -DSTRATA_BUILD_CONVERSATION_TESTS=ON \
  -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=OFF \
  -DSTRATA_GGML_DIR="$PWD/third_party/llama.cpp"
```

After building the nine named targets, the test command was:

```sh
ctest --test-dir /tmp/strata-memory-backport/cpu --output-on-failure \
  -R '^(mmq_ids_margin_test|conversation_heap_test|conversation_cache_test|chunk_cache_disk_test|session_save_reclaim_test|conversation_memory_test|conversation_file_test|conversation_split_failure_test|stage_reserve_test)$'
```

### Expected baseline failure

The same heap test, compiled with the unchanged `mtp_enhanced` cache
header, failed: evicting the oldest returned 0 of 512 MiB (RSS stayed
1,539 MiB). This reproduces the RAM-reclamation bug locally without a
model or GPU inference.

### CUDA build passed

The `strata` target built in Release mode with GCC 13.3.0, CUDA 13.0.88,
architectures 89 and 120, and K-quant MMQ enabled. This compiles the modified
Flash-Next prompt path, MTP prompt pass, Qwen3.6 engine, cache header and
RAM admission gate. The new executable's `--help` command exited 0 without
loading a model. Compiler warnings were present; no compile or link error
remained.

```sh
cmake -S . -B /tmp/strata-memory-backport/cuda \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_BUILD_TESTS=ON \
  -DSTRATA_ENABLE_CUDA=ON '-DCMAKE_CUDA_ARCHITECTURES=89;120' \
  -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_GGML_DIR="$PWD/third_party/llama.cpp"
CCACHE_DIR=/tmp/strata-memory-backport/ccache \
CCACHE_TEMPDIR=/tmp/strata-memory-backport/ccache-tmp \
CCACHE_LOGFILE=/tmp/strata-memory-backport/ccache.log \
  cmake --build /tmp/strata-memory-backport/cuda --target strata -j 4
/tmp/strata-memory-backport/cuda/strata --help
```

Built artifact SHA-256:

- `strata`: `c682860b242706b8b82bc2b8879cf05862c7a3bb0d203f5a9e4795d85c30917a`
- `libstrata_kq.so`: `1ebffd6548ea91ed88468d19965df429a719599581bc510057e4647b6350d217`

Initial build setup attempts stopped because the CPU configuration tried
to fetch ggml over the restricted network and ccache tried to write outside
the writable folders. Supplying the existing local ggml checkout and a
temporary ccache folder resolved both without changing product code.

### Not run

HIP, SYCL, Metal and Windows builds or execution are not validated on this
Linux/NVIDIA PC; their toolchains are not installed. In particular, the
HIP-only dense MMQ branch is not compiled by the CUDA build. No live model
test, GPU memory-sanitizer run, token parity comparison or performance
benchmark is claimed. These checks do not establish that the installed
model previously encountered the MMQ over-read.

## Runtime and rollback

At the end of source validation, the installed engine, library and build
metadata, both local model configs, the Qwen3.6 launcher and full
248,320-token draft vocabulary still matched the saved baseline. Its manifest is
`engine/.runtime-backups/mtp_enhanced-20261115T050414Z/manifest.json`.
The source rollback point is `mtp_enhanced`.

The user then gave standing authorization to build and install fixes without
asking for installation permission again. The validated executable and
matching K-quant library were installed into `engine/` on 2026-11-15 using
verified temporary files and atomic renames. Installed hashes match the
build hashes above, and the installed `--help` command exited 0. `BUILD.json`
records source commit `389c4483`, the backported commits, matching source
fingerprint, installed hashes and rollback location. Version stays 0.1.54
with local backports; this is not the upstream 0.1.59 release.

No Strata engine or server was found by the host process check before
installation. No process was stopped, started or restarted. Model configs,
the launcher and the full draft vocabulary remain unchanged by SHA-256.
No model inference test has been run on the installed build.

Build/test logs, installed help output and the installation manifest are
retained at `engine/.build-records/389c4483-memory-safety/`. The task's
temporary builds, staging files and compiler cache were removed after
installation. Three obsolete runtime backups were removed; their small
JSON metadata was retained with the build records. The verified
`mtp_enhanced` backup is the single retained rollback runtime. Saved
benchmarks, model files and unrelated work were not removed.
