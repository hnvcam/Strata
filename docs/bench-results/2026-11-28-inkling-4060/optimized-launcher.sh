#!/usr/bin/env bash
# Inkling 2 Mini SQ-10: RTX 4060 only, with overflow in system RAM.
# Text API: http://127.0.0.1:1234/v1 (128K context, one request at a time).
set -euo pipefail

readonly STRATA_ROOT='/home/hnvcam/Workplace/Strata'
inkling_runtime="$STRATA_ROOT/engine/inkling-0.1.70"
if [[ ! -x "$inkling_runtime/strata-inkling" && -x "$STRATA_ROOT/terminal/engine/inkling-0.1.70/strata-inkling" ]]; then
    inkling_runtime="$STRATA_ROOT/terminal/engine/inkling-0.1.70"
fi
readonly RUNTIME="$inkling_runtime"
unset inkling_runtime
inkling_config="$STRATA_ROOT/strata-inkling2-sq10.json"
if [[ ! -f "$inkling_config" && -f "$STRATA_ROOT/terminal/strata-inkling2-sq10.json" ]]; then
    inkling_config="$STRATA_ROOT/terminal/strata-inkling2-sq10.json"
fi
readonly CONFIG="$inkling_config"
unset inkling_config
readonly MODEL_DIR='/media/hnvcam/AI/LLAMA_Models'
readonly MODEL="$MODEL_DIR/Inkling-2-Mini-SQ-10.strata"
readonly GPU_UUID='GPU-4af3555e-337b-abac-f887-4b6a34e8a698'

if [[ "${1:-}" == '--help' || "${1:-}" == '-h' ]]; then
    printf '%s\n' \
        'Usage: inkling2.sh' \
        'Starts Inkling 2 Mini SQ-10 on the RTX 4060 only.' \
        'Local text API: http://127.0.0.1:1234/v1' \
        'Set INKLING_PORT to use another local port (default 1234).' \
        'Stop with Ctrl+C. This script never downloads files.'
    exit 0
fi
if (( $# )); then
    printf 'Unknown argument: %s\n' "$1" >&2
    exit 2
fi
if [[ ! -s "$MODEL" ]]; then
    printf 'Model is missing: %s\nThis launcher never downloads model files.\n' "$MODEL" >&2
    exit 1
fi
if [[ ! -x "$RUNTIME/strata-inkling" || ! -x "$RUNTIME/control/python/bin/python3" || ! -f "$CONFIG" ]]; then
    printf 'Inkling runtime installation is incomplete: %s\n' "$RUNTIME" >&2
    exit 1
fi
gpu_name=$(nvidia-smi --id="$GPU_UUID" --query-gpu=name --format=csv,noheader)
if [[ "$gpu_name" != 'NVIDIA GeForce RTX 4060' ]]; then
    printf 'Expected RTX 4060 at %s; found: %s\n' "$GPU_UUID" "$gpu_name" >&2
    exit 1
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
# The engine looks for dflash2.safetensors beside the model; this points it at the descriptive name instead.
export STRATA_INK_DFLASH2="$MODEL_DIR/Inkling-2-Mini-DFlash2.safetensors"
export PYTHONNOUSERSITE=1
export MALLOC_ARENA_MAX=2
unset PYTHONHOME PYTHONPATH
cd "$RUNTIME/control"
exec "$RUNTIME/control/python/bin/python3" "$RUNTIME/control/serve/server.py" \
    --engine strata --config "$CONFIG" --host 127.0.0.1 --port "${INKLING_PORT:-1234}"
