#!/bin/sh
set -eu
engine=/Applications/MLX-Serve.app/Contents/MacOS/mlx-serve
model="$HOME/.mlx-serve/models/local/MiniCPM5-15B-A2.5B-4bit-Fast"
case "${1:-scout}" in
    scout) mode=--mtp ;;
    full) mode=--no-mtp ;;
    *) echo 'Usage: serve-fast.sh [scout|full]' >&2; exit 2 ;;
esac
exec "$engine" --model "$model" --serve --host 127.0.0.1 --port "${MINICPM5_PORT:-19787}" \
    --ctx-size "${MINICPM5_CTX:-524288}" --prefill-chunk "${MINICPM5_PREFILL_CHUNK:-2560}" --os-reserve-gib 3 \
    --no-drafter "$mode" --no-pld --no-prefix-cache-ram
