#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Uso: $0 <entrada> <salida> [inicio_seg] [duracion_seg] [perfil:eating|voice-close-mic|breathing|clicks|sub-bass|balanced] [intensidad:0..1]"
    exit 1
fi

INPUT="$1"
OUTPUT="$2"
START="${3:-0}"
DURATION="${4:-20}"
PROFILE="${5:-eating}"
INTENSITY="${6:-0.80}"
REPORT="${OUTPUT}.report.json"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="$ROOT_DIR/target/release/misoff"

if [ ! -x "$BIN" ]; then
    echo "Compilando misoff-cli en modo release..."
    cargo build --release -p misoff-cli --manifest-path "$ROOT_DIR/Cargo.toml"
fi

"$BIN" process "$INPUT" "$OUTPUT" \
    --profile "$PROFILE" \
    --intensity "$INTENSITY" \
    --start "$START" \
    --duration "$DURATION" \
    --report "$REPORT"
