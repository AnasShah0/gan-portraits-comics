#!/usr/bin/env bash
# Start the web app. Usage: STYLEGAN3_DIR=/path/to/stylegan3 bash app/run.sh [painting.pkl] [comic.pt] [port]
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; ROOT="${GANS_ROOT:-$REPO}"
exec python "$REPO/app/server.py" --painting "${1:-$ROOT/models/painting.pkl}" --comic "${2:-$ROOT/models/comic_512.pt}" --port "${3:-8001}"
