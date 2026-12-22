#!/usr/bin/env bash
# Download face2comics v2 (Sxela, MIT licence): 10,000 photo/comic pairs at 1024x1024.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; ROOT="${GANS_ROOT:-$REPO}"
mkdir -p "$ROOT/data/face2comics" && cd "$ROOT/data/face2comics"
for p in faces comics; do
  [ -f "$p.done" ] && continue
  wget -c "https://github.com/Sxela/face2comics/releases/download/v2.0.0/face2comics_v2.0.0_by_Sxela_$p.tar" -O "$p.tar"
  tar xf "$p.tar" && rm "$p.tar" && touch "$p.done"
done
echo "done: $(pwd)"
