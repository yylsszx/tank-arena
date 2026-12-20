#!/usr/bin/env bash
# Build the deployable static site into dist/.
#   1. wasm-pack the tank-web crate into web/pkg
#   2. copy web/ static files
#   3. copy trained checkpoints + report (if present)
set -e
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:$PATH"
command -v wasm-pack >/dev/null || { echo "wasm-pack missing"; exit 1; }

echo "[1/3] wasm-pack"
wasm-pack build crates/tank-web --target web --out-dir web/pkg --release --scope tank

echo "[2/3] static files"
rm -rf dist
mkdir -p dist
cp -r crates/tank-web/web/* dist/
rm -rf dist/pkg.bak

echo "[3/3] checkpoints + report"
mkdir -p dist/checkpoints
if [ -d trained ]; then
  names=""
  : > dist/checkpoints/index.json.tmp
  echo "[" > dist/checkpoints/index.json
  first=1
  for f in ppo neat ga sdsac r2d2 r2d2flat cmaes maddpg mappo; do
    if [ -f "trained/$f.json" ]; then
      cp "trained/$f.json" "dist/checkpoints/$f.json"
      name=$(python3 -c "import json;print(json.load(open('trained/$f.json'))['name'])" 2>/dev/null || echo "$f")
      algo=$(python3 -c "import json;print(json.load(open('trained/$f.json'))['algo'])" 2>/dev/null || echo "$f")
      mode=$(python3 -c "import json;print(json.load(open('trained/$f.json'))['mode'])" 2>/dev/null || echo "1v1")
      if [ $first -eq 1 ]; then first=0; else echo "," >> dist/checkpoints/index.json; fi
      printf '{"file":"%s.json","name":"%s","algo":"%s","mode":"%s"}' "$f" "$name" "$algo" "$mode" >> dist/checkpoints/index.json
      names="$names $name"
    fi
  done
  echo "]" >> dist/checkpoints/index.json
  rm -f dist/checkpoints/index.json.tmp
  if [ -f trained/report.json ]; then
    cp trained/report.json dist/report.json
  fi
  echo "checkpoints:$names"
fi
echo "dist/ ready: $(find dist -type f | wc -l) files, $(du -sh dist | cut -f1)"
