#!/usr/bin/env bash
# Phase-2 retrain (improved binary: GA sparring, NEAT delta 2.2),
# then the final league evaluation.
set -e
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:$PATH"

echo "[retrain] ppo 8M / sdsac 500k / r2d2 400k / neat — in parallel"
./target/release/tank-train train ppo 8000000 > logs/ppo2.log 2>&1 &
P1=$!
./target/release/tank-train train sdsac 500000 > logs/sdsac2.log 2>&1 &
P2=$!
./target/release/tank-train train r2d2 400000 > logs/r2d22.log 2>&1 &
P3=$!
./target/release/tank-train train neat > logs/neat2.log 2>&1 &
P4=$!
wait $P1 $P2 $P3 $P4
echo "[retrain] all done; final stats:"
for a in ppo sdsac r2d2 neat; do echo "--- $a ---"; grep "done:" logs/${a}2.log | tail -1 | cut -c1-260; done

echo "[eval] final league evaluation"
./target/release/tank-train eval > logs/eval.log 2>&1
echo "[eval] done — report at trained/report.json"
