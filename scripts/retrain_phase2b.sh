#!/usr/bin/env bash
# Phase-2b: retrain the 2v2 trainers with more budget.
set -e
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:$PATH"
./target/release/tank-train train mappo 800000 47 > logs/mappo2.log 2>&1 &
M1=$!
./target/release/tank-train train maddpg 500000 48 > logs/maddpg2.log 2>&1 &
M2=$!
wait $M1 $M2
for a in mappo maddpg; do echo "--- $a ---"; grep "done:" logs/${a}2.log | tail -1 | cut -c1-300; done
