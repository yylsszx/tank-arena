#!/usr/bin/env bash
# Phase-3: regenerate all RL-family artifacts with the fixed snapshot logic
# (final-actor fallback instead of ancient zero-wr eval params).
set -e
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:$PATH"

./target/release/tank-train train ppo 8000000 101 > logs/ppo3.log 2>&1 &
P1=$!
./target/release/tank-train train r2d2 400000 102 > logs/r2d23.log 2>&1 &
P2=$!
./target/release/tank-train train mappo 800000 103 > logs/mappo3.log 2>&1 &
P3=$!
./target/release/tank-train train sdsac 500000 104 > logs/sdsac3.log 2>&1 &
P4=$!
./target/release/tank-train train maddpg 500000 105 > logs/maddpg3.log 2>&1 &
P5=$!
wait $P1 $P2 $P3 $P4 $P5
for a in ppo r2d2 mappo sdsac maddpg; do
  echo "--- $a ---"; grep "done:" logs/${a}3.log 2>/dev/null | tail -1 | cut -c1-320
done
echo "[eval]"
./target/release/tank-train eval > logs/eval.log 2>&1
echo "[eval] done"
