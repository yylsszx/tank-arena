#!/usr/bin/env bash
# Full training pipeline: GA first (its champion feeds NEAT/CMA-ES pools),
# then the rest in parallel, then the league evaluation.
set -e
cd "$(dirname "$0")/.."
mkdir -p trained logs
if [ ! -x target/release/tank-train ]; then
  echo "building release binary..."
  cargo build --release -p tank-train
fi

echo "phase 1: GA baseline"
./target/release/tank-train train ga > logs/ga.log 2>&1
tail -3 logs/ga.log

echo "phase 2: parallel training"
for a in ppo sdsac r2d2 r2d2flat maddpg mappo neat cmaes; do
  ./target/release/tank-train train "$a" > "logs/$a.log" 2>&1 &
  echo "  launched $a (pid $!)"
done
wait
for a in ga ppo sdsac r2d2 r2d2flat maddpg mappo neat cmaes; do
  echo "--- $a ---"; tail -2 "logs/$a.log"
done

echo "phase 3: league evaluation"
./target/release/tank-train eval > logs/eval.log 2>&1
tail -40 logs/eval.log
echo "DONE — trained/*.json + trained/report.json"
