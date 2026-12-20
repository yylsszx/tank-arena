// Node 冒烟：验证 wasm 包的三个入口（SimHandle / TrainerHandle / league）。
import fs from "node:fs";
import { fileURLToPath } from "node:url";
const here = fileURLToPath(new URL(".", import.meta.url));
const mod = await import(here + "../dist/pkg/tank_web.js");
const bytes = fs.readFileSync(here + "../dist/pkg/tank_web_bg.wasm");
await mod.default(bytes);
console.log("wasm loaded, version", mod.version());

const script = { algo: "script", name: "脚本", mode: "1v1", params: {} };
const random = { algo: "random", name: "随机", mode: "1v1", params: {} };

// ---- battle
const sim = new mod.SimHandle("1v1", 0, JSON.stringify([script]), JSON.stringify([random]), false, 7);
let fires = 0, hits = 0, guard = 0;
let f;
while (!(f = JSON.parse(sim.step(25))).done && guard++ < 200) {
  for (const e of f.events) {
    if (e.type === "fire") fires++;
    if (e.type === "hit") hits++;
  }
}
console.log(`battle: t=${f.t} winner=${f.winner} fires=${fires} hits=${hits} hp=${f.tanks[0].hp}/${f.tanks[1].hp}`);
if (!(f.t > 0)) throw new Error("no steps");
if (f.winner === 1) throw new Error("script lost to random in wasm?!");
if (fires === 0) throw new Error("no fire events");

// ---- 2v2 battle frame sanity
const sim2 = new mod.SimHandle("2v2", 1, JSON.stringify([script, script]), JSON.stringify([random, random]), false, 3);
const f2 = JSON.parse(sim2.step(10));
if (f2.tanks.length !== 4) throw new Error("2v2 needs 4 tanks");
console.log("2v2 ok, tanks:", f2.tanks.length);

// ---- trainer (GA small)
const t = new mod.TrainerHandle("ga", 360000, 5); // → ~6 gens
let p;
let iters = 0;
do {
  p = JSON.parse(t.tick(30000));
  if (++iters > 200) throw new Error("trainer never finished");
} while (!p.done);
const snap = t.snapshot("GA-smoke");
const snapObj = JSON.parse(snap);
console.log("trainer ok:", p.stats.gen, "gens; snapshot algo:", snapObj.algo);
if (snapObj.algo !== "ga") throw new Error("bad snapshot");

// ---- trainer (PPO small) — verifies the RL path in wasm too
const t2 = new mod.TrainerHandle("ppo", 30000, 11);
let p2;
let it2 = 0;
do {
  p2 = JSON.parse(t2.tick(6000));
  if (++it2 > 300) throw new Error("ppo trainer never finished");
} while (!p2.done);
console.log("ppo trainer ok:", JSON.stringify(p2.stats).slice(0, 120));

// ---- league
const res = JSON.parse(
  mod.league(JSON.stringify([
    { ...script, name: "脚本A" },
    { ...random, name: "随机B" },
  ]), "1v1", 6, 99)
);
console.log("league:", res.names, res.winrate.map((r) => r.map((x) => Math.round(x * 100))));
if (res.names.length !== 2) throw new Error("league names");
if (!(res.winrate[0][1] > res.winrate[1][0])) throw new Error("script should beat random in league");

console.log("\nALL WASM SMOKE TESTS PASSED");
