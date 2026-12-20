// 联赛 Worker：导入 wasm 包，跑循环赛并回传结果。
import init, { league } from "../pkg/tank_web.js";

self.onmessage = async (ev) => {
  const m = ev.data;
  if (m.cmd !== "league") return;
  try {
    await init();
    const result = JSON.parse(league(JSON.stringify(m.snapshots), m.mode, m.games, m.seed));
    self.postMessage({ type: "done", result });
  } catch (e) {
    self.postMessage({ type: "error", error: String(e) });
  }
};
