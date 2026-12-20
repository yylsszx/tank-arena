// 训练 Worker：导入 wasm 包，按时间片推进训练。
import init, { TrainerHandle } from "../pkg/tank_web.js";

let running = false;

self.onmessage = async (ev) => {
  const m = ev.data;
  if (m.cmd !== "start") return;
  try {
    await init();
    const t = new TrainerHandle(m.algo, m.steps, m.seed || 1);
    running = true;
    let lastPost = 0;
    while (running) {
      const prog = JSON.parse(t.tick(4000)); // ~4k env steps per slice
      const now = performance.now();
      if (now - lastPost > 250 || prog.done) {
        self.postMessage({ type: "progress", stats: prog.stats, steps: prog.steps, done: prog.done });
        lastPost = now;
      }
      if (prog.done) {
        const snapshot = t.snapshot(m.algo.toUpperCase());
        self.postMessage({ type: "done", snapshot });
        break;
      }
      // let the event loop breathe
      await new Promise((r) => setTimeout(r, 0));
    }
  } catch (e) {
    self.postMessage({ type: "error", error: String(e) });
  }
};
