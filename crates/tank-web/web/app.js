// 坦克竞技场前端 —— 纯 vanilla ES module，无构建步骤。
// wasm 包由 build_web.sh 生成于 ../pkg/tank_web.js，文末动态导入。

const $ = (id) => document.getElementById(id);
const fmt = (v, d = 2) => (v == null || Number.isNaN(v) ? "—" : Number(v).toFixed(d));

// ---------------------------------------------------------------- 状态
const state = {
  wasm: null,
  builtins: [],      // [{key,name,algo,mode,snap}]
  locals: [],        // localStorage checkpoints
  sim: null,         // SimHandle
  running: false,
  raf: 0,
  speed: 1,
  lastFrame: null,
  fires: 0,
  hits: 0,
  hitTaken: 0,
  moving: 0,
  stepsSeen: 0,
  chart: { pool: [], vs: [] },
  trainer: null,     // current training worker
  algoMeta: null,
};

const ALGOS = [
  { key: "ga",     name: "GA",        cat: "遗传算法 · 固定拓扑", desc: "仅权重变异 + 锦标赛选择。快速收敛，作为全生态位的陪练池基线。" , def: 9000000 },
  { key: "ppo",    name: "PPO",       cat: "On-policy 深度强化学习", desc: "裁剪目标 + 历史快照自博弈。压制型、计算型打法的上限选手。", def: 1200000 },
  { key: "neat",   name: "NEAT",      cat: "神经进化 · 拓扑+权重", desc: "结构变异 + 物种隔离。不可预测，偶发奇招，行为分化最明显。", def: 6000000 },
  { key: "sdsac",  name: "SDSAC",     cat: "Off-policy 离散 SAC 稳定变体", desc: "Double-Average Q 目标 + α 裁剪。防御、卡位、控制距离。", def: 400000 },
  { key: "r2d2",   name: "R2D2",      cat: "DQN + LSTM 记忆", desc: "序列经验回放 + burn-in。耐心设伏，装填期拉距打带跑。", def: 200000 },
  { key: "cmaes",  name: "CMA-ES",    cat: "进化策略 · 协方差自适应", desc: "对角协方差 + IPOP 重启。稳健收敛，水平介于 GA 与 NEAT 之间。", def: 6000000 },
  { key: "maddpg", name: "MADDPG",    cat: "多智能体 DRL · CTDE", desc: "集中式 critic ×2 + 分散 actor ×2。2v2 夹击分工。", def: 300000 },
  { key: "mappo",  name: "MAPPO",     cat: "多智能体 PPO · CTDE", desc: "共享 actor + 全局 critic。隐式角色分化、利用队友。", def: 400000 },
  { key: "r2d2flat", name: "R2D2-Flat", cat: "消融 · 无记忆 DQN", desc: "同 R2D2 但去掉 LSTM——用于验证记忆的价值（R2D2 需对它 >60%）。", def: 200000 },
];

// ---------------------------------------------------------------- 启动
async function boot() {
  $("b-fps").textContent = "引擎加载中…";
  await loadBuiltins();
  loadLocals();
  buildBattleSelectors();
  buildAlgoCards();
  buildPicker();
  renderDocs();
  wireBattle();
  wireTrain();
  wireLeague();
  $("b-fps").textContent = `引擎 v${state.wasm.version()} · 就绪`;
}

async function loadBuiltins() {
  try {
    const idx = await (await fetch("./checkpoints/index.json")).json();
    const out = [];
    for (const e of idx) {
      try {
        const snap = await (await fetch("./checkpoints/" + e.file)).json();
        out.push({ key: e.file.replace(".json", ""), name: e.name, algo: e.algo, mode: e.mode, snap });
      } catch (e2) { console.warn("checkpoint load failed", e.file, e2); }
    }
    state.builtins = out;
  } catch (e) {
    console.warn("no checkpoints index", e);
    state.builtins = [];
  }
}

function loadLocals() {
  try {
    state.locals = JSON.parse(localStorage.getItem("tankArena.checkpoints") || "[]");
  } catch { state.locals = []; }
}
function saveLocals() {
  localStorage.setItem("tankArena.checkpoints", JSON.stringify(state.locals));
}

// ---------------------------------------------------------------- 标签页
document.querySelectorAll("#tabs button").forEach((b) => {
  b.addEventListener("click", () => {
    document.querySelectorAll("#tabs button").forEach((x) => x.classList.remove("on"));
    document.querySelectorAll("section.tab").forEach((x) => x.classList.remove("on"));
    b.classList.add("on");
    $("tab-" + b.dataset.tab).classList.add("on");
  });
});

// ---------------------------------------------------------------- 对战
function allBattleEntries() {
  const list = [];
  for (const b of state.builtins) list.push({ label: `${b.name}`, src: "builtin", snap: b.snap });
  for (const l of state.locals) list.push({ label: `${l.name}`, src: "local", snap: l.snap });
  list.push({ label: "规则脚本", src: "script", snap: { algo: "script", name: "规则脚本", mode: "1v1/2v2", params: {} } });
  list.push({ label: "随机策略", src: "random", snap: { algo: "random", name: "随机策略", mode: "1v1/2v2", params: {} } });
  return list;
}

function buildBattleSelectors() {
  const entries = allBattleEntries();
  for (const sel of [$("b-red"), $("b-blue")]) {
    sel.innerHTML = "";
    for (const e of entries) {
      const o = document.createElement("option");
      o.value = e.label;
      o.textContent = e.label;
      sel.appendChild(o);
    }
  }
  // defaults: PPO vs 规则脚本 if present
  const ppo = entries.findIndex((e) => e.label === "PPO");
  const script = entries.findIndex((e) => e.label === "规则脚本");
  if (ppo >= 0) $("b-red").selectedIndex = ppo;
  if (script >= 0) $("b-blue").selectedIndex = script;
}

function teamJsonFor(label, mode) {
  const e = allBattleEntries().find((x) => x.label === label);
  if (!e) return "[]";
  if (mode === "2v2") return JSON.stringify([e.snap, e.snap]);
  return JSON.stringify([e.snap]);
}

function newSim() {
  const mode = $("b-mode").value;
  const map = Number($("b-map").value);
  const seed = Number($("b-seed").value) || 1;
  const stoch = $("b-stoch").checked;
  const red = teamJsonFor($("b-red").value, mode);
  const blue = teamJsonFor($("b-blue").value, mode);
  state.sim = new state.wasm.SimHandle(mode, map, red, blue, stoch, seed);
  state.fires = 0; state.hits = 0; state.hitTaken = 0; state.moving = 0; state.stepsSeen = 0;
  state.lastFrame = JSON.parse(state.sim.frame());
  $("b-feed").innerHTML = "";
  $("b-result").textContent = "";
  draw();
  updateHud();
}

function wireBattle() {
  $("b-start").addEventListener("click", () => { if (!state.sim) newSim(); state.running = true; loop(); });
  $("b-pause").addEventListener("click", () => { state.running = false; cancelAnimationFrame(state.raf); });
  $("b-step").addEventListener("click", () => { if (!state.sim) newSim(); state.sim.step(1); ingestFrame(); draw(); updateHud(); });
  $("b-reset").addEventListener("click", () => { state.running = false; cancelAnimationFrame(state.raf); newSim(); });
  $("b-speed").addEventListener("input", (ev) => {
    state.speed = [0.25, 1, 2, 4, 8, 30][Number(ev.target.value)];
    $("b-speed-val").textContent = state.speed < 1 ? "¼" : state.speed;
  });
  ["b-mode", "b-map", "b-red", "b-blue", "b-stoch"].forEach((id) =>
    $(id).addEventListener("change", () => { state.running = false; cancelAnimationFrame(state.raf); newSim(); })
  );
}

let lastT = 0;
function loop() {
  cancelAnimationFrame(state.raf);
  const tick = (ts) => {
    if (!state.running) return;
    const budget = 8; // ms per frame slice
    if (state.speed <= 2) {
      state.sim.step(1);
      ingestFrame();
    } else {
      const t0 = performance.now();
      let n = 0;
      while (performance.now() - t0 < budget && n < 200) { state.sim.step(1); n++; }
      ingestFrame();
    }
    draw();
    updateHud();
    if (state.lastFrame.done) {
      state.running = false;
      finishBattle();
      return;
    }
    state.raf = requestAnimationFrame(tick);
  };
  state.raf = requestAnimationFrame(tick);
  lastT = performance.now();
}

function ingestFrame() {
  const f = JSON.parse(state.sim.frame());
  for (const e of f.events) {
    if (e.type === "fire") { state.fires++; feed(`t${f.t} 开火（坦克${e.tank}）`, "fire"); }
    if (e.type === "hit") { if (e.shooter < (state.lastFrame.tanks.length / 2)) state.hits++; else state.hitTaken++; feed(`t${f.t} 命中：坦克${e.shooter} → 坦克${e.victim}`, "hit"); }
    if (e.type === "death") feed(`t${f.t} 击毁：坦克${e.shooter} ⊗ 坦克${e.victim}`, "death");
  }
  state.lastFrame = f;
  state.stepsSeen = f.t;
}

function feed(text, cls) {
  const el = document.createElement("div");
  el.className = cls;
  el.textContent = text;
  const box = $("b-feed");
  box.prepend(el);
  while (box.children.length > 120) box.removeChild(box.lastChild);
}

function finishBattle() {
  const f = state.lastFrame;
  const w = f.winner;
  const red = $("b-red").value, blue = $("b-blue").value;
  let msg;
  if (w === 0) msg = `🏆 ${red}（红方）胜利 · ${f.t} 步`;
  else if (w === 1) msg = `🏆 ${blue}（蓝方）胜利 · ${f.t} 步`;
  else msg = `⏱ 平局（${f.timeLimit ? "步数上限" : "同归于尽"}）· ${f.t} 步`;
  $("b-result").textContent = msg;
  feed(`—— ${msg}`, "death");
}

// ---------------------------------------------------------------- 渲染
const cv = $("arena");
const cx = cv.getContext("2d");
const W = 100; // world units
function px(v) { return (v / W) * cv.width; }

function draw() {
  const f = state.lastFrame;
  if (!f) return;
  cx.fillStyle = "#0d1319";
  cx.fillRect(0, 0, cv.width, cv.height);
  // grid
  cx.strokeStyle = "#16222c";
  cx.lineWidth = 1;
  for (let g = 10; g < W; g += 10) {
    cx.beginPath(); cx.moveTo(px(g), 0); cx.lineTo(px(g), cv.height); cx.stroke();
    cx.beginPath(); cx.moveTo(0, px(g)); cx.lineTo(cv.width, px(g)); cx.stroke();
  }
  // obstacles
  cx.fillStyle = "#2a3a46";
  for (const o of f.obstacles) {
    cx.fillRect(px(o.cx - o.hw), px(o.cy - o.hh), px(o.hw * 2), px(o.hh * 2));
    cx.strokeStyle = "#3d5263";
    cx.strokeRect(px(o.cx - o.hw), px(o.cy - o.hh), px(o.hw * 2), px(o.hh * 2));
  }
  // projectiles
  for (const p of f.projs) {
    cx.fillStyle = p.team === 0 ? "#ff9b8a" : "#8ac6ff";
    cx.beginPath();
    cx.arc(px(p.x), px(p.y), Math.max(2, px(0.35)), 0, Math.PI * 2);
    cx.fill();
  }
  // tanks
  for (const t of f.tanks) {
    const col = t.team === 0 ? "#e06a5a" : "#5aa6e0";
    const dark = t.team === 0 ? "#5e2d27" : "#274b66";
    if (!t.alive) {
      cx.strokeStyle = col + "66";
      cx.lineWidth = 2;
      const s = px(2.2);
      cx.beginPath();
      cx.moveTo(px(t.x) - s, px(t.y) - s); cx.lineTo(px(t.x) + s, px(t.y) + s);
      cx.moveTo(px(t.x) + s, px(t.y) - s); cx.lineTo(px(t.x) - s, px(t.y) + s);
      cx.stroke();
      continue;
    }
    cx.save();
    cx.translate(px(t.x), px(t.y));
    // hull
    cx.rotate(t.hull);
    cx.fillStyle = col;
    const r = px(2.2);
    roundRect(cx, -r * 1.15, -r, r * 2.3, r * 2, r * 0.5);
    cx.fill();
    cx.strokeStyle = dark; cx.lineWidth = 2;
    roundRect(cx, -r * 1.15, -r, r * 2.3, r * 2, r * 0.5);
    cx.stroke();
    // tracks
    cx.fillStyle = dark;
    cx.fillRect(-r * 1.05, -r * 1.25, r * 2.1, r * 0.32);
    cx.fillRect(-r * 1.05, r * 0.93, r * 2.1, r * 0.32);
    // turret
    cx.rotate(t.turret - t.hull);
    cx.fillStyle = dark;
    cx.fillRect(0, -r * 0.38, px(2.6), r * 0.76);
    cx.beginPath();
    cx.arc(0, 0, r * 0.85, 0, Math.PI * 2);
    cx.fillStyle = col;
    cx.fill();
    cx.strokeStyle = dark; cx.lineWidth = 2; cx.stroke();
    cx.restore();
    // hp arc
    cx.strokeStyle = col;
    cx.lineWidth = 3;
    cx.beginPath();
    cx.arc(px(t.x), px(t.y), px(3.4), -Math.PI / 2, -Math.PI / 2 + (t.hp / 100) * Math.PI * 2);
    cx.stroke();
    // reload ring
    if (t.reload > 0) {
      cx.strokeStyle = "#e6b45588";
      cx.lineWidth = 2;
      cx.beginPath();
      cx.arc(px(t.x), px(t.y), px(4.1), -Math.PI / 2, -Math.PI / 2 + (1 - t.reload / 16) * Math.PI * 2);
      cx.stroke();
    }
  }
  // step counter
  cx.fillStyle = "#7d938f";
  cx.font = "12px monospace";
  cx.fillText(`t=${f.t}  ${f.mapCn}`, 10, 16);
}

function roundRect(c, x, y, w, h, r) {
  c.beginPath();
  c.moveTo(x + r, y);
  c.arcTo(x + w, y, x + w, y + h, r);
  c.arcTo(x + w, y + h, x, y + h, r);
  c.arcTo(x, y + h, x, y, r);
  c.arcTo(x, y, x + w, y, r);
  c.closePath();
}

function updateHud() {
  const f = state.lastFrame;
  if (!f) return;
  let html = "";
  const nRed = f.tanks.length / 2;
  for (const t of f.tanks) {
    const side = t.team === 0 ? "红方" : "蓝方";
    const cls = t.team === 0 ? "r" : "b";
    const label = t.team === 0 ? $("b-red").value : $("b-blue").value;
    html += `<div class="tank-hud"><div class="name ${cls}">${label} · ${side}${t.slot ? "·" + (t.slot + 1) : ""} ${t.alive ? "" : "☠"}</div>
      <div class="bar hp"><i style="width:${Math.max(0, t.hp)}%"></i></div>
      <div class="bar rl"><i style="width:${(1 - t.reload / 16) * 100}%"></i></div>
      <div class="hint">HP ${fmt(t.hp, 0)} · 弹药 ${t.ammo} · 装填 ${t.reload} 步</div></div>`;
  }
  $("b-hud").innerHTML = html;
  // live fingerprint-ish
  const n = Math.max(1, state.stepsSeen);
  const myTeamIdx = [...f.tanks.keys()].slice(0, nRed);
  const reward = myTeamIdx.reduce((s, i) => s + (f.rewards[i] || 0), 0);
  $("b-fp").innerHTML = `
    <span>步数<b>${state.stepsSeen}</b></span>
    <span>红方开火<b>${state.fires}</b></span>
    <span>红方命中<b>${state.hits}</b></span>
    <span>命中率<b>${state.fires ? fmt(state.hits / state.fires) : "—"}</b></span>
    <span>被命中<b>${state.hitTaken}</b></span>
    <span>红方累计回报<b>${fmt(reward, 1)}</b></span>`;
}

// ---------------------------------------------------------------- 训练
function buildAlgoCards() {
  const grid = $("algo-grid");
  grid.innerHTML = "";
  for (const a of ALGOS) {
    const card = document.createElement("div");
    card.className = "algo-card";
    card.dataset.algo = a.key;
    card.innerHTML = `<h4>${a.name}</h4><div class="cat">${a.cat}</div><p>${a.desc}</p>`;
    card.addEventListener("click", () => {
      document.querySelectorAll(".algo-card").forEach((x) => x.classList.remove("on"));
      card.classList.add("on");
      openTrainPanel(a);
    });
    grid.appendChild(card);
  }
}

function openTrainPanel(a) {
  state.algoMeta = a;
  $("train-panel").classList.remove("hidden");
  $("tp-title").textContent = `${a.name} — ${a.cat}`;
  $("tp-steps").value = a.def;
  state.chart = { pool: [], vs: [] };
  drawChart();
  $("tp-stats").textContent = "";
  $("tp-bar").style.width = "0";
  $("tp-save").classList.add("hidden");
}

function wireTrain() {
  $("tp-go").addEventListener("click", () => {
    if (state.trainer) state.trainer.terminate();
    const algo = state.algoMeta.key;
    const steps = Number($("tp-steps").value) || state.algoMeta.def;
    const seed = Number($("tp-seed").value) || 1;
    state.chart = { pool: [], vs: [] };
    const w = new Worker("./workers/train.js", { type: "module" });
    state.trainer = w;
    $("tp-go").disabled = true;
    $("tp-stop").disabled = false;
    $("tp-save").classList.add("hidden");
    w.postMessage({ cmd: "start", algo, steps, seed });
    w.onmessage = (ev) => {
      const m = ev.data;
      if (m.type === "progress") {
        const st = m.stats || {};
        // evolutionary trainers report gens; RL trainers report steps
        const frac = (() => {
          if (st.gen != null && st.gens_total) return st.gen / st.gens_total;
          if (st.steps != null && st.steps_total) return st.steps / st.steps_total;
          return 0;
        })();
        $("tp-bar").style.width = `${Math.min(100, frac * 100)}%`;
        const kv = [];
        for (const [k, v] of Object.entries(st)) {
          if (k === "hist" || k === "evals") continue;
          kv.push(`${k}: ${typeof v === "number" ? fmt(v, 4) : v}`);
        }
        $("tp-stats").textContent = kv.join("\n");
        if (st.win_rate_pool != null) state.chart.pool.push(st.win_rate_pool);
        if (st.vs_script != null) state.chart.vs.push(st.vs_script);
        drawChart();
      } else if (m.type === "done") {
        $("tp-go").disabled = false;
        $("tp-stop").disabled = true;
        $("tp-save").classList.remove("hidden");
        state.pendingSnap = m.snapshot;
        state.pendingName = state.algoMeta.name;
        $("tp-stats").textContent += "\n✅ 训练完成，可保存检查点";
      } else if (m.type === "error") {
        $("tp-go").disabled = false;
        $("tp-stop").disabled = true;
        $("tp-stats").textContent = "错误：" + m.error;
      }
    };
  });
  $("tp-stop").addEventListener("click", () => {
    if (state.trainer) { state.trainer.terminate(); state.trainer = null; }
    $("tp-go").disabled = false;
    $("tp-stop").disabled = true;
    $("tp-save").classList.remove("hidden");
  });
  $("tp-save").addEventListener("click", () => {
    if (!state.pendingSnap) return;
    const snap = JSON.parse(state.pendingSnap);
    snap.name = `${state.pendingName}#${Date.now() % 100000}`;
    snap.mode = state.algoMeta.key === "maddpg" || state.algoMeta.key === "mappo" ? "2v2" : "1v1";
    state.locals.push({ id: Date.now(), name: snap.name, algo: snap.algo, mode: snap.mode, snap });
    saveLocals();
    buildBattleSelectors();
    buildPicker();
    renderLocalList();
    $("tp-save").classList.add("hidden");
  });
  renderLocalList();
}

function renderLocalList() {
  const t = $("local-cp");
  if (!state.locals.length) {
    t.innerHTML = "<tr><td class='hint'>暂无。先在上方选择算法训练，完成后保存。</td></tr>";
    return;
  }
  let rows = "<tr><th>名称</th><th>算法</th><th>模式</th><th>操作</th></tr>";
  for (const l of state.locals) {
    rows += `<tr><td class="n">${l.name}</td><td>${l.algo}</td><td>${l.mode}</td>
      <td><button data-export="${l.id}">导出</button> <button data-del="${l.id}">删除</button></td></tr>`;
  }
  t.innerHTML = rows;
  t.querySelectorAll("[data-del]").forEach((b) =>
    b.addEventListener("click", () => {
      state.locals = state.locals.filter((x) => x.id !== Number(b.dataset.del));
      saveLocals(); buildBattleSelectors(); buildPicker(); renderLocalList();
    })
  );
  t.querySelectorAll("[data-export]").forEach((b) =>
    b.addEventListener("click", () => {
      const l = state.locals.find((x) => x.id === Number(b.dataset.export));
      if (!l) return;
      const blob = new Blob([JSON.stringify(l.snap)], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${l.name}.json`;
      a.click();
    })
  );
}

function drawChart() {
  const c = $("tp-chart");
  if (!c) return;
  const g = c.getContext("2d");
  g.clearRect(0, 0, c.width, c.height);
  g.fillStyle = "#10161d";
  g.fillRect(0, 0, c.width, c.height);
  const plot = (arr, color) => {
    if (!arr.length) return;
    g.strokeStyle = color;
    g.lineWidth = 2;
    g.beginPath();
    arr.forEach((v, i) => {
      const x = 40 + (i / Math.max(1, arr.length - 1)) * (c.width - 60);
      const y = c.height - 20 - v * (c.height - 40);
      if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
    });
    g.stroke();
  };
  // axes
  g.strokeStyle = "#22303d";
  g.beginPath(); g.moveTo(40, 10); g.lineTo(40, c.height - 20); g.lineTo(c.width - 20, c.height - 20); g.stroke();
  g.fillStyle = "#7d938f";
  g.font = "11px monospace";
  g.fillText("1.0", 8, 16); g.fillText("0", 20, c.height - 18);
  g.fillText("训练胜率（对混合对手池）", 60, 14);
  plot(state.chart.pool, "#58d68d");
  if (state.chart.vs.length) plot(state.chart.vs, "#e6b455");
}

// ---------------------------------------------------------------- 联赛
function buildPicker() {
  const box = $("l-picker");
  box.innerHTML = "";
  const entries = [];
  for (const b of state.builtins) entries.push({ label: b.name, mode: b.mode === "2v2" ? "2v2" : "either", snap: b.snap });
  for (const l of state.locals) entries.push({ label: l.name, mode: l.mode === "2v2" ? "2v2" : "either", snap: l.snap });
  entries.push({ label: "规则脚本", mode: "either", snap: { algo: "script", name: "规则脚本", mode: "1v1/2v2", params: {} } });
  entries.push({ label: "随机策略", mode: "either", snap: { algo: "random", name: "随机策略", mode: "1v1/2v2", params: {} } });
  for (const e of entries) {
    const lab = document.createElement("label");
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.value = e.label;
    cb.dataset.snap = JSON.stringify(e.snap);
    const two = $("l-mode").value === "2v2";
    // default selections
    const defaults1v1 = ["PPO", "NEAT", "GA-基线", "SDSAC", "R2D2", "CMA-ES", "规则脚本", "随机"];
    const defaults2v2 = ["MADDPG", "MAPPO", "规则脚本", "随机"];
    const list = two ? defaults2v2 : defaults1v1;
    cb.checked = list.includes(e.label) || e.label.endsWith("-双人");
    lab.appendChild(cb);
    lab.appendChild(document.createTextNode(e.label));
    box.appendChild(lab);
  }
}

function wireLeague() {
  $("l-mode").addEventListener("change", buildPicker);
  $("l-run").addEventListener("click", () => {
    const mode = $("l-mode").value;
    const games = Number($("l-games").value) || 24;
    const seed = Number($("l-seed").value) || 1;
    const picked = [...$("l-picker").querySelectorAll("input:checked")].map((cb) => ({
      ...JSON.parse(cb.dataset.snap),
      name: cb.value,
    }));
    if (picked.length < 2) { $("l-status").textContent = "至少选择两个参赛者"; return; }
    $("l-status").textContent = "运行中…（浏览器内循环赛）";
    $("l-run").disabled = true;
    const w = new Worker("./workers/league.js", { type: "module" });
    w.postMessage({ cmd: "league", snapshots: picked, mode, games, seed });
    w.onmessage = (ev) => {
      if (ev.data.type === "done") {
        renderLeague(ev.data.result);
        $("l-status").textContent = `完成 · ${picked.length} 名参赛者 × ${games} 局/对`;
        $("l-run").disabled = false;
        w.terminate();
      } else if (ev.data.type === "error") {
        $("l-status").textContent = "错误：" + ev.data.error;
        $("l-run").disabled = false;
      }
    };
  });
  $("l-report").addEventListener("click", async () => {
    try {
      const rep = await (await fetch("./report.json")).json();
      renderReport(rep);
      $("l-status").textContent = "已载入官方训练管线报告";
    } catch (e) {
      $("l-status").textContent = "报告加载失败（构建时未包含）";
    }
  });
}

function renderLeague(res) {
  // matrix
  const m = $("l-matrix");
  let html = "<tr><th>↘</th>";
  for (const n of res.names) html += `<th>${n}</th>`;
  html += "</tr>";
  res.rows.forEach((r) => {
    html += `<tr><td class="n">${r.name}</td>`;
    for (const v of r.wr) {
      html += `<td>${v < 0 ? "—" : Math.round(v * 100)}</td>`;
    }
    html += "</tr>";
  });
  m.innerHTML = html;
  // cosine
  const cm = $("l-cos");
  let chtml = "<tr><th>↘</th>";
  for (const n of res.names) chtml += `<th>${n}</th>`;
  chtml += "</tr>";
  res.rows.forEach((r) => {
    chtml += `<tr><td class="n">${r.name}</td>`;
    for (const v of r.cos) {
      const idx = res.names.indexOf(r.name);
      const self = v >= 0.999 && res.names.indexOf(r.name) === res.names.indexOf(r.name);
      chtml += `<td class="${v >= 0.85 && idx !== res.names.indexOf(r.name) ? "bad" : ""}">${v.toFixed(3)}</td>`;
    }
    chtml += "</tr>";
  });
  cm.innerHTML = chtml;
  drawRadar(res.fingerprints, res.names, res.fpLabels);
  // simple checks for cosine threshold
  let checks = "";
  let worst = 0, worstPair = "";
  for (let i = 0; i < res.names.length; i++) {
    for (let j = i + 1; j < res.names.length; j++) {
      if (res.cosine[i][j] > worst) { worst = res.cosine[i][j]; worstPair = `${res.names[i]} vs ${res.names[j]}`; }
    }
  }
  checks += item(`指纹余弦最大值 ${worst.toFixed(3)}（${worstPair}）`, "任意两方案 < 0.85", worst < 0.85);
  $("l-checks").innerHTML = checks;
}

function item(text, target, pass) {
  return `<div class="item ${pass ? "pass" : "fail"}">${pass ? "✔" : "✘"} ${text}<div class="target">目标：${target}</div></div>`;
}

function renderReport(rep) {
  const one = rep["1v1"];
  if (one) {
    // reuse renderers with report data
    const res = {
      names: one.names,
      rows: one.rows.map((r) => ({ name: r.name, wr: r.wr, cos: r.cos })),
      fingerprints: one.fingerprints,
      fpLabels: one.fp_labels,
      cosine: one.cosine,
    };
    renderLeague(res);
    $("l-status").textContent = "官方报告（1v1 视图）";
  }
  const checks = rep.checks || [];
  let html = "";
  for (const c of checks) {
    html += item(`${c.check} — ${c.actual}`, c.target, c.pass);
  }
  $("l-checks").innerHTML = html || "报告中无检查项";
}

function drawRadar(fps, names, labels) {
  const c = $("l-radar");
  if (!c) return;
  const g = c.getContext("2d");
  g.clearRect(0, 0, c.width, c.height);
  g.fillStyle = "#10161d";
  g.fillRect(0, 0, c.width, c.height);
  const cxp = c.width / 2, cyp = c.height / 2 + 10;
  const R = Math.min(c.width, c.height) / 2 - 60;
  const dim = labels.length;
  const colors = ["#58d68d", "#e6b455", "#e06a5a", "#5aa6e0", "#c792ea", "#f0778a", "#8ac6ff", "#b8d68d", "#e6b455", "#7d938f"];
  // web
  g.strokeStyle = "#22303d";
  for (let ring = 1; ring <= 4; ring++) {
    g.beginPath();
    for (let k = 0; k <= dim; k++) {
      const a = (k / dim) * Math.PI * 2 - Math.PI / 2;
      const r = (R * ring) / 4;
      const x = cxp + Math.cos(a) * r, y = cyp + Math.sin(a) * r;
      if (k === 0) g.moveTo(x, y); else g.lineTo(x, y);
    }
    g.stroke();
  }
  for (let k = 0; k < dim; k++) {
    const a = (k / dim) * Math.PI * 2 - Math.PI / 2;
    g.beginPath(); g.moveTo(cxp, cyp); g.lineTo(cxp + Math.cos(a) * R, cyp + Math.sin(a) * R); g.stroke();
    g.fillStyle = "#7d938f";
    g.font = "11px sans-serif";
    const lx = cxp + Math.cos(a) * (R + 18), ly = cyp + Math.sin(a) * (R + 18);
    g.textAlign = Math.cos(a) > 0.3 ? "left" : Math.cos(a) < -0.3 ? "right" : "center";
    g.fillText(labels[k], lx, ly + 4);
  }
  // series (max 8)
  fps.slice(0, 8).forEach((fp, i) => {
    g.strokeStyle = colors[i % colors.length];
    g.lineWidth = 2;
    g.beginPath();
    for (let k = 0; k <= dim; k++) {
      const kk = k % dim;
      const a = (kk / dim) * Math.PI * 2 - Math.PI / 2;
      const r = R * Math.max(0.02, fp[kk]);
      const x = cxp + Math.cos(a) * r, y = cyp + Math.sin(a) * r;
      if (k === 0) g.moveTo(x, y); else g.lineTo(x, y);
    }
    g.stroke();
    // legend
    g.fillStyle = colors[i % colors.length];
    g.font = "12px sans-serif";
    g.textAlign = "left";
    g.fillText(names[i], 12, 18 + i * 16);
  });
}

// ---------------------------------------------------------------- 文档
function renderDocs() {
  $("docs-body").innerHTML = `
  <h2>共享基础设施（八方案复用同一套规则）</h2>
  <ul>
    <li><strong>环境</strong>：2D 俯视坦克竞技场，3 张 180° 旋转对称地图，1v1 与 2v2。</li>
    <li><strong>感知</strong>：固定 93 维观测向量 —— 自身（血量/弹药/装填/位姿）+ 敌方相对方向与距离（距离受视线门控，被墙遮挡时为 0）+ 队友状态 + 12 条射线（30° 间隔，命中距离与类型：墙/敌/友/弹）。</li>
    <li><strong>动作</strong>：8 个离散动作 —— 前进 / 后退 / 车体左转 / 车体右转 / 炮塔左转 / 炮塔右转 / 开火 / 不动。</li>
    <li><strong>奖励基线</strong>：击中 +10，被击中 −10，击杀 +50，阵亡 −50，每步存活 +0.1，弹药耗尽 −0.5/步，误伤队友 −5。八方案共用，不作个性化整形。</li>
    <li><strong>对战框架</strong>：对手池 + 循环赛，统计胜率、存活步数、10 维行为指纹。</li>
  </ul>
  <h2>八种方案</h2>
  <table>
    <tr><th>方案</th><th>类别</th><th>要点</th></tr>
    <tr><td><strong>PPO + 自博弈</strong></td><td>On-policy DRL</td><td>裁剪目标 + GAE；历史快照对手池（混合脚本/随机切片），KL 早停。</td></tr>
    <tr><td><strong>NEAT</strong></td><td>神经进化</td><td>拓扑+权重同时变异；物种隔离（δ 阈值），精英保留，结构变异拒绝成环。</td></tr>
    <tr><td><strong>GA 固定拓扑</strong></td><td>遗传算法</td><td>仅权重变异，锦标赛选择；全生态位的陪练池基线。</td></tr>
    <tr><td><strong>SDSAC</strong></td><td>Off-policy 离散 SAC</td><td>Double-<em>average</em> Q 目标替代 min；熵系数 α 自动调节并裁剪，抑制爆炸。</td></tr>
    <tr><td><strong>R2D2</strong></td><td>DQN + LSTM</td><td>序列经验回放 + burn-in；C51 分布式 Q；双 Q 自举；对手池自博弈。</td></tr>
    <tr><td><strong>CMA-ES</strong></td><td>进化策略</td><td>对角协方差自适应（sep 变体），IPOP 停滞重启。</td></tr>
    <tr><td><strong>MADDPG</strong></td><td>多智能体 CTDE</td><td>每个智能体独立 actor，集中式 critic 条件于（全局状态, 联合动作）。</td></tr>
    <tr><td><strong>MAPPO</strong></td><td>多智能体 PPO</td><td>共享分散 actor（局部观测）+ 共享集中 critic（全局状态）。</td></tr>
  </table>
  <h2>统一评估协议</h2>
  <ul>
    <li>每方案训练至预算上限，保存最优检查点（对脚本胜率或适应度最佳）。</li>
    <li>全方案循环赛（24 局/对，3 张地图轮换、固定种子、种子内换边），记录胜率矩阵。</li>
    <li>行为指纹 10 维：开火频率 / 命中率 / 移动强度 / 倒车占比 / 静止占比 / 掩体停留 / 无视线占比 / 绕后占比 / 装填期距离 / 炮塔追踪。</li>
    <li>要求：任意两方案指纹余弦相似度 &lt; 0.85；各方案对 GA 基线胜率 &gt; 70%（官方报告中逐项给出达标情况，未达标项如实标注）。</li>
  </ul>
  <h2>技术说明</h2>
  <ul>
    <li>纯 Rust：手写前向/反向传播（Dense / LSTM / C51 / Adam），数值梯度校验进入单元测试（<code>cargo test</code>）。</li>
    <li>WASM：同一份代码编译到浏览器，对战/训练/联赛全部在客户端 Worker 中运行，无任何服务器。</li>
    <li>确定性：xoshiro256++ RNG + 种子混合，训练与评估可复现。</li>
    <li>训练管线：<code>scripts/train_all.sh</code>（GA 先行，其冠军注入 NEAT/CMA-ES 评估池）。</li>
  </ul>
  <h2>本站检查点</h2>
  <p id="cp-docs" class="hint"></p>`;
  const names = state.builtins.map((b) => b.name).join(" · ");
  $("cp-docs").textContent = state.builtins.length
    ? `内置：${names}（含 R2D2-Flat 消融与两个基线）。`
    : "内置检查点未随构建打包（可在训练页自行训练保存）。";
}

// ---------------------------------------------------------------- wasm 载入
// tank_web.js 由 wasm-pack 生成；SimHandle 等类型由 JS 胶水调用。
// 这里通过动态 import 绑定（pkg 与本文件同源）。
import("../pkg/tank_web.js").then((mod) => {
  state.wasm = mod;
  return mod.default();
}).then(() => {
  // SimHandle 是 wasm-bindgen class：直接 new
  boot();
}).catch((e) => {
  console.error(e);
  document.body.insertAdjacentHTML(
    "afterbegin",
    `<div style="padding:12px;color:#e06a5a;background:#1a1113">WASM 加载失败：${e}</div>`
  );
});
