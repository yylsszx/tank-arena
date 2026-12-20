# 坦克竞技场 · 八种学习/演化内核

2D 俯视坦克竞技场 + **八种**学习/演化内核（PPO / NEAT / GA / SDSAC / R2D2 / CMA-ES / MADDPG / MAPPO）在同一套规则下互相竞争。纯 Rust 实现（手写反向传播），编译为 WASM 后整个训练与对战都在浏览器里跑 —— 无服务器、纯静态部署。

**在线体验**：<https://tank-arena-7vn.pages.dev>（Cloudflare Pages）

## 特性

- **共享基础设施**：3 张 180° 旋转对称地图、93 维射线感知（12 射线 × 30°，敌方距离受视线门控）、8 个离散动作、统一奖励基线（击中 +10 / 被击中 −10 / 击杀 +50 / 阵亡 −50 / 存活 +0.1/步 / 弹尽 −0.5/步 / 误伤 −5）。
- **八种内核**（内部实现可在规格基础上微调，方案不减）：

| 方案 | 类别 | 实现要点 |
| --- | --- | --- |
| GA 固定拓扑 | 遗传算法 | 锦标赛选择 + 权重高斯扰动；冠军注入其它方案评估池 |
| PPO + 自博弈 | On-policy DRL | GAE、裁剪目标、KL 早停；对手池混合历史快照/脚本/随机/GA 冠军 |
| NEAT | 神经进化 | 结构变异拒绝成环、物种隔离、精英保留 |
| SDSAC | Off-policy 离散 SAC | Double-**average** Q 目标 + 熵系数 α 自动调节且**裁剪** |
| R2D2 | DQN + LSTM | C51 分布式 Q、序列回放 + burn-in、双 Q 自举；`memory=false` 即无记忆消融 |
| CMA-ES | 进化策略 | 对角协方差（sep 变体）、IPOP 停滞重启；球面/椭球基准进单元测试 |
| MADDPG (2v2) | 多智能体 CTDE | 每智能体独立 actor + 集中式 critic（全局状态+联合动作） |
| MAPPO (2v2) | 多智能体 PPO | 共享分散 actor（局部观测）+ 共享集中 critic（全局状态） |

- **行为指纹**：10 维（开火频率、命中率、移动强度、倒车、静止、掩体停留、无视距、绕后、装填期距离、炮塔追踪），循环赛胜率矩阵 + 余弦相似度矩阵 + 雷达图。
- **评估协议**：24 局/对、3 图轮换、种子内换边、固定种子可复现。验收清单（含未达标项的如实标注）见页面「联赛 → 载入官方报告」。

## 目录

```
crates/
  tank-core/    环境：物理、射线、观测、奖励、联赛、指纹
  tank-nn/      手写神经网络：Dense/MLP/LSTM/C51/Adam（数值梯度校验）
  tank-algo/    八种算法 + 规则脚本基线 + 快照序列化
  tank-train/   无头训练管线（本仓库训练出内置检查点与官方报告）
  tank-web/     wasm 绑定 + 前端（对战 / 浏览器内训练 / 联赛 / 文档）
scripts/
  train_all.sh  完整训练管线（GA 先行 → 8 路并行 → 评估）
  build_web.sh  构建 dist/（wasm-pack + 静态资源 + 检查点）
  smoke_web.mjs Node 冒烟（对战/训练器/联赛三个 wasm 入口）
trained/        训练产物：各算法检查点 + report.json（胜率矩阵、指纹、验收清单）
```

## 构建与运行

```bash
# 测试（含数值梯度校验）
cargo test --release

# 训练管线（产物进 trained/）
./scripts/train_all.sh

# 构建 Web（产物进 dist/）
./scripts/build_web.sh
# 本地预览：任何静态服务器均可，例如
npx -y serve dist
```

## 技术说明

- 零 ML 依赖：网络前向/反向全部手写，`Dense`、`LSTM(BPTT)`、`SDSAC actor`、`R2D2 BPTT`、`PPO 策略梯度` 均有对数值差分的单元测试。
- 确定性：xoshiro256++ RNG + 种子混合函数；训练与评估可复现。
- 前端：vanilla ES module + Web Worker，无构建步骤；wasm 由 wasm-pack `--target web` 生成。
- 时间上限的回合按终止处理（各算法一致）；2v2 开启友军伤害（误伤 −5），炮塔随车体转动。

## License

MIT
