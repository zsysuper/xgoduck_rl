# 小鸭子跑步训练

已新增 `Mjlab-Run-Flat-XgoDuck`，沿用仓库现有动作任务的组织方式。通过速度目标、物理接触和奖励学习跑步，不依赖动作 JSON、参考 NPZ 或按时间编排的姿势。训练、保存、回放和导出已通过短训验证；跑步效果尚未验收。

## 任务设计

| 项目 | 设计 |
| --- | --- |
| 机器人 | 复用 XgoDuck Walk 的模型、14 个舵机、BAM、传动间隙与物理参数 |
| 观测 / 动作 | Actor 61维、Critic 76维、动作14维；沿用普通行走的顺序和关节控制 |
| 训练指令 | 只向前；侧向速度和转向目标为 0；保留少量站立指令练习停止 |
| 速度课程 | 前期 0.10–0.25 m/s，1000 轮后 0.15–0.35 m/s，2500 轮后 0.20–0.50 m/s |
| 回放指令 | 0.30–0.50 m/s，不启用训练课程 |
| 头 / 身体指令 | 设为 home / 零偏移，不同时学习随机头部动作 |
| 主要奖励 | 跟踪前进速度、保持直立、抑制转弯和侧滑 |
| 步态引导 | 合理摆动后左右交替落脚；高速度下轻度奖励短暂腾空 |
| 执行约束 | 继承关节限位、力矩与碰撞约束，逐步增加动作平滑要求 |
| PPO | 沿用已有网络与优化器配置，每个环境收集 24 步后更新 |
| 输出 | `logs/rsl_rl/xgoduck_run/` 中的 checkpoint、配置和 TensorBoard 记录 |

“跑步”不由任务名字自动保证。训练后要测前进速度、转弯、摔倒率、左右脚落地次数、交替次数和腾空时间；双脚一起蹦、滑行或高速转圈都不能当作目标已经达成。

### 奖励如何使用实际接触

交替奖励只在一只脚完成有效摆动并落地时计算；与上一次有效落地脚不同才奖励。双脚同时落地、同一脚重复落地不会获得交替奖励。每次环境重置清空该环境的记录，避免上一回合给下一回合制造虚假交替。

腾空奖励要求目标速度至少0.35 m/s，实际前进速度至少达到目标的70%、误差不超过0.15 m/s，身体直立、基座高度在站姿高度的−25至+35 mm范围内，两脚同时离地不超过80 ms。它的权重低于速度与交替奖励；这些门槛限制原地跳跃获得奖励，但仍需训练后检查有无其他投机行为。有效落脚的摆动时间为60–350 ms；这些阈值是奖励范围，不是强制相位或动作时间表。

## 实施与清理

- [x] 新增 `src/mjlab_microduck/tasks/xgoduck_run_env_cfg.py`，实现独立任务工厂、速度课程和步态奖励。
- [x] 在 `tasks/__init__.py` 注册新任务，删除旧参考任务注册和加载模块。
- [x] 删除旧方案专用的生成、训练、回放、验证、打包、教程渲染脚本，以及参考动作与本地历史产物。
- [x] 移除编辑器中专用于旧任务的训练 NPZ 导出及接触标注；保留姿势编辑、插值、JSON 保存和物理回放。
- [x] 更新 README、编辑器指南、行走教程及本地启动配置，清除指向旧产物的链接。
- [x] 验证任务隔离、指令课程、奖励边界与环境重置；在 GPU 验证标准训练入口、保存和导出；核验编辑器基本操作。

本次已清理当前仓库及其中的旧交付/共享副本；GPU 上其他历史工作目录未删除。验证使用独立目录 `~/xgoduck_runs/run_20261230_validation`，复用已安装的依赖环境，并通过 `PYTHONPATH` 加载该新目录的源码。

## 使用方法

在带 NVIDIA GPU 的训练机上，进入项目根目录并安装依赖：

```bash
uv sync --frozen
uv run list-envs
```

列表应包含 `Mjlab-Run-Flat-XgoDuck`。首次先进行两轮接线验证：

```bash
uv run train Mjlab-Run-Flat-XgoDuck \
  --env.scene.num-envs 32 --agent.max-iterations 2
```

正式从零训练：

```bash
uv run train Mjlab-Run-Flat-XgoDuck \
  --env.scene.num-envs 2048 --agent.max-iterations 10000
```

查看同一实验目录下的最新 checkpoint：

```bash
uv run play Mjlab-Run-Flat-XgoDuck
```

导出时从本次 run 中选定实际存在的 checkpoint，沿用仓库统一的 `scripts/export.py`。导出的网络输出为标准任务的动作；运行端仍需遵循该任务的观测、动作缩放、home 与关节顺序，不再需要周期参考文件。

```bash
uv run python scripts/export.py Mjlab-Run-Flat-XgoDuck \
  --checkpoint-file logs/rsl_rl/xgoduck_run/<run>/model_XXXX.pt \
  --onnx-file logs/rsl_rl/xgoduck_run/<run>/policy.onnx
```

`<run>` 和 `model_XXXX.pt` 替换为本次实际输出。旧参考策略与此任务的接口不同，不作为本任务 checkpoint 继续训练。

## 验证记录

2026-12-30，NVIDIA L4 / mjlab 1.3.0 / PyTorch 2.9.1。运行标准 `mjlab.scripts.train` 入口，参数为 `Mjlab-Run-Flat-XgoDuck --env.scene.num-envs 32 --agent.max-iterations 2`；默认 seed=42，每轮24步，共1,536条 transitions。随后使用上述统一导出脚本导出 `model_1.pt`。

| 检查 | 实际结果 |
| --- | --- |
| 任务隔离 | 新任务可加载；普通行走的模型、观测、动作及配置未被工厂修改 |
| 指令课程 | 第1000、2500轮边界及边界前一步通过；回放无课程，头/身体/侧移/转向指令为零 |
| 奖励边界 | 初次落脚、同脚重复、双脚同时落地无交替奖励；选择性重置与停止后清空记录；原地跳、长腾空、高跳、倾倒不获腾空奖励 |
| PPO | 2轮完成，40次优化器更新，loss有限；NaN终止记录为0 |
| 保存 | Actor/Critic张量均有限；两次保存间最大权重变化分别为0.003284 / 0.003470 |
| 恢复后物理执行 | 8环境 × 120步（2.4秒），观测、动作、奖励均有限，未结束回合 |
| ONNX | 标准导出成功；10份实际观测与PyTorch比较，最大绝对误差 `1.0431e-7` |
| 编辑器 | 浏览器保存并重新读取5帧、14关节JSON，修改帧名、姿态播放与物理播放/暂停均通过；旧训练入口已移除 |

验证产物在 [`artifacts/run_task_validation/`](../artifacts/run_task_validation/)：`config_rewards.log`、`train.log`、`export.log`、`inference.json`、`editor_validation.json` 及原始验证脚本。checkpoint、ONNX 和训练配置在其中的 `logs/rsl_rl/xgoduck_run/2026-12-30_12-01-10_run/`；`sha256.json` 记录已核对一致的本地/GPU源码与检查点哈希。这些本地产物不纳入源码版本管理。

这仅证明新任务能采样、更新、保存、恢复和导出。现有NaN清理逻辑保持启用；尚未进行长训、速度/步态验收或真机验证，不能据此声称机器人已经学会跑步。
