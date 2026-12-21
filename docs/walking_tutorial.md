# 小鸭子训练第一课：平地慢速向前走

目标：让 XgoDuck 在平地上按身体朝向向前走，目标速度 0.08–0.15 m/s；静止命令占训练样本的 10%。先理解配置，再完成一次 GPU 训练，最后在浏览器中查看 checkpoint 的真实仿真。

本课复用 `Mjlab-Velocity-Flat-XgoDuck` 的机器人、物理仿真、观测、奖励和 PPO，只简化速度与头部命令。教学入口是 `scripts/walk_lesson.py`；原任务保持独立。训练结果只代表仿真中的表现。

本次已经跑完 300 轮并打开两个 Web 页面。最终策略的实测仍主要站立，尚未达到步行目标；这是入门短跑的实际结果，不应视为步行验收通过。详细记录见文末。

| 想看什么 | 对应文件 |
|---|---|
| 本课的速度、静止比例、训练和播放入口 | `scripts/walk_lesson.py` |
| XgoDuck 步行任务相对基线的调整 | `src/mjlab_microduck/tasks/__init__.py` 中 `_xgoduck_velocity_cfg` |
| 观测、奖励、课程学习、PPO 参数 | `src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py` |
| 物理周期、摩擦与质量随机化 | `src/mjlab_microduck/tasks/xgoduck_physics.py` |
| HOME 姿态、BAM 舵机、机器人模型 | `src/mjlab_microduck/robot/xgoduck_constants.py` |

先通过教学入口改速度与静止比例。熟悉后再看底层文件；改底层共享配置会影响其他任务。

## 1. 先认识训练的五个部分

| 部分 | 本项目中是什么 | 作用 |
|---|---|---|
| 机器人 | XgoDuck MJCF、网格、HLS1910 BAM 舵机模型 | 决定质量、关节、碰撞、动力学；不是画一只鸭子就能训练 |
| 环境 | 平面、接触、重置、观测、终止条件 | 提供小鸭子练习走路的场景 |
| 命令 | 身体坐标系的 `vx, vy, yaw_rate` | 告诉策略“现在要往哪里、以多快的速度走” |
| 策略 | Actor 神经网络 | 根据观测输出关节目标；没有手写左右脚的固定时间表 |
| 学习算法 | PPO + Critic | 用采集到的运动和奖励更新 Actor |

一次控制循环：观测 → Actor → 关节目标 → 舵机与物理仿真 → 新观测、奖励、是否重置。

一次训练迭代：所有并行环境各采集 24 个控制步 → Critic 估计价值和优势 → PPO 分小批次更新 → 继续采集。checkpoint 是网络和训练状态的快照；Web 播放是加载策略后再次运行仿真。

## 2. 准备依赖并确认 GPU

在服务器终端中执行，后面的命令都在同一个项目目录运行：

```bash
export PATH="$HOME/.local/bin:$PATH"
cd /home/zsy.seanyo/xgoduck_rl
UV_HTTP_TIMEOUT=600 uv sync --python 3.12
CUDA_VISIBLE_DEVICES=0 uv run python -c 'import sys,torch; print(sys.executable); print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0)); assert torch.cuda.is_available()'
```

本服务器已经安装 `uv 0.10.4`，位置为 `/home/zsy.seanyo/.local/bin/uv`。若终端提示 `uv: command not found`，先执行上面的 `export PATH`，再用 `uv --version` 检查。希望新开的 zsh 终端也能使用时，将这条 `export` 放进 `~/.zshrc`。也可以直接用绝对路径 `/home/zsy.seanyo/.local/bin/uv` 执行后续命令。

项目的 `pyproject.toml` 要求 Python `>=3.12,<3.13`。不要把其他项目的 Python 3.11 site-packages 混进来，也不要用系统里同名的 `train` 命令。`uv run` 会使用本项目环境。

CUDA 检查必须输出 `True` 和显卡型号，才继续训练。安装完成仅表示依赖就绪，后面还需要用实际训练检查 MuJoCo Warp 与 GPU 是否能运行。

## 3. 配置这一个动作

```bash
uv run python scripts/walk_lesson.py config
```

它打印本课的最终环境与 PPO 参数。你修改配置后，再运行一次，确认实际生效值。

### 命令、物理和重置

| 参数 | 本课设置 | 为什么 |
|---|---|---|
| 地形 | 平地 | 先解决平衡与步态，避免障碍物增加难度 |
| `lin_vel_x` | 0.08–0.15 m/s | 每次重采样选一个较慢的向前速度 |
| `lin_vel_y` | 0 | 先不练侧移 |
| `ang_vel_z` | 0 rad/s | 先不练转弯 |
| 命令重采样间隔 | 3–8 s | 在一段时间内练习同一个目标速度，而不是每步换一个目标 |
| 静止比例 | 0.10 | 让策略同时学会收到零速度命令时站稳 |
| 独立方向采样 | 0 | 原任务会分配前后左右和转弯样本；本课只有向前和静止 |
| 头部、身体姿态命令 | 0 | 保持 HOME 姿态，集中练步行；保留观测维度 |
| 物理步长 | 0.005 s | 每秒 200 次物理积分 |
| `decimation` | 4 | 每 4 次物理积分更新一次策略，控制周期 0.02 s，即 50 Hz |
| 初始站立高度 | 0.139158 m | 来自 XgoDuck 几何与 HOME 姿态，不能照抄 MicroDuck 高度 |
| 舵机动作延迟 | 1–6 个物理步 | 模拟 5–30 ms 延迟；动作不会瞬间实现 |

命令以身体坐标系表示：如果鸭子朝向变了，`vx` 仍是它自己的前方。零转速命令要求不继续旋转，但不等于一个绝对世界方向的 heading 控制器。

入门时保留现有的摩擦、质量、传感器噪声与舵机模型设置；这让训练面对小范围物理差异。不要同时改速度、奖励、舵机和随机化，否则难以判断效果来自哪里。

### 观测和动作

Actor 看到的主要信息是身体角速度、重力在身体坐标系的投影、关节位置与速度、上一动作、速度命令、头部和身体命令。项目会加入噪声和延迟。Critic 还可以看到仿真中可直接读取的身体线速度等额外信息。

本次运行实际解析到 Actor 61 维、Critic 76 维，动作 14 维，对应两条腿的 10 个关节和头颈的 4 个关节。头部命令设为零表示要求回到 HOME；没有锁住头部舵机，仍需要策略控制它。

重力投影帮助判断倾斜；关节状态帮助判断腿在哪里；上一动作和延迟帮助策略处理运动连续性。Actor 不依赖训练时专有的真实身体线速度，利于后续使用可获得的传感器输入。

动作是关节位置目标的控制输入，经过项目的 action 配置缩放和 HOME 偏置，再由 BAM 舵机模型驱动关节。策略没有直接设置脚的位置，也没有跳过动力学去移动身体。

本课继承的 `joint_pos.scale=1.0`。概念上是 `目标关节角 = HOME 关节角 + scale × Actor 输出`，单位为 rad；动作裁剪、关节约束和舵机动态仍由原系统处理。

### 奖励：定义什么叫“走得好”

| 奖励 | XgoDuck 基线权重 | 学习目标 |
|---|---:|---|
| 线速度跟踪 | +3.0 | 实际速度接近命令速度；误差容忍 `std=0.22` |
| 角速度跟踪 | +3.0 | 减少意外旋转；yaw 的 `std=0.48` |
| 身体直立 | +2.0 | 保持躯干直立 |
| HOME 姿态 | +0.975 | 避免不必要的大幅关节偏离，同时允许迈步 |
| 脚部腾空时间 | +2.5 | 鼓励脚真正离地；有效区间 0.125–0.30 s，中间有额外奖励 |
| 脚部净空 | −10.0 | 惩罚摆动时脚离地高度与 0.02 m 目标不匹配 |
| 脚滑 | −0.1 | 减少接触地面时的滑动 |
| 关节软限位 | −1.0/越界关节 | 避免靠撞限位完成动作 |
| 相邻动作变化 | 初始 −0.1，逐步到 −1.0 | 初期允许探索，后期要求动作平滑 |

权重是不同奖励项的系数，原始奖励函数量纲与归一化不同，不能只按绝对值判断哪个“更重要”。环境还会按控制周期缩放每步奖励，因此 TensorBoard 里的值通常不是表中的系数本身。

本课线速度跟踪公式是 `exp(−[(vx_cmd−vx)² + (vy_cmd−vy)² + vz²] / 0.22²)`，速度都在身体坐标系中表达。误差越小，得分越高，还会惩罚身体上下乱动。

例如目标 `vx=0.12`、实际 `vx=0.02`，其余速度为零，原始奖励约为 0.813；乘权重 3 和控制周期 0.02 后，该项每步贡献约 0.0488。它仍有一定得分，所以“速度奖励变高”不等于鸭子真的达到目标速度。只奖励速度还可能导致拖脚或不自然姿态，因此需要其他奖励配合。

### PPO：一次更新怎样发生

| 参数 | 设置 | 含义 |
|---|---|---|
| Actor / Critic 隐藏层 | 512、256、128，ELU | 两个网络分别选动作、估计长期收益 |
| 观测归一化 | 开启 | 将不同量纲的输入缩放，便于网络学习 |
| `num_steps_per_env` | 24 | 每个环境在一次更新前提供 24 个控制步 |
| `learning_rate` | 初始 0.001，自适应 | 控制参数更新幅度；按 KL 偏差调整 |
| `clip_param` | 0.2 | 限制新策略相对旧策略变化过大 |
| `num_learning_epochs` | 5 | 对这一批经历执行 5 轮学习 |
| `num_mini_batches` | 4 | 每轮将经历分成 4 份更新 |
| `gamma` | 0.99 | 不只看当前一步，也看未来收益 |
| `lam` | 0.95 | 优势估计的偏差与方差折中 |
| `entropy_coef` | 0.01 | 保留探索，避免过早只做一种动作 |
| `seed` | 42 | 固定采样种子，便于比较；GPU 并行仍可能产生运行差异 |

例如，512 个环境 × 24 步 = 一次迭代 12,288 条 transition。每个环境采集的是 24 × 0.02 = 0.48 秒仿真运动，并不是现实时间 0.48 秒。300 次迭代约 369 万条 transition，但样本多不自动等于已学会稳定步行。

不要一上来改网络或 PPO 系数。第一课主要调整目标动作和训练规模。

## 4. 先跑一个可观察的小训练

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/walk_lesson.py train \
  --env.scene.num-envs 512 \
  --agent.max-iterations 300 \
  --agent.save-interval 100
```

第一次运行需要编译或缓存 Warp 物理内核，开始阶段可能比后续运行慢。终端应出现训练迭代、采样速度、奖励和 episode 统计；如出现 CUDA 或 Warp traceback，先解决错误，不要当作正常训练等待。

本课输出独立保存到 `logs/rsl_rl/xgoduck_walk_lesson/<时间戳>_forward/`：

- `model_*.pt`：checkpoint，可用于播放或继续训练。
- TensorBoard `events.out.tfevents.*`：奖励与训练曲线。
- `params/`：该次训练保存的实际环境和 agent 配置。

300 轮的目的首先是跑通采样、学习、保存、播放；它不保证稳定步行。播放前期 checkpoint 看到摔倒、蹒跚或只站立都可能是当前学习阶段的真实表现。

## 5. 在 Web 看两种效果

### 看学习曲线：TensorBoard

另开一个服务器终端：

```bash
cd /home/zsy.seanyo/xgoduck_rl
uv run tensorboard --logdir logs/rsl_rl/xgoduck_walk_lesson --host 0.0.0.0 --port 6006
```

在 TRAE 的端口转发界面转发服务器 `6006`，打开本机 `http://localhost:6006`。

本机实测也可直接访问服务器 `http://10.37.111.0:6006/`。该地址依赖当前网络；若无法访问，使用端口转发。

重点比较同一个 run 的趋势：

1. 总奖励是否提高，但不要只看它。
2. episode 长度是否增加，是否越来越少因摔倒重置。
3. 速度误差是否降低。
4. 抬脚相关统计是否改善，脚是否真的离地。
5. 动作是否平滑，是否频繁撞限位。

Episode 的正常超时也会重置，不能把所有重置都算作摔倒。不同奖励、命令与训练配置之间，总奖励通常不能直接横向比较。

| 本次实际出现的 tag | 怎样读 |
|---|---|
| `Train/mean_reward` | 看同一个 run 的改善趋势，再结合实际步态 |
| `Train/mean_episode_length` | 单位是控制步；乘 0.02 得到秒，20 s 上限对应 1000 步 |
| `Episode_Termination/fell_over` | 摔倒终止的记录；不是直接的百分比 |
| `Metrics/twist/error_vel_xy` | 官方累计误差指标，按最大命令重采样时长归一化；早早摔倒也可能让它变小 |
| `Metrics/air_time_mean` | 与脚部腾空时间一起观察，不只看总奖励 |
| `Metrics/peak_height_mean` | 足部抬起高度，结合 0.02 m 目标判断是否拖脚 |

在 Time Series 顶部的 `Filter tags` 中输入 tag 的关键词，集中看这些曲线；使用 `Filter runs` 选择本课 run。

### 看小鸭子运动：Viser 3D 播放

```bash
cd /home/zsy.seanyo/xgoduck_rl
CUDA_VISIBLE_DEVICES=0 uv run python scripts/walk_lesson.py play --viewer viser
```

教学入口默认选择本课最新 checkpoint。要比较某一个阶段，把实际文件路径传给 `--checkpoint-file`。播放只创建少量环境，不会继续更新策略。

按启动日志中的 HTTP 地址转发端口，在浏览器中打开；默认 Viser 端口为 `8080`。远程服务器的 `localhost` 不是你电脑的 `localhost`，因此需要转发或使用能访问服务器的地址。

本机实测服务器地址为 `http://10.37.111.0:8080/`。

在页面里观察双脚是否交替离地、身体是否保持直立、是否向前移动。使用暂停、单步和 reset 检查步态；“目标速度”区域显示本课的向前速度范围，侧移和转速固定为零。想改变速度，使用本课 CLI 参数重新启动播放。

本课的两个零速度轴不符合官方通用 joystick 的滑块范围要求，因此教学入口在播放时显示固定命令说明；物理和策略推理沿用原实现。

训练仍在继续时，查看新 checkpoint：

1. 打开 `Checkpoints` 页签。
2. 点击 `Sync` 更新文件列表，在 `Checkpoint` 中选择早期或后期文件。
3. 点击 `Use Latest` 加载当前最新 checkpoint；这个按钮不是自动轮询开关。
4. 回到 `Controls`，点击 `Reset Environment`，让新策略从新的一次 episode 开始，再观察动作。

Viser 显示的是 checkpoint 的实际策略推理和物理仿真。TensorBoard 显示的是训练过程，两者不能互相替代。

## 6. 完整训练：配置 → 训练 → 验收 → Web

完整训练需要产生达到步行目标的 checkpoint。5000 轮是首个训练预算，达到下面的验收条件才算有效；未通过时需要分析和调整，不能仅凭进程结束或奖励上涨判断成功。

### 6.1 设置完整训练参数

| 参数 | 建议值 | 原因 |
|---|---|---|
| experiment | `xgoduck_walk_full` | 单独保存完整训练，不混入 300 轮教学样例 |
| 目标速度 | 0.08–0.15 m/s | 保持同一个步行动作 |
| 静止比例 | 0.10 | 同时练习站稳 |
| 线速度奖励 `std` | 0.06 | 让“站着不动”和“达到目标速度”的奖励差异更明确 |
| 并行环境 | 1024 | 当前 L4 的候选规模，运行前先做小规模 GPU 检查 |
| 每环境每轮采样步数 | 24 | 保留与课程学习阶段的对应关系 |
| 首个训练预算 | 5000 轮 | 覆盖 500–1500 轮的平滑和姿态课程，留出后期学习时间 |
| 保存间隔 | 250 轮 | 方便比较中期与后期模型 |

准备好 PATH 和项目环境后执行：

```bash
uv run python scripts/walk_lesson.py config \
  --experiment-name xgoduck_walk_full --tracking-std 0.06 --early-stop \
  --env.scene.num-envs 1024 --agent.max-iterations 5000 --agent.save-interval 250
```

确认 `cuda_available=true`、`tracking_std=0.06`、`num_envs=1024`、`max_iterations=5000`、`save_interval=250`、`log_root=logs/rsl_rl/xgoduck_walk_full`。正式训练的实际参数也会保存在该 run 的 `params/` 中。

目标 0.12 m/s、实际完全静止时，`std=0.22` 的原始线速度奖励约为 0.743，`std=0.06` 时约为 0.018。收紧容忍度更强调速度跟踪，同时也增加探索难度。这是待验收的候选设置，不是已经证明能收敛的配方。

### 6.2 先确认完整配置能运行

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/walk_lesson.py train \
  --experiment-name xgoduck_walk_full_smoke --tracking-std 0.06 \
  --env.scene.num-envs 1024 --agent.max-iterations 5 --agent.save-interval 5
```

检查没有 CUDA、NaN 或物理仿真错误，能完成采样、PPO 更新和保存。这个检查的输出单独存放，不会成为正式训练的恢复来源，也不用于步行验收。

### 6.3 开始正式训练

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/walk_lesson.py train \
  --experiment-name xgoduck_walk_full --tracking-std 0.06 --early-stop \
  --env.scene.num-envs 1024 \
  --agent.max-iterations 5000 --agent.save-interval 250
```

本次新奖励使用一个新的 experiment 从头训练。输出在 `logs/rsl_rl/xgoduck_walk_full/<时间戳>_forward/`。1024 × 24 × 5000 = 122,880,000 条 transition；从头运行的最终 checkpoint 编号为 `model_4999.pt`。

需要关闭终端时，用以下后台命令替代前台命令：

```bash
mkdir -p logs
PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 nohup /home/zsy.seanyo/.local/bin/uv run python scripts/walk_lesson.py train \
  --experiment-name xgoduck_walk_full --tracking-std 0.06 --early-stop \
  --env.scene.num-envs 1024 --agent.max-iterations 5000 --agent.save-interval 250 \
  > logs/xgoduck_walk_full_train.log 2>&1 < /dev/null &
tail -f logs/xgoduck_walk_full_train.log
```

`tail -f` 中按 `Ctrl+C` 只退出日志查看，后台训练继续运行。

按实际日志的 `Iteration time × 剩余轮数` 估算耗时。本机 5 轮检查的最后一轮约 3.45 秒，对应 5000 轮约 4.8 小时；检查期间也运行着 Web 和评估，这仅用于预算，正式运行以实际速度为准。首次初始化和评估另需时间。在当前 Viser 中点击 `Pause` 可以减少并行仿真的 GPU 开销。

另开终端看完整训练曲线：

```bash
cd /home/zsy.seanyo/xgoduck_rl
export PATH="$HOME/.local/bin:$PATH"
uv run tensorboard --logdir logs/rsl_rl/xgoduck_walk_full --host 0.0.0.0 --port 6007
```

转发 `6007` 或访问服务器对应地址。之前的 `6006` 服务查看的是教学样例目录。

### 6.4 用独立评估判断是否有效

在大约 1000、2000、3000 轮以及训练结束时评估已保存的 checkpoint。首次使用以下命令，默认在零速度、0.08、0.12、0.15 m/s 四个条件下，各测 32 个环境、每个 20 秒：

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate_walk.py \
  --experiment-name xgoduck_walk_full --tracking-std 0.06 --seeds 123
```

脚本打印使用的 checkpoint，评估其确定性策略，输出每个条件的存活率、真实速度、误差、双脚迈步和通过率，保存 JSON 记录及 checkpoint SHA256。发生提前重置后，不把新 episode 拼接进同一次成功试验。

| 条件 | 本课建议的单次试验通过条件 |
|---|---|
| 所有命令 | 连续完成 20 s，无提前重置，平均绝对 yaw 角速度 ≤0.2 rad/s |
| 站立 | 平均绝对向前、侧向速度均 ≤0.02 m/s |
| 步行 | 前向速度平均绝对误差 ≤0.03 m/s，平均绝对侧向速度 ≤0.03 m/s |
| 步行的足部动作 | 两只脚各至少完成 3 次 ≥0.08 s 的腾空后落地，相邻落地脚切换至少 4 次 |
| 每个命令条件 | 至少 90% 的试验同时满足该条件的要求 |

这些门槛是本课的建议，不是通用实机安全标准。足部事件能排除完全站立；是否明显拖脚、跳跃或动作不自然，仍需在 Web 中检查。

对一个候选 checkpoint，使用三个不同 seed 重测：

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate_walk.py \
  --experiment-name xgoduck_walk_full --tracking-std 0.06 --seeds 123 456 789
```

命令开始时只选择一次最新 checkpoint，三个 seed 始终测试同一个文件，每个条件累计 96 次试验。也可以通过 `--checkpoint-file` 指定某个已选中的具体文件，不要只挑一个容易通过的 seed。

脚本退出码 `0` 表示所有命令条件达到建议通过率，`2` 表示评估运行完成但未达到门槛。CUDA、文件或模型加载错误属于运行错误。

#### 防止过拟合与 early stopping

基础 rsl_rl 训练循环仍按 `max_iterations` 运行。本项目在教学训练入口提供可选的 `--early-stop`：验证点先保存 checkpoint，再暂停训练更新、运行独立 GPU 评估，记录最佳模型与 patience 状态。

训练奖励上涨不一定表示过拟合，也可能只是策略更善于获得某些奖励。验证表现下降还可能来自 PPO 更新波动或课程变化。当前只有 500 号模型的独立评估，非零速度条件通过率均为 0%，尚不能据此判断过拟合。

采用三组用途不同的数据：

| 用途 | 固定设置 | 使用规则 |
|---|---|---|
| 训练 | seed=42，现有摩擦、质量、舵机延迟、观测噪声随机化 | 学习策略，随机化范围依据实际机器人设置 |
| 验证 / 选模 | seeds=123/456/789，同样的速度、环境数、20 s 时长 | 比较 checkpoint、调整配置、判断停止时机 |
| 最终测试 | seeds=2026/2027/2028 | 模型与配置选定后再测试，保留作最终验收，不反复用来调参 |

换 seed 检查同一随机化分布下的新初始状态和物理样本，不等于完成了真实硬件或分布范围以外的泛化验证。现有随机化有助于减少对单一仿真条件的依赖，但不能代替验证。

自动早停的默认规则：

| 规则 | 首个建议值 |
|---|---|
| 验证间隔 | 每 500 轮一次，固定验证条件 |
| 最早判断轮数 | 1500 轮之后，覆盖现有主要课程阶段 |
| 优先指标 | 各条件中最低的联合通过率；通过率接近时比较非零速度的平均误差 |
| 明显改善 | 最低通过率提高 ≥3 个百分点，或最低通过率不下降且速度误差降低 ≥0.005 m/s |
| patience | 连续 4 次验证没有明显改善，即连续约 2000 轮 |
| 停止后的模型 | 保留验证表现最好的 checkpoint，再做独立最终测试 |
| 验证配置 | seeds=123/456/789，速度 0/0.08/0.12/0.15 m/s，各 16 个环境、20 s |
| 单次验证超时 | 900 s；超时或评估错误不计入 patience |

只有出现满足所有验证条件的达标候选后，才因平台期自动早停。尚未达标时，长期没有改善应触发排查；程序会继续到训练预算结束，并明确标记未达标。1500 轮和 patience 是可调预算规则，不是收敛保证。

启动带早停的新训练：

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/walk_lesson.py train \
  --experiment-name xgoduck_walk_full --tracking-std 0.06 --early-stop \
  --early-stop-interval 500 --early-stop-min-iterations 1500 --early-stop-patience 4 \
  --env.scene.num-envs 1024 --agent.max-iterations 5000 --agent.save-interval 250
```

可以用相同参数运行 `config` 查看生效配置。`--early-stop-eval-envs`、`--early-stop-eval-seconds`、`--early-stop-eval-seeds` 和 `--early-stop-eval-speeds` 可调整固定验证条件。它只支持当前项目的单 GPU 训练；未加开关时沿用原训练行为。

每个 run 保存 `early_stop/state.json`（最佳指标、patience、验证历史和停止原因）、`best_checkpoint.json`（最佳文件、SHA256、是否达标），以及每次验证的 JSON 和完整日志。checkpoint 对应的状态快照用于恢复；验证条件相同时保留历史，条件变化时重新开始比较。最佳模型使用已有文件，不额外复制 `.pt`。

预算的最后一轮也会验证，避免漏掉最终 checkpoint。仅更改 patience 等停止控制参数时保留可比较的最佳模型并重置计数；修改验证 seed、速度、环境数、时长或 `tracking_std` 时重新开始比较。

早停完成后仍需独立最终测试。下面使用当前已保存的 2000 号模型演示；实际验收时使用 `best_checkpoint.json` 中选出的准确路径：

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate_walk.py \
  --checkpoint-file logs/rsl_rl/xgoduck_walk_full/2026-12-21_16-14-21_forward/model_2000.pt \
  --tracking-std 0.06 --seeds 2026 2027 2028 --num-envs 32 --seconds 20
```

实现位于 `src/mjlab_microduck/early_stopping.py`，通过项目 runner 的每轮日志事件触发验证，先保存模型，再由 `learn` 包装层处理早停与日志关闭。不会复制第三方训练循环。验证间隔与普通保存间隔独立，同一次迭代的相同 checkpoint 避免重复保存；TensorBoard 的 `Validation/*` 和 `EarlyStopping/*` 显示验证表现、耗时及未改善次数。这个接入在下一次启动训练时生效，当前已运行的进程仍使用启动时的逻辑。

### 6.5 选择最优 checkpoint，并用 Web 复核

最优 checkpoint 应来自同一套固定评估条件。训练奖励会随课程阶段改变，文件编号和总奖励都不能直接作为最佳模型的标准。

1. 从约 1000、2000、3000、4000 轮和最终模型中选候选；必要时加上指标改善阶段附近的 checkpoint。初筛可以使用同一个 seed 和 16 个环境。
2. 对前 2–3 个候选统一用 32 个环境、20 秒、速度 0/0.08/0.12/0.15 m/s 和 seeds 123/456/789 复测。每次显式指定文件，保证比较的是各自固定的 checkpoint。
3. 先筛选所有速度与 seed 条件均达到建议通过率的模型。若没有模型达标，当前没有可验收的最优模型，继续分析和训练。
4. 在达标模型中，先比较最弱条件的 `pass_rate`，再比较三个非零速度条件的平均 `forward_speed_mae_m_s`。同样重要的速度条件应等权比较；稳定性优先于小幅误差改善。
5. 指标接近时增加不同 seed 复测，并在 Web 观察脚滑、跳跃、抖动和步态是否自然。保留最终选择的准确路径、SHA256 和对应评估报告。

当前检查到的完整训练 run 为 `2026-12-21_16-14-21_forward`，已有 0、250、500 号模型，尚无评估报告。下面以已保存的 500 号模型演示固定条件评估；对其他候选替换具体文件名：

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate_walk.py \
  --checkpoint-file logs/rsl_rl/xgoduck_walk_full/2026-12-21_16-14-21_forward/model_500.pt \
  --tracking-std 0.06 --seeds 123 456 789 --num-envs 32 --seconds 20
```

报告中的主要字段：

| 字段 | 选择依据 |
|---|---|
| 顶层 `passed` | 所有评估条件是否达到本课建议门槛 |
| `cases[].pass_rate` | 联合满足存活、速度和步态条件的比例；比较最弱条件 |
| `cases[].survival_rate` | 是否存在某个速度或 seed 特别容易摔倒 |
| `cases[].forward_speed_mae_m_s` | 实际前向速度与命令的平均绝对误差，越低越好 |
| `cases[].mean_swings_per_foot` / `mean_alternations` | 是否有实际迈步，避免把站立误判为步行 |

评估会使用 GPU，宜安排在阶段训练结束或正式训练结束后。确认候选文件已保存完整，再开始测试。

选定后用 Web 复核：

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/walk_lesson.py play \
  --experiment-name xgoduck_walk_full --tracking-std 0.06 --viewer viser
```

这条未指定文件的命令默认选择最新 checkpoint。播放已选定的模型时，加上 `--checkpoint-file` 和其准确路径；页面中的 `Use Latest` 也只代表最新模型。打开启动日志中的地址，在相同命令和 reset 条件下比较步态。旧的 `8080` 仍被占用时，以新日志给出的端口为准。

#### 同时看 1024 只鸭子的动作与训练进步

1024 个训练环境共享一份 Actor 策略，分别提供不同初始状态和物理条件下的经历；不是 1024 份独立策略。可以加载一个 checkpoint，再在 1024 个播放环境中运行同一策略：

```bash
cd /home/zsy.seanyo/xgoduck_rl
CUDA_VISIBLE_DEVICES=0 /home/zsy.seanyo/.local/bin/uv run python scripts/walk_lesson.py play \
  --experiment-name xgoduck_walk_full --tracking-std 0.06 \
  --viewer viser --num-envs 1024
```

打开启动日志中的 Web 地址。现有 `8080` 被占用时，以新地址为准。当前检查到的 `8080` 播放进程没有传 `--num-envs`，只创建了 1 个环境，需要通过新命令创建多环境播放器。

1. 在 `Controls → Scene → Environment` 中保持 `Hide others` 未勾选，显示全部环境。该选项默认未勾选。
2. 关闭 `Track camera`，拉远镜头查看整个环境网格。只想观察一只时，用 `Select` 选择 0–1023，再勾选 `Hide others` 并跟踪相机。
3. 在 `Checkpoints` 中分别加载早期、后期模型；每次加载后 reset，用同样的命令条件比较群体动作。`Sync` 更新文件列表，`Use Latest` 加载当前最新模型，两者都需要点击，不会自动随训练更新。
4. `Debug Viz → All envs` 控制的是所有环境的调试标记。全景查看时可关闭 `Debug Viz → Enabled`，减少标记和传输开销。

上面的多环境播放能力已核对 CLI 和批量场景渲染实现，但没有在当前满负荷 GPU 上额外启动 1024 环境测试，不能保证浏览器帧率。它会另做 1024 环境的物理仿真，与正在运行的训练争用 GPU；全景可以先用 64 或 128 个环境试运行，再按需要开到 1024。

#### 自定义相机旋转中心

若只能绕角上的鸭子旋转，先关闭 `Controls → Scene → Camera → Track camera`。它会跟踪 `Environment → Select` 选中的鸭子，默认 0 号在方阵角上。关闭后，场景使用世界坐标；默认 32×32 方阵的中心在 `(0, 0, 0)`。

可以打开 [方阵中心视角](http://10.37.111.0:8080/?initialCameraPosition=65,-65,55&initialCameraLookAt=0,0,0&initialCameraUp=0,0,1)。其中 `initialCameraLookAt=x,y,z` 是旋转中心，`initialCameraPosition=x,y,z` 是相机位置，`initialCameraUp=0,0,1` 使用 Z 轴向上。保存这个链接可复用视角；若需要重新应用链接中的初始设置，使用 `Reset View`。

要在画布上手动移动中心，打开面板顶部的 `Configuration & diagnostics`（调节图标），勾选 `Orbit Origin Tool`，拖动出现的粉色坐标轴或平面，把旋转中心移到目标位置。该工具也能修改相机的向上方向；只调中心时使用平移轴或平面。调整结束后可以关闭工具，并保持 `Track camera` 关闭。

本次已在当前 1024 环境播放器页面核验并关闭相机跟踪，打开了带方阵中心参数的链接；相机操作不需要重启训练或播放器。

如果需要看正在训练的那 1024 个实例的实时动作，则需要在训练进程里增加场景输出：采样期间低频读取所有机器人姿态，异步发送最新帧，由独立 Viser 服务只负责批量绘制，队列满时丢旧帧，避免阻塞训练。当前训练进程未启用这条输出链路，无法通过现有播放器开关直接连接；可在下一次训练启动时接入。

### 6.6 需要继续训练时

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/walk_lesson.py train --resume-latest \
  --experiment-name xgoduck_walk_full --tracking-std 0.06 --early-stop \
  --env.scene.num-envs 1024 --agent.max-iterations 1000 --agent.save-interval 250
```

入口打印并加载该 experiment 的最新 checkpoint。这里的 `1000` 表示本次再训练 1000 轮；单纯改变轮数、没有启用 resume，会从头开始。恢复会创建新输出 run，环境重新初始化，不会还原原仿真现场。

## 7. 只改一个参数，再观察原因

| 现象 | 先检查 | 再尝试 |
|---|---|---|
| 只站不走 | 命令是否非零、速度奖励、腾空统计 | 先多训练；仍不走再适当降低初期姿态或平滑惩罚 |
| 一走就摔 | episode 长度、身体倾斜、初始姿态与高度 | 把速度范围降到 0.05–0.10 m/s |
| 拖脚滑行 | 足部腾空、净空、脚滑 | 小幅调抬脚相关奖励，避免直接把全部权重放大 |
| 抖动明显 | 相邻动作变化、舵机延迟、限位 | 观察平滑课程是否进入后期，再调整动作变化惩罚 |
| 后期效果变差 | 课程阶段、随机化、各项奖励变化 | 比较保存的配置与 checkpoint，保留表现最好的阶段 |

通过教学入口的 `--speed-min`、`--speed-max` 修改速度范围，通过 `--standing-fraction` 修改静止比例。训练和播放使用同样的选项，避免训练 0.10 m/s 却播放 0.30 m/s。

```bash
uv run python scripts/walk_lesson.py config --speed-min 0.05 --speed-max 0.10
```

先练会慢速向前，再回到原任务练后退、侧移和转弯。之后才考虑粗糙地形和实机部署。

速度跟踪容忍度可以直接通过 `--tracking-std` 调整，训练、播放和评估应使用相同设置。完整训练的候选设置与验收方法见第 6 节。若在 1000–2000 轮仍几乎没有迈步，应先检查命令、足部事件、速度与各项奖励，再决定是否继续消耗训练预算。

## 8. 停止任务

前台终端按 `Ctrl+C` 结束自己启动的训练或播放；TensorBoard 也有单独的进程。检查 `nvidia-smi` 确认 GPU 已释放。训练停止后，已保存的 checkpoint 仍可播放。

## 9. 从零读懂这次训练：参数、原理与 PPO 代码

阅读顺序：先读 9.1–9.4 理解鸭子怎样运动，再读 9.5–9.9 理解怎样学习，最后读 9.10–9.15 对照配置和执行步骤。数学中的数字例子均为教学示例，实测结果单独标注。

本节依据当前源码、项目 `.venv` 中的实际依赖，以及正式训练 `2026-12-21_16-14-21_forward/params/` 快照。这里的“全部参数”覆盖本课的命令行、观测、动作、奖励、课程、随机化、舵机与 PPO；模型网格的顶点、灯光纹理等不参与学习机制，按模型资源处理。

### 9.1 我们到底在训练什么

训练得到的是一个函数：输入机器人此刻的观测和目标速度，输出 14 个关节的控制动作。这个函数由神经网络表示，称为策略，代码里叫 Actor。

例如目标是 `0.12 m/s`，含义是每秒向前约 12 cm。程序没有提供一段“左脚抬起 → 右脚抬起”的标准动作让网络模仿；它让网络尝试动作，用仿真检查后果，再根据评分调整网络。

| 名词 | 在这次训练里的含义 |
|---|---|
| 状态 state | 仿真里完整的身体、关节、速度、接触等信息 |
| 观测 observation，记作 `o` | 给网络的数字输入；Actor 只看到完整状态中的一部分 |
| 命令 command | 希望达到的 `vx、vy、yaw_rate`，与测得的实际速度不同 |
| 动作 action，记作 `a` | 网络输出的 14 个关节位置控制输入 |
| 奖励 reward，记作 `r` | 环境对当前运动结果的评分 |
| transition | 一次 `观测 → 动作 → 奖励/结束标记 → 新观测` 的经历 |
| episode | 某个环境从重置开始，到摔倒、异常或时间上限结束的一次尝试 |
| rollout | 一次更新前收集的一段经历，本课每个环境 24 步 |
| iteration | 收集一批 rollout，然后完成一轮 PPO 学习的外层迭代 |
| epoch | 对同一批经历学习一遍；本课每次 iteration 学习 5 遍 |
| mini-batch | 每次反向传播使用的那一小份经历 |
| checkpoint | 网络、归一化统计、优化器等训练状态的文件快照 |

这里的 `r` 是奖励。后文 PPO 的概率比另写作 `rho`，避免把两个东西混在一起。

1024 个并行环境共享同一个 Actor 和同一个 Critic。它们不是训练 1024 个模型，而是在不同初始姿态、命令和物理条件下，为同一个模型收集经验。

### 9.2 当前改造改了哪几层

配置逐层覆盖，后面的设置覆盖前面的设置：

```text
mjlab 的通用速度任务
  → make_microduck_velocity_env_cfg：小型双足的观测、奖励和 PPO 配方
  → _xgoduck_velocity_cfg：XgoDuck 模型、HOME、背隙和专用奖励
  → make_lesson_env：只向前/站立，头部和身体命令固定为零
  → 命令行 --env.*、--agent.*：本次训练的规模和预算
```

| 层 | 当前职责 | 主要文件 |
|---|---|---|
| 教学入口 | 简化运动目标、注册任务、处理 train/play/config/早停 | [walk_lesson.py](../scripts/walk_lesson.py) |
| 机器人 | 几何、质量、惯量、关节、HOME、BAM 舵机 | [xgoduck_constants.py](../src/mjlab_microduck/robot/xgoduck_constants.py)、`robot_walk_backlash.xml` |
| 任务 | 观测、奖励、重置、课程、噪声 | [microduck_velocity_env_cfg.py](../src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py)、[tasks/__init__.py](../src/mjlab_microduck/tasks/__init__.py) |
| 物理 | 步长、摩擦、质量随机化、背隙接入 | [xgoduck_physics.py](../src/mjlab_microduck/tasks/xgoduck_physics.py) |
| 仿真与训练适配 | 管理并行环境、把结果交给 PPO、记录和保存 | `.venv/.../mjlab/` |
| PPO | 采样、GAE、裁剪损失、反向传播 | `.venv/.../rsl_rl/` |
| 独立验证 | 测真正的速度、存活和交替迈步 | [evaluate_walk.py](../scripts/evaluate_walk.py) |
| 早停 | 定期验证、比较模型、判断是否结束 | [early_stopping.py](../src/mjlab_microduck/early_stopping.py) |

`Mjlab-Walk-Lesson-XgoDuck` 是脚本运行时注册的任务 ID；`xgoduck_walk_full` 是日志目录名。二者用途不同。

| 参数 | 教学脚本默认值 | 当前正式训练快照 |
|---|---:|---:|
| 前向速度 | 0.08–0.15 m/s | 相同 |
| 静止采样比例 | 0.10 | 相同 |
| 线速度奖励容忍 `tracking_std` | 0.22 | 0.06 |
| 并行环境 | 512 | 1024 |
| 每环境 rollout 步数 | 24 | 24 |
| 最大训练迭代 | 2000 | 5000 |
| 保存间隔 | 100 | 250 |
| experiment | xgoduck_walk_lesson | xgoduck_walk_full |
| seed | 42 | 42 |

自动早停默认关闭，加 `--early-stop` 才启用。已有进程执行的是启动时加载的代码，修改脚本或补加文档不会自动改变正在运行的进程。

### 9.3 鸭子每 20 ms 怎样动一次

物理步长 `0.005 s`，`decimation=4`，所以每个策略控制步是 `0.005 × 4 = 0.02 s`，即 50 Hz。一次策略动作保持一个控制周期，舵机和物理在这个周期内更新 4 次。

1. 从仿真和历史缓冲中取得观测 `o_t`，加入 Actor 对应的噪声、偏差和延迟。
2. Actor 把观测转换为 14 个动作均值；训练时还从高斯分布采样一个具体动作 `a_t`。
3. action 层把动作变成 HOME 附近的关节目标。
4. 舵机延迟缓冲给出当前实际生效的目标，BAM 根据目标与关节反馈计算电机力矩和摩擦。
5. MuJoCo Warp 根据力矩、重力、接触、限位推进物理，重复 4 次。
6. 环境计算是否结束、各项奖励；结束的环境自动重置。
7. 更新命令计时、间隔事件和传感器，生成下一份观测 `o_{t+1}`。
8. PPO 保存这次动作、旧动作概率、旧价值、奖励和结束标记。

这是 `ManagerBasedRlEnv.step()` 的实际主要顺序。观测属于动作执行前；奖励评价动作执行后的结果。自动重置后返回的新观测可能已经属于新 episode，因此 PPO 还必须使用 `done` 分隔两次尝试。

动作的目标转换更准确地写成：

```text
processed_target = HOME + action_scale × action
target_sent_to_servo = processed_target − encoder_bias
```

第二步来自 `JointPositionAction.apply_actions()`，模拟编码器校准偏差对位置控制的影响。它不是网络重新输出一个动作。

本课 `action_scale=1.0`。例如左髋前后关节 HOME 约 `−0.384 rad`，Actor 输出 `+0.10`，没有编码器偏差时目标约为 `−0.284 rad`。`0.10 rad` 约为 `5.73°`。这是目标角，关节不会在一个瞬间直接跳到那里。

当前快照 `agent.clip_actions=null`，action 的 `clip` 也是 `null`，高斯 Actor 不自动把输出限制到 `[-1,1]`。关节物理限位和电机能力依然存在。PPO 的 `clip_param` 与这里的动作幅度裁剪是两件事。

### 9.4 输入的 61 个数和输出的 14 个数

Actor 的观测按以下顺序拼接；零命令的维度也保留：

| Actor 输入 | 维数 / 下标 | 告诉网络什么 |
|---|---|---|
| `base_ang_vel` | 3 / 0–2 | 身体正在绕三个轴转得多快 |
| `projected_gravity` | 3 / 3–5 | 身体相对重力方向怎样倾斜；直立时通常接近 `(0,0,-1)` |
| `joint_pos` | 14 / 6–19 | 输出侧编码器角度相对 HOME 的偏差 |
| `joint_vel` | 14 / 20–33 | 输出侧关节转动速度，相对默认速度 |
| `actions` | 14 / 34–47 | 上一个控制步的动作，帮助保持连续性 |
| `command` | 3 / 48–50 | 目标前进速度、侧向速度、转速 |
| `head_command` | 4 / 51–54 | 四个头颈关节相对 HOME 的目标偏移，本课全为零 |
| `body_command` | 6 / 55–60 | 身体位置/角度目标偏移，本课全为零 |
| 合计 | 61 | 一个时刻给 Actor 的整份输入 |

这里的 `projected_gravity` 是方向量，不是原始加速度计每个轴的 `m/s²` 读数。本课没有把身体地形扫描传给 Actor，也没有把真实身体线速度传给 Actor。

Critic 有 76 维观测：包含上述信息类型，另有真实线速度 3 维、双脚高度 2 维、双脚腾空时间 2 维、接触状态 2 维、接触力 6 维，共多 15 维。Critic 实际拼接顺序与 Actor 不同，不能直接把“Actor 61 维 + 15 维”当作它的字节布局。

这叫不对称 Actor–Critic：训练时 Critic 可以利用仿真的额外信息，帮助评估长期收益；播放和部署只使用 Actor。Actor 没有线速度输入也能学习，是因为动作造成的速度变化会通过奖励影响学习，关节状态和 IMU 也携带运动信息。

当前 MJCF actuator 顺序对应的 14 个输出如下。正负方向以 XML 关节局部坐标轴为准，左右镜像关节不能机械地使用相同符号。

| 动作下标 | 关节 | 作用 | HOME | 硬限位约值 |
|---:|---|---|---:|---|
| 0 | left_hip_yaw | 左髋转向 | 0° | −0.22–0.45 rad |
| 1 | left_hip_roll | 左髋侧摆 | −5° | ±22° |
| 2 | left_hip_pitch | 左髋前后摆 | −22° | ±90° |
| 3 | left_knee | 左膝 | −0.28° | ±90° |
| 4 | left_ankle | 左踝 | +22° | ±90° |
| 5 | neck_pitch | 脖子俯仰 | +20° | −135°–60° |
| 6 | head_pitch | 头部俯仰 | +20° | ±105° |
| 7 | head_yaw | 头部转向 | 0° | ±170° |
| 8 | head_roll | 头部侧倾 | 0° | ±25° |
| 9 | right_hip_yaw | 右髋转向 | 0° | −0.45–0.22 rad |
| 10 | right_hip_roll | 右髋侧摆 | +5° | ±22° |
| 11 | right_hip_pitch | 右髋前后摆 | +22° | ±90° |
| 12 | right_knee | 右膝 | +0.28° | ±90° |
| 13 | right_ankle | 右踝 | −22° | ±90° |

`soft_joint_pos_limit_factor=0.9` 把用于奖励的软限位设在硬限位区间内。软限位用于提前扣分；硬限位是仿真中的物理约束。

背隙模型还包含每个舵机关节串联的 `passive_<joint>_backlash`，活动区间 ±1.5°。这些被动关节没有额外的 Actor 输出：

```text
编码器位置观测 = 舵机侧角度 + 背隙角度 − HOME + 校准偏差
编码器速度观测 = 舵机侧角速度 + 背隙角速度
```

Actor 的位置观测有校准偏差，Critic 的没有。舵机位置反馈同样读取输出侧的“舵机角 + 背隙角”；电机反电动势仍使用电机侧速度。

### 9.5 奖励怎样判断动作好坏

每个控制步的总奖励为：

```text
总奖励 = 0.02 × Σ（某项原始函数值 × 某项权重）
```

当前 `scale_rewards_by_dt=true`。权重是评分规则，不是 Actor 的网络权重。正权重常用来奖励好行为；负权重常乘一个非负的“坏行为成本”。`head_pose_bias` 是例外：函数自己返回负值，配正权重。

| 奖励项 | 初始权重 | 原始函数与各参数 |
|---|---:|---|
| `track_linear_velocity` | +3 | `exp(-[(vx_cmd-vx)²+(vy_cmd-vy)²+vz²]/std²)`；正式训练 `std=0.06` |
| `track_angular_velocity` | +3 | `exp(-(yaw_cmd-wz)²/0.48²-(wx²+wy²)/0.5)`；yaw 容忍 0.48，XY 容忍 `sqrt(0.5)` |
| `upright` | +2 | `exp(-(重力投影x²+重力投影y²)/0.05)`；`std=sqrt(0.05)`，选 `trunk_base` |
| `pose` | +0.975 | 对腿部 HOME 误差取 `exp(-mean(error²/std_joint²))`；按命令选择站立/步行容忍度 |
| `body_ang_vel` | −0.05 | 躯干世界坐标系 X/Y 角速度平方和，抑制前后/左右摇晃 |
| `angular_momentum` | −0.02 | `robot/root_angmom` 角动量向量平方和 |
| `dof_pos_limits` | −1 | 每个严格超出软限位的受控关节计 1；不按超出的距离累计 |
| `action_rate_l2` | −0.1 起步 | 所有 14 维相邻动作差平方和；课程后期到 −1 |
| `air_time` | +2.5 | 当前脚离地时间严格在 0.125–0.30 s 内得 1；中间再加最多 0.5/脚 |
| `foot_clearance` | −10 | 每脚 `abs(高度-0.02m) × 脚的水平速度模长`，然后求和 |
| `foot_swing_height` | −0.25 | 在脚落地时评价该次摆动峰值：`(峰值高度/0.02m-1)²` |
| `foot_slip` | −0.1 | 每脚水平速度平方 × 接触标记，然后求和 |
| `self_collisions` | −1 | 自碰撞传感器成本；当前传感器以 `found` 接触记录为主 |
| `head_pose_tracking` | +2 | 四个头颈输出侧关节分别计算 `exp(-(误差/0.5rad)²)`，再取平均；目标为 HOME |
| `body_pose_tracking` | 0 | 不参与评分；`nominal_height=0.095、xy_std=0.05、z_std=0.02、angle_std=15°` 在本课均不生效 |
| `head_pose_bias` | 0 起步，后期 +3 | `-mean(abs(头颈误差的EMA))`；时间常数 1 s |
| `hip_yaw_home` | −4 | 命令线速度模长 `<0.03m/s` 且转速绝对值 `<=1e-6rad/s` 时，左右髋 yaw 相对 HOME 的绝对误差之和 |

`air_time、foot_clearance、foot_swing_height、foot_slip` 的运动命令门槛均为 `0.01`：`线速度命令模长 + 转速命令绝对值 >0.01` 才生效。本课转速为零，所以相当于线速度命令门槛。站立命令不会得到这些迈步奖励或惩罚。

注意三点：`air_time` 评价当前腾空时间，并非只在落地时给分；`foot_clearance` 不是要求支撑脚一直悬在 2 cm；这些奖励没有直接编码“必须左右交替并向前移动”的完整要求，所以验证还要独立检查真实速度与交替动作。

姿态奖励的容忍度表如下，单位 rad。站立/步行的切换看命令，不看实际已经走多快：总命令 `<0.01` 用站立，`0.01–1.5` 用步行，`>=1.5` 用 running。本课不会进入 running。

| 关节类别 | 站立 std | 步行 std | running std（本课不触发） |
|---|---:|---:|---:|
| hip_yaw | 0.05 | 0.15 | 0.25 |
| hip_roll | 0.05 | 0.08727（5°） | 0.13963（8°） |
| hip_pitch | 0.15 | 0.4 | 0.4 |
| knee | 0.15 | 0.4 | 0.4 |
| ankle | 0.1 | 0.25 | 0.25 |

例如 `air_time` 的中点为 `(0.125+0.30)/2=0.2125 s`，半宽为 `0.0875 s`。附加奖励公式是 `0.5 × max(0,1-((腾空时间-0.2125)/0.0875)²)`，且只在上述严格区间内生效。一只脚刚好在中点时，基础 1 加附加 0.5，共 1.5；乘 2.5 和 0.02，该步贡献 0.075。另一只脚也会单独计算。

头部 EMA 用 `alpha=0.02/1=0.02`：`EMA_new=0.98×EMA_old+0.02×当前误差`。左右摆动的误差会部分抵消，持续低头的误差保留下来。它抑制长期低头，同时容许走路时短时摆动。

**为什么把 tracking_std 从 0.22 改成 0.06？**

目标 0.12 m/s，其余速度均为零时：

| 实际前进速度 | 误差 | std=0.22 的原始分 | std=0.06 的原始分 |
|---:|---:|---:|---:|
| 0 | 0.12 | 0.7427 | 0.0183 |
| 0.06 | 0.06 | 0.9283 | 0.3679 |
| 0.09 | 0.03 | 0.9816 | 0.7788 |
| 0.12 | 0 | 1 | 1 |

宽容忍度使站着不动也能拿不少速度分；收紧后更强调真的走起来。它不是“越小越好”：太小会让大多数初始探索动作都得近零分，很难区分稍好的动作。这里的奖励容忍 `std` 与 Actor 高斯探索 `std` 无关。

这些奖励只在仿真里计算。PPO 不对 MuJoCo 的碰撞或奖励函数反向求导；它用动作概率与优势建立可求导的学习目标。

### 9.6 Actor、Critic 和高斯探索

Actor 结构：`61 → 512 → ELU → 256 → ELU → 128 → ELU → 14`。

Critic 结构：`76 → 512 → ELU → 256 → ELU → 128 → ELU → 1`。

网络里的一层主要做 `y=Wx+b`：输入乘一个参数矩阵，再加偏置。隐藏层经过 ELU，把多个简单变换组合成复杂的动作规则。ELU 正数部分为 `x`，负数部分为 `exp(x)-1`。最后输出层不再加 ELU。

Actor 输出 14 个动作均值 `mu`。训练时：

```text
每个关节动作 a_j ~ Normal(mu_j, sigma_j)
也就是 a_j = mu_j + sigma_j × 标准正态随机数
```

`init_std=1.0` 表示初始探索标准差为 1.0。`std_type=scalar` 表示直接学习 std 参数，不表示所有关节共享同一个数：实际是 14 个独立可学习的标准差，每个关节一个，且它们不随当前观测改变。条件动作分布采用对角协方差。

例如网络平均建议某个关节偏移 0.1 rad，当前探索 std 为 0.2 rad，每次尝试可能得到 0.05、0.17 或 −0.08 rad。尝试结果通过奖励和长期价值告诉算法哪些方向更有用。

播放/评估默认直接取均值 `mu`，减少探索随机性。这解释了为什么训练中更抖、播放中更稳；并不保证确定性策略已经达到前进速度。

Critic 输出的是“从这个状态继续执行当前策略，预期还能获得多少折扣后的奖励”，称为价值 `V`。它不输出动作，也不决定下一步抬哪只脚。它的估计不要求精确正确，而是通过后续经历不断修正。

Actor 和 Critic 分别有自己的网络参数；当前使用同一个 Adam optimizer 管理二者参数。两者没有共享隐藏层；`share_cnn_encoders=false`，也没有 CNN/RNN。

输入归一化开启：`normalized=(input-running_mean)/(running_std+0.01)`。这避免速度、角度、接触力等不同量纲造成网络学习尺度失衡。两个网络分别维护统计；采样时更新统计，评估时冻结，checkpoint 和导出的 Actor 保存这些统计。零命令维度依然保留。

### 9.7 PPO 为什么要看长期结果：回报和 GAE

一个动作可能当下得分高，但 5 步后摔倒。强化学习希望提高长期收益，而不仅仅提高下一步奖励。

概念上的折扣回报：`G_t=r_t+gamma*r_{t+1}+gamma²*r_{t+2}+...`。`gamma=0.99` 表示越远的奖励越打折：100 步后的权重约为 0.366；100 个控制步是 2 秒。它没有硬性规定只看 2 秒，Critic 还能估计 rollout 之外的未来。

GAE（广义优势估计）先看一步的预测偏差，再把相邻时刻的预测偏差向前传递：

```text
delta_t = reward_t + (1-done_t) × gamma × V_next − V_old_t
A_t     = delta_t + (1-done_t) × gamma × lambda × A_next
R_t     = A_t + V_old_t
```

| 数量 | 含义 | 用途 |
|---|---|---|
| `delta`，TD error | 当前得分加下一状态预期价值，比上一预测多多少 | 一步的“比预期好/差” |
| `A`，advantage | 结合后续结果，这次动作比当前预期好/差多少 | 学 Actor |
| `R`，return target | 这次经历给出的长期收益目标 | 学 Critic |

教学例子：当前 `V_old=1.00`，该步奖励 `0.05`，下一状态 `V_next=1.02`，还没结束，则 `delta=0.05+0.99×1.02−1=0.0598`。若下一步优势为 `0.10`，则当前 `A=0.0598+0.99×0.95×0.10=0.15385`，目标回报 `R=1.15385`。

`lambda=0.95` 决定多大程度向前传播后续 TD 误差。小一些更依赖 Critic 的短期预测，通常方差小但偏差更大；大一些更依赖多步实际结果，通常偏差更小但方差更大。它与 gamma 作用不同。

代码从 24 步中的最后一步往前算。最后一个状态用 Critic 估计未来；遇到真正结束用 `done` 截断，避免把重置后的新 episode 价值算给旧动作。

当前实现对正常超时还有一层补偿：`process_env_step()` 先给 timeout 那一步的奖励加上 `gamma×当时记录的V`，之后 GAE 再按 done 截断。这是在有限采样窗口结束时保留未来价值的近似，不等同于摔倒；这里实际使用的是记录的当前价值，不是另行读取终止前最终观测的价值。

算完后全批优势归一化：`A_norm=(A-A_mean)/(A_std+1e-8)`。因此 PPO 实际看到的正负优势是经过标准化的相对值，不能只看“原始奖励为正”就判断这是好动作。

### 9.8 PPO 怎样谨慎修改策略

PPO 全名 Proximal Policy Optimization，常译为近端策略优化。它的关键是：使用当前策略收集经历，再根据优势更新，但不鼓励一次把策略改得过猛。

采样时保存 `log_prob_old`。更新时把同一份旧观测和已经执行过的旧动作送进当前 Actor，重新求 `log_prob_new`。不是重新在仿真里执行这段动作，也不需要复制一个完整旧 Actor：旧概率和旧分布参数已经保存。

连续动作使用概率密度而非“恰好取某个角度的离散概率”；代码把 14 个关节的 log 密度相加，得到整组动作的 `log_prob`。使用 log 是为了避免很多小密度相乘的数值问题。

```text
rho = exp(log_prob_new − log_prob_old)
PPO希望最大化 J = mean(min(rho×A, clip(rho,0.8,1.2)×A))
```

`rho=1` 是新旧策略给这次动作的密度一样；`1.1` 是变成原来的 1.1 倍；`0.9` 是变成 0.9 倍。

| 优势 | rho | 未裁剪目标 rho×A | PPO 采用的目标 | 含义 |
|---:|---:|---:|---:|---|
| +2 | 1.1 | 2.2 | 2.2 | 提高好动作倾向可以继续得到收益 |
| +2 | 1.4 | 2.8 | 2.4 | 这条样本不再奖励超过 1.2 的进一步提高 |
| −2 | 0.6 | −1.2 | −1.6 | 这条样本不再奖励低于 0.8 的进一步降低 |
| −2 | 1.4 | −2.8 | −2.8 | 坏动作被变得更常见，仍要完整惩罚 |
| +2 | 0.6 | 1.2 | 1.2 | 好动作被变得更少见，仍保留纠正信号 |

所以 `clip_param=0.2` 不是关节角 ±0.2 rad，也不是强制所有概率比永远落在 0.8–1.2 内。它限制特定方向上的学习收益；同一个网络的共享参数仍可能使其他样本的 rho 越界。

优化器做的是最小化 loss，而上面的目标是最大化。因此真实源码取负号，写成 `max(-rho×A,-clip(rho)×A)`。

Critic 使用回报目标学习：普通形式是 `mean((V_new-R)²)`。当前启用 clipped value loss：先把 `V_new-V_old` 裁剪到 ±0.2，再取普通平方误差和裁剪后平方误差的较大者。它约束价值学习目标的变化，单位是价值分，不是动作概率。

总损失：

```text
loss = policy_loss + 1.0 × value_loss − 0.01 × entropy
```

entropy（熵）衡量动作分布的分散程度。减去熵表示训练倾向保留一定探索；它不是“分布越乱越好”，还要与策略和价值损失平衡。连续高斯的熵也不要求永远为正。

然后 PyTorch 自动计算哪些网络参数该怎样改：

```python
optimizer.zero_grad()  # 清掉上次梯度，避免叠加
loss.backward()        # 自动求损失对网络参数的导数
clip_grad_norm_(actor.parameters(), 1.0)
clip_grad_norm_(critic.parameters(), 1.0)
optimizer.step()       # Adam 根据梯度更新参数
```

梯度可以理解为“把某个参数略微增大，loss 会往哪个方向变、变多快”。反向传播沿网络计算图分配这种影响。Adam 还维护梯度的一阶/二阶统计来调节更新。梯度范数裁剪保护一次更新，和 PPO 概率裁剪、动作裁剪分别发生在三个不同位置。

### 9.9 代码怎样把 PPO 各功能连起来

依赖源码根目录是 `.venv/lib/python3.12/site-packages/`。下面的代码保留真实主逻辑，省略多 GPU、RND、对称增强等当前未启用分支。

外层 `rsl_rl/runners/on_policy_runner.py:OnPolicyRunner.learn()`：

```python
for it in range(start_it, start_it + num_learning_iterations):
    with torch.inference_mode():
        for _ in range(num_steps_per_env):  # 当前24步
            actions = alg.act(obs)
            obs, rewards, dones, extras = env.step(actions)
            alg.process_env_step(obs, rewards, dones, extras)
        alg.compute_returns(obs)
    loss_dict = alg.update()
    # 记录日志，按间隔保存模型
```

`torch.inference_mode()` 表示采样阶段不保存用于反向传播的计算图，减少显存和开销；PPO 学习阶段 `update()` 在它外面，重新构建可求导的网络计算。

采样 `rsl_rl/algorithms/ppo.py:PPO.act()`：

```python
transition.actions = actor(obs, stochastic_output=True).detach()
transition.values = critic(obs).detach()
transition.actions_log_prob = actor.get_output_log_prob(transition.actions).detach()
transition.distribution_params = tuple(p.detach() for p in actor.output_distribution_params)
transition.observations = obs
return transition.actions
```

`detach()` 切断梯度连接。这里保存的是旧策略给出的动作、价值和概率数据，后面作为学习参照，不需要对采样时的旧计算反向传播。

回报 `PPO.compute_returns()`：

```python
advantage = 0
for step in reversed(range(storage.num_transitions_per_env)):
    next_values = last_values if step == last_step else storage.values[step + 1]
    not_terminal = 1.0 - storage.dones[step].float()
    delta = storage.rewards[step] + not_terminal * gamma * next_values - storage.values[step]
    advantage = delta + not_terminal * gamma * lam * advantage
    storage.returns[step] = advantage + storage.values[step]
storage.advantages = storage.returns - storage.values
```

损失 `PPO.update()` 的核心与真实变量名一致：

```python
ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))
surrogate = -torch.squeeze(batch.advantages) * ratio
surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(
    ratio, 1.0 - clip_param, 1.0 + clip_param
)
surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

value_clipped = batch.values + (values - batch.values).clamp(-clip_param, clip_param)
value_losses = (values - batch.returns).pow(2)
value_losses_clipped = (value_clipped - batch.returns).pow(2)
value_loss = torch.max(value_losses, value_losses_clipped).mean()
loss = surrogate_loss + value_loss_coef * value_loss - entropy_coef * entropy.mean()
```

| 功能 | 真实代码位置 | 读代码时看什么 |
|---|---|---|
| 注册/启动本课 | `scripts/walk_lesson.py:main` | `make_lesson_env → replace(agent) → register_mjlab_task → train_main` |
| 创建环境/runner | `mjlab/scripts/train.py:run_train` | CUDA/seed、环境、wrapper、配置快照、runner、恢复、learn |
| 执行运动和算奖励 | `mjlab/envs/manager_based_rl_env.py:step` | 4 次物理推进、结束、奖励、重置、新观测 |
| 汇总评分 | `mjlab/managers/reward_manager.py:compute` | `func×weight×dt` |
| 整理训练数据接口 | `mjlab/rl/vecenv_wrapper.py:step` | 将 terminated/truncated 合为 dones，提供 timeout 信息 |
| 构建网络与 PPO | `rsl_rl/algorithms/ppo.py:construct_algorithm` | Actor 输出 `env.num_actions`，Critic 输出 1，创建 storage |
| 网络前向/归一化 | `rsl_rl/models/mlp_model.py:forward/get_latent` | 拼接观测、归一化、MLP、采样或均值输出 |
| 高斯密度/熵/KL | `rsl_rl/modules/distribution.py:GaussianDistribution` | `Normal`、`log_prob.sum`、`entropy.sum`、KL |
| 采样并保存旧预测 | `PPO.act/process_env_step` | 存动作、旧log概率、价值、奖励、done |
| 存储/分批 | `rsl_rl/storage/rollout_storage.py` | `[时间,环境,...]` 展平，索引分小批次 |
| 计算优势/目标回报 | `PPO.compute_returns` | 从后往前的 delta、GAE、return |
| 学习 | `PPO.update` | 重新算旧动作新密度、KL、loss、backward、step |
| checkpoint | `OnPolicyRunner.save/load`、`PPO.save/load` | 网络、optimizer、iteration、归一化状态 |
| 独立验证/早停 | `evaluate_walk.py`、`early_stopping.py` | 测动作效果、比较最弱通过率，控制训练结束 |

当前库的 `mini_batch_generator()` 对每次 rollout 生成一次 `randperm`，五个 epoch 使用同一组打乱索引。它没有在每个 epoch 内再次重新打乱。数据每次外层迭代都会换成新采集的经历。

### 9.10 PPO 和 runner 的每个参数

| 参数 | 当前值 | 含义及影响 |
|---|---|---|
| `algorithm.class_name` | PPO | 选择学习算法 |
| `actor/critic.class_name` | MLPModel | 全连接网络实现 |
| `hidden_dims` | 512/256/128 | 三个隐藏层的神经元数；更大通常更耗算力/显存，不保证更好 |
| `activation` | elu | 隐藏层非线性函数 |
| `obs_normalization` | true | 使用在线均值/标准差归一化输入 |
| `distribution_cfg.class_name` | GaussianDistribution | Actor 连续动作探索分布；Critic 为 null |
| `init_std` | 1.0 | 初始动作探索尺度 |
| `std_type` | scalar | 每个动作维度直接学习一个状态无关 std |
| `num_steps_per_env` | 24 | 一次更新前每个环境收集的控制步数 |
| `num_learning_epochs` | 5 | 同一批经历学习 5 遍 |
| `num_mini_batches` | 4 | 每遍分成 4 批，合计 20 次梯度更新 |
| `learning_rate` | 初始 0.001 | Adam 的参数更新尺度，不是机器人运动速度 |
| `schedule` | adaptive | 根据新旧分布的 KL 调整学习率 |
| `desired_kl` | 0.01 | 自适应学习率的 KL 参考值，不是保证值 |
| `clip_param` | 0.2 | 策略损失的概率比裁剪，和价值损失的变化裁剪 |
| `value_loss_coef` | 1.0 | Critic 误差在总 loss 中的系数 |
| `use_clipped_value_loss` | true | 同时计算普通/裁剪价值误差，使用更大的那个 |
| `entropy_coef` | 0.01 | 保留探索的强度 |
| `gamma` | 0.99 | 未来奖励的折扣 |
| `lam` | 0.95 | GAE 中多步 TD 误差的传播比例 |
| `max_grad_norm` | 1.0 | Actor 与 Critic 分别裁剪参数梯度范数 |
| `normalize_advantage_per_mini_batch` | false | 使用整份 rollout 的优势归一化，非每小批归一化 |
| `optimizer` | adam | 根据梯度更新网络的优化器 |
| `symmetry_cfg` | null | 当前没有镜像数据增强/对称损失；腿交替不是这个参数保证的 |
| RND | 未启用 | 当前没有额外的内在新奇奖励 |
| `share_cnn_encoders` | false | 没有共享 CNN 编码器；本课本身也没有 CNN |
| `cnn_cfg` | null | 输入是数值向量，不是图像 |
| `rnn_type` | null | 没有循环网络；配置中的 `rnn_hidden_dim=256、rnn_num_layers=1` 不生效 |
| `seed` | 42 | 训练随机种子；GPU 执行仍可能存在非确定性差异 |
| `max_iterations` | 5000 | 本次 learn 的迭代预算；早停可提前结束 |
| `save_interval` | 250 | 按零起始迭代编号定期保存，结束时也保存 |
| `experiment_name` | xgoduck_walk_full | `logs/rsl_rl/` 下的 experiment 目录 |
| `run_name` | forward | 时间戳后面的 run 名称后缀 |
| `logger` | tensorboard | 曲线记录方式，不参与动作选择 |
| `wandb_project/tags` | mjlab_microduck / 空 | 当前 TensorBoard 模式下不用于云端训练记录 |
| `upload_model` | false | 不上传模型 |
| `resume` | false（新训练） | 是否加载旧模型/optimizer/iteration |
| `load_run` | `.*` | 恢复时匹配 run 的规则，教学入口会指定最新 run |
| `load_checkpoint` | `model_.*.pt` | 恢复时匹配 checkpoint，教学入口会指定准确文件 |
| `clip_actions` | null | wrapper 不对原始动作做数值裁剪 |
| runner `class_name` | OnPolicyRunner | 配置中的默认名；本课实际优先使用 registry 注册的项目 runner |

KL 是新旧动作分布的差异量。当前代码每个 mini-batch 计算一次 KL：

```text
KL > 0.02：学习率除以1.5，下限0.00001
0 < KL < 0.005：学习率乘以1.5，上限0.01
其他情况：保持学习率
```

KL=0 时不会乘 1.5。当前实现是调学习率，没有“KL 超标立即停止这一批更新”的硬规则。

正式训练一次迭代的账：

```text
1024 环境 × 24 步 = 24,576 条 transition
每个环境本轮经历 = 24 × 0.02 = 0.48 秒仿真时间
每批 = 24,576 / 4 = 6,144 条
梯度更新 = 5 epoch × 4 batch = 20 次
5000 迭代上限 = 122,880,000 条新采样经历
```

5 个 epoch 重复使用数据，不能把“新采样条数”再乘 5。一个 episode 可跨很多 iteration；一次 24 步 rollout 中也可能含多个短 episode。5000 次迭代编号是 0–4999，所以 `model_0.pt` 已经做过第一轮学习，并非未训练模型。

### 9.11 命令、环境和传感器的每个参数

| 参数 | 本课值 | 作用 |
|---|---|---|
| `speed_min/max` | 0.08/0.15 m/s | 从区间均匀采样前进目标，默认每 3–8 s 重采样 |
| `lin_vel_y/ang_vel_z` | 固定 0 | 只练前进，不主动侧移/转弯 |
| `standing_fraction/rel_standing_envs` | 训练 0.10，play 0 | 每次命令采样约 10% 设为站立，不保证每一步恰有 102.4 只鸭子静止 |
| `independent_command_fraction` | 0 | 关闭原任务七类独立方向采样 |
| `rel_forward_envs` | 0 | 关闭额外的前向分组；本课普通采样已经全部向前 |
| `rel_turn_in_place_envs/rel_backward_envs` | 0/0 | 关闭转圈/后退的额外采样 |
| `rel_heading_envs/rel_world_envs` | 0/0 | 关闭绝对朝向和世界方向分组；速度按身体方向解释 |
| `heading_command/ranges.heading` | false/null | 零转速不是锁定某个世界朝向 |
| `heading_control_stiffness` | 0.5，当前不生效 | 只有启用 heading 命令时才控制朝向误差转成转速 |
| `init_velocity_prob` | 0 | 不按目标命令直接赋予初始运动速度 |
| head/body `ranges` | 全为 `(0,0)` | 目标偏移均为零，要求 HOME；不锁住关节 |
| head/body `zero_command_prob` | 1.0 | 姿态命令始终为零 |
| head/body `resampling_time_range` | 2–5 s | 计时仍运行，但重新采样后仍是零 |
| `scene.num_envs` | 正式1024，play默认1 | 并行练习的实例数 |
| `env_spacing` | 2 m | 场景实例的布局间隔；不同环境不是彼此碰撞的多人场景 |
| `terrain_type/generator` | plane/null | 平地；粗糙地形配置在本课未启用 |
| 初始根部高度 | 0.139158 m | HOME 下脚底约离地1 mm，不是动作目标速度 |
| 重置 x/y | 各 −0.5–0.5 m | 相对场景原点随机初始位置 |
| 重置 z 偏移 | 0 | 不再给 HOME 高度重复叠加高度 |
| 重置 yaw | −3.14–3.14 rad | 随机初始朝向；仍朝自己的前方走 |
| 重置关节位置/速度偏移 | 0/0 | 从 HOME 和零关节速度开始；被动背隙初始为0 |
| `episode_length_s` | 20 s | 一次尝试最长1000控制步 |
| `fell_over.limit_angle` | 70° | 身体倾斜超过门槛终止 |
| `nan_state` | 开启 | 机器人/接触状态非有限数时终止重置 |
| `out_of_terrain_bounds` | 保留 | 对有限地形的边界处理；平地分支通常不产生此终止 |
| `auto_reset` | true | 单个环境结束后自动恢复，其他环境继续 |
| `is_finite_horizon` | false | 正常时间截断向 PPO 提供 timeout 信息 |
| `scale_rewards_by_dt` | true | 奖励乘0.02 |

| 传感器参数 | 本课值 | 含义 |
|---|---|---|
| `feet_ground_contact.primary` | left/right_foot_collision | 左右脚地面接触检测，顺序左、右 |
| `secondary` | terrain | 只匹配地面一侧 |
| `fields` | found/force | 是否接触和接触力 |
| `reduce/num_slots` | netforce/1 | 每只脚汇总接触力，不保存所有接触点明细 |
| `track_air_time` | true | 维护当前/最近腾空时间和首次落地事件 |
| `self_collision` | trunk_base 子树对自身 | 检查机器人内部符合碰撞掩码的接触 |
| `foot_height_scan.frame` | 左右脚site | 从每只脚测附近地面高度，非 Actor 摄像头 |
| ray pattern | 半径0.04m，2个采样 | 每脚附近少量射线估计地面 |
| `max_distance` | 1m | 射线最大检测距离 |
| `ray_alignment` | yaw | 射线布局随水平朝向对齐 |
| `exclude_parent_body` | true | 避免测到脚所属身体 |
| `include_geom_groups` | 0 | 只测指定碰撞几何组 |
| `debug_vis` | false | 不显示辅助射线，对训练输入无影响 |

接触传感器还继承 `secondary_policy=first`（匹配次侧对象的方式）、`global_frame=false`（使用传感器定义的局部坐标系）、`history_length=0`（不保留接触历史序列）、`debug=false`。`self_collision.track_air_time=false`，只有脚地面传感器统计腾空。

### 9.12 噪声、随机化和课程的每个参数

随机化让同一策略适应一批略有差异的机器人和地面。`startup` 在环境创建时采样，`reset` 每次重置采样，`interval` 按秒触发。噪声、校准偏差、延迟、物理随机化是四种不同机制。

| Actor 观测项 | 随机噪声 | 延迟 |
|---|---|---|
| 身体角速度 | 均匀 ±0.06 rad/s | 0–1控制步，即0–20ms；每64步重采样lag |
| 重力投影 | 每分量均匀 ±0.03 | 0–1控制步；每64步重采样lag |
| 关节位置 | 均匀 ±0.01 rad | 无额外观测lag；另有固定校准偏差 |
| 关节速度 | 均匀 ±0.25 rad/s | 固定1控制步，即20ms |
| 前动作/命令 | 无此类加性噪声 | 前动作本身就是历史输入 |

`delay_update_period=64` 是重新抽取延迟步数的周期，不是 IMU 每 64 步才测量一次。`joint_vel.delay_update_period=0` 按默认规则每步更新延迟，但 min=max=1，所以仍固定一拍。

Critic 观测组 `enable_corruption=false`，不应用上述 Actor 噪声与观测延迟；它还保留未偏移的真实关节位置。Actor 的 `enable_corruption=true`。

观测继承 `delay_per_env=true`（各环境单独抽延迟）、`delay_hold_prob=0`（不额外概率保持旧lag）、`delay_per_env_phase=true`（重采样周期在环境间错开）、`history_length=0`（不把多帧历史拼成额外维度）、`flatten_history_dim=true`（无历史时不生效）。`concatenate_terms=true` 把各观测项拼成向量；各项 `clip=null`，没有额外数值裁剪；没有额外手工缩放的项使用原值，再进入网络归一化。

| 随机化 | 当前范围/开关 | 何时/作用 |
|---|---|---|
| 脚底摩擦 | 0.2–0.8，uniform | startup；不同地面抓地能力 |
| 躯干质量与惯量 | 0.95–1.05 倍 | startup；`pseudo_inertia` 同步调整，CoM不因这个缩放改变 |
| 躯干CoM | 初始每方向 ±0.003m | reset；课程逐步扩大 |
| 头部CoM | 初始每方向 ±0.003m | reset；neck、neck_pitch、yaw_roll_motion、jaw_soft |
| 舵机摩擦 budget | 0.9–1.3倍 | reset；BAM 的库仑/Stribeck/负载项，粘性项保持标称 |
| 电机转子反射惯量 armature | 0.9–1.1倍 | reset；影响关节加速惯性 |
| 编码器偏差 | 每关节 −0.015–0.015rad | startup；约±0.86°，与每步噪声不同 |
| IMU安装误差 | 随机轴，最大6° | Actor观测旋转；每环境固定误差，不给Critic伪造姿态 |
| 外部推扰 | 每2–5s，x/y速度增量各−0.3–0.3m/s | 训练interval事件，学习抗扰；play/独立评估移除 |
| KP/KD随机化 | false/false | 表中的0.85–1.15、0.9–1.1为备用范围，本课不采样 |
| 关节damping随机化 | false | 备用0.9–1.1，本课不采样；BAM粘性模型另行处理 |
| 初始roll/pitch额外随机化 | false | 备用±5°/±10°，本课不额外倾斜 |

躯干质量/惯量使用 `alpha_range=(log(0.95)/2,log(1.05)/2)`，因为实际缩放为 `exp(2×alpha)`。这些是物理一致的参数变化，不是每次把上次参数再乘一遍。

当前仍有效的课程如下。迭代编号为近似阶段位置，源码按 `common_step_counter > stage_step`，在环境重置时更新 live manager；不是到某个编号的一瞬间所有参数同步跳变。

| 阶段（约iteration） | 动作变化惩罚 | 躯干CoM范围 | 头部CoM范围 | 头部EMA偏差权重 |
|---:|---:|---:|---:|---:|
| 0 | −0.1 | ±3mm | ±3mm | 0 |
| 500 | −0.2 | ±5mm | ±5mm | 0 |
| 600 | −0.2 | ±5mm | ±5mm | +1 |
| 750 | −0.4 | ±5mm | ±5mm | +1 |
| 1000 | −0.6 | ±10mm | ±10mm | +2 |
| 1250 | −0.8 | ±10mm | ±10mm | +2 |
| 1500以后 | −1.0 | ±15mm | ±10mm | +3 |

`stage.step=500×24` 表示每个环境共同走过的控制步计数，不乘1024。这个阶段并不是 500×24 条总transition。

本课移除了站立比例课程、头部命令范围课程、身体命令范围课程；平地任务也没有地形难度课程，速度范围不会自动放大。剩余课程会改变奖励/环境难度，所以不同阶段的总奖励不能只看高低就判断策略退步或进步。

### 9.13 物理与舵机参数怎样参与运动

| 物理参数 | 当前值 | 含义 |
|---|---|---|
| `timestep` | 0.005s | 每次物理积分长度 |
| `decimation` | 4 | 一个策略步包含4个物理步 |
| `integrator` | implicitfast | MuJoCo积分方法，处理运动随时间的变化 |
| `solver` | newton | 接触和约束求解器 |
| `iterations/tolerance` | 10 / 1e-8 | 求解迭代上限与收敛容忍，不是 PPO epoch |
| `ls_iterations/ls_tolerance` | 20 / 0.01 | 求解器线搜索设置 |
| `ls_parallel` | true | GPU并行线搜索 |
| `cone` | pyramidal | 摩擦锥近似方式 |
| `jacobian` | auto | 自动选择约束雅可比表示 |
| `impratio` | 1.0 | 摩擦/法向约束阻抗相关比例 |
| `ccd_iterations` | 50 | 凸几何碰撞检测相关迭代预算 |
| `gravity` | `(0,0,-9.81)` m/s² | 世界坐标重力 |
| `nconmax/njmax` | 35 / 1500 | 接触/约束存储预算，不是鸭子数量 |
| `contact_sensor_maxmatch` | 64 | 接触传感器匹配预算 |
| `nan_guard.enabled` | false | 额外仿真诊断转储关闭；任务自身nan终止仍开启 |

`disableflags/enableflags` 均为空，不额外开关物理特性。未启用的NaN诊断还有 `buffer_size=100、max_envs_to_dump=5、output_dir=/tmp/mjlab/nan_dumps`，分别是历史缓冲、转储环境数和输出目录，不参与正常训练评分。

舵机不是“理想的角度执行器”。简化看，BAM 执行：位置误差 → 固件控制 → 电压/电流 → 电机力矩 → 加上摩擦约束 → 物理运动。电机力矩的基础关系是 `torque=kt×(voltage-kt×motor_velocity)/R`，实际还包含 PWM 限制和摩擦模型。

| 舵机配置 | 当前值 | 意义 |
|---|---|---|
| `json_path` | xgoduck/params/1910_m6.json | HLS1910识别参数文件 |
| `target_names_expr` | 排除 passive 的关节 | 只驱动14个舵机关节 |
| `kp_fw` | 5.0 | 固件位置误差增益，不是 PPO learning rate |
| `vin_range` | 7.4–8.0V | startup抽取供电电压 |
| `vin_drop_gain_range` | 0–0.2V/Nm | 负载总力矩越大，模拟电压下降越大 |
| `vin_min` | 7.0V | 电压下降的最低值 |
| `delay_min/max_lag` | 本课1/6物理步 | 5–30ms的舵机命令延迟；不是观测控制步延迟 |
| 背隙角 | ±1.5° | 输出侧机械间隙；并非额外网络输出 |
| `soft_joint_pos_limit_factor` | 0.9 | 用于软限位评分 |

舵机继承 `delay_hold_prob=0、delay_update_period=0`，所以按每个物理步重新采样lag；`delay_per_env_phase=true` 是周期错开的备用设置，周期为0时无周期错开效果。`stiff_frictionloss=true` 启用较硬的摩擦约束，降低静态关节缓慢爬动；`armature/frictionloss/viscous_damping=null` 表示不额外覆盖BAM参数。`vin=null` 由 `vin_range` 优先提供供电；`motor_name/model=null` 因为使用自定义JSON。`transmission_type=joint` 指驱动关节；`sort_actuators=false` 保留模型的actuator顺序。

电压下降使用上一物理步电机力矩的绝对值总和，形如 `vin=max(7.0,vin_sampled-drop_gain×sum(abs(prev_torque)))`。比直接给关节指定恒定速度更贴近负载变化。

`1910_m6.json` 每个字段的解释如下；数值为便于阅读的近似，精确值保存在 JSON：

| 字段 | 数值约值 | 作用 |
|---|---:|---|
| `model` | m6 | 使用含Stribeck、方向负载和二次项的摩擦模型 |
| `actuator` | sts3215 | 使用Feetech固件/电机控制模型；HLS1910识别采用该模型形式 |
| `kt` | 0.623761 | 电机力矩常数及反电动势系数 |
| `R` | 4.910192 | 等效电阻，影响同电压下电机力矩 |
| `error_gain_ratio` | 1.321739 | 修正固件位置误差到控制量的增益 |
| `armature` | 0.001781905 | 折算到关节的电机转子惯量 |
| `q_offset` | 0.032748rad | 识别中的位置偏置；当前mjlab `compute` 不额外叠加该字段，训练编码器偏差是另一路 |
| `command_delay` | 0.006005s | 识别文件中的延迟；本课实际由mjlab的1–6步延迟缓冲处理，不再叠加此值 |
| `friction_base` | 0.015803 | 基础库仑摩擦预算，Nm |
| `friction_stribeck` | 0.009590 | 低速附加摩擦预算，Nm |
| `load_friction_motor` | 0.068513 | 电机侧负载相关线性摩擦系数 |
| `load_friction_external` | 0.158222 | 外部负载相关线性摩擦系数 |
| `load_friction_motor_stribeck` | 0.122025 | 电机侧低速负载摩擦系数 |
| `load_friction_external_stribeck` | 0.078625 | 外部低速负载摩擦系数 |
| `load_friction_motor_quad` | 0.001968 | m6方向选择后的电机力矩平方相关项系数 |
| `load_friction_external_quad` | 0.0008854 | m6方向选择后的外部力矩平方相关项系数 |
| `dtheta_stribeck` | 0.946466rad/s | 低速附加摩擦衰减的速度尺度 |
| `alpha` | 1.522051 | Stribeck衰减形状，`exp(-(abs(速度)/dtheta)^alpha)` |
| `friction_viscous` | 0.000310165 | 随角速度增长的粘性摩擦系数 |
| `max_velocity` | 100rad/s | 固件内部目标平滑的速度上限；设置很大以放宽这层限速，实际关节速度仍由电压、负载、反电动势等决定 |

当前训练不会通过 PPO 修改这些舵机识别参数。PPO 修改 Actor/Critic 的网络参数与 Actor 探索 std；舵机参数是固定配置或按既定范围随机采样的物理条件。

### 9.14 自动早停与独立评估的每个参数

早停是训练外层的预算与选模机制，不是 PPO 的学习公式。当前接入方式是包装 runner 的日志回调：一次 PPO 更新后保存 checkpoint，暂停后续训练更新，调用独立评估，再继续或正常退出。

| 教学入口参数 | 默认 | 作用 |
|---|---|---|
| `--early-stop` | 不开启 | 开启验证驱动早停 |
| `--early-stop-interval` | 500 | 按迭代编号每500轮验证；预算最后一轮额外验证 |
| `--early-stop-min-iterations` | 1500 | 达到这个训练进度后才累计平台期计数 |
| `--early-stop-patience` | 4 | 连续4次没有明显改善才允许早停 |
| `--early-stop-min-pass-improvement` | 0.03 | 最弱条件通过率至少提高3个百分点算明显改善 |
| `--early-stop-min-error-improvement` | 0.005m/s | 最弱通过率不下降时，平均步行速度误差至少下降0.005算明显改善 |
| `--early-stop-eval-envs` | 16 | 每个速度/seed条件的并行试验数 |
| `--early-stop-eval-seconds` | 20s | 单次不重置试验时长，前2秒不计速度均值 |
| `--early-stop-eval-seeds` | 123/456/789 | 固定验证随机样本 |
| `--early-stop-eval-speeds` | 0/0.08/0.12/0.15m/s | 固定验证命令集合 |
| `--early-stop-eval-timeout` | 900s | 整次评估子进程超时；错误/超时不消耗patience |

16个环境 × 4种速度 × 3个seed = 192次试验。一次评估中依次跑这些条件；20秒是每次仿真试验时长，900秒是实际评估进程的墙钟时间上限。

评分先比较是否所有条件达标，再比较所有条件中最低的 `pass_rate`，相同通过率再比较非零速度条件的平均绝对误差。每次更新最佳候选；“显著改善”相对参考成绩计算，小幅改善可以累计到门槛。

只有已经出现达标候选，且达到最早停止轮数，连续patience次没有明显改善时才早停。一直未达标会继续到预算结束，状态写为 `max_iterations_reached_not_qualified`；退出码0本身不代表学会走路。

| 独立评估参数 | 默认 | 含义 |
|---|---|---|
| `--experiment-name` | xgoduck_walk_full | 未指定文件时，从这里选最新checkpoint |
| `--checkpoint-file` | 未指定 | 指定后固定测试这个文件，适合比较/最终验收 |
| `--tracking-std` | 0.06 | 重建评估环境的奖励设置；应与对应训练一致，不会改已训练网络 |
| `--seeds` | 123 | 每个seed都测试全部速度 |
| `--speeds` | 0/0.08/0.12/0.15 | 固定命令，不是训练随机区间 |
| `--num-envs` | 32 | 每个条件的独立试验数 |
| `--seconds` | 20 | 单次试验仿真时间，需大于2秒 |
| `--output` | checkpoint旁自动命名JSON | 结果与各试验记录的文件位置 |

| 单次试验门槛 | 当前规则 |
|---|---|
| 存活 | 全程无任何提前reset，不拼接摔倒后的新episode |
| 前向速度MAE | 行走命令≤0.03m/s，站立≤0.02m/s |
| 侧向速度绝对均值 | 行走≤0.03m/s，站立≤0.02m/s |
| 转速绝对均值 | ≤0.2rad/s |
| 迈步 | 非零命令时每只脚至少3次完成摆动，每次腾空≥0.08s |
| 交替 | 非零命令时至少4次左右脚落地切换 |
| 一个条件达标 | 通过试验比例≥90% |
| 整个模型达标 | 每个seed×速度条件都达标 |

速度用 `mean(abs(vx-speed))`，不是 `abs(mean(vx)-speed)`。一会儿快一会儿慢不能相互抵消。站立不要求脚完全不动，只按存活和速度门槛判断。

换验证seed是在相同随机化范围内重新抽样，不等于真实硬件测试。训练seed=42、选模seed=123/456/789、最终测试seed=2026/2027/2028分别承担不同用途。

当前已有的 `model_500_eval_seeds_123_456_789.json` 显示：三个seed的非零速度条件通过率均为0，存活率均为1；0.12m/s条件速度MAE约0.132–0.137m/s，但每只脚有约33次摆动。它说明“会抬脚、能存活”仍未达到前进速度要求。该结论只针对500号checkpoint，不代表后续所有模型的成绩，也不是本节新跑的评估。

### 9.15 你从终端到看效果，逐步做什么

下面解释操作含义；执行时沿用第2节项目Python3.12与GPU检查。

**第一步：看配置，先不训练。**

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/walk_lesson.py config \
  --experiment-name xgoduck_walk_full --tracking-std 0.06 --early-stop \
  --env.scene.num-envs 1024 --agent.max-iterations 5000 --agent.save-interval 250
```

`uv run` 使用项目依赖；`python scripts/walk_lesson.py` 执行教学入口；`config` 注册并解析设置、打印结果；`CUDA_VISIBLE_DEVICES=0` 指定可见GPU。`--env.*` 控制环境，`--agent.*` 控制学习器，教学入口自己的参数如 `--tracking-std` 先被脚本解析。剩余参数交给mjlab的tyro CLI。

看输出里的速度区间、std、控制频率、num_envs、迭代预算、保存间隔、log_root、early_stopping，再核对奖励。`config` 输出不包含每个底层子参数；上面的表和实际run快照补充它们。

**第二步：新训练、恢复训练要分清。**

将第一步 `config` 换成 `train`，就是从头训练；这会新建时间戳目录。`--resume-latest` 才会加载指定experiment里最新的模型；不要仅靠同一个experiment名以为自动接着训练。

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/walk_lesson.py train \
  --experiment-name xgoduck_walk_full --tracking-std 0.06 --early-stop \
  --env.scene.num-envs 1024 --agent.max-iterations 5000 --agent.save-interval 250
```

恢复时额外加 `--resume-latest`，脚本会拼接 `--agent.resume True` 和准确的run/checkpoint。当前第三方 `learn` 把 `max_iterations` 作为本次调用的新增循环预算，并从恢复的迭代编号起循环；它不是自动把“总进度上限5000”扣掉已训练轮数。恢复后的首轮可能再次使用checkpoint的编号。恢复也不完整重放原来的仿真状态或随机数序列。

初次运行可能编译Warp内核。随后每轮输出采样耗时、学习耗时、loss、奖励、episode长度和速度误差等。训练慢不能只看轮数，要看实际每轮耗时和验证耗时。

**第三步：读曲线，但用运动指标判断。**

| 看到的量 | 怎么理解 |
|---|---|
| 总reward上升 | 在当前奖励规则下评分更高，不自动等于真前进 |
| episode变长 | 可能更稳，也要区分正常超时和摔倒 |
| value loss下降 | Critic预测更贴近回报，不能证明Actor步行合格 |
| surrogate loss | PPO目标函数统计；数值为负或接近0都不能独立判断成功 |
| entropy/action std | 探索强弱；不是越小越好，也不是越大越好 |
| learning rate变化 | KL自适应机制的结果，不是目标速度变化 |
| air_time/peak_height | 有抬脚迹象，仍需真速度和交替检查 |
| Validation/worst_pass_rate | 固定验证中最弱条件的联合通过率，比训练总分更适合选模 |

**第四步：固定文件做独立评估。**

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate_walk.py \
  --checkpoint-file logs/rsl_rl/xgoduck_walk_full/2026-12-21_16-14-21_forward/model_500.pt \
  --tracking-std 0.06 --seeds 123 456 789 --num-envs 32 --seconds 20
```

这条命令是固定候选文件的完整例子。实际选模时把文件改为已保存的候选；训练中模型继续保存时，显式文件可避免每个条件测到不同模型。输出0表示全部条件通过建议门槛，2表示评估正常完成但未达标；运行异常另算。

**第五步：用Web看同一个模型。**

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/walk_lesson.py play \
  --experiment-name xgoduck_walk_full --tracking-std 0.06 \
  --speed-min 0.12 --speed-max 0.12 \
  --checkpoint-file logs/rsl_rl/xgoduck_walk_full/2026-12-21_16-14-21_forward/model_500.pt \
  --viewer viser
```

play默认使用CUDA、一个环境、确定性动作、无训练推扰。固定速度0.12便于和评估对齐；这不是向网络重新学习速度，而是给同一个网络不同命令。Viser默认端口8080，实际以启动输出URL为准，当前play CLI没有 `--viser-port` 参数；浏览器通过服务器端口或端口转发查看，TensorBoard另用第6节6007端口。Web看的是新的物理仿真，不是自动播放训练时录好的视频。

检查身体是否真向前、是否向侧面漂移、脚是否滑地、左右落地是否自然、是否频繁抖动。浏览器观感与独立数值评估一起判断。

**第六步：认识留下的文件。**

| 文件 | 用途 |
|---|---|
| `params/env.yaml`、`params/agent.yaml` | 启动时解析的真实配置，课程运行后的动态权重不全部反映在这里 |
| `model_*.pt` | Actor、Critic、optimizer、归一化和iteration等状态，用于恢复/播放 |
| TensorBoard events | 时间序列曲线 |
| 导出的ONNX | 确定性Actor及归一化，便于推理；本课runner保存时会尝试自动导出，失败会警告并继续训练 |
| `early_stop/state.json` | 验证历史、比较参考、patience与停止原因 |
| `best_checkpoint.json` | 最佳已验证模型的准确文件、SHA256、达标标记；最佳不自动等于达标 |
| `*_eval_seeds_*.json` | 具体checkpoint的独立试验数据 |

初学时先能用自己的话解释：观测和命令有什么区别；动作怎样变成目标角；一次24步采样怎样变成20次网络更新；为什么正奖励不等于正优势；为什么抬脚多和总分高仍可能没学会前进。理解这些后，再逐个调整本节参数，才容易判断改动带来的效果。

## 本次运行记录

运行日期：2026-12-21。设备为 NVIDIA L4 24 GB，项目环境为 Python 3.12.12、PyTorch 2.9.1+cu128、mjlab 1.3.0、Warp 1.12.0。CUDA 检查、实际 GPU tensor 运算、MuJoCo Warp 采样、PPO 更新和 checkpoint 保存均已执行。

| 项目 | 实际结果 |
|---|---|
| run | `2026-12-21_14-38-04_forward` |
| 并行环境 / 每轮控制步 | 512 / 24 |
| 训练轮数 / 累计 transition | 300 / 3,686,400 |
| 日志记录的学习耗时 | 8 分 16 秒；首次环境初始化另有耗时 |
| 平均训练奖励 | 约 −0.864 → 4.17 |
| 平均训练 episode 长度 | 22.78 → 87.26 个控制步，约 0.456 → 1.745 秒 |
| 保存的 checkpoint | `model_0.pt`、`model_100.pt`、`model_200.pt`、`model_299.pt` |
| Viser | 浏览器已打开；暂停、reset、`Use Latest` 均做过实际交互验证，已加载 `model_299.pt` |
| TensorBoard | 浏览器已显示本课 run 的实际曲线 |

最终 checkpoint：

```text
logs/rsl_rl/xgoduck_walk_lesson/2026-12-21_14-38-04_forward/model_299.pt
SHA256: 85394467d39c0aad51784af28c7f456e8c68348104b9bd0d20563f3e8f1a4b90
```

对该 checkpoint 单独做了 GPU 确定性策略评估：seed=42，8 个环境，每个 1000 个控制步（20 秒），固定目标速度 0.12 m/s。

| 评估指标 | 实测 |
|---|---:|
| 平均实际向前速度 | 0.000699 m/s |
| 平均向前速度绝对误差 | 0.119414 m/s |
| 非超时重置次数 | 0 |
| 正常超时重置次数 | 8 |
| 首个 episode 未提前重置的环境 | 8/8 |

这表明策略主要站立，尚未达到步行目标。训练时 Actor 会随机采样动作进行探索，Web 与上述评估默认使用确定性动作，因此训练 episode 较短而播放能站立较久是可能的。稳定站立、奖励提高和步行成功是不同的结论。

当前保留 Viser 与 TensorBoard 服务供查看，300 轮训练进程已正常结束。中间安装、训练与评估日志位于 `/tmp/xgoduck-*.log`；checkpoint、训练配置快照和 TensorBoard 事件文件保留在本课 run 目录。

### 完整训练命令的核验

- `config` 已实际核对：GPU 可用、`tracking_std=0.06`、1024 个环境、5000 轮预算、250 轮保存间隔，独立 experiment 为 `xgoduck_walk_full`。
- 用同一奖励和 1024 个环境完成了 5 轮 GPU 检查，累计采样 122,880 条 transition，保存 `model_4.pt`。检查输出位于 `/tmp/xgoduck-walk-full-smoke/`，没有启动 5000 轮正式任务。
- 独立评估旧的 `model_299.pt`：seed=123、8 个环境各 20 秒，目标 0.12 m/s。存活率 100%，实际向前速度约 0.000278 m/s，速度平均绝对误差 0.119722 m/s，双脚迈步和交替次数均为 0，通过率 0%，退出码 2。它正确排除了“只站不走”。
- 零速度分支另做了 1 个环境、3 秒的功能检查并通过，退出码 0；这是短时分支检查，不是完整 20 秒验收。

这些记录证明配置、采样、学习、保存和评估命令可运行。新奖励下的完整训练收敛和步行效果尚未验收，应按第 6 节正式训练与验证。

### 自动早停功能验收

2026-12-21 已完成 17 项状态与生命周期测试，覆盖验证间隔、最早停止轮数、未达标门槛、微小改善累计、patience、恢复、保存去重、最终 checkpoint 验证，以及评估失败、超时和损坏报告不消耗 patience。

另完成三组真实 L4 GPU 短跑，使用 4 个训练环境、1 个验证环境、3 秒验证窗口和固定学习率 0，仅检查功能机制，不用于步行质量验收：

| 检查 | run / 结果 |
|---|---|
| 正常触发早停 | `/tmp/xgoduck-early-stop-trigger/2026-12-21_18-07-46_forward`：验证速度 0，patience=1，第 1 号模型后正常退出，保留第 0 号模型；历史 `[0,1]` |
| 未达标时继续 | `/tmp/xgoduck-early-stop-negative/2026-12-21_18-07-47_forward`：验证速度 0.12 m/s，跑满 3 轮，`stop_reason=max_iterations_reached_not_qualified`，patience 未消耗 |
| 恢复历史 | `/tmp/xgoduck-early-stop-trigger/2026-12-21_18-13-04_forward`：通过 `--resume-latest` 恢复第 1 号模型与状态，在第 2 号模型后正常早停，历史 `[0,1,2]`，保留原最佳模型 |

三个训练检查均正常结束，退出码 0；是否达到验证目标由状态和评估记录判断。触发测试的最佳模型 SHA256 为 `3a6df005956c7aa105850ab759a43f41a6d11e2925ca4aa480b6660380b233a7`。完整日志为 `/tmp/xgoduck-early-stop-trigger.log`、`/tmp/xgoduck-early-stop-negative.log`、`/tmp/xgoduck-early-stop-resume.log`，状态测试日志为 `/tmp/xgoduck-early-stop-unit.log`。

实际 TensorBoard 事件已核验包含 `Validation/worst_pass_rate`、`Validation/mean_forward_speed_mae`、`Validation/qualified`、`Validation/seconds`、`Validation/evaluation_error` 和 `EarlyStopping/no_improvement_count`。恢复入口同时修正了官方 CLI 需要显式 `--agent.resume True` 的参数拼接。
