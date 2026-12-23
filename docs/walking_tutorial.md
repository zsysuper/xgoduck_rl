# 从零读懂 XgoDuck 行走训练：先看动作，再懂代码，最后学会 PPO

这是一门围绕本仓库的实操课。你会先把“让鸭子向前走”写成可检查的要求，再配置、训练和验收；然后用亲手算得出的数字理解神经网络、GAE 和 PPO，最后学着设计另一个动作。每一步都给出：做什么、改哪里、看到什么才算完成。

飞书版：[打开同一份教程](https://bytedance.larkoffice.com/docx/DEHXdbKQgogLPrxHqtecRKFFnkd)。本地正文是 `docs/walking_tutorial.md`；配套计算练习是 `docs/walking_math_lab.py`。飞书版使用原生数学公式；本地版显示排版后的公式图，不需要公式插件。代码块保留可执行命令、实现示例和流程说明。

阅读约定：公式先看下方的符号解释，再代入例子；`bash` 代码块是终端命令，在仓库根目录执行；`python` 代码块若标为伪代码或核心配置，只用于对照实现，不作为完整脚本运行，完整文件见文末附件；流程块按箭头和编号阅读。参数名、文件名和命令选项保持代码字体，便于准确复制。

核验基线：2026-12-22，仓库 commit `448ddee86ad198915f30c162cc35c6a2331e5a79`，`mjlab==1.3.0`、`rsl-rl-lib==5.0.1`。教程中的手算数据是教学例子；训练配置是实验起点，不是已验证最优参数。本次核对了实现并运行 CPU 数学练习，没有在这台 Mac 上执行 CUDA 训练，也没有新模型成绩。

## 第 1 课：先知道自己要交出什么

学完的标准是你能完成三个作品：一份动作需求表、一份能复现的配置与训练记录、一份固定模型的验收报告。能解释算法，意味着你能手算一条经历怎样变成更新信号，并在源码中找到对应语句；不要求背下所有函数名。

| 学习阶段 | 你要做的事 | 完成标志 |
| --- | --- | --- |
| 看懂身体：第 2–3 课 | 区分命令与关节动作，算一次目标角 | 知道 `a[2]=0.1` 控制哪个关节、单位是什么 |
| 跑通流程：第 4–7 课 | 安装、检查配置、短跑、完整训练、评估 | 能拿出 checkpoint 路径、配置、JSON 结果 |
| 理解学习：第 8–12 课 | 理解批量数据、网络、GAE、PPO、优化 | 能独立算出优势和正负优势的裁剪结果 |
| 读懂实现：第 13–14 课 | 从入口跟到物理步和参数更新 | 能说明每个张量是谁产生、谁使用 |
| 迁移能力：第 15–16 课 | 设计新动作、做对照实验、定位失败 | 能判断该改命令、奖励、物理还是算法 |

第一次阅读按顺序做。没有 GPU 也可以完成身体、配置阅读、数学和代码课程；第 4、7 课的仿真训练需要 Linux NVIDIA CUDA 环境。不要用“读完了”替代每课的检查题。

### 1.1 本课动作需求表

先用人能看懂的话约定成功，再写奖励。否则你会不断改参数，却不知道改好没有。

| 项目 | 本课约定 |
| --- | --- |
| 场景 | 平地；站立姿态附近开始；不包含摔倒后起身 |
| 目标 | 身体前方速度 0.08–0.15 m/s，即每秒 8–15 cm |
| 其他方向 | 侧移目标为 0 m/s，转向目标为 0 rad/s |
| 零命令 | 能站住；训练命令中约 10% 是站立 |
| 身体与头部 | 头颈目标为 HOME，身体偏移命令为零 |
| 一次验收 | 连续 20 s，不把摔倒后的新片段接起来 |
| 行走精度 | 前进速度 MAE ≤0.03 m/s，侧向速度绝对均值 ≤0.03 m/s，转速绝对均值 ≤0.2 rad/s |
| 站立精度 | 前进速度 MAE、侧向速度绝对均值都 ≤0.02 m/s |
| 步态 | 行走时每脚至少 3 次有效摆动，左右有效落地切换至少 4 次 |
| 总体验收 | 每个速度×seed 条件通过率 ≥90%；不是所有条件平均 ≥90% |

这里的门槛是课程建议标准。20 s 内只走几步也可能满足最低步态计数，所以它不等于“步态美观”或“真机可部署”。如果要限制身体晃动、足部冲击或能耗，先为这些新增明确验收指标，再设计对应奖励。

**检查题：** 鸭子一直原地抬脚，视频很像走路，是否合格？ **答案：** 不合格。至少还必须达到目标速度、持续存活和步态计数要求。

## 第 2 课：先把四种“动作”分清

| 词 | 本课例子 | 谁决定 |
| --- | --- | --- |
| 技能 skill | 按目标速度走路，同时保持平衡 | 人定义任务，训练得到策略 |
| 命令 command | `vx=0.12, vy=0, yaw_rate=0` | 人或命令采样器给目标 |
| 单步动作 action | 14 个关节目标偏移，例如 `a[2]=0.10` | Actor 每 20 ms 输出一次 |
| 动作轨迹 trajectory | 一段时间内的关节角、脚位置、身体运动 | 策略与物理系统共同产生；也可以人为预先设计 |

本项目行走是“命令驱动的反馈策略”：看到当前身体状态，再决定下一步。没有提前规定左脚第几秒抬、右脚第几秒落。因此“设计行走动作”主要是设计命令、观测、动作接口、奖励、初始条件和验收，不是填写一张逐帧关节角表。

如果你的要求是“第 0 秒站立，第 1 秒抬头，第 2 秒鞠躬，精确复现同一段表演”，应考虑关键帧轨迹或参考动作跟踪。当前行走任务没有参考轨迹输入，也没有模仿学习损失；仅改速度范围不能把它变成指定编舞。

### 2.1 人和算法各管什么

人管三类东西：目标和打分方式、训练超参数、仿真物理参数。PPO 学的是 Actor 与 Critic 的网络权重、偏置及探索分布参数，不会自动学习机器人质量、脚底摩擦或你希望的验收门槛。

![训练闭环：观测与命令进入 Actor，动作经过物理仿真，奖励与 Critic 共同支持 PPO 更新](walking_tutorial_assets/learning_loop.png)

把图读成一句完整的话：Actor 尝试动作，环境告诉它结果；Critic 估计以后还会怎样，GAE 判断这次尝试相对预期好不好，PPO 让相似状态下的好尝试更常出现。

**检查题：** 把速度命令从 0.08 改成 0.15，是否直接把所有关节角放大？ **答案：** 不是。命令进入观测；网络按身体状态输出新的关节目标。训练分布之外的命令也不保证会执行。

## 第 3 课：跟着一个数字，看身体怎样动

### 3.1 先认识方向、单位和 HOME

x 是鸭子自身前方，y 是侧方，z 是上下方向；身体转向后，这套坐标也跟着转。yaw 是转向，pitch 是前后俯仰，roll 是左右侧倾。前进命令是身体坐标中的速度，不是地图上固定方向的速度。

代码中的角度通常是弧度：弧度等于度数乘 π/180，所以 `0.1 rad ≈ 5.73°`。速度用 m/s，角速度用 rad/s，时间用 s，力矩用 N·m。HOME 是参考站立角，不是每个关节都为零。

下面是动作数组的真实顺序。14 个数在同一个控制步同时输出，下标不是执行顺序。左右指鸭子自己的左右；正方向由每个关节的局部轴决定，不能把左右关节同号理解成同方向运动。

| 下标 | 关节名 | 中文理解 | HOME 约值 |
| --- | --- | --- | --- |
| 0 | `left_hip_yaw` | 左髋转向，改变左脚朝向 | 0° |
| 1 | `left_hip_roll` | 左髋侧摆，腿向身体侧面张开或收回 | −5° |
| 2 | `left_hip_pitch` | 左髋前后摆，参与迈步 | −22° |
| 3 | `left_knee` | 左膝弯曲和伸展 | −0.28° |
| 4 | `left_ankle` | 左踝俯仰，调整脚底姿态 | +22° |
| 5 | `neck_pitch` | 脖子根部前后摆，带动整颗头 | +20° |
| 6 | `head_pitch` | 头相对脖子抬起、低下 | +20° |
| 7 | `head_yaw` | 头左右转向 | 0° |
| 8 | `head_roll` | 头左右歪斜 | 0° |
| 9 | `right_hip_yaw` | 右髋转向 | 0° |
| 10 | `right_hip_roll` | 右髋侧摆 | +5° |
| 11 | `right_hip_pitch` | 右髋前后摆 | +22° |
| 12 | `right_knee` | 右膝弯曲和伸展 | +0.28° |
| 13 | `right_ankle` | 右踝俯仰 | −22° |

例如 `left_hip_pitch` 拆成 left（左）+ hip（髋）+ pitch（前后摆）。想改变左膝，要看 `a[3]`，不是 `a[2]`。一个关节转动会带着下游部件一起动，所以抬脚需要髋、膝、踝协调，还要把身体重心移到支撑脚上。

### 3.2 从 `a[2]=0.10` 到关节运动

动作接口做的是：

![动作如何换成关节目标](walking_tutorial_assets/equations/joint_target.svg)

其中 j 是关节下标，q 是角度；sₐ 对应 `action_scale`，aⱼ 是本步动作，bⱼ 对应 `encoder_bias`。HOME、目标角、偏差都使用 rad。

左髋 HOME 约 −0.384 rad，`action_scale=1`，`a[2]=0.10`，编码器偏差为零时，发送目标约 −0.284 rad。含义是“请向这个目标转过去”，不是“立刻把关节放到那里”，也不是“施加 0.10 N·m 力矩”。

接下来依次发生：动作目标进入延迟缓冲；舵机控制根据目标与当前角的差产生控制量；电机产生力矩；MuJoCo 计算重力、惯性、接触、摩擦和关节约束；身体和脚才移动。第 14 课逐层展开。

背隙是齿轮咬合之间的空程。本模型为受控关节串联 ±1.5° 的被动背隙关节，它们没有新增 Actor 输出。关节观测使用舵机角加背隙角，更接近机械输出侧，而不是把这 14 个被动角再当成 14 个动作。

### 3.3 三种时间，绝对不要混在一起

![物理步 5 ms、控制步 20 ms，以及采样 24 步后的一轮 PPO 更新](walking_tutorial_assets/two_clocks.png)

| 名字 | 本课长度 | 发生什么 |
| --- | --- | --- |
| 物理步 physics step | 0.005 s，200 Hz | 更新舵机力矩、碰撞与身体运动 |
| 控制步 control step | 4 个物理步，共 0.02 s，50 Hz | Actor 给一次动作；得到一次奖励 |
| rollout | 每环境 24 个控制步，共 0.48 s | 收集一批新经历，之后进行多次网络更新 |
| episode | 直到失败或时限；常规时限 20 s | 一次完整尝试，可以横跨很多 rollout |
| iteration | 一个 rollout 加一轮学习 | 训练命令里的 2000、5000 是这个数量 |

控制步内目标保持不变，舵机和物理仍每 5 ms 计算。行走配置的指令延迟是 1–6 个物理步，即 5–30 ms；延迟可以跨过一个控制周期。

当前 `clip_actions=None`，没有在 wrapper 中把动作裁剪成 [−1,1]。物理模型仍有角度限位和舵机能力限制。PPO 的 `clip_param=0.2` 约束学习目标中的密度比，不是动作角度限位。

**动手：** 计算左髋 `a[2]=−0.05` 时的目标。 **答案：** 忽略编码器偏差，约 −0.434 rad，即 −24.86°。换成右髋必须重新用它自己的 HOME 和关节轴，不能直接照搬左腿结论。

## 第 4 课：先跑一个不会走路的模型

这一课只验证安装、模型、日志和播放链路。零策略或 10 轮训练不会证明走路已经学会。

### 4.1 安装并确认环境

以下仿真命令都在 Linux NVIDIA 训练机的仓库根目录执行。已有仓库就从 `uv sync` 开始；新机器先克隆。需要已安装 Git、uv 和能正常工作的 NVIDIA 驱动。

```bash
git clone https://github.com/zsysuper/xgoduck_rl.git
cd xgoduck_rl
uv sync --locked --python 3.12
nvidia-smi
uv run python -c 'import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.device_count())'
```

应看到 CUDA 可用为 `True`，设备数至少为 1。`nvidia-smi` 正常但 PyTorch 返回 `False`，说明驱动可见不等于 Python 环境已有 CUDA 版 Torch；先修环境，不要继续靠调 PPO 参数解决。依赖由 `uv.lock` 管理，BAM 使用仓库内 `vendor/bam`。

在 Mac 上只做不依赖仿真的数学课，可直接执行：

```bash
python3 docs/walking_math_lab.py
```

### 4.2 打印实际配置

```bash
uv run python scripts/walk_lesson.py config
```

至少检查：`cuda_available=true`、速度范围 `[0.08,0.15]`、`standing_fraction=0.1`、`num_envs=512`、`steps_per_env=24`、`control_frequency_hz=50`、`tracking_std=0.22`。`config` 会导入依赖和组装配置，不执行训练。

### 4.3 看零策略

```bash
uv run python scripts/walk_lesson.py play --agent zero --viewer viser
```

打开终端打印的 Viser 地址。零策略每次输出 14 个零，关节目标就是 HOME 附近。你应该能看到模型和地面、识别头颈和双腿；它可能站不稳，也不会因为有前进命令就主动走。此时还没有一个学会响应命令的网络。

### 4.4 做一次 10 轮短跑

```bash
uv run python scripts/walk_lesson.py train \
  --experiment-name xgoduck_walk_smoke \
  --env.scene.num-envs 64 \
  --agent.max-iterations 10 --agent.save-interval 5
```

检查终端出现 iteration、采样/学习统计，且 `logs/rsl_rl/xgoduck_walk_smoke/` 下产生运行子目录与 `.pt`。检查没有 NaN、CUDA OOM 或持续报错。首轮 Warp 编译可能较慢，不把编译时间当成稳定训练速度。

固定短跑模型并播放：

```bash
SMOKE_CHECKPOINT=$(uv run python -c 'from pathlib import Path; from mjlab_microduck.play_hook import find_latest_checkpoint; print(find_latest_checkpoint(Path("logs/rsl_rl/xgoduck_walk_smoke")).resolve())')
uv run python scripts/walk_lesson.py play \
  --checkpoint-file "$SMOKE_CHECKPOINT" --viewer viser
```

**检查题：** 短跑正常退出、但鸭子乱动，下一步该不该先重写奖励？ **答案：** 这 10 轮只用于排除运行故障。先完成配置和奖励课程，再做有足够预算的实验；不能据此判定奖励失败。

## 第 5 课：学会配置，而不是到处找一个同名参数

### 5.1 配置按什么顺序生效

```text
mjlab 通用 velocity 环境
  → microduck_velocity_env_cfg.py：项目公共奖励、观测与课程
  → tasks/__init__.py 的 _xgoduck_velocity_cfg：换成 XgoDuck 并覆盖参数
  → configure_xgoduck_physics：舵机、背隙、时间步和物理随机化
  → walk_lesson.py 的 make_lesson_env：只练前进与站立
  → 命令行覆盖：本次 num_envs、迭代数等
  → 训练期间 curriculum：按进度再调整指定项
```

后面的值可能覆盖前面的值。例如公共配置中脚底摩擦写 0.7–1.3，但 XgoDuck 物理配置最终写成 0.2–0.8。读到第一个值就停止，会配错实验。

课程脚本载入 `Mjlab-Velocity-Flat-XgoDuck`，把侧移与转向范围设为零，固定前进范围，保留 10% 站立；头颈 4 维和身体 6 维命令都置零，并移除它们的命令范围课程。维度仍然保留，头部也仍由策略控制。

### 5.2 第一轮实验只需要会改这些

| 参数 / 默认 | 含义 | 改动后你应该检查什么 |
| --- | --- | --- |
| `--speed-min 0.08`、`--speed-max 0.15` | 非站立前进命令范围，m/s | 实际配置范围；评估速度是否仍被覆盖 |
| `--standing-fraction 0.10` | 站立命令采样比例 | 零速表现；不是每个批次严格 10% |
| `--tracking-std 0.22` | 速度评分容忍尺度 | 站着是否也拿到高速度分，第 6 课手算 |
| `--experiment-name` | 日志与模型的实验目录 | 不同实验使用不同名字 |
| `--env.scene.num-envs 512` | 并行环境数 | 显存、每轮样本数；不改变网络输入维数 |
| `--agent.max-iterations 2000` | 本次训练迭代预算 | 不把它当 episode 数或仿真秒数 |
| `--agent.save-interval 100` | 保存模型的迭代间隔 | 是否有足够密集的候选供比较 |
| `--agent.seed 42` | 训练随机种子 | 对照实验先固定；结论再用多个种子复查 |

速度范围要求 `0 < speed_min <= speed_max`；纯零速度不由这个 CLI 参数表达，零速训练来自站立采样。评估脚本另外支持速度 0。

`config` 不是任意参数的完整导出器，它打印的是重点摘要。想看完整对象或查一个具体奖励，用下面的只读方法：

```bash
uv run python - <<'PY'
import sys
sys.path.insert(0, "scripts")
import mjlab_microduck.tasks
from walk_lesson import make_lesson_env
cfg = make_lesson_env(play=False, speed_min=0.08, speed_max=0.15,
                      standing_fraction=0.10, tracking_std=0.06)
print(cfg.rewards["air_time"])
print(cfg.events["foot_friction"])
print(cfg.curriculum)
print(cfg.terminations)
PY
```

### 5.3 怎样选择“改命令”还是“改动作接口”

要让现有技能适应不同速度，先改命令范围并训练；要改变评分宽松程度，改奖励参数；要表达已有 14 个关节之外的新控制量，才需要改动作接口并同步网络输出、观测、保存加载与部署。删掉观测中的头部命令会改变 61 维输入，原 checkpoint 通常就不能直接严格加载。

**检查题：** 在基础文件把 `air_time.weight` 改成 3，最终一定是 3 吗？ **答案：** 不一定。XgoDuck 层又设成 2.5。必须核对最终配置和运行时课程。

## 第 6 课：把“走得好”翻译成分数

奖励是训练时的引导，验收是训练后的考卷。两者应围绕同一目标，但不能只用奖励本身证明成功。先研究最容易产生捷径的一项：速度分。

### 速度分：从中文要求变成可计算函数

中文要求：“实际速度越接近目标越好，也不要上下乱蹦。”仿真提供实际身体速度，命令提供目标。先算平方误差，再用指数把原始速度分压到 0–1：

![速度误差、原始速度分与本步速度奖励](walking_tutorial_assets/equations/velocity_tracking.svg)

Eᵥ 是平方误差，fᵥ 是未加权的速度分，rᵥ 是本步速度奖励；sᵥ 对应 `tracking_std`，Δt 是控制周期。公式里的 cmd 是“目标”的上标，不是乘方。

逐个读：`cmd_vx` 是希望达到的前进速度，`vx` 是实际速度；本课侧移目标为零，上下速度目标也是零，所以最后一项是 v_z 的平方。平方是一个数乘自己，让正负误差都受罚。指数函数 exp(x) 表示 e 的 x 次方，其中 e≈2.718，和 error 的英文首字母没有关系。

`tracking_std` 是人设定的容忍尺度，单位 m/s。它不是网络探索噪声，也不是实时测出的速度标准差。数值越大，同样的误差越容易得分；乘权重 3 再乘控制周期 0.02，才是该项本步真正进入总奖励的数。

目标为 0.12 m/s，侧向、上下速度为零时：

| 实际前进速度 | 绝对误差 | 原始分，std=0.22 | 原始分，std=0.06 |
| --- | --- | --- | --- |
| 0.00 | 0.12 | 0.7427 | 0.0183 |
| 0.06 | 0.06 | 0.9283 | 0.3679 |
| 0.09 | 0.03 | 0.9816 | 0.7788 |
| 0.12 | 0.00 | 1.0000 | 1.0000 |
| 0.15 | 0.03 | 0.9816 | 0.7788 |

第一行值得停下来想：默认容忍尺度下，完全不走也拿到约 74% 的原始速度分；它再从直立、姿态和平滑中得分，就可能更愿意站着。收紧到 0.06 是一个有理由的实验，但更严也意味着离目标很远时几乎没有分数区分，不能无限收紧。

![不同 tracking_std 下速度误差与得分的关系](walking_tutorial_assets/tracking_reward.png)

自己算第二行，误差与容忍尺度都是 0.06 m/s：

![代入速度误差计算本步奖励](walking_tutorial_assets/equations/velocity_example.svg)

完全跟上目标时，这项每步最多贡献 0.06。

### 6.1 为什么一个目标需要多项评分

![加权评分按控制周期累加](walking_tutorial_assets/equations/reward_sum.svg)

K 是评分项数，i 是项下标，wᵢ 是权重，fᵢ(t) 是该项在第 t 步的原始值。

Σ 就是“全部加起来”。只奖速度可能学到蹦、滑、冲；只奖稳定可能学到不动。权重表示相对重视程度，但不同函数原始数值的尺度不同，不能只比较权重绝对值。

| 评分项 | 最终权重 | 原始计算在管什么 |
| --- | --- | --- |
| `track_linear_velocity` | +3 | 前向、侧向和上下速度平方误差的指数分 |
| `track_angular_velocity` | +3 | 目标 yaw 及不必要的 roll/pitch 角速度；yaw std=0.48，xy std=√0.5 rad/s |
| `upright` | +2 | 用重力投影判断躯干倾斜；std=√0.05 |
| `pose` | +0.975 | 腿部接近 HOME；站立更紧，走路放松；不含头颈 |
| `body_ang_vel` | −0.05 | 身体指定角速度的平方成本 |
| `angular_momentum` | −0.02 | 角动量平方成本，减少强烈旋转 |
| `dof_pos_limits` | −1 | 每个超出软限位的舵机关节计 1；软限位比例 0.9 |
| `action_rate_l2` | −0.1 → −1 | 相邻动作差的平方和；课程逐渐加重 |
| `air_time` | +2.5 | 当前腾空时长落入 0.125–0.30 s 严格开区间，每脚基础分 1，中点最多再加 0.5 |
| `foot_clearance` | −10 | 每脚离地高度距 0.02 m 的绝对误差，乘水平移动速度后求和 |
| `foot_swing_height` | −0.25 | 落地时评价一次摆动峰值相对 0.02 m 的偏差 |
| `foot_slip` | −0.1 | 接地脚的水平速度平方，减少滑动 |
| `self_collisions` | −1 | 自碰撞传感器发现的接触；受碰撞掩码覆盖范围限制 |
| `head_pose_tracking` | +2 | 四个头颈关节跟踪命令的指数分取平均，std=0.5 rad |
| `head_pose_bias` | 0 → +3 | 头颈误差的 1 s 滑动平均取负绝对值，减少长期偏头 |
| `hip_yaw_home` | −4 | 低速且几乎不转向时，左右髋 yaw 不要一直偏离 HOME |
| `body_pose_tracking` | 0 | 当前不计分；对应输入维度仍然保留 |

四项足部评分 `air_time`、`foot_clearance`、`foot_swing_height`、`foot_slip` 有运动命令门槛 0.01，本课零速站立时不靠这四项得分。`hip_yaw_home` 的线速度门槛为 0.03，转速绝对值门槛为 1e-6。

奖励符号要看函数和权重一起：多数惩罚是“非负成本×负权重”；`head_pose_bias` 的函数已经返回负值，所以它外面的正权重仍然是惩罚。

### 6.2 手算一次“抬脚”和“平滑”

一只脚已经腾空 0.2125 s，处于窗口正中点，原始分是 1.5。这一个控制步贡献 1.5×2.5×0.02=0.075。它是在腾空期间持续评分，不是等落地才发一次分；腾空太短或太久都不在窗口。这个窗口没有指定完整步态周期，更没有写死左右交替。

一个关节上步 action=0.10，本步=0.30，动作差平方是 0.04；后期权重 −1，对总奖励贡献 −1×0.04×0.02=−0.0008，其他关节也各自计算再求和。这里惩罚的是目标突变，不能把它直接解释成电池能耗。

头部长期偏差使用 EMA（指数滑动平均）：本课近似每步 新平均=0.98×旧平均+0.02×本次有符号误差。短时正负摇动会部分抵消，持续低头会累积出同方向偏差；最后才取绝对值。这与“先对每步取绝对值再平均”不同。

![腾空得分、动作平滑成本与 EMA 更新](walking_tutorial_assets/equations/air_and_smoothness.svg)

最后一行 eₜ 是本次有符号头部误差，ēₜ 是 EMA 记住的平均误差。

### 6.3 你自己设计奖励时按这个顺序

1. 写下能观察的成功标准：达到速度、不中断、脚离地且交替。
2. 给核心目标一个连续的评分：例如速度越接近越高。
3. 给必要约束加成本：滑动、抖动、关节越界。
4. 手算至少三种策略：站着、原地踏步、真正向前走。检查错误策略有没有容易拿高分的路径。
5. 一次只改一个因素，固定其他条件，用独立评估检验。

例如要试 2 cm 与 3 cm 抬脚目标，应同时对齐 `foot_clearance` 和 `foot_swing_height` 的目标高度；它们描述同一个高度要求。不能一项希望 2 cm，另一项希望 3 cm，再把冲突归咎于 PPO。

**检查题：** 为什么不用“走得快给 100，摔倒扣 1000”就结束？ **答案：** 速度目标是跟踪而非越快越好；惩罚尺度还会影响探索、Critic 预测和其他项的相对作用。先定义可衡量的要求与合理数值尺度，再做实验。

## 第 7 课：完成一次能复现的训练与验收

### 7.1 先检查完整实验配置，再训练

本轮实验把速度评分收紧到 0.06，其余目标沿用前文。1024 环境、5000 轮是预算方案，不承诺这个预算一定学会。先执行 config，核对输出后再执行 train：

```bash
uv run python scripts/walk_lesson.py config \
  --experiment-name xgoduck_walk_full --tracking-std 0.06 --early-stop \
  --env.scene.num-envs 1024 --agent.max-iterations 5000 \
  --agent.save-interval 250 --agent.seed 42

uv run python scripts/walk_lesson.py train \
  --experiment-name xgoduck_walk_full --tracking-std 0.06 --early-stop \
  --env.scene.num-envs 1024 --agent.max-iterations 5000 \
  --agent.save-interval 250 --agent.seed 42
```

检查配置：`tracking_std=0.06`、`num_envs=1024`、`steps_per_env=24`、`max_iterations=5000`、`save_interval=250`、控制 50 Hz、`early_stopping.enabled=true`。完整预算收集 `1024×24×5000=122,880,000` 条新经历；不含早停评估，也不是需要同样多秒现实时间。

产物在 `logs/rsl_rl/xgoduck_walk_full/<时间戳>_forward/`：模型 `.pt`、配置快照、日志，以及启用早停后的记录。checkpoint 编号从 0 起，`model_0.pt` 已经过第一轮更新；从头跑 5000 轮通常最终是 `model_4999.pt`。

### 7.2 训练过程中看什么

```bash
uv run tensorboard --logdir logs/rsl_rl/xgoduck_walk_full \
  --host 0.0.0.0 --port 6007
```

在浏览器访问训练机对应的 6007 端口。按“是否能活下来 → 是否实际前进 → 脚是否合理运动 → 精度是否改善”的顺序读指标。

| 证据 | 你想回答的问题 | 容易误读的地方 |
| --- | --- | --- |
| episode 长度、终止原因 | 是否还总在摔倒 | 长时间站着也能活很久 |
| 速度相关奖励、命令误差 | 是否更接近目标 | 奖励宽松时站立也有高分 |
| 腾空、摆动、滑动、姿态 | 靠什么方式移动 | 有抬脚不代表左右交替前进 |
| value loss、surrogate loss | 网络预测与更新有没有异常 | RL 的数据分布会变，loss 不必单调下降 |
| 探索 std、entropy、learning rate | 尝试和学习是否过早变弱或突然过猛 | entropy 越低并不总越好 |
| 固定 checkpoint 评估 | 是否真正达到动作需求 | 不能用不断变化的“最新模型”做公平比较 |

### 7.3 早停究竟按什么停止

早停是本项目包在 PPO 外的验证流程：到验证点先保存模型，暂停训练，用独立评估比较候选，再决定继续或停止。它不以总奖励不涨作为唯一依据。

| 选项 / 默认 | 作用 |
| --- | --- |
| `--early-stop-interval 500` | 约每 500 个迭代编号验证，预算末轮也验证 |
| `--early-stop-min-iterations 1500` | 到这个进度才累计可触发停止的平台期 |
| `--early-stop-patience 4` | 连续 4 次无显著改善才可提前停止 |
| `--early-stop-min-pass-improvement 0.03` | 最弱条件通过率提高 3 个百分点算明显改善 |
| `--early-stop-min-error-improvement 0.005` | 最弱通过率不降时，步行误差改善 0.005 m/s 也算 |
| `--early-stop-eval-envs 16`、`--early-stop-eval-seconds 20` | 每条件 16 次试验，每次 20 s |
| `--early-stop-eval-seeds 123 456 789` | 选模验证种子 |
| `--early-stop-eval-speeds 0 0.08 0.12 0.15` | 选模验证速度 |
| `--early-stop-eval-timeout 900` | 单轮评估子进程现实时间上限，单位 s |

必须已经有合格候选、达到最早停止进度、平台期达到 patience，才提前停。始终不合格就继续到预算结束，可能记录 `max_iterations_reached_not_qualified`。运行错误或评估超时不当作一次“没有进步”。“最好的一份”仍可能没过门槛。

记录位置：运行目录下 `early_stop/state.json` 有 `best` 和平台期状态；`best_checkpoint.json` 有最佳候选的 `checkpoint`、`qualified` 和验证协议。不要去找不存在的 `early_stopping.json`。

### 7.4 固定模型，运行保留测试

下面先定位一次运行目录。有最佳记录就选其中的模型，没有则固定最新 checkpoint。终端输出会告诉你选了什么；路径只解析一次。要复核某个旧实验，直接将 `CHECKPOINT` 设为那份模型的准确路径。

```bash
CHECKPOINT=$(uv run python - <<'PY'
import json
from pathlib import Path
from mjlab_microduck.play_hook import find_latest_checkpoint
latest = find_latest_checkpoint(Path("logs/rsl_rl/xgoduck_walk_full")).resolve()
record = latest.parent / "best_checkpoint.json"
if record.exists():
    best = json.loads(record.read_text())
    checkpoint = Path(best["checkpoint"]).resolve(strict=True)
else:
    checkpoint = latest
print(checkpoint)
PY
)
uv run python scripts/evaluate_walk.py \
  --checkpoint-file "$CHECKPOINT" --tracking-std 0.06 \
  --seeds 2026 2027 2028 --speeds 0 0.08 0.12 0.15 \
  --num-envs 32 --seconds 20 --output logs/walk_final_eval.json
```

123/456/789 已用于选模型，所以最终换 2026/2027/2028。这是同一仿真分布下的保留测试，不是现实世界验证。共 3×4×32=384 次试验，各条件依次运行。

每次试验前 2 s 不计速度统计；但这 2 s 内摔倒也会失败。评估把环境正常时限设到测试窗口之后，窗口内任何 reset 都判失败。`alive` 一旦变成 false，就不再把该实例重置后的表现拼回来。

MAE 是平均绝对误差：先逐时刻取实际速度与目标速度之差的绝对值，再平均。

![平均绝对误差及忽快忽慢的例子](walking_tutorial_assets/equations/velocity_mae.svg)

N 是参与统计的时刻数，vₖ 是第 k 个时刻的实际速度，vᶜᵐᵈ 是目标速度。目标 0.12，实际先 0.06 再 0.18，平均实际速度恰好 0.12，MAE 却是 0.06，不能靠忽快忽慢抵消。

有效摆动要求腾空至少 0.08 s，再出现落地；行走时双脚各至少 3 次、有效落地脚切换至少 4 次。站立没有这两个步态计数要求。每条件 32 次试验，至少 29 次通过才能达到 90%。

退出 0 表示全部条件合格；退出 2 表示评估完成但没过标准；其他运行报错要单独处理。JSON 保存 `checkpoint_sha256`、总结果 `passed`、各条件 `cases`、逐次结果 `trials`。即使总体均值不错，也要看最弱条件和失败试验。

### 7.5 看同一个模型，再决定下一轮

```bash
uv run python scripts/walk_lesson.py play \
  --experiment-name xgoduck_walk_full --tracking-std 0.06 \
  --checkpoint-file "$CHECKPOINT" --viewer viser
```

肉眼检查是否真正位移、拖脚、蹦跳、长期低头或明显晃动。播放和当前评估使用 play 环境，关闭了训练推扰；不等于所有物理随机化都关闭，也不等于专门通过了抗推测试。

| 结果 | 下一步 |
| --- | --- |
| 运行报错 | 先按第 16 课解决环境、形状或数值问题 |
| 能站但速度明显不足 | 核对命令实际值、速度奖励容忍度及姿态成本 |
| 速度达标但靠滑行或跳跃 | 看有效摆动、交替与滑动；改针对性的评分或验收 |
| 某一速度/种子失败 | 保留失败条件复现，不只展示成功视频 |
| 所有条件达标 | 保存配置、checkpoint/hash、评估 JSON 和视频，再测试更广条件 |

### 7.6 中断后怎样继续

```bash
uv run python scripts/walk_lesson.py train \
  --experiment-name xgoduck_walk_full --tracking-std 0.06 --early-stop \
  --resume-latest --env.scene.num-envs 1024 \
  --agent.max-iterations 1000 --agent.save-interval 250
```

`--resume-latest` 加载该实验最新模型；这里 1000 是继续训练的追加预算，不是“从第 1000 轮重新开始”，也不是“最多总共 1000 轮”。保持任务接口与主要配置一致。改变奖励后续训属于新的实验条件，应另作记录，不能当成无变化的断点续跑。

**本课交作业：** 记录 commit、完整命令、训练 seed、运行目录、选模依据、checkpoint/hash、每条件 pass rate 与失败原因。本教程没有替你填入未经执行的成绩。

## 第 8 课：1024 只鸭子，到底怎样一起学

### 8.1 每只鸭子有自己的状态，共用同一套网络

tensor 是按形状排列的一组数字。`[1024,61]` 可以看成 1024 行、每行 61 个数：一行属于一个环境。共享 Actor 一次读入整张表，输出 `[1024,14]`；每行输出仍送回该行对应的鸭子。

Actor 的 61 个输入按下面顺序拼接：

| 观测项 | 维数 | 网络获得的线索 |
| --- | --- | --- |
| `base_ang_vel` | 3 | 身体绕三个轴转得多快 |
| `projected_gravity` | 3 | 重力在身体坐标的方向，帮助判断倾斜 |
| `joint_pos` | 14 | 输出侧关节角相对 HOME 的偏差 |
| `joint_vel` | 14 | 输出侧关节转速 |
| `actions` | 14 | 上一次动作，帮助保持连续 |
| `command` | 3 | 目标前进、侧移、转向速度 |
| `head_command` | 4 | 头颈命令，本课为零 |
| `body_command` | 6 | 身体位置与姿态命令，本课为零 |
| 合计 | 61 | 每个环境一行 |

Actor 没有真实身体线速度、相机或地形图。环境知道真实速度用来打分，Critic 也能看到；Actor 只能从已有运动线索形成控制规律。对 Actor 来说信息是不完全的，这也是为什么延迟、噪声和实物差异会影响效果。

Critic 共 76 维：比 Actor 多真实线速度 3、双脚高度 2、腾空时间 2、接触状态 2、接触力 6，共 15。实际拼接顺序由 critic 配置决定，不应在代码里假定它只是把额外 15 维接在 Actor 尾部。

![多个环境共享网络，分别收集轨迹，先计算 GAE 再展平分批](walking_tutorial_assets/multi_env.png)

### 8.2 训练缓存长什么样

| 字段 | 一步 | 24 步缓存 | 用途 |
| --- | --- | --- | --- |
| Actor 观测 | `[1024,61]` | `[24,1024,61]` | 更新时重算同一状态的动作分布 |
| Critic 观测 | `[1024,76]` | `[24,1024,76]` | 预测价值 |
| 旧动作 | `[1024,14]` | `[24,1024,14]` | 保存实际尝试过的动作 |
| 奖励、done | `[1024]` | `[24,1024,1]` | 每条经历的评分和结束标记 |
| 旧价值、旧 log_prob | `[1024,1]` / `[1024]` | `[24,1024,1]` | 旧预期与旧动作对数密度 |
| return、advantage | 采完后算 | `[24,1024,1]` | 分别作为价值目标和策略评价 |

缓存还保存旧分布参数，用于 KL 比较。24×1024=24576 条新经历。4 个 mini-batch，每个 6144 条；5 个 epoch，共 20 次优化器更新。同一条经历在这一轮被重复使用 5 次，不能说采到了 5 倍新经历。

某环境摔倒，只重置那行身体、命令、历史与计时。其他环境继续，Actor 权重也不会重置。初次训练会随机化 episode 计时进度，错开第一次超时；这不代表已预先模拟了一段轨迹。

### 8.3 先算时间关系，才允许打乱

GAE 必须沿每个环境自己的时间线倒推。算好优势与 return 后，才把 `[24,1024,...]` 展平为 `[24576,...]`，对所有字段使用同一组随机索引抽小批。

小例子中 3 步×2 环境展平顺序是 `(t0,e0),(t0,e1),(t1,e0),(t1,e1),(t2,e0),(t2,e1)`。编号公式 index=t×num_envs+env_id。抽中 `(t1,e0)` 时，必须拿它自己的观测、动作、奖励推导出的优势和旧密度，不能各字段分别打乱。

本课是非循环 MLP，未来信息已压进每条样本的优势，因此之后可以打乱。RNN 需要保留序列，不能照搬。本版本每轮 rollout 的随机排列生成一次，5 个 epoch 重用这组排列。

**检查题：** 把 num_envs 从 512 改成 1024，Actor 第一层输入变成 122 吗？ **答案：** 仍是 61；改变的是批量行数，不是每只鸭子的观测内容。

## 第 9 课：神经网络是一套可调整的计算规则

### 9.1 从一个计算单元到多层网络

假设一个简化计算单元看见身体倾斜 `x1=0.2`、上一动作 `x2=0.1`，当前权重 `w1=0.5,w2=−0.3`、偏置 `b=0.01`：

![一个计算单元的加权求和](walking_tutorial_assets/equations/neuron_example.svg)

权重表示各输入怎样影响结果，偏置调整基础输出。把许多计算单元放在一起就是一层，用矩阵记作：

![一层网络的矩阵计算](walking_tutorial_assets/equations/network_layer.svg)

W 是连接系数表，不是机器人质量表。粗体 x、y、b 表示由多个数构成的向量。

Actor 是 `61 → 512 → 256 → 128 → 14`。第一层权重形状 `[512,61]`，批量输入 `[N,61]` 乘转置权重后得到 `[N,512]`，再加每个计算单元的偏置。三层隐藏层用 ELU：正数不变，负数变成 eˣ−1。分段写成：

![ELU 的正负输入分段规则](walking_tutorial_assets/equations/elu_activation.svg)

非线性使网络能表达“倾斜超过某种程度时换一种补偿方式”等复杂关系；纯线性层叠起来仍只是一个线性变换。

Critic 是 `76 → 512 → 256 → 128 → 1`，最后只给一个预计未来累计分数。它与 Actor 是两套独立网络，没有共享隐藏层。训练中 Critic 使用更多仿真信息，部署时只需要 Actor，这叫不对称 Actor–Critic。

### 9.2 为什么训练时动作带随机性

Actor 最后一层给出 14 个均值 μ，每个关节按高斯分布试动作：

![高斯动作采样](walking_tutorial_assets/equations/gaussian_action.svg)

μⱼ 是 Actor 给第 j 个关节的动作均值，σⱼ 是探索标准差；εⱼ 是从均值 0、标准差 1 的正态分布抽出的随机数，符号 ∼ 表示“服从这个分布”。

比如 μ=0.10、σ=0.20、ε=−0.5，本次 action=0。另一次 ε 不同就会尝试另一角度。σ 大，探索范围更宽；σ 小，尝试更集中。

`init_std=1.0` 是初始探索标准差。本版本 `std_type="scalar"` 实际保存每个动作维度一个可学习标准差，共 14 个，不是全机器人只用一个数；它们不依赖当前观测，但会随学习更新。播放/评估直接使用均值，不再添加这份探索噪声。

条件高斯分布在 14 个动作维度上独立，并不意味着 14 个关节毫无协调：它们的均值由同一份身体观测、同一个网络一起产生，训练奖励评价整只身体。

### 9.3 归一化与“旧数据”

观测量尺度很不一样，例如角度可能 0.1、接触力可能几十。运行均值/标准差把它们换到较近尺度：

![观测按历史统计量归一化](walking_tutorial_assets/equations/observation_normalization.svg)

波浪号 x̃ 表示处理后的输入；μ_run、σ_run 是该观测项的历史均值和标准差，不是动作探索的 μⱼ、σⱼ。

训练更新统计，推理冻结统计。checkpoint 与导出的策略需要保留这部分；丢掉统计等于给网络换了输入含义。归一化不会把关节顺序、单位或传感器方向错误自动修好。

采样时的旧动作、旧价值和旧 log_prob 会保存下来并断开梯度；在同一轮 PPO 更新里它们是固定参照。新网络不断变化，但不能反过来把“当时发生过什么”也一起改写。

### 9.4 反向传播为什么能修改动作规则

梯度表示“参数小改一点，损失会怎样变”。最简单例子：预测 y=w×x，损失是预测与目标之差的平方，x=2、w=0.5、目标=2。预测 1、损失 1，梯度 2×(1−2)×2=−4；用学习率 0.1 的普通梯度下降，w_new=0.5−0.1×(−4)=0.9，预测变 1.8，损失变 0.04。

![简单网络的损失、梯度与更新](walking_tutorial_assets/equations/gradient_example.svg)

y* 是目标值，η 是学习率，∂L/∂w 表示损失对权重 w 的梯度。

真实网络用链式法则：输出对后一层的变化、后一层对前一层的变化逐层相乘，把损失影响传到所有权重。PyTorch 自动计算这些导数。本课用 Adam 而非上述朴素更新，下一课之后再解释。

对 Actor 而言没有老师直接给“正确关节角”；PPO 用优势和动作密度构造损失，让自动求导知道哪些尝试应更常见。梯度不需要穿过 MuJoCo 碰撞求解器；环境已经用奖励提供评价。

**检查题：** Critic 输出 1.3，是否意味着左脚抬高 1.3 cm？ **答案：** 不是。它的单位是本任务奖励体系下的预期累计分数，与关节动作不是同一种量。

## 第 10 课：奖励怎样变成“这一步值得学”

### 10.1 奖励 r、价值 V、回报 R、优势 A

| 名字 | 人话 | 谁给出 |
| --- | --- | --- |
| 即时奖励 r | 做完这一步，现在得几分 | 环境的奖励函数 |
| 价值 V | 从这儿继续，预计以后累计多少分 | Critic 的预测 |
| 回报目标 R | 用已见奖励和末端估值构造的学习目标 | GAE/回报计算 |
| 优势 A | 这次尝试相对原来的预期好多少 | 回报目标减旧价值 |

想象一次抬脚当时身体略晃、分数下降，但后面成功迈出一步。只看当前分会压制抬脚，所以需要未来反馈。

折扣收益写作：

![未来奖励的折扣累加](walking_tutorial_assets/equations/discounted_return.svg)

Gₜ 是从第 t 步向后看的折扣收益，k 表示往后数多少步。γ=0.99，让越远的分权重越小；它控制时间上的看重程度，不是成功概率。50 Hz 下约 100 步是 2 s，0.99¹⁰⁰≈0.366；这只是衰减尺度，不是硬切掉 2 s 以后的奖励。

### 10.2 TD 误差：先修正“一步后的预期”

![一步 TD 误差](walking_tutorial_assets/equations/td_error.svg)

下标 t 是当前控制步，t+1 是下一步；dₜ 对应 `done[t]`，未结束为 0、结束为 1。Vₜ 是当前旧价值预测，Vₜ₊₁ 是下一状态的旧估值；末端使用采样窗口结束后的估值。

读作：“刚得到的分，加上下一步还可能得到的分，减去我原来以为能得到的分。”δ 是 delta 的希腊字母，表示这个预测差。

本步奖励 0.1，旧 V=1.0，下一步 V=1.1，则 δ=0.1+0.99×1.1−1.0=0.189，比原来预期好。摔倒终止时没有这段轨迹的未来，done=1，把下一步项乘成零。

### 10.3 GAE：把之后几步的预测误差也算回来

![GAE 优势递推与价值学习目标](walking_tutorial_assets/equations/gae_recursion.svg)

Aₜ 是优势，Rₜ 是价值学习目标；λ 控制后续 TD 误差传回来的程度。这里的大写 Rₜ 与即时奖励的小写 rₜ 是不同量。

从最后一步往前算，采样窗口之后的优势尾项初始化为零。γ=0.99，λ=0.95，所以传播系数为 0.9405。GAE 是 Generalized Advantage Estimation，广义优势估计。

λ=0 时只看这一步 TD，较依赖 Critic；λ 接近 1 时使用更多后续反馈，通常更容易受轨迹随机性影响。这里的折中叫偏差与方差折中：过分相信不准的估值会偏，过分依赖单次长轨迹会抖。

### 10.4 一组完整数字：2 个环境，各走 3 步

这些奖励是教学数字，不是当前任务的一段实测；其中 −1 是人为例子，不代表代码有固定“摔倒扣 1”。

| 时间 | env 0：r / V / done | env 1：r / V / done | 发生什么 |
| --- | --- | --- | --- |
| t0 | 0.10 / 1.00 / 0 | 0.20 / 2.00 / 0 | 两只都还在尝试 |
| t1 | 0.10 / 1.10 / 0 | −1.00 / 2.10 / 1 | env 1 摔倒 |
| t2 | 0.10 / 1.20 / 0 | 0.05 / 0.30 / 0 | env 1 已重置，是新的一次尝试 |
| 窗口结束后的估值 | 1.30 | 0.40 | 给未结束轨迹估计后续价值 |

先沿 env 0 倒推：

![环境 0 的三步倒推计算](walking_tutorial_assets/equations/gae_environment_zero.svg)

再沿 env 1：

t1 结束标记为 1，下一步价值和优势都断开：

![环境 1 在失败处阻断新 episode](walking_tutorial_assets/equations/gae_environment_one.svg)

env 1 新 episode 的 0.146 没有传回摔倒前；摔倒造成的坏结果却传回了 t0。这就是“看未来”和“不要串 episode”同时成立。

| 环境 | 三步优势 A | 三步价值学习目标 R=A+V |
| --- | --- | --- |
| env 0 | 0.531223，0.363874，0.187000 | 1.531223，1.463874，1.387000 |
| env 1 | −2.636550，−3.100000，0.146000 | −0.636550，−1.000000，0.446000 |

R 是给 Critic 学的固定目标，不是新的即时奖励；A 是给 Actor 判断相对好坏的量。此例 env 0 的好结果和 env 1 的坏结果不会先平均成同一个评价。

### 10.5 优势标准化与超时处理

本配置在整批 rollout 上做优势标准化：

![整批优势的标准化](walking_tutorial_assets/equations/advantage_normalization.svg)

Ā 是整批优势均值，s_A 是整批优势的样本标准差；帽子 Â 表示标准化结果。这里 i 是展平后的样本下标。使用样本标准差，不是先对每个环境单独标准化。上面六个数均值约 −0.751409、标准差 1.651944，展平后的标准化优势为：

![六条样本按展平顺序得到的标准化优势](walking_tutorial_assets/equations/normalized_advantages.svg)

标准化让更新尺度更稳定。正负号此时反映相对整批中心的位置，不能把标准化后负值都说成绝对失败；return 不跟着这样标准化。

还要区分三种结束：真正失败（摔倒/NaN），正常时间截断（试验时间到了），rollout 窗口结束（只是该收一批数据去学习）。最后一种没有 reset，直接用窗口末端 Critic 值补未来。

本版本对 `time_outs` 的具体处理是先给奖励加 γ×该步已保存的旧 V，再在 GAE 中按 done 截断。例：r=0.1、旧 V=1.2，修正奖励为 1.288，终止步优势为 0.088。它没有另取 terminal observation 算 V；不要把教科书上另一种超时实现当成这里的实际代码。

**动手：** 把练习脚本 env 1 的 t1 done 改为 0，观察 t2 的新轨迹怎样错误传回 t1；然后改回。 **答案：** t1 不再等于 −3.1，错误地接入重置后的状态价值和优势，这正是 done 掩码要避免的事。

## 第 11 课：PPO 怎样让好的尝试更常出现

### 11.1 为什么计算动作的“密度”

连续动作精确落在一个数上的概率为零，因此高斯分布使用概率密度。比较的是“同一个旧动作附近，新策略比旧策略更愿意尝试多少”。密度可大于 1，没有矛盾。

一维高斯对数密度为：

![高斯对数密度与 PPO 新旧密度比](walking_tutorial_assets/equations/gaussian_log_probability.svg)

π 表示策略的动作密度，oₜ 是旧观测，aₜ 是实际执行的旧动作；竖线表示“在这份观测条件下”。ρₜ 对应代码里的 `ratio`；用 ρ 避免把它与即时奖励 rₜ 混淆。log 是自然对数。

14 维联合密度是各维相乘，对数密度则是各维相加。用 log 避免连乘小数下溢。更新时把旧观测交给新 Actor，但算 log_prob 的动作仍然是缓存里的旧动作，不是重新抽一个动作来冒充原来那次尝试。

例如旧动作 a=0.2，旧 μ=0、σ=0.2，新 μ=0.1、σ仍=0.2。旧 logp≈0.190499，新 logp≈0.565499，ratio=e⁰·³⁷⁵≈1.454991。新策略在这个旧动作附近的密度提高约 45.5%。这个例子只变一个关节，其他维度完全不变时，联合比值仍是它。

### 11.2 先不裁剪：让优势告诉我们方向

如果 A>0，增大旧动作的密度通常有利；如果 A<0，减小它通常有利。因此最朴素的目标是最大化 ρ×A。但同一批数据连续学 5 遍，可能把旧动作概率推得太猛，所以 PPO 在这个目标上限制额外收益。

![PPO 裁剪目标与策略损失](walking_tutorial_assets/equations/ppo_clipped_objective.svg)

Jₜ 是单条样本的目标，B 是当前小批样本数，L_actor 是要最小化的策略损失；ε 对应 `clip_param`。本课实际使用标准化优势 Â，后面的 ±1 表格单独用 A 观察正负方向。

clip 表示小于 0.8 用 0.8、大于 1.2 用 1.2、中间不变。min 取两个目标里更保守的一个；训练程序最小化 loss，所以前面加负号。源码用 max(−ρ×A,−ρ_clip×A)，与这式子完全等价。

### 11.3 正优势和负优势必须分别算

| A | ratio | 未裁剪 ratio×A | 裁剪后乘 A | min 后目标 | 含义 |
| --- | --- | --- | --- | --- | --- |
| +1 | 0.7 | 0.7 | 0.8 | 0.7 | 好动作被减得太多，仍鼓励恢复 |
| +1 | 1.0 | 1.0 | 1.0 | 1.0 | 新旧相同 |
| +1 | 1.3 | 1.3 | 1.2 | 1.2 | 好动作已经增多，继续增加不再额外奖励 |
| −1 | 0.7 | −0.7 | −0.8 | −0.8 | 坏动作已经减少，继续减少不再额外奖励 |
| −1 | 1.0 | −1.0 | −1.0 | −1.0 | 新旧相同 |
| −1 | 1.3 | −1.3 | −1.2 | −1.3 | 坏动作反而增多，仍要纠正 |

最后一行是最常见的误解：不是所有超出范围的 ratio 都停止梯度。PPO 只在“沿有利方向推得太远”时停止这条样本继续提供额外收益；不利方向仍要受罚。而且共享网络的其他样本、熵项仍可能继续改变这个动作的密度，裁剪不是硬保证 ratio 永远在范围内。

### 11.4 把前面同一条经历串起来

env 0、t0 的旧价值是 1，GAE 算 A=0.531223，标准化后 A≈0.776438。若该样本的新旧密度比是前面算出的 1.454991，则它属于“好动作增幅超过 20%”：目标为 1.2×0.776438≈0.931726，对应策略损失约 −0.931726。

这个样本的 Critic 学习目标仍是 1.531223。策略和价值的学习目标不同，但都来自同一份已采集经历。

**检查题：** PPO clip=0.2，会把 `a[2]=0.5` 改成 0.2 吗？ **答案：** 不会。它裁剪的是损失里的新旧密度比，和执行器的动作角度限位是两回事。

## 第 12 课：一轮学习还涉及哪些算法

### 12.1 Critic 为什么也需要 loss

Critic 要把预测 V_new 拉近固定目标 R，最基本的是预测值与目标值之差的平方。本课启用价值裁剪：

![Critic 价值裁剪与均方损失](walking_tutorial_assets/equations/clipped_value_loss.svg)

new、old、clip 分别表示当前预测、采样时保存的旧预测、限制变化量后的预测。Rₜ 始终是本轮固定的学习目标。

沿用 env0,t0：V_old=1、R≈1.531223。如果 V_new=1.4，普通误差平方约 0.0172；V_clip=1.2，误差平方约 0.1097，取较大值 0.1097。目的也是避免用这批旧目标把价值预测一下拉得过猛。这里 0.2 是价值变化量，不是百分比。

### 12.2 熵：给继续探索一点动力

熵表示动作分布的分散程度。单维高斯熵为：

![高斯熵衡量分布的分散程度](walking_tutorial_assets/equations/gaussian_entropy.svg)

Hⱼ 是第 j 个动作维度的熵，H 是 14 维总熵。σ 变小，熵降低；越早失去探索，越可能困在“站着也还行”的局部解。

![策略、价值和熵组成总损失](walking_tutorial_assets/equations/total_loss.svg)

最小化总损失时，负熵项鼓励保留一定分散。探索太强又会让动作粗暴，所以系数不是越大越好。连续分布的微分熵也可能为负，不要把它误读成负概率。

### 12.3 Adam、梯度裁剪和学习率各管一层

| 算法 | 解决的问题 | 本项目实现 |
| --- | --- | --- |
| 反向传播 | 计算每个参数对损失的影响 | `loss.backward()` |
| 梯度范数裁剪 | 一批异常梯度不要造成过大更新 | Actor、Critic 各自裁剪，最大范数均为 1.0 |
| Adam | 根据梯度的历史方向与大小调整每个参数步幅 | 一个 optimizer 同时持有 Actor 与 Critic 参数 |
| KL 自适应学习率 | 整体策略改得太快就减速，太慢则可加速 | 初始学习率 0.001，目标 KL 0.01 |

Adam 可按下面四步理解。g 是本次梯度，m 记方向的滑动平均，v 记梯度平方的滑动平均：

![Adam 的历史统计、偏差校正与参数更新](walking_tutorial_assets/equations/adam_update.svg)

θ 是待更新参数，η 对应 `learning_rate`；这里的 ε_Adam 是防止除零的小常数，对应 Adam 的 `eps`，与 PPO 的裁剪 ε 无关。所有平方、除法和平方根按各参数位置计算。

默认 Adam 常数是 β1=0.9、β2=0.999、eps=1e-8，k 是更新次数。前两步把近期方向与幅度记下来；偏差校正修正初始零历史；最后按各参数的历史幅度调节步长。同一个优化器不表示两个网络共享隐藏层。

### 12.4 KL 在比较什么

KL 比较同一批状态下旧分布与新分布差得多远。对单维高斯，旧 μ0/σ0、新 μ1/σ1：

![旧高斯分布到新高斯分布的 KL](walking_tutorial_assets/equations/gaussian_kl.svg)

下标 0 表示旧分布，1 表示新分布；D_KL 是 KL 散度，双竖线表示比较方向，不是除法。

14 维求和，再对样本平均。相同分布时为零。前面的均值从 0 变 0.1、σ=0.2 的单维例子，KL=0.125，已经大于这里目标尺度。

本版本若平均 KL>0.02，学习率除以 1.5，最低 1e-5；若 0<KL<0.005，乘 1.5，最高 1e-2；否则保持。它修改优化器学习率，不是直接终止整个 epoch。

### 12.5 完整迭代，用人话再走一遍

1. 暂不求梯度，用当前 Actor 在所有环境采 24 步，保存旧观测、动作、价值、log_prob 和反馈。
2. 对每环境倒推 GAE，算固定 return 和优势，再标准化优势。
3. 展平数据、分 4 小批，连续过 5 遍。
4. 每小批用新网络重算同一旧动作的密度与价值，算策略、价值、熵损失。
5. 按 KL 调学习率，清旧梯度、反向传播、裁剪梯度、Adam 更新。
6. 清空这一轮 rollout 缓存，用更新后的策略采下一批新经历。

这是 on-policy 的含义：反复收集当前策略附近的新经历，没有一个长期无限复用的旧经验回放池。当前未启用对称数据增强、RND 内在奖励或 RNN；读库代码时看到那些分支，不代表本课在使用。

**本课作业：** 运行数学脚本，对照每行输出；先自己填第 11 课的六格裁剪表，再核对。能完成这一步，才算理解 PPO 裁剪的方向，而不是只记住“限制更新”。

## 第 13 课：沿着源码，走完一个控制步和一次更新

先按调用顺序阅读，再查辅助函数。不要从几千行的 `mdp.py` 第一行一路往下读；其中包含其他任务，不全属于行走。

### 13.1 文件各自负责什么

下表“仓库内”路径都相对项目根目录；“依赖包”在安装环境的 site-packages 中。行号随版本变化，用函数名定位更稳妥。

| 路径 / 函数 | 负责什么 | 阅读时回答的问题 |
| --- | --- | --- |
| `scripts/walk_lesson.py`：`main`、`make_lesson_env` | 解析课程参数、覆盖基础任务、注册任务、转给 train/play | 本课到底练哪些命令？ |
| `src/mjlab_microduck/tasks/__init__.py`：`_xgoduck_velocity_cfg` | 组装 XgoDuck 最终任务并注册 | 机器人、奖励和延迟被覆盖成什么？ |
| `tasks/microduck_velocity_env_cfg.py` | 公共观测、奖励、事件、课程、RL 配置 | 每个项为什么存在？ |
| `tasks/xgoduck_physics.py`、`tasks/backlash.py` | 物理周期、物理随机化、背隙模型 | 仿真如何接近真实硬件？ |
| `robot/xgoduck_constants.py` | HOME、XML、碰撞与 HLS1910 配置 | 14 个动作在控制什么身体？ |
| `tasks/xgoduck_walk_rewards.py`、`tasks/mdp.py` | 自定义奖励、观测、命令与课程实现 | 参数怎样变成每环境一个值？ |
| 依赖包 `mjlab/scripts/train.py` | 建环境、wrapper、runner，启动训练 | 谁组织这次运行？ |
| 依赖包 `mjlab/envs/manager_based_rl_env.py`：`step` | 物理步、终止、奖励、reset、观测 | 先评分还是先 reset？ |
| 依赖包 `rsl_rl/runners/on_policy_runner.py`：`learn` | 收 rollout、算 returns、调用 update | 24 步怎样衔接 20 次参数更新？ |
| 依赖包 `rsl_rl/algorithms/ppo.py` | `act`、`process_env_step`、`compute_returns`、`update` | PPO 的每个数学量在哪里？ |
| 依赖包 `rsl_rl/storage/rollout_storage.py` | 轨迹缓存、展平、mini-batch | 哪个字段保存旧数据？ |
| `src/mjlab_microduck/early_stopping.py`、`scripts/evaluate_walk.py` | 选模与量化验收 | 训练结束与动作合格怎样区分？ |

`tasks/`、`robot/` 的短路径均位于 `src/mjlab_microduck/` 下。安装好依赖后，可用以下命令找到依赖源码位置：

```bash
uv run python - <<'PY'
import inspect
from rsl_rl.algorithms.ppo import PPO
from mjlab.envs import ManagerBasedRlEnv
print(inspect.getfile(PPO))
print(inspect.getfile(ManagerBasedRlEnv))
PY
```

### 13.2 入口怎样启动训练

`walk_lesson.main` 先用 argparse 取走课程自定义参数，剩余参数交给 mjlab 的 Tyro CLI。它注册 `Mjlab-Walk-Lesson-XgoDuck`，所以这个名字只在运行课程脚本的进程中存在，不能假定在另一个普通 `train` 进程里已经注册。

train 创建 `ManagerBasedRlEnv`，用 `RslRlVecEnvWrapper` 适配 RSL-RL，再创建 runner。wrapper 把 actor/critic 观测组织成 TensorDict（带名字的张量集合），合并 terminated/truncated 为 dones，并保留 `time_outs`。

PPO 创建一套 Actor、一套 Critic 和 rollout storage。环境数只决定缓存和批量行数，不是循环创建 1024 个模型。optimizer 收集两套网络的可学习参数，不包含机器人状态、模型质量或奖励配置。

### 13.3 一次 `env.step(actions)` 的真实顺序

```text
1. process_action：保存原始 action，换成关节目标
2. 重复 4 次：apply_action → 写仿真 → sim.step → 更新 scene/sensor
3. episode 计数与全局控制步计数加 1
4. termination_manager：算失败和超时标记
5. reward_manager：按尚未 reset 的状态评分，乘控制 dt
6. 只 reset 结束的 env，写回仿真
7. sim.forward：刷新位置、姿态等派生量
8. 更新命令，执行 step/interval 事件，再采传感器和观测
9. 返回观测、奖励、结束标记与附加信息
```

关键一：returned observation 对已结束环境可能是重置后的状态，而 reward/done 属于刚结束的那一步。因此不能看到返回了一份正常站立观测，就以为上一段没有摔倒。

关键二：本版本为减少重复 forward，在奖励和终止计算之后才统一刷新派生量。所以评分使用的位置、速度等派生量可能比积分后的 qpos/qvel 滞后一个物理步，即 5 ms。读代码应保留这个细节，不能写成所有量都严格在同一新时刻。

关键三：命令可能在这次评分之后重采样。刚完成的动作按照之前命令评分，下一份观测携带更新后的命令；不要用新命令反推刚才那一步的跟踪误差。

### 13.4 一次 PPO 采样与更新的代码骨架

下面是便于阅读的伪代码，不是另一套可替换训练器：

```python
for iteration in range(budget):
    with inference_mode():
        for step in range(24):
            actions = algorithm.act(obs)  # 同时保存旧 V、旧 logp 等
            obs, rewards, dones, extras = env.step(actions)
            algorithm.process_env_step(obs, rewards, dones, extras)
        algorithm.compute_returns(obs)  # 按时间倒推 GAE
    losses = algorithm.update()         # 5 epochs × 4 mini-batches
```

`process_env_step` 更新观测归一化统计、处理 timeout 补偿，把反馈与之前保存的动作关联后写入 storage。`compute_returns` 在 PPO 文件中，不在 storage 文件里。`update` 使用旧数据重算新分布；在 `zero_grad → backward → clip_grad_norm → optimizer.step` 之后清空 rollout，进入下一轮。

### 13.5 项目还有哪些会改变实际行为的补丁

导入 `tasks/mdp.py` 会给库函数装数值保护：奖励计算后清理 NaN，PPO 原始 `compute_returns` 完成后清理 advantages/returns 中的 NaN/Inf。源码注释把后一项说成“标准化前”，但实际调用顺序是先执行原方法，再清理，应以代码为准。

还有被动关节元数据过滤，以及背隙观测/执行器适配。critic 的足部传感器观测有非有限值保护，`nan_state` 会结束异常环境。这些是工程防护，不是 PPO 推导的一部分，也不意味着物理异常本身已经解决；反复出现异常仍要检查接触、状态和动作来源。

**代码阅读练习：** 从 `a[2]` 开始标出经过的函数，再从 `reward_buf[0]` 标出怎样到达 Actor loss。 **答案路线：** act → step/process_action → apply_action/舵机 → 物理 → reward → process_env_step/storage → compute_returns → update/new logp → surrogate loss → backward/Adam。

## 第 14 课：为什么物理、随机化与课程也属于训练设计

### 14.1 先分清运动学和动力学

运动学问“关节转到这些角度，脚在哪里”；动力学问“有重力、惯性、摩擦和接触，要施加怎样的力才会那样运动”。HOME 和连杆长度属于身体几何与姿态关系；电机力矩、质量、惯量、摩擦、碰撞则决定它能否真做出来。

抬左脚的直觉步骤是：重心向右支撑区域移动 → 左脚卸载 → 髋膝踝协同让左脚离地向前 → 左脚落地承重 → 右脚进入摆动。这是帮助你观察的说明，当前策略没有一个显式状态机逐项执行这些阶段。

重力投影让网络感知倾斜；关节角和转速提供肢体状态；接触与高度信息帮助 Critic 和奖励评价结果。四元数是仿真描述三维姿态的四个数，不等于四个欧拉角；观察者不用手动拼四元数喂给 Actor，本课输入的是处理后的角速度和重力方向。

### 14.2 BAM 怎样把目标变成力矩

BAM 是 Better Actuator Models，舵机动力学模型。模型参数来自 HLS1910 的 `robot/xgoduck/params/1910_m6.json`。它把控制与电机物理拆开，不能把它简化为“网络输出多少力矩就直接施加多少”。

| 层 | 输入到输出 | 关键意义 |
| --- | --- | --- |
| 动作/校准 | HOME 偏移 → 编码器校准后的目标 | 保持训练和实物角度定义一致 |
| 延迟 | 新目标 → 缓冲中的延迟目标 | 行走为 5–30 ms，不假设瞬时通信 |
| 固件控制 | 目标角、实测角、转速 → 控制量 | 使用 BAM `compute_control`，含固件约束 |
| 电机 | 控制量、供电、转速 → motor torque | 转得越快，反电动势通常越限制可用力矩 |
| 摩擦预算 | 速度与负载 → frictionloss/damping | 静摩擦、低速摩擦和黏性阻力不同 |
| MuJoCo | 电机力矩、摩擦、重力、接触 → 状态变化 | 求解约束并积分，产生下一物理步 |

电机的直觉关系是：

![电压、反电动势、电流和力矩的近似关系](walking_tutorial_assets/equations/motor_intuition.svg)

I 是电流，U 是施加电压，E_back 是反电动势，R_motor 是电阻，τ 是力矩，K_t 是力矩常数。实际常数与限流、占空比处理由 BAM 内部实现，不要拿这两条直觉式替换真实控制器。这里 `kp_fw=5` 是固件模型参数，不能直接当成 N·m/rad 的普通仿真刚度。

供电采样 7.4–8.0 V，负载压降增益 0–0.2，最低 7.0 V。指令目标速度限制设得很高，使有效速度主要由电压和反电动势决定；不是把真实关节设成能跑 100 rad/s。

摩擦的三种直觉：库仑摩擦是运动方向反向的基本阻力；黏性摩擦随速度增大；Stribeck 描述从静止到低速时摩擦的变化。此 BAM 分支把摩擦预算写给 MuJoCo 求解器，返回的是电机力矩，不能再手动减一次完整摩擦，否则重复计入。

背隙还影响反馈位置：`BacklashEncoderBamActuator.get_command` 把输出侧角度（主关节角+背隙角）送入位置控制；BAM 计算反电动势和摩擦时的速度仍使用电机侧速度。Actor 看到的输出侧关节速度与这条电机物理速度链路不是同一个定义。

脚底接触不是“脚碰到地面就固定不动”。法向约束阻止穿透，摩擦限制切向滑动；摩擦不足或推力过大时脚仍会滑。碰撞掩码决定哪些几何会发生接触；Walk 模型为行走筛选过碰撞结构，不适合直接当作翻滚或起身任务的全接触身体模型。

### 14.3 Domain randomization：不要只会一台完美的虚拟鸭子

随机化的目的，是训练同一策略处理参数误差。它不会保证跨越所有真实差异。过宽的范围也可能把训练问题变成几乎无法完成的动作任务。

| 项目 | 本课最终范围 / 行为 | 模拟的差异 |
| --- | --- | --- |
| 脚底摩擦 | 0.2–0.8 | 地面与脚垫不同 |
| 舵机摩擦系数缩放 | 0.9–1.3 | 齿轮、温度与个体差异 |
| 躯干质量和惯量 | 一起约 0.95–1.05 倍，startup 每环境固定 | 物理一致的重量变化 |
| 转子等效惯量 armature | 0.9–1.1 倍 | 加减速阻力差异 |
| 躯干 CoM | 初始 ±3 mm，课程扩大到 ±15 mm | 电池、装配造成的重心偏差 |
| 头部 CoM | 初始 ±3 mm，课程扩大到 ±10 mm | 头部质量分布误差 |
| 编码器偏差 | 每关节 ±0.015 rad | 校准误差；Actor 带偏，Critic 看真值 |
| IMU 安装误差 | 随机轴、最大 6° | 传感器坐标与身体坐标不完全一致 |
| Actor 观测噪声 | 角速度 ±0.06，重力 ±0.03，角度 ±0.01，关节速度 ±0.25 | 传感器读数不完美，各项保持自身单位 |
| 观测延迟 | IMU 项 0–1 控制步；关节速度固定 1 控制步 | 测量/滤波延迟，20 ms 一步 |
| 训练推扰 | 每 2–5 s，x/y 速度扰动范围 ±0.3 m/s | 外界干扰；play 中移除 |

KP/KD 随机化、额外关节 damping 随机化和初始倾斜随机化当前开关关闭。不要因文件里有它们的范围常量，就说训练实际启用了它们。reset 随机化通常从基准参数重新采样，不应每次在上次偏移上继续累加。

### 14.4 Curriculum：先学基础，再逐渐加要求

这里的 curriculum 是配置随训练进度变化，不是另一个会自动设计奖励的 AI。

| 保留的课程 | 大致迭代进度 | 生效值 |
| --- | --- | --- |
| 动作平滑权重 | 0 / 500 / 750 / 1000 / 1250 / 1500 | −0.1 / −0.2 / −0.4 / −0.6 / −0.8 / −1 |
| 头部长期偏差权重 | 0 / 600 / 1000 / 1500 | 0 / 1 / 2 / 3 |
| 躯干重心范围 | 0 / 500 / 1000 / 1500 | ±3 / 5 / 10 / 15 mm |
| 头部重心范围 | 0 / 500 / 1000 | ±3 / 5 / 10 mm |

底层阈值写的是全局控制步，表中的迭代按每轮 24 步换算；若修改 rollout 长度，就不能继续照表按 iteration 理解。课程在 reset 时计算，权重阶段检查使用 `common_step_counter > threshold`，不是精确在某个 iteration 开头立即切换。修改的是 live manager 配置，只打印初始 `env.cfg` 不一定看到训练后的当前值。

本课移除了 standing、head_pose_range、body_pose_range 等课程：站立比例保持指定值，头身命令保持零。动作平滑、CoM 和头部偏差课程仍保留，所以“只练前进”不等于“没有任何课程或随机化”。

**检查题：** 模型恰好在约 1500 轮表现变差，可以只怪 PPO 学坏了吗？ **答案：** 先核对那一阶段平滑、CoM、头部偏差要求是否改变；分数口径和任务难度可能一起变了，再用固定条件评估判断。

## 第 15 课：自己设计另一个动作

先用同一张设计表迁移，不从改网络层数开始。以下包含一个直接可跑的速度实验和一个完整的站立转头教学示例；它们都不是已训练成功的模型。

### 15.1 作业 A：比较宽松与严格的速度评分

问题假设：“std=0.22 下站立得分过高；std=0.06 是否改善真实前进？”两组命令除了实验名和 std，其他保持一致。先不启用早停，让预算一致：

```bash
uv run python scripts/walk_lesson.py train \
  --experiment-name xgoduck_walk_std022 --tracking-std 0.22 \
  --env.scene.num-envs 512 --agent.max-iterations 2000 \
  --agent.save-interval 250 --agent.seed 42

uv run python scripts/walk_lesson.py train \
  --experiment-name xgoduck_walk_std006 --tracking-std 0.06 \
  --env.scene.num-envs 512 --agent.max-iterations 2000 \
  --agent.save-interval 250 --agent.seed 42
```

用第 7 课方法固定各自相同进度 checkpoint，按相同速度、seed、32 环境、20 s 验收，分别保存 JSON。比较每条件通过率、速度 MAE、步态和存活，不直接比较两组总奖励：因为你已经改变了奖励口径。

| 实验记录项 | A 组 | B 组 |
| --- | --- | --- |
| 唯一训练变量 | std=0.22 | std=0.06 |
| 其他条件 | seed=42、512 env、2000 轮 | 与 A 相同 |
| 固定 checkpoint/hash | 运行后填实际值 | 运行后填实际值 |
| 最弱条件通过率 / 步行 MAE | 从 JSON 填 | 从 JSON 填 |
| 结论 | 是否支持假设，具体在哪些条件 | 不能只凭某一段视频判断 |

单次 seed 的结果是初步证据。要得出较稳的结论，再用不同训练 seeds 重复；保留测试 seeds 与训练 seeds、选模 seeds 是不同角色。不要同时改 std、速度范围、学习率和摩擦，否则变好也不知道原因。

### 15.2 作业 B：站着按命令左右转头

目标定义为“躯干保持站立，头 yaw 跟踪 HOME±20°，每 4 s 换一个目标，20% 命令回到 HOME”。这里是跟踪随机目标，不是固定频率的左右摇头动画。

| 设计部分 | 本例决定 | 理由 |
| --- | --- | --- |
| 速度命令 | 三维全零，站立比例 1 | 不同时要求前进 |
| 头颈命令 | `[0,0,yaw,0]`，yaw 在 ±0.349066 rad | 第三维是 head_yaw；不是动作数组下标 2 |
| 动作与观测 | 保留 61 输入、14 动作 | 现有接口已经能表达；腿可参与平衡 |
| 奖励 | 复用 head_pose_tracking、直立、站立、平滑 | 已有头部目标跟踪，不需先写新 PPO |
| 初始状态 | HOME 站立 | 先学站立转头，不混入起身 |
| 命令课程 | 移除头部范围课程后固定 ±20° | 避免训练中被覆盖成 ±80° 等更大范围 |
| 验收 | 命令切换后 1 s 稳定段，头 yaw MAE≤5°，同时站稳 | 这是新动作的建议标准，需专门检查 |

注意两种下标：`head_command[2]` 表示四维头颈命令中的 yaw；`action[7]` 才对应 14 维动作中的 head_yaw。命令说“希望头在这里”，action 是策略每步为达到目标给出的关节偏移。

完整示例已放在 `docs/head_turn_lesson.py`，核心配置如下。读完再看完整文件中的注册和 train/play 转发；不需要修改原行走脚本。

```python
cfg = make_lesson_env(play=play, speed_min=0.08, speed_max=0.15,
                      standing_fraction=0.1, tracking_std=0.06)
cfg.commands["twist"].ranges.lin_vel_x = (0.0, 0.0)
cfg.commands["twist"].rel_standing_envs = 1.0
cap = math.radians(20)
cfg.commands["head_pose"].ranges = (
    (0.0, 0.0), (0.0, 0.0), (-cap, cap), (0.0, 0.0)
)
cfg.commands["head_pose"].zero_command_prob = 0.2
cfg.commands["head_pose"].resampling_time_range = (4.0, 4.0)
```

`make_lesson_env` 的函数本身接受配置组合；CLI 的正速度限制在 `main` 中。这个例子先复用它，再把最终 twist 改零，不是给 `walk_lesson.py --speed-min 0` 绕开校验。

运行方法：

```bash
uv run python docs/head_turn_lesson.py config
uv run python docs/head_turn_lesson.py train \
  --gpu-ids '[0]' --env.scene.num-envs 64 \
  --agent.max-iterations 10 --agent.save-interval 5
# 短跑正常后，再用同一示例默认 512 env / 2000 轮开始正式实验。
uv run python docs/head_turn_lesson.py train --gpu-ids '[0]'

HEAD_CHECKPOINT=$(uv run python -c 'from pathlib import Path; from mjlab_microduck.play_hook import find_latest_checkpoint; print(find_latest_checkpoint(Path("logs/rsl_rl/xgoduck_head_turn_lesson")).resolve())')
uv run python docs/head_turn_lesson.py play \
  --checkpoint-file "$HEAD_CHECKPOINT" --device cuda:0 --viewer viser
```

`config` 应显示 twist_x 为 `[0,0]`、standing_fraction=1、头部第三维约 ±0.349066、零命令概率 0.2。播放时可见随机目标切换后的转头响应。示例只做过语法与接口静态核对，未执行 GPU 训练。

### 15.3 新动作的验收也必须一起设计

原来的 `evaluate_walk.py` 只懂站立/行走，没有头部跟踪指标，且会重建前进行走课程配置。直接拿它检查转头模型，会把头部命令置零，不能证明转头成功。

新增评估时，可复用它的固定 checkpoint、alive 掩码、逐条件报告结构，但环境要来自本例 `make_env(play=True)`，并采集以下量：

![输出侧头部角度与跟踪误差](walking_tutorial_assets/equations/head_yaw_error.svg)

这里 q 都指 head_yaw 对应角度，c_yaw 对应当前 `head_command[2]`；竖线表示绝对值。

每次命令切换前先记录旧目标，下一控制步再用对应新目标统计；剔除每次切换后 1 s 的过渡段。建议测试固定 −20°、0°、+20° 保持，再测试序列 `0→+20→−20→0`；保持时检测静差，切换时检测响应时间和过冲。任意 reset 都失败，站立速度沿用第 1 课标准；头部误差必须单独过线。

这一步是课程的扩展编程作业，不把“示例能播放”写成已经量化验收。你需要交出每条件头部 MAE、站立指标、存活率和失败原因，才能声称这个新动作学会了。

### 15.4 如果想精确设计一段关节动作

**浏览器编辑入口：**现在可以用 Python + Viser 编辑14个关节的角度和关键帧，选择线性、三次或五次插值，切换姿态预览与物理回放，并保存、下载或导入 JSON。默认仍为五次平滑、每段0.5秒的转头示例。

```bash
.viewer-venv/bin/python -m pip install -r scripts/requirements-motion-editor.txt
.viewer-venv/bin/python scripts/motion_editor.py
```

打开终端打印的网址（默认 `http://127.0.0.1:8080`），先编辑关键帧，再预览、物理回放，最后保存。此入口使用普通 Python，无需 `mjpython`、CUDA 或桌面窗口。姿态预览不测试平衡，物理回放使用 XML 位置执行器；均不代表 BAM 或真机验收。详细操作与远程访问见 [动作编辑器说明](motion_editor.md)。

如果希望直接用脚本回放，可运行完整示例 [cubic_motion_play.py](cubic_motion_play.py)。它加载 STAND，把全部14个舵机目标初始化为站立角，再用五次平滑插值回放头部 `0° → +20° → 0° → −20° → 0°`；每段默认0.5秒，完整序列2秒，其余关节保持 STAND 目标。每段两端的目标速度和加速度均为零。这是普通 MuJoCo 位置执行器回放，不运行 PPO，也没有接入训练环境的 BAM 模型。

![五次平滑的角度进度](walking_tutorial_assets/equations/quintic_smoothing.svg)

在 Mac 的独立查看环境中执行（被动查看器必须使用 `mjpython`）：

```bash
.viewer-venv/bin/mjpython docs/cubic_motion_play.py
# 每段改为2秒，并循环播放；空格暂停/继续，R从STAND重播。
.viewer-venv/bin/mjpython docs/cubic_motion_play.py --seconds-per-transition 2 --loop
# 不开窗口的CPU验证，在Linux无桌面环境也可以使用已安装MuJoCo的Python。
.viewer-venv/bin/python docs/cubic_motion_play.py --headless
```

修改脚本中的 `times` 指定各帧时间，修改 `poses` 指定各关节的绝对目标角（rad）。`interpolate` 计算中间目标，写入 `data.ctrl` 后由物理系统执行；不直接改 `qpos` 让关节瞬移。默认只播放一次，然后保持末帧目标；`--loop` 会重复序列。该默认示例已做3秒CPU物理回放和插值端点检查，不能据此证明其他动作或真机也能稳定完成。

可以先在仿真中规定关键帧：时间 t、14 个目标角 q_ref。两帧之间做插值；线性插值 q=(1−u)q₀+u q₁，u 从 0 变到 1，表示时间推进比例。插值公式与平滑时间比例为：

![关键帧插值与平滑时间比例](walking_tutorial_assets/equations/keyframe_interpolation.svg)

q₀、q₁ 是相邻关键帧角度，u 是两帧之间已过去的时间比例。若希望两端速度更平滑，可用 u_smooth 替换原来的 u，但仍要检查角速度、加速度、限位和接触。

要让 RL 跟踪这段轨迹，还需让观测知道“当前处于哪一阶段/参考目标是什么”，增加关节或关键部位跟踪奖励，明确失败与重置方式，并为不同相位构造训练样本。相位就是一段周期动作已经走到哪儿；同样的身体姿态处在抬脚前和落地前，目标动作可能不同。

需要倒地、翻滚、起身时，还要选择对应全接触模型、初始姿态和终止条件。当前行走的倾斜失败条件会在大幅翻转时提前终止，脚底主导的碰撞模型也不适合靠躯干支撑；这些是任务定义变化，不是多训练几千轮就能补上的。

## 第 16 课：遇到问题，按证据定位

| 现象 | 先看哪份证据 | 优先行动 |
| --- | --- | --- |
| CUDA 不可用 | Torch 版本、CUDA 版本、device_count | 修训练环境；Mac 的 CPU 数学练习正常不代表 CUDA 仿真可跑 |
| CUDA OOM | 报错位置、num_envs、是否训练与评估并行 | 先减 num_envs；区分采样显存和学习批量显存 |
| 首轮特别慢 | Warp 编译输出、后续轮耗时 | 等首轮编译完成后再评价速度 |
| 一开始就摔/穿地 | 零策略、HOME、根部高度、脚底和碰撞 | 先核对身体与物理，不先改网络深度 |
| 站着不走 | 最终命令、速度原始分、姿态与平滑成本 | 用第 6 课手算竞争；只改一个评分因素 |
| 原地踏步 | 实际速度、摆动计数、air_time 分 | 明确速度目标，不能继续只加抬脚奖励 |
| 移动但滑脚/蹦跳 | 触地、脚速度、交替次数 | 针对滑动与步态评分，同时复查摩擦是否合理 |
| 长期低头 | 头命令、输出侧角度、EMA 偏差、课程进度 | 区分瞬时摇动和持续偏差，避免一味收紧瞬时头部 std |
| 某课程阶段突然变差 | common_step_counter、live 权重、CoM 范围 | 固定验收条件区分能力退化与任务变难 |
| 训练分数涨，验收差 | 固定模型 hash、逐条件 JSON、训练/评估配置 | 查评分捷径、选模与评估分布差异 |
| 加载维度不匹配 | 观测顺序与 61/76/14、网络层、任务名称 | 加载正确任务；别靠忽略不匹配硬接模型 |
| loss/动作出现 NaN | 第一个非有限状态/传感器/奖励、接触与动作 | 从异常来源排查；有清理补丁也不能当成正常训练 |
| resume 后进度不如预期 | 加载的路径、iteration、追加预算 | 核对是否误选最新而非最佳，预算是否理解错 |

### 16.1 学会读一次失败，而不是盲调十个参数

假设评估显示 0.08 条件通过、0.15 条件频繁摔倒。先固定这个 checkpoint、speed=0.15、失败 seed；确认命令真实生效，再看摔倒前身体倾斜、足部摆动、关节目标与饱和。若高速度根本无法持续达到而舵机持续受限，应查动作和动力学能力；若足部得分高但实际速度低，应查目标竞争；若加载了错误模型，则先修复实验记录。每个分支都要有对应证据。

### 16.2 从仿真走向部署还差什么

可以把合格 Actor 导出成 ONNX。沿用第 7 课固定的 checkpoint：

```bash
uv run python scripts/export.py Mjlab-Velocity-Flat-XgoDuck \
  --checkpoint-file "$CHECKPOINT" --num-envs 1 \
  --onnx-file logs/xgoduck_walk_actor.onnx
```

这里使用基础任务，是因为它与行走课程的 Actor 接口同为 61 输入/14 输出；课程注册名不会自动存在于导出进程。导出包含 Actor 观测归一化；需要核对导出元数据、关节顺序、HOME、角度单位和 action scale。改变过输入/输出接口的自定义模型不能照搬这一命令。

实物控制还要按 50 Hz 构造同顺序观测，提供正确的重力方向和角速度，保留上一步动作，填入命令，用 HOME/校准把输出转成目标角，并匹配电机、延迟、限位与异常停止行为。当前 `scripts/infer_policy.py` 仍有 MicroDuck 默认假设，不能仅换一个 ONNX 文件名就视为完成 XgoDuck 真机接入。

先在同一批观测上比对训练框架与 ONNX 输出，再做独立仿真回放，最后才做受控实物验证。仿真验收通过只是这里的第一份成绩，不是实物通过证明。

### 16.3 最后的闭卷检查与答案

| 你需要独立回答 | 答案要点 |
| --- | --- |
| 为什么不能用 command 直接设置关节？ | 目标速度不是关节角；Actor 结合身体状态持续控制 |
| 为什么 action=0 不等于关节角=0？ | 动作是 HOME 偏移，发送时还涉及编码器校准 |
| 为什么头命令零了还会动？ | 目标在 HOME；关节未锁死，策略仍控制并受负载/背隙影响 |
| 为什么 critic 可以看更多？ | 它只在训练时提供估值，部署 Actor 不依赖那些额外量 |
| 为什么要保存旧 log_prob？ | 用同一旧动作比较新旧分布，形成 PPO ratio |
| 为什么 done 能避免 episode 串线？ | 把下一步价值和递推优势都乘零；timeout 另有补偿 |
| 为什么 GAE 先算再打乱？ | 先把未来信息压进每条样本；打乱后已无完整时间关系 |
| 为什么 PPO 负优势 ratio=1.3 不裁成最终 −1.2？ | min 取更差的 −1.3，仍惩罚坏动作变多 |
| 为什么总奖励变高不等于走得更好？ | 可能钻评分捷径或课程改变分值，需固定模型的独立指标 |
| 为什么增加环境数不是增加模型数？ | 多行经历共享一套 Actor/Critic，网络维度不变 |
| 为什么不能只说“最佳模型通过了”？ | 最佳是相对排序；合格看绝对标准、逐条件结果与 hash |
| 设计一个新动作至少同步哪些东西？ | 命令、可见信息、动作接口、奖励、初态/终止、训练分布、验收 |

## 源码与继续学习

课程覆盖当前行走链路使用的算法与工程机制：高斯策略、MLP/ELU、归一化、折扣回报、TD、GAE、PPO 策略/价值裁剪、熵、Adam、梯度裁剪、KL 学习率、批量采样、课程、随机化、BAM 与接触仿真。MuJoCo 的通用求解器源码、其他任务和真机固件不属于本课逐函数走读范围；要扩展技能时按第 15 课补齐对应任务设计。

| 阅读目标 | 入口 |
| --- | --- |
| 仓库固定版本 | [XgoDuck 448ddee](https://github.com/zsysuper/xgoduck_rl/tree/448ddee86ad198915f30c162cc35c6a2331e5a79) |
| 配置/训练入口 | [walk_lesson.py](https://github.com/zsysuper/xgoduck_rl/blob/448ddee86ad198915f30c162cc35c6a2331e5a79/scripts/walk_lesson.py) |
| 评估实现 | [evaluate_walk.py](https://github.com/zsysuper/xgoduck_rl/blob/448ddee86ad198915f30c162cc35c6a2331e5a79/scripts/evaluate_walk.py) |
| XgoDuck 覆盖与注册 | [tasks/__init__.py](https://github.com/zsysuper/xgoduck_rl/blob/448ddee86ad198915f30c162cc35c6a2331e5a79/src/mjlab_microduck/tasks/__init__.py) |
| 奖励与课程配置 | [microduck_velocity_env_cfg.py](https://github.com/zsysuper/xgoduck_rl/blob/448ddee86ad198915f30c162cc35c6a2331e5a79/src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py) |
| 原论文：PPO | [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) |
| 原论文：GAE | [High-Dimensional Continuous Control Using GAE](https://arxiv.org/abs/1506.02438) |
| 强化学习系统教材 | [Sutton & Barto, Reinforcement Learning](http://incompleteideas.net/book/the-book-2nd.html) |

论文适合在完成手算后阅读，用来理解方法适用条件与局限。遇到抽象符号时，先把它换回本课的一只鸭子、一个控制步、一条缓存经历，再回到公式。

### 配套文件

本地可直接打开 [数学练习 walking_math_lab.py](walking_math_lab.py) 和 [站立转头示例 head_turn_lesson.py](head_turn_lesson.py)。飞书文末附同名文件；下载后分别放入仓库 `docs/`，按正文命令运行。数学练习只依赖标准库，转头示例需要本项目环境。
