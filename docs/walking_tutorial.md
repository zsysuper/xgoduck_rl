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

**本节的61/76维对应普通行走任务。**独立快速跑步任务重新组织了任务信息与Critic额外观测，当前使用67/79维；逐项对比见[跑步教程第6.2节](../artifacts/xgoduck_fast_run_delivery/README.md#observation-dimensions)。不能混用两类任务的模型输入。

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

下面按上表顺序收录 15 个文件的完整源码。只新增以“# 【解读】”开头的中文注释，原有代码、英文注释和版权声明都保留；没有用省略号删去函数。

读法：先看每个文件的一句话用途和“先看这里”，再顺着中文注释读代码。代码按原文件行号连续分段；长函数跨段时接着往下看，各段合起来才是完整文件。

常用词：cfg=配置清单；env=仿真环境；obs=机器人看到的数据；action=网络输出的控制；reward=评分；done=这局结束；rollout=一轮采到的经历；checkpoint=保存的模型。

调用顺序：walk_lesson → 任务注册与公共配置 → train → runner.learn → PPO.act → env.step → 缓存 → compute_returns → PPO.update → 验收与选模。

这是一份教学源码快照：仓库文件取自本次编辑时的工作区；依赖文件取自 uv.lock 锁定的 mjlab 1.3.0 和 rsl-rl-lib 5.0.1 发布包，已核对包 SHA-256。日后源码改变时，以当时运行环境为准。

#### 13.1.1 walk_lesson.py：课程入口：把通用行走任务变成本课练习

输入命令行参数，输出课程环境和训练配置，再交给 train 或 play。

路径：scripts/walk_lesson.py；原文件 215 行；原源码 SHA-256：30098cc9a2f8f678de790cf9d06815bd0ea1bfa6fae5db378b405d4fc728aee2。

先看这里：

1. make_lesson_env 只允许前进，侧移和转向设为 0；头部、身体姿态命令也设为 0。

2. main 先处理本课参数，再把剩余参数交给训练库；config 只打印配置，train 训练，play 回放。

3. 默认训练 512 个环境、2,000 轮；命令行可以覆盖。--early-stop 才启用提前停止。

scripts/walk_lesson.py｜原文件第 1–120 行（含新增中文注释）

````python
"""A small, independent forward-walking lesson using the existing XgoDuck task.

Run from the repository root with `uv run python scripts/walk_lesson.py`.
Lesson options are parsed here; remaining options go to mjlab's train/play CLI.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import sys


TASK = "Mjlab-Walk-Lesson-XgoDuck"
BASE_TASK = "Mjlab-Velocity-Flat-XgoDuck"
EXPERIMENT = "xgoduck_walk_lesson"


# 【解读】复制基础任务，把速度范围和站立比例改成本课要求；返回配置，尚未开始训练。
def make_lesson_env(*, play: bool, speed_min: float, speed_max: float,
                    standing_fraction: float, tracking_std: float = 0.22):
    from mjlab.tasks.registry import load_env_cfg

    # 【解读】先取完整基础任务；后面的赋值覆盖同名设置。
    cfg = load_env_cfg(BASE_TASK, play=play)
    cfg.rewards["track_linear_velocity"].params["std"] = tracking_std
    command = cfg.commands["twist"]
    command.ranges.lin_vel_x = (speed_min, speed_max)
    # 【解读】左右移动目标固定为零，先专心学前进。
    command.ranges.lin_vel_y = (0.0, 0.0)
    # 【解读】转向角速度目标固定为零。
    command.ranges.ang_vel_z = (0.0, 0.0)
    command.independent_command_fraction = 0.0
    command.rel_standing_envs = 0.0 if play else standing_fraction
    command.rel_forward_envs = 0.0
    command.rel_turn_in_place_envs = 0.0
    command.rel_backward_envs = 0.0
    command.rel_heading_envs = 0.0
    command.rel_world_envs = 0.0
    command.heading_command = False
    command.ranges.heading = None
    if play:
        from mjlab_microduck.tasks.mdp import (
            VelocityCommandCommandOnly, VelocityCommandCommandOnlyCfg,
        )

        class LessonVelocityCommand(VelocityCommandCommandOnly):
            # 【解读】在回放界面显示本课速度范围；这里侧移和转向固定为零。
            def create_gui(self, name, server, get_env_idx, on_change=None,
                           request_action=None):
                # The upstream joystick requires a positive range on all three
                # axes. This lesson has fixed-zero lateral and yaw commands.
                with server.gui.add_folder("目标速度"):
                    server.gui.add_markdown(
                        f"向前：**{speed_min:.2f}–{speed_max:.2f} m/s**\n\n"
                        "侧移：**0 m/s**　转速：**0 rad/s**"
                    )

        @dataclass(kw_only=True)
        class LessonVelocityCommandCfg(VelocityCommandCommandOnlyCfg):
            # 【解读】根据这份配置创建实际执行的对象。
            def build(self, env):
                return LessonVelocityCommand(self, env)

        cfg.commands["twist"] = LessonVelocityCommandCfg(**vars(command))
    for name, dimension in (("head_pose", 4), ("body_pose", 6)):
        cfg.commands[name].ranges = ((0.0, 0.0),) * dimension
        cfg.commands[name].zero_command_prob = 1.0
        cfg.curriculum.pop(f"{name}_range", None)
    cfg.curriculum.pop("standing_envs", None)
    # 【解读】回放用 1 只虚拟鸭子，默认训练用 512 只并行收集经历。
    cfg.scene.num_envs = 1 if play else 512
    return cfg


# 【解读】解析命令行，检查参数，再执行配置查看、训练或回放。
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Configure, train, or play the XgoDuck forward-walking lesson.",
        add_help=False,
    )
    parser.add_argument("mode", choices=("config", "train", "play"))
    parser.add_argument("--speed-min", type=float, default=0.08)
    parser.add_argument("--speed-max", type=float, default=0.15)
    parser.add_argument("--standing-fraction", type=float, default=0.10)
    parser.add_argument("--tracking-std", type=float, default=0.22)
    parser.add_argument("--experiment-name", default=EXPERIMENT)
    parser.add_argument("--resume-latest", action="store_true")
    parser.add_argument("--early-stop", action="store_true")
    parser.add_argument("--early-stop-interval", type=int, default=500)
    parser.add_argument("--early-stop-min-iterations", type=int, default=1500)
    parser.add_argument("--early-stop-patience", type=int, default=4)
    parser.add_argument("--early-stop-min-pass-improvement", type=float, default=0.03)
    parser.add_argument("--early-stop-min-error-improvement", type=float, default=0.005)
    parser.add_argument("--early-stop-eval-envs", type=int, default=16)
    parser.add_argument("--early-stop-eval-seconds", type=float, default=20.0)
    parser.add_argument("--early-stop-eval-seeds", type=int, nargs="+", default=[123, 456, 789])
    parser.add_argument("--early-stop-eval-speeds", type=float, nargs="+", default=[0.0, 0.08, 0.12, 0.15])
    parser.add_argument("--early-stop-eval-timeout", type=float, default=900.0)
    # 【解读】取走本课参数；remaining 留给 mjlab 的命令行解析。
    args, remaining = parser.parse_known_args()
    if not (math.isfinite(args.speed_min) and math.isfinite(args.speed_max)
            and 0 < args.speed_min <= args.speed_max):
        parser.error("Require 0 < speed-min <= speed-max.")
    if not 0 <= args.standing_fraction < 1:
        parser.error("Require 0 <= standing-fraction < 1.")
    if args.resume_latest and args.mode != "train":
        parser.error("--resume-latest is only valid for train.")
    if not math.isfinite(args.tracking_std) or args.tracking_std <= 0:
        parser.error("Require a finite tracking-std > 0.")
    if args.experiment_name in ("", ".", "..") or Path(args.experiment_name).name != args.experiment_name:
        parser.error("experiment-name must be a single directory name.")
    early_config = None
    if args.early_stop:
        if args.mode == "play":
            parser.error("--early-stop is a training option; use train or config.")
        from mjlab_microduck.early_stopping import EarlyStoppingConfig

        try:
            early_config = EarlyStoppingConfig(
                interval=args.early_stop_interval, min_iterations=args.early_stop_min_iterations,
                patience=args.early_stop_patience, min_pass_improvement=args.early_stop_min_pass_improvement,
                min_error_improvement=args.early_stop_min_error_improvement,
                eval_envs=args.early_stop_eval_envs, eval_seconds=args.early_stop_eval_seconds,
                seeds=tuple(args.early_stop_eval_seeds), speeds=tuple(args.early_stop_eval_speeds),
                tracking_std=args.tracking_std, timeout=args.early_stop_eval_timeout,
````

scripts/walk_lesson.py｜原文件第 121–215 行（含新增中文注释）

````python
            )
        except ValueError as error:
            parser.error(str(error))

    import torch
    import mjlab_microduck.tasks  # Register the project's base tasks first.
    from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task
    from mjlab_microduck.tasks import MicroduckOnPolicyRunner

    options = dict(speed_min=args.speed_min, speed_max=args.speed_max,
                   standing_fraction=args.standing_fraction, tracking_std=args.tracking_std)
    log_root = Path("logs/rsl_rl") / args.experiment_name
    train_env = make_lesson_env(play=False, **options)
    play_env = make_lesson_env(play=True, **options)
    agent = replace(load_rl_cfg(BASE_TASK),
                    experiment_name=args.experiment_name, run_name="forward",
                    seed=42, max_iterations=2000, save_interval=100)
    runner_class = MicroduckOnPolicyRunner
    if early_config is not None:
        from mjlab_microduck.early_stopping import make_early_stopping_runner

        runner_class = make_early_stopping_runner(
            MicroduckOnPolicyRunner, early_config, Path(__file__).with_name("evaluate_walk.py")
        )
    register_mjlab_task(task_id=TASK, env_cfg=train_env, play_env_cfg=play_env,
                        rl_cfg=agent, runner_cls=runner_class)
    if args.mode == "config":
        if remaining:
            import mjlab
            import tyro
            from mjlab.scripts.train import TrainConfig

            parsed = tyro.cli(TrainConfig, args=remaining,
                              default=TrainConfig.from_task(TASK), config=mjlab.TYRO_FLAGS)
            train_env, agent = parsed.env, parsed.agent
        print(json.dumps({
            "task": TASK, "python": sys.executable, "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "speed_range_m_s": train_env.commands["twist"].ranges.lin_vel_x,
            "standing_fraction": args.standing_fraction,
            "tracking_std": train_env.rewards["track_linear_velocity"].params["std"],
            "physics_dt_s": train_env.sim.mujoco.timestep,
            "decimation": train_env.decimation,
            "control_frequency_hz": 1 / (train_env.sim.mujoco.timestep * train_env.decimation),
            "episode_length_s": train_env.episode_length_s,
            "action_scale": train_env.actions["joint_pos"].scale,
            "actor_observation_terms": list(train_env.observations["actor"].terms),
            "critic_observation_terms": list(train_env.observations["critic"].terms),
            "num_envs": train_env.scene.num_envs,
            "steps_per_env": agent.num_steps_per_env,
            "max_iterations": agent.max_iterations,
            "save_interval": agent.save_interval,
            "log_root": str(Path("logs/rsl_rl") / agent.experiment_name),
            "early_stopping": {"enabled": True, **early_config.to_dict()} if early_config else {"enabled": False},
            "reward_weights": {name: term.weight for name, term in train_env.rewards.items()
                               if term is not None},
        }, indent=2, ensure_ascii=False))
        return

    if not any(flag in remaining for flag in ("-h", "--help")):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Fix the GPU environment before running.")
        print(f"[LESSON] GPU: {torch.cuda.get_device_name(0)}; "
              f"forward speed: {args.speed_min}–{args.speed_max} m/s; "
              f"tracking std: {args.tracking_std}; experiment: {args.experiment_name}", flush=True)
    # 【解读】把调用改成 train/play 能识别的参数格式。
    sys.argv = [args.mode, TASK, *remaining]
    if args.mode == "train":
        if not any(a == "--gpu-ids" or a.startswith("--gpu-ids=") for a in remaining):
            sys.argv += ["--gpu-ids", "[0]"]
        if args.resume_latest and not any(a in ("-h", "--help") for a in remaining):
            from mjlab_microduck.play_hook import find_latest_checkpoint
            checkpoint = find_latest_checkpoint(log_root)
            sys.argv += ["--agent.resume", "True", "--agent.load-run", checkpoint.parent.name,
                         "--agent.load-checkpoint", checkpoint.name]
            print(f"[LESSON] Resume: {checkpoint}", flush=True)
        from mjlab.scripts.train import main as train_main
        train_main()
    else:
        if not any(a == "--device" or a.startswith("--device=") for a in remaining):
            sys.argv += ["--device", "cuda:0"]
        if not any(a == "--checkpoint-file" or a.startswith("--checkpoint-file=")
                   or a == "--wandb-run-path" or a.startswith("--wandb-run-path=")
                   or a in ("-h", "--help") for a in remaining) and not any(
                       a in ("zero", "random") for a in remaining):
            from mjlab_microduck.play_hook import find_latest_checkpoint
            checkpoint = find_latest_checkpoint(log_root)
            sys.argv += ["--checkpoint-file", str(checkpoint.resolve())]
            print(f"[LESSON] Checkpoint: {checkpoint}", flush=True)
        from mjlab.scripts.play import main as play_main
        play_main()


if __name__ == "__main__":
    main()
````


#### 13.1.2 __init__.py：任务注册：把机器人、奖励和配置装起来

把任务名称与环境、PPO 配置、runner 绑定，方便入口按名字找到任务。

路径：src/mjlab_microduck/tasks/__init__.py；原文件 801 行；原源码 SHA-256：5f36c809caced2441d6f900dc7ead6d3bf791f6c27b85db1b1e2337670c9f1c3。

先看这里：

1. 优先看 _xgoduck_velocity_cfg：先拿公共模板，再换成 XgoDuck 身体，调整奖励和随机化。

2. 文件前后还注册 MicroDuck、起身、坐站、滑行等任务；完整保留，读行走时可以先跳过。

3. 最终行走延迟在函数末尾设为 1–6 个物理步，即 5–30 ms；会覆盖机器人文件的 0–6 步默认值。

src/mjlab_microduck/tasks/__init__.py｜原文件第 1–120 行（含新增中文注释）

````python
from mjlab_microduck.train_hook import maybe_submit_to_hf_jobs

# `train <task> ... --hf-jobs` submits to HF Jobs and exits here, before any
# of the cfg imports below: this module is what mjlab's plugin loader pulls
# in, and it is the only train path no install order can take from us (see
# train_hook.py). A no-op without the flag.
maybe_submit_to_hf_jobs()

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner


class MicroduckOnPolicyRunner(VelocityOnPolicyRunner):
    # 【解读】创建对象并准备配置、状态或缓存；self 表示这个对象本身。
    def __init__(self, env, train_cfg: dict, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        # resolve_symmetry_config injects _env into train_cfg["algorithm"]["symmetry_cfg"]
        # in-place, sharing the same dict object with self.alg.symmetry.  Replace the
        # train_cfg reference with a copy that omits _env so dump_yaml can serialize the
        # config (MjSpec is not picklable), without touching the PPO's internal reference.
        alg = train_cfg.get("algorithm", {})
        sym = alg.get("symmetry_cfg") if isinstance(alg, dict) else None
        if isinstance(sym, dict) and "_env" in sym:
            alg["symmetry_cfg"] = {k: v for k, v in sym.items() if k != "_env"}


from .microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
    MicroduckRlCfg,
)
from .microduck_standup_env_cfg import (
    make_microduck_standup_env_cfg,
    MicroduckStandUpRlCfg,
)
from .microduck_velstand_env_cfg import (
    make_microduck_velstand_env_cfg,
    MicroduckVelStandRlCfg,
)
from .microduck_ground_pick_env_cfg import (
    DESCENT_END as _GP_DESCENT_END,
    HOLD_END as _GP_HOLD_END,
    RISE_END as _GP_RISE_END,
    make_microduck_ground_pick_env_cfg,
    MicroduckGroundPickRlCfg,
)
from .microduck_ball_kick_env_cfg import (
    make_microduck_ball_kick_env_cfg,
    MicroduckBallKickRlCfg,
)
from .microduck_sitstand_env_cfg import (
    make_microduck_sitstand_env_cfg,
    MicroduckSitStandRlCfg,
)
from .microduck_velocity_rollers_env_cfg import (
    make_microduck_velocity_rollers_env_cfg,
    MicroduckRollersRlCfg,
)
from .microduck_velocity_swizzle_env_cfg import (
    make_microduck_velocity_swizzle_env_cfg,
    MicroduckSwizzleRlCfg,
)
from .microduck_roller_crouch_env_cfg import (
    make_microduck_roller_crouch_env_cfg,
    MicroduckRollerCrouchRlCfg,
)
from .microduck_roller_slope_env_cfg import (
    make_microduck_roller_slope_env_cfg,
    MicroduckRollerSlopeRlCfg,
)
from .microduck_roller_standup_env_cfg import (
    make_microduck_roller_standup_env_cfg,
    MicroduckRollerStandUpRlCfg,
)
from .microduck_spin_env_cfg import (
    make_microduck_spin_env_cfg,
    MicroduckSpinRlCfg,
)
from .microduck_roulade_env_cfg import (
    make_microduck_roulade_env_cfg,
    MicroduckRouladeRlCfg,
)
from .backlash import make_backlash_variant

# Standard velocity task
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-MicroDuck",
    env_cfg=make_microduck_velocity_env_cfg(),
    play_env_cfg=make_microduck_velocity_env_cfg(play=True),
    rl_cfg=MicroduckRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Rough-MicroDuck",
    env_cfg=make_microduck_velocity_env_cfg(rough=True),
    play_env_cfg=make_microduck_velocity_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# VelStand — walking + fall recovery + body pose control in one policy.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-MicroDuck",
    env_cfg=make_microduck_velstand_env_cfg(),
    play_env_cfg=make_microduck_velstand_env_cfg(play=True),
    rl_cfg=MicroduckVelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-VelStand-Rough-MicroDuck",
    env_cfg=make_microduck_velstand_env_cfg(rough=True),
    play_env_cfg=make_microduck_velstand_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckVelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Stand-up task — robot starts inverted (lying on back) and must stand up
register_mjlab_task(
    task_id="Mjlab-StandUp-Flat-MicroDuck",
    env_cfg=make_microduck_standup_env_cfg(),
````

src/mjlab_microduck/tasks/__init__.py｜原文件第 121–240 行（含新增中文注释）

````python
    play_env_cfg=make_microduck_standup_env_cfg(play=True),
    rl_cfg=MicroduckStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-StandUp-Rough-MicroDuck",
    env_cfg=make_microduck_standup_env_cfg(rough=True),
    play_env_cfg=make_microduck_standup_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# SitStand task — commanded sit ↔ stand in one policy, gently, head commandable
register_mjlab_task(
    task_id="Mjlab-SitStand-Flat-MicroDuck",
    env_cfg=make_microduck_sitstand_env_cfg(),
    play_env_cfg=make_microduck_sitstand_env_cfg(play=True),
    rl_cfg=MicroduckSitStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-SitStand-Rough-MicroDuck",
    env_cfg=make_microduck_sitstand_env_cfg(rough=True),
    play_env_cfg=make_microduck_sitstand_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckSitStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Ground-pick task — crouch, touch the ground with the mouth tip, return to stand
register_mjlab_task(
    task_id="Mjlab-GroundPick-Flat-MicroDuck",
    env_cfg=make_microduck_ground_pick_env_cfg(),
    play_env_cfg=make_microduck_ground_pick_env_cfg(play=True),
    rl_cfg=MicroduckGroundPickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# BallKick task — kick a 70mm/15g ball forward hard with the right foot from a
# standing start (flat terrain only — a ball on rough terrain is another task).
register_mjlab_task(
    task_id="Mjlab-BallKick-Flat-MicroDuck",
    env_cfg=make_microduck_ball_kick_env_cfg(),
    play_env_cfg=make_microduck_ball_kick_env_cfg(play=True),
    rl_cfg=MicroduckBallKickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-GroundPick-Rough-MicroDuck",
    env_cfg=make_microduck_ground_pick_env_cfg(rough=True),
    play_env_cfg=make_microduck_ground_pick_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckGroundPickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roller skate velocity task (passive-wheel model; historical task id kept)
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-MicroDuck-Rollers",
    env_cfg=make_microduck_velocity_rollers_env_cfg(),
    play_env_cfg=make_microduck_velocity_rollers_env_cfg(play=True),
    rl_cfg=MicroduckRollersRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roller SWIZZLE task — clean classic swizzle (symmetric, feet grounded).
register_mjlab_task(
    task_id="Mjlab-Velocity-Swizzle-MicroDuck",
    env_cfg=make_microduck_velocity_swizzle_env_cfg(),
    play_env_cfg=make_microduck_velocity_swizzle_env_cfg(play=True),
    rl_cfg=MicroduckSwizzleRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-RollerCrouch-Flat-MicroDuck",
    env_cfg=make_microduck_roller_crouch_env_cfg(),
    play_env_cfg=make_microduck_roller_crouch_env_cfg(play=True),
    rl_cfg=MicroduckRollerCrouchRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-RollerSlope-Flat-MicroDuck",
    env_cfg=make_microduck_roller_slope_env_cfg(),
    play_env_cfg=make_microduck_roller_slope_env_cfg(play=True),
    rl_cfg=MicroduckRollerSlopeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roller STANDUP — se relever sur rollers (policy dédiée, départ au sol).
register_mjlab_task(
    task_id="Mjlab-RollerStandUp-Flat-MicroDuck",
    env_cfg=make_microduck_roller_standup_env_cfg(),
    play_env_cfg=make_microduck_roller_standup_env_cfg(play=True),
    rl_cfg=MicroduckRollerStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Spin task — rotation rapide sur place, sur rollers (slot ground-pick).
register_mjlab_task(
    task_id="Mjlab-Spin-Flat-MicroDuck",
    env_cfg=make_microduck_spin_env_cfg(),
    play_env_cfg=make_microduck_spin_env_cfg(play=True),
    rl_cfg=MicroduckSpinRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roulade — forward roll over the flat head top, land back on the feet.
register_mjlab_task(
    task_id="Mjlab-Roulade-Flat-MicroDuck",
    env_cfg=make_microduck_roulade_env_cfg(),
    play_env_cfg=make_microduck_roulade_env_cfg(play=True),
    rl_cfg=MicroduckRouladeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Backlash variants — ±1° serial gear play per servo + encoder-through-backlash
# actuator feedback and joint obs (see tasks/backlash.py). Each family keeps its
````

src/mjlab_microduck/tasks/__init__.py｜原文件第 241–360 行（含新增中文注释）

````python
# base task's collision model: Velocity → robot_walk_backlash.xml,
# VelStand/StandUp → robot_allcollisions_backlash.xml. Obs/action dims are
# unchanged vs the base tasks.
from mjlab_microduck.robot.microduck_constants import (
    MICRODUCK_BACKLASH_ROBOT_CFG,
    MICRODUCK_ROLLERS_BACKLASH_ROBOT_CFG,
    MICRODUCK_WALK_BACKLASH_ROBOT_CFG,
)

# (task_id, make_fn, make_kwargs, rl_cfg, backlash robot cfg). Task ids mirror
# the base ids with "-Backlash" inserted. Walk-model tasks get the walk
# backlash robot, roller tasks the wheels+backlash robot, the rest the
# allcollisions backlash robot — same model as their base task in each case.
_BL_ALLCOL = MICRODUCK_BACKLASH_ROBOT_CFG
_BL_WALK = MICRODUCK_WALK_BACKLASH_ROBOT_CFG
_BL_ROLLERS = MICRODUCK_ROLLERS_BACKLASH_ROBOT_CFG
_BACKLASH_TASKS = (
    ("Mjlab-Velocity-Flat-Backlash-MicroDuck", make_microduck_velocity_env_cfg, {}, MicroduckRlCfg, _BL_WALK),
    ("Mjlab-Velocity-Rough-Backlash-MicroDuck", make_microduck_velocity_env_cfg, {"rough": True}, MicroduckRlCfg, _BL_WALK),
    ("Mjlab-VelStand-Flat-Backlash-MicroDuck", make_microduck_velstand_env_cfg, {}, MicroduckVelStandRlCfg, _BL_ALLCOL),
    ("Mjlab-VelStand-Rough-Backlash-MicroDuck", make_microduck_velstand_env_cfg, {"rough": True}, MicroduckVelStandRlCfg, _BL_ALLCOL),
    ("Mjlab-StandUp-Flat-Backlash-MicroDuck", make_microduck_standup_env_cfg, {}, MicroduckStandUpRlCfg, _BL_ALLCOL),
    ("Mjlab-StandUp-Rough-Backlash-MicroDuck", make_microduck_standup_env_cfg, {"rough": True}, MicroduckStandUpRlCfg, _BL_ALLCOL),
    ("Mjlab-SitStand-Flat-Backlash-MicroDuck", make_microduck_sitstand_env_cfg, {}, MicroduckSitStandRlCfg, _BL_ALLCOL),
    ("Mjlab-SitStand-Rough-Backlash-MicroDuck", make_microduck_sitstand_env_cfg, {"rough": True}, MicroduckSitStandRlCfg, _BL_ALLCOL),
    ("Mjlab-GroundPick-Flat-Backlash-MicroDuck", make_microduck_ground_pick_env_cfg, {}, MicroduckGroundPickRlCfg, _BL_ALLCOL),
    ("Mjlab-GroundPick-Rough-Backlash-MicroDuck", make_microduck_ground_pick_env_cfg, {"rough": True}, MicroduckGroundPickRlCfg, _BL_ALLCOL),
    ("Mjlab-BallKick-Flat-Backlash-MicroDuck", make_microduck_ball_kick_env_cfg, {}, MicroduckBallKickRlCfg, _BL_ALLCOL),
    ("Mjlab-Velocity-Flat-Backlash-MicroDuck-Rollers", make_microduck_velocity_rollers_env_cfg, {}, MicroduckRollersRlCfg, _BL_ROLLERS),
    ("Mjlab-Velocity-Swizzle-Backlash-MicroDuck", make_microduck_velocity_swizzle_env_cfg, {}, MicroduckSwizzleRlCfg, _BL_ROLLERS),
    ("Mjlab-RollerCrouch-Flat-Backlash-MicroDuck", make_microduck_roller_crouch_env_cfg, {}, MicroduckRollerCrouchRlCfg, _BL_ROLLERS),
    ("Mjlab-RollerSlope-Flat-Backlash-MicroDuck", make_microduck_roller_slope_env_cfg, {}, MicroduckRollerSlopeRlCfg, _BL_ROLLERS),
)
for _task_id, _make_cfg, _kw, _rl_cfg, _robot_cfg in _BACKLASH_TASKS:
    register_mjlab_task(
        task_id=_task_id,
        env_cfg=make_backlash_variant(_make_cfg(**_kw), _robot_cfg),
        play_env_cfg=make_backlash_variant(_make_cfg(play=True, **_kw), _robot_cfg),
        rl_cfg=_rl_cfg,
        runner_cls=MicroduckOnPolicyRunner,
    )

# XgoDuck velocity: walk recipe with the XgoDuck XML and spawn height.
from copy import deepcopy
from dataclasses import replace

import math

from mjlab_microduck.robot.xgoduck_constants import (
    XGODUCK_GETUP_COLLISION,
    XGODUCK_SIT_Z,
    XGODUCK_STAND_Z,
    XGODUCK_STANDUP_ROBOT_CFG,
    XGODUCK_SITSTAND_ROBOT_CFG,
    XGODUCK_WALK_ROBOT_CFG,
    XGODUCK_WALK_STAND_Z,
)
from . import mdp as microduck_mdp
from .microduck_standup_env_cfg import STAND_Z as _MICRODUCK_STANDUP_STAND_Z

# Drop-from-air standup: 10 cm above measured stand height, 2 s frozen, then rise.
_XGODUCK_STANDUP_DROP_DZ = 0.10
_XGODUCK_STANDUP_FREEZE_S = 2.0
# 2 s freeze + MicroDuck's 6 s rise window.
_XGODUCK_STANDUP_EPISODE_S = 8.0

# view.py pick_conf (deg): legs + neck/head so the mouth can reach the floor.
_XGODUCK_PICK_POSE = {
    "left_hip_yaw": 0.0,
    "left_hip_roll": math.radians(-5),
    "left_hip_pitch": math.radians(-80),
    "left_knee": 0.0,
    "left_ankle": math.radians(50),
    "neck_pitch": math.radians(-120),
    "head_pitch": math.radians(-90),
    "head_yaw": 0.0,
    "head_roll": 0.0,
    "right_hip_yaw": 0.0,
    "right_hip_roll": math.radians(5),
    "right_hip_pitch": math.radians(80),
    "right_knee": 0.0,
    "right_ankle": math.radians(-50),
}

# TensorBoard logs under logs/rsl_rl/xgoduck_velocity/.
# 【解读】沿用公共 PPO 参数，改成 XgoDuck 日志与实验名称。
XgoduckRlCfg = replace(
    MicroduckRlCfg,
    logger="tensorboard",
    experiment_name="xgoduck_velocity",
    run_name="xgoduck",
    upload_model=False,
)


from mjlab.managers import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .xgoduck_physics import configure_xgoduck_physics


# 【解读】把公共行走配置换成 XgoDuck：换身体、改奖励和噪声，最后设置舵机延迟。
def _xgoduck_velocity_cfg(**kwargs):
    cfg = make_microduck_velocity_env_cfg(**kwargs)
    # MicroDuck's legacy head list includes bearing_roll, a right hip on XgoDuck.
    if "randomize_head_com" in cfg.events:
        cfg.events["randomize_head_com"].params["asset_cfg"].body_names = (
            "neck", "neck_pitch", "yaw_roll_motion", "jaw_soft",
        )
    cfg.scene.entities = {"robot": deepcopy(XGODUCK_WALK_ROBOT_CFG)}
    # reset_root_state_uniform ADDS these offsets to InitialStateCfg.pos.
    # HOME already leaves 1 mm below the soles; do not add the height again
    # or sample negative offsets that push the feet into the floor.
    cfg.events["reset_base"].params["pose_range"]["z"] = (0.0, 0.0)
    if kwargs.get("rough", False):
        # terrain_levels assumes increasing difficulty along rows.
        cfg.scene.terrain.terrain_generator.curriculum = not kwargs.get("play", False)
    if "push_robot" in cfg.events:
        cfg.events["push_robot"].params["velocity_range"] = {
            "x": (-0.3, 0.3),
            "y": (-0.3, 0.3),
        }
````

src/mjlab_microduck/tasks/__init__.py｜原文件第 361–480 行（含新增中文注释）

````python
        cfg.events["push_robot"].interval_range_s = (2.0, 5.0)
    actor = cfg.observations["actor"].terms
    actor["base_ang_vel"].noise.n_min = -0.06
    actor["base_ang_vel"].noise.n_max = 0.06
    actor["projected_gravity"].noise.n_min = -0.03
    actor["projected_gravity"].noise.n_max = 0.03
    actor["joint_pos"].noise.n_min = -0.01
    actor["joint_pos"].noise.n_max = 0.01
    cfg.rewards["pose"].weight = 1.3 * 0.75
    cfg.rewards["track_linear_velocity"].weight = 3.0
    cfg.rewards["track_angular_velocity"].weight = 3.0
    # Tighten yaw independently; keep roll/pitch angular-rate tolerance unchanged.
    cfg.rewards["track_angular_velocity"].func = microduck_mdp.track_angular_velocity_split_std
    cfg.rewards["track_angular_velocity"].params.update(std=0.48, xy_std=math.sqrt(0.5))
    cfg.rewards["track_linear_velocity"].params["std"] = 0.22
    cfg.rewards["foot_swing_height"].weight = -0.25
    from .xgoduck_walk_rewards import feet_air_time_centered, joint_pos_soft_limit_count
    cfg.rewards["air_time"].func = feet_air_time_centered
    cfg.rewards["air_time"].params.update(
        threshold_min=0.125, threshold_max=0.30, center_bonus=0.5,
    )
    cfg.rewards["air_time"].weight = 2.5
    cfg.rewards["foot_clearance"].weight = -10.0
    cfg.commands["twist"].ranges.ang_vel_z = (-1.5, 1.5)
    # One fixed point per violating servo joint, irrespective of excess distance.
    cfg.rewards["dof_pos_limits"].func = joint_pos_soft_limit_count
    cfg.rewards["dof_pos_limits"].weight = -1.0
    # Keep the hips near HOME at low commanded speed, while allowing turns.
    cfg.rewards["hip_yaw_home"] = RewardTermCfg(
        func=microduck_mdp.joint_pos_l1_when_standing,
        weight=-4.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=("left_hip_yaw", "right_hip_yaw"),
            ),
            "command_name": "twist",
            "linear_threshold": 0.03,
            "angular_threshold": 1e-6,
        },
    )
    # Mutually exclusive sampling: seven independent commands at 10% each,
    # with the remaining 30% uniformly mixing body-frame vx, vy and yaw rate.
    if not kwargs.get("play", False):
        command = cfg.commands["twist"]
        command.independent_command_fraction = 0.10
        command.rel_standing_envs = 0.10
        command.rel_forward_envs = 0.0
        command.rel_turn_in_place_envs = 0.0
        command.rel_backward_envs = 0.0
        command.rel_heading_envs = 0.0
        command.heading_command = False
        command.ranges.heading = None
        command.rel_world_envs = 0.0
        cfg.curriculum.pop("standing_envs", None)
    # Hip yaw inward stop is 0.22 rad.
    _std_s = dict(cfg.rewards["pose"].params["std_standing"])
    _std_w = dict(cfg.rewards["pose"].params["std_walking"])
    _std_r = dict(cfg.rewards["pose"].params["std_running"])
    _std_s[r".*hip_yaw.*"] = 0.05
    _std_w[r".*hip_yaw.*"] = 0.15
    _std_r[r".*hip_yaw.*"] = 0.25
    _std_w[r".*hip_roll.*"] = math.radians(5.0)
    _std_r[r".*hip_roll.*"] = math.radians(8.0)
    cfg.rewards["pose"].params["std_standing"] = _std_s
    cfg.rewards["pose"].params["std_walking"] = _std_w
    cfg.rewards["pose"].params["std_running"] = _std_r
    if kwargs.get("play", False):
        # Playback should show the policy without random velocity kicks.
        cfg.events.pop("push_robot", None)
        # Match the requested Walk playback posture; the training curriculum
        # must not re-enable random head commands after entering play.
        cfg.commands["head_pose"].ranges = ((0.0, 0.0),) * 4
        cfg.commands["head_pose"].zero_command_prob = 1.0
        cfg.curriculum.pop("head_pose_range", None)
    cfg = configure_xgoduck_physics(cfg)
    # Walk command latency: 1-6 physics steps at 5 ms = 5-30 ms.
    # configure_xgoduck_physics returns a deep copy; other tasks keep their delay.
    for servo in cfg.scene.entities["robot"].articulation.actuators:
        # 【解读】本课最终最小指令延迟是 1 个物理步，即 5 ms。
        servo.delay_min_lag = 1
        # 【解读】本课最终最大指令延迟是 6 个物理步，即 30 ms。
        servo.delay_max_lag = 6
    return cfg


register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-XgoDuck",
    env_cfg=_xgoduck_velocity_cfg(),
    play_env_cfg=_xgoduck_velocity_cfg(play=True),
    rl_cfg=XgoduckRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Rough-XgoDuck",
    env_cfg=_xgoduck_velocity_cfg(rough=True),
    play_env_cfg=_xgoduck_velocity_cfg(play=True, rough=True),
    rl_cfg=XgoduckRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# XgoDuck StandUp / GroundPick / SitStand use the full-contact model.
# Heights measured on the upstream trunk are shifted to XGODUCK_STAND_Z.
XgoduckStandUpRlCfg = replace(
    MicroduckStandUpRlCfg,
    logger="tensorboard",
    experiment_name="xgoduck_standup",
    run_name="xgoduck",
    upload_model=False,
)
XgoduckGroundPickRlCfg = replace(
    MicroduckGroundPickRlCfg,
    logger="tensorboard",
    experiment_name="xgoduck_ground_pick",
    run_name="xgoduck",
    upload_model=False,
)
XgoduckSitStandRlCfg = replace(
    MicroduckSitStandRlCfg,
    logger="tensorboard",
    experiment_name="xgoduck_sitstand",
    run_name="xgoduck",
````

src/mjlab_microduck/tasks/__init__.py｜原文件第 481–600 行（含新增中文注释）

````python
    upload_model=False,
)


# 【解读】把起身任务的高度、重置和头部命令换成 XgoDuck 对应值。
def _retarget_xgoduck_standup(cfg):
    """Retarget standup heights, drop+freeze reset, and HOME head commands."""
    stand = XGODUCK_STAND_Z
    sit = XGODUCK_SIT_Z
    dz = stand - _MICRODUCK_STANDUP_STAND_Z
    r = cfg.rewards
    for name in (
        "height_stand",
        "height_stand_sharp",
        "height_stand_l1",
        "standing_composite",
    ):
        r[name].params["target_height"] = stand
    r["com_upward_velocity"].params["max_height"] = stand + 0.010
    r["upright_sharp"].params["height_low"] = sit
    r["upright_sharp"].params["height_high"] = stand
    r["arrival_damping"].params["height_low"] += dz
    r["arrival_damping"].params["height_high"] += dz
    if "head_pose_bias" in r:
        r["head_pose_bias"].params["gate_height_low"] += dz
        r["head_pose_bias"].params["gate_height_high"] += dz
    if "body_pose_tracking" in r:
        r["body_pose_tracking"].params["nominal_height"] = stand

    drop_z = stand + _XGODUCK_STANDUP_DROP_DZ
    cfg.events["set_ground_state"].func = microduck_mdp.set_random_drop_state
    cfg.events["set_ground_state"].params = {
        "drop_z_min": drop_z - 0.005,
        "drop_z_max": drop_z + 0.005,
        "euler_abs_max": math.pi,
    }
    cfg.curriculum.pop("ground_state_mix", None)
    # StandUp holds the head at HOME instead of sampling head commands.
    cfg.commands["head_pose"].ranges = ((0.0, 0.0),) * 4
    cfg.commands["head_pose"].zero_command_prob = 1.0
    cfg.curriculum.pop("head_pose_range", None)
    cfg.episode_length_s = _XGODUCK_STANDUP_EPISODE_S

    joint = cfg.actions["joint_pos"]
    cfg.actions["joint_pos"] = microduck_mdp.FreezeThenJointPositionActionCfg(
        entity_name=joint.entity_name,
        actuator_names=joint.actuator_names,
        scale=joint.scale,
        offset=joint.offset,
        preserve_order=joint.preserve_order,
        use_default_offset=joint.use_default_offset,
        clip=joint.clip,
        freeze_s=_XGODUCK_STANDUP_FREEZE_S,
    )
    if "push_robot" in cfg.events:
        cfg.events["push_robot"].func = (
            microduck_mdp.push_by_setting_velocity_after_delay
        )
        cfg.events["push_robot"].params["delay_s"] = _XGODUCK_STANDUP_FREEZE_S

    cfg.sim.nconmax = 200
    cfg.sim.mujoco.iterations = 30
    cfg.sim.mujoco.ls_iterations = 50
    return configure_xgoduck_physics(cfg)


# 【解读】组装 XgoDuck 起身任务；行走课可以先跳过。
def _xgoduck_standup_cfg(**kwargs):
    from mjlab.managers import RewardTermCfg
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    from .standup_hip_home import standup_joint_home_l1

    cfg = make_microduck_standup_env_cfg(**kwargs)
    cfg.scene.entities = {"robot": deepcopy(XGODUCK_STANDUP_ROBOT_CFG)}
    cfg.scene.entities["robot"].collisions = (deepcopy(XGODUCK_GETUP_COLLISION),)
    cfg = _retarget_xgoduck_standup(cfg)
    arrival = cfg.rewards["arrival_damping"].params
    for axis in ("yaw", "roll"):
        cfg.rewards[f"hip_{axis}_home_l1"] = RewardTermCfg(
            func=standup_joint_home_l1, weight=-1.0,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=(f"left_hip_{axis}", f"right_hip_{axis}"),
                ),
                "height_low": arrival["height_low"],
                "height_high": arrival["height_high"],
                "tilt_full_deg": arrival["tilt_full_deg"],
                "tilt_zero_deg": arrival["tilt_zero_deg"],
                "freeze_s": cfg.actions["joint_pos"].freeze_s,
            },
        )
    from .standup_training_rewards import configure_pose_tilt_gate, configure_standup_penalty_course
    cfg = configure_pose_tilt_gate(cfg, minimum_gate=.5)
    return configure_standup_penalty_course(cfg)


# 【解读】组装低头触地再站起的任务；行走课可以先跳过。
def _xgoduck_ground_pick_cfg(**kwargs):
    from mjlab.managers import RewardTermCfg
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    cfg = make_microduck_ground_pick_env_cfg(**kwargs)
    cfg.scene.entities = {"robot": deepcopy(XGODUCK_STANDUP_ROBOT_CFG)}
    cfg.scene.entities["robot"].collisions = (deepcopy(XGODUCK_GETUP_COLLISION),)
    cfg.events["reset_base"].params["pose_range"]["z"] = (
        XGODUCK_STAND_Z - 0.005,
        XGODUCK_STAND_Z + 0.005,
    )
    # Hip yaw/roll stay at the default pose during the crouch.
    cfg.rewards["hip_yaw_roll_hold"] = RewardTermCfg(
        func=microduck_mdp.joint_deviation_l1,
        weight=-7.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=(r".*hip_yaw.*", r".*hip_roll.*")
            ),
        },
    )
    # Measured send_conf crouch balances at gx≈0.54 (~33° forward), gy≈0.
    cfg.rewards["descent_gravity_x"] = RewardTermCfg(
        func=microduck_mdp.ground_pick_gravity_x_phased,
        weight=1.0,
        params={
````

src/mjlab_microduck/tasks/__init__.py｜原文件第 601–720 行（含新增中文注释）

````python
            "command_name": "twist",
            "max_forward": 0.65,
            "descent_end": _GP_DESCENT_END,
            "hold_end": _GP_HOLD_END,
            "rise_end": _GP_RISE_END,
        },
    )
    cfg.rewards["descent_gravity_y_abs"] = RewardTermCfg(
        func=microduck_mdp.ground_pick_gravity_y_abs_phased,
        weight=-1.0,
        params={
            "command_name": "twist",
            "descent_end": _GP_DESCENT_END,
            "hold_end": _GP_HOLD_END,
            "rise_end": _GP_RISE_END,
        },
    )
    cfg.rewards["mouth_ground_proximity"].params["std"] = 0.04
    cfg.rewards["neck_vel_descent"].weight = -0.01
    # Light STAND↔pick interpolation (view.py pick_conf). Down-gate via blend.
    cfg.rewards["descent_pick_pose"] = RewardTermCfg(
        func=microduck_mdp.phase_pose_track,
        weight=1.0,
        params={
            "command_name": "twist",
            "std": 0.4,
            "target_pose": _XGODUCK_PICK_POSE,
            "descent_end": _GP_DESCENT_END,
            "hold_end": _GP_HOLD_END,
            "rise_end": _GP_RISE_END,
        },
    )
    return configure_xgoduck_physics(cfg)


# 【解读】把坐下和站起的目标高度换成 XgoDuck 身体对应值。
def _retarget_xgoduck_sitstand(cfg):
    """Shift MicroDuck sit/stand heights onto XGODUCK kinematic trunk z."""
    stand = XGODUCK_STAND_Z
    sit = XGODUCK_SIT_Z
    r = cfg.rewards
    for name in (
        "posture_height",
        "posture_height_sharp",
        "posture_height_l1",
        "posture_stillness",
        "posture_composite",
    ):
        r[name].params["sit_z"] = sit
        r[name].params["stand_z"] = stand
    r["rise_bootstrap"].params["max_height"] = stand + 0.010
    # MicroDuck: SIT_UPRIGHT_Z = SIT_Z + 0.015, STAND_UPRIGHT_Z = STAND_Z - 0.015
    r["upright_while_tall"].params["height_low"] = sit + 0.015
    r["upright_while_tall"].params["height_high"] = stand - 0.015
    cfg.commands["twist"].sit_z = sit
    cfg.commands["twist"].stand_z = stand
    cfg.events["reset_base"].params["pose_range"]["z"] = (
        stand - 0.005,
        stand + 0.005,
    )
    gs = cfg.events["set_ground_state"].params
    gs["sitting_z_min"] = sit
    gs["sitting_z_max"] = sit + 0.015
    gs["standing_z_min"] = stand - 0.005
    gs["standing_z_max"] = stand + 0.005
    return configure_xgoduck_physics(cfg)


# 【解读】组装坐站任务及其被动关节重置。
def _xgoduck_sitstand_cfg(**kwargs):
    cfg = make_microduck_sitstand_env_cfg(**kwargs)
    cfg.scene.entities = {"robot": deepcopy(XGODUCK_SITSTAND_ROBOT_CFG)}
    cfg.scene.entities["robot"].collisions = (deepcopy(XGODUCK_GETUP_COLLISION),)
    cfg = _retarget_xgoduck_sitstand(cfg)
    if "randomize_head_com" in cfg.events:
        cfg.events["randomize_head_com"].params["asset_cfg"].body_names = (
            "neck", "neck_pitch", "yaw_roll_motion", "jaw_soft",
        )
    # Preserve servo reset noise, but always reset tiny passive hinges to zero.
    reset = cfg.events["reset_robot_joints"]
    passive_reset = deepcopy(reset)
    reset.params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=(r"^(?!passive_).*",),
    )
    passive_reset.params.update(
        asset_cfg=SceneEntityCfg("robot", joint_names=(r"^passive_.*_backlash$",)),
        position_range=(0.0, 0.0), velocity_range=(0.0, 0.0),
    )
    cfg.events["reset_backlash_joints"] = passive_reset
    # XgoDuck neck pitch HOME is +20°, upper stop +60°: cap positive
    # commands at +36° (90% of the remaining travel), rather than +63°.
    for stage in cfg.curriculum["head_pose_range"].params["range_stages"]:
        ranges = list(stage["ranges"])
        lo, hi = ranges[0]
        ranges[0] = (lo, min(hi, math.radians(36)))
        stage["ranges"] = tuple(ranges)
    if kwargs.get("play", False):
        cfg.events.pop("push_robot", None)
        cfg.curriculum.pop("push_magnitude", None)
    return configure_xgoduck_physics(cfg)


register_mjlab_task(
    task_id="Mjlab-StandUp-Flat-XgoDuck",
    env_cfg=_xgoduck_standup_cfg(),
    play_env_cfg=_xgoduck_standup_cfg(play=True),
    rl_cfg=XgoduckStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
register_mjlab_task(
    task_id="Mjlab-StandUp-Rough-XgoDuck",
    env_cfg=_xgoduck_standup_cfg(rough=True),
    play_env_cfg=_xgoduck_standup_cfg(play=True, rough=True),
    rl_cfg=XgoduckStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
register_mjlab_task(
    task_id="Mjlab-GroundPick-Flat-XgoDuck",
    env_cfg=_xgoduck_ground_pick_cfg(),
    play_env_cfg=_xgoduck_ground_pick_cfg(play=True),
    rl_cfg=XgoduckGroundPickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
````

src/mjlab_microduck/tasks/__init__.py｜原文件第 721–801 行（含新增中文注释）

````python
)
register_mjlab_task(
    task_id="Mjlab-GroundPick-Rough-XgoDuck",
    env_cfg=_xgoduck_ground_pick_cfg(rough=True),
    play_env_cfg=_xgoduck_ground_pick_cfg(play=True, rough=True),
    rl_cfg=XgoduckGroundPickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
register_mjlab_task(
    task_id="Mjlab-SitStand-Flat-XgoDuck",
    env_cfg=_xgoduck_sitstand_cfg(),
    play_env_cfg=_xgoduck_sitstand_cfg(play=True),
    rl_cfg=XgoduckSitStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
register_mjlab_task(
    task_id="Mjlab-SitStand-Rough-XgoDuck",
    env_cfg=_xgoduck_sitstand_cfg(rough=True),
    play_env_cfg=_xgoduck_sitstand_cfg(play=True, rough=True),
    rl_cfg=XgoduckSitStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# XgoDuck dynamic tricks (flat terrain); default BallKick is right-footed.
from .xgoduck_tricks_env_cfg import (
    make_xgoduck_ball_kick_env_cfg, make_xgoduck_roulade_env_cfg,
    XgoduckBallKickRlCfg, XgoduckBallKickLeftRlCfg, XgoduckRouladeRlCfg,
)

for _task_id, _factory, _kwargs, _runner_cfg in (
    ("Mjlab-BallKick-Flat-XgoDuck", make_xgoduck_ball_kick_env_cfg,
     {"kick_foot": "right"}, XgoduckBallKickRlCfg),
    ("Mjlab-BallKick-Left-Flat-XgoDuck", make_xgoduck_ball_kick_env_cfg,
     {"kick_foot": "left"}, XgoduckBallKickLeftRlCfg),
    ("Mjlab-Roulade-Flat-XgoDuck", make_xgoduck_roulade_env_cfg, {}, XgoduckRouladeRlCfg),
):
    register_mjlab_task(
        task_id=_task_id,
        env_cfg=_factory(**_kwargs),
        play_env_cfg=_factory(play=True, **_kwargs),
        rl_cfg=_runner_cfg,
        runner_cls=MicroduckOnPolicyRunner,
    )


from .xgoduck_velocity_swizzle_env_cfg import (
    XgoduckSwizzleRlCfg,
    make_xgoduck_velocity_swizzle_env_cfg,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Swizzle-XgoDuck",
    env_cfg=make_xgoduck_velocity_swizzle_env_cfg(),
    play_env_cfg=make_xgoduck_velocity_swizzle_env_cfg(play=True),
    rl_cfg=XgoduckSwizzleRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)


# Dedicated recovery on the latest four-passive-wheel XgoDuck model.
from .xgoduck_roller_standup_env_cfg import make_xgoduck_roller_standup_env_cfg

XgoduckRollerStandUpRlCfg = replace(
    XgoduckStandUpRlCfg,
    experiment_name="xgoduck_roller_standup",
    run_name="xgoduck_roller_standup",
)
register_mjlab_task(
    task_id="Mjlab-RollerStandUp-Flat-XgoDuck",
    env_cfg=make_xgoduck_roller_standup_env_cfg(),
    play_env_cfg=make_xgoduck_roller_standup_env_cfg(play=True),
    rl_cfg=XgoduckRollerStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)


from mjlab_microduck.play_hook import maybe_inject_latest_checkpoint

# After all task ids are registered: `play TASK` with no checkpoint flag
# picks the latest local model_*.pt. Explicit wandb/file flags still win.
maybe_inject_latest_checkpoint()
````


#### 13.1.3 microduck_velocity_env_cfg.py：公共配置：规定看什么、练什么、怎样评分

把观测、动作、命令、奖励、终止、随机化和课程组装进一个环境配置。

路径：src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py；原文件 941 行；原源码 SHA-256：53333bae33c4d71178dd5a2d5e4fb3b273874b6a0380340e78a9142f831dfd43。

先看这里：

1. 这是共享模板；XgoDuck 注册函数和课程入口会继续覆盖它，最终参数要看覆盖后的结果。

2. func 是实际执行的函数，params 是传给它的参数，weight 是奖励权重；配置本身不会训练神经网络。

3. 末尾 MicroduckRlCfg 指定两套网络、24 步采样、5 遍 × 4 小批更新；一轮共 20 次 optimizer.step。

src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py｜原文件第 1–120 行（含新增中文注释）

````python
"""Microduck velocity (walking) environment.

The main locomotion task: velocity-command tracking + head-pose commands.
The reward/regularization recipe is locomotion-focused (lean tracking +
gait/feet terms, curriculum-ramped action-rate smoothing), with:

  - foot_slip kept at -0.1 (deliberately weak — stronger was too restrictive
    for this robot's pivot-heavy turning)
  - fixed, modest command ranges (ang ±1.0 makes turning learnable) instead of
    a widening curriculum that outpaced the robot's capability
  - turn-in-place: 15% of envs get lin=0 + |ang| ∈ [0.4, 1.0] (2026-07 audit:
    independent uniform sampling makes spin-on-the-spot ~2% of data → untrained)
  - head_pose_tracking as a primary objective, plus an EMA-based head_pose_bias
    penalty that prices only the escapable DC head droop (see below)
  - body_pose tracking infra kept intact but DISABLED (weight 0) so the obs
    slot stays alive for envs that use it
"""

import math
from copy import deepcopy

# 【解读】每个环境每轮采 24 个控制步；这不是物理积分次数。
NUM_STEPS_PER_ENV = 24

# Fraction of envs commanded to spin on the spot (lin=0, |ang| ∈ [0.4·max, max]).
TURN_IN_PLACE_FRACTION = 0.15

# Symmetry
# 【解读】对称数据增强开关；False 表示本模板不启用。
ENABLE_SYMMETRY = False

# Domain randomization toggles
ENABLE_COM_RANDOMIZATION = True
ENABLE_HEAD_COM_RANDOMIZATION = True  # Randomize CoM of the head assembly bodies
ENABLE_KP_RANDOMIZATION = False # Was True
ENABLE_KD_RANDOMIZATION = False # Was True
ENABLE_MASS_INERTIA_RANDOMIZATION = True  # Can enable once walking is stable
ENABLE_JOINT_FRICTION_RANDOMIZATION = True  # Scales BAM's friction budget per-env via FrictionDRBamActuator.friction_scale
ENABLE_JOINT_DAMPING_RANDOMIZATION = False
ENABLE_ARMATURE_RANDOMIZATION = True  # Reflected rotor inertia (microban-style). DOES affect BAM (armature is set, not zeroed).
ENABLE_VELOCITY_PUSHES = True  # Velocity-based pushes for robustness training
ENABLE_IMU_ORIENTATION_RANDOMIZATION = True  # Simulates mounting errors
ENABLE_ENCODER_BIAS = True  # Per-env joint encoder calibration offset (actor obs sees joint_pos + bias)
ENABLE_BASE_ORIENTATION_RANDOMIZATION = False  # Randomize initial tilt to force reactive behavior

# Head/body pose command tracking (replaces the old neck-offset disturbance scheme).
# Head pose: 4D deltas-from-HOME on neck/head joints; vel env tracks these as a
# primary objective. Body pose: 6D delta in [x, y, z, roll, pitch, yaw]; vel env
# samples small ranges + tiny reward weight so input neurons stay alive but
# tracking isn't the priority (standup env raises the weight).
HEAD_POSE_CMD_RESAMPLE_S = (2.0, 5.0)
BODY_POSE_CMD_RESAMPLE_S = (2.0, 5.0)

# Observation configuration
USE_PROJECTED_GRAVITY = True  # If True, use projected gravity instead of raw accelerometer

# Domain randomization ranges (adjust as needed)
# Conservative ranges proven to be stable - can increase gradually if needed
COM_RANDOMIZATION_RANGE = 0.003  # ±3mm initial, ramped to ±8mm via curriculum
# Head CoM DR applies to the four head links. bearing_roll is a hip link.
HEAD_COM_RANDOMIZATION_RANGE = 0.003
HEAD_BODY_NAMES = (
    "neck", "neck_pitch", "yaw_roll_motion", "(bottom_head_shell|jaw_soft)",
)
MASS_INERTIA_RANDOMIZATION_RANGE = (0.95, 1.05)  # ±5% applied to BOTH mass and inertia together.
KP_RANDOMIZATION_RANGE = (0.85, 1.15)  # ±15%
KD_RANDOMIZATION_RANGE = (0.9, 1.1)  # ±10% (can increase to 0.8-1.2)
JOINT_FRICTION_RANDOMIZATION_RANGE = (0.9, 1.1)
JOINT_DAMPING_RANDOMIZATION_RANGE = (0.9, 1.1)
ARMATURE_RANDOMIZATION_RANGE = (0.9, 1.1)  # ±10% reflected rotor inertia (microban: dr.joint_armature, same range)
VELOCITY_PUSH_INTERVAL_S = (3.0, 6.0)  # Apply pushes every 3-6 seconds
VELOCITY_PUSH_RANGE = (-0.3, 0.3)  # Velocity change range in m/s. Was ±0.5 — an
# ADDITIVE kick larger than max walk speed (0.4) every 3-6 s trains a permanently
# nervous fall-recovery gait (2026-07 audit). ±0.3 keeps push robustness while
# letting a calmer gait be optimal.
IMU_ORIENTATION_RANDOMIZATION_ANGLE = 6.0  # up-to-6° random-axis IMU mounting error. NOTE: zero-centered (random axis) — trains tolerance to misalignment *magnitude*, NOT a pitch bias. The real board's systematic ~5° pitch offset is corrected at the source in the runtime (imu-pitch-offset), not here.
ENCODER_BIAS_RANGE = (-0.015, 0.015)  # ±0.86° per-joint encoder offset (constant per env)
BASE_ORIENTATION_MAX_PITCH_DEG = 10.0  # ±10° forward/backward tilt at episode start
BASE_ORIENTATION_MAX_ROLL_DEG = 5.0  # ±5° side-to-side tilt at episode start

import mujoco as _mujoco
import mjlab.terrains as terrain_gen
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlModelCfg,
)
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    ObjRef,
    RingPatternCfg,
    TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mjlab_microduck.robot.microduck_constants import MICRODUCK_WALK_ROBOT_CFG
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg, SYMMETRY_CFG


# Microduck-specific rough terrain: much gentler than the default ROUGH_TERRAINS_CFG.
# The robot can only lift its feet ~1-2 cm, so steps are capped at 1.5 cm.
# 【解读】粗糙地形模板；平地行走不使用这些地形块。
MICRODUCK_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
````

src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py｜原文件第 121–240 行（含新增中文注释）

````python
    num_cols=20,
    sub_terrains={
        "flat": terrain_gen.BoxFlatTerrainCfg(proportion=0.25),
        "pyramid_stairs": terrain_gen.BoxPyramidStairsTerrainCfg(
            proportion=0.25,
            step_height_range=(0.0, 0.015),  # max 1.5 cm (vs 10 cm default)
            step_width=0.15,
            platform_width=2.0,
            border_width=1.0,
        ),
        # NOTE: BoxInvertedPyramidStairsTerrainCfg removed — it sets env_origin_z to the pit
        # bottom (negative), causing resets at root_z = 0.12 + env_origin_z ≈ −0.10 m which
        # places the robot below the pit floor and makes it fall through the ground.
        # Uneven cobblestone-like ground: random per-cell height offsets.
        # grid_width=0.12 on an 8m patch = 66×66 = 4 356 boxes/patch → ~261 K total → OOM.
        # 0.45 m gives 17×17 = 289 boxes/patch → ~17 K total (border = 0.35 m ✓).
        # Must not divide evenly into terrain size (8.0 m): 0.45 × 17 = 7.65 ✓
        "random_grid": terrain_gen.BoxRandomGridTerrainCfg(
            proportion=0.30,
            grid_width=0.45,
            grid_height_range=(0.0, 0.010),  # max 1 cm
            platform_width=1.5,
        ),
        # Gentle slopes (heightfield pyramid, platform on TOP — robot spawns on
        # the flat platform and walks down/up/across the slope as commands
        # resample). slope_range is rise/run: 0.03→0.10 ≈ 1.7°→5.7° by
        # difficulty — small robot, small slopes. NOT inverted (see the
        # inverted-pyramid env_origin note above — same pit-spawn risk class).
        # vertical_scale=0.001 keeps quantization steps at 1 mm so a gentle
        # slope is smooth instead of a staircase of 5 mm ledges.
        "pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.20,
            slope_range=(0.03, 0.10),
            platform_width=2.0,
            vertical_scale=0.001,
        ),
    },
    add_lights=False,
)


# 【解读】调整地形接触参数，让硬边接触更容易稳定求解。
def _soften_terrain_contacts(spec: _mujoco.MjSpec) -> None:
    """Soften terrain box geom contacts to reduce edge-contact NaN instability.

    Box terrains place adjacent geoms at different heights. The hard edges where
    heights change cause contact normal instability when feet land on them, which
    can produce impulsive NaN forces in the MuJoCo solver.

    Doubling the solref time constant (0.02 → 0.04 s) makes contact springs
    2× softer — enough to damp the instability without noticeably changing the
    macro-level walking physics. Applied to all geoms in the "terrain" body,
    which contains every box generated by TerrainGenerator.
    """
    body = spec.body("terrain")
    count = 0
    for geom in body.geoms:
        geom.solref = [0.04, 1.0]   # 2× softer time constant (default: 0.02)
        geom.solimp = [0.85, 0.95, 0.001, 0.5, 2.0]  # slightly softer impedance
        count += 1
    print(f"[rough terrain] spec_fn: softened {count} terrain geoms (solref=0.04)")


# 【解读】组装公共行走模板：传感器、观测、动作、奖励、事件和课程。
def make_microduck_velocity_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Create Microduck velocity tracking environment configuration."""

    std_standing = {
        # Lower body — tighter to keep the robot in home pose when standing
        r".*hip_yaw.*": 0.1,
        r".*hip_roll.*": 0.05,  # 0.1→0.06→0.05 — hold the 5°-inward stance (sole sits flat), stop leg splay
        r".*hip_pitch.*": 0.15,
        r".*knee.*": 0.15,
        r".*ankle.*": 0.1,
    }

    std_walking = {
        # Lower body
        r".*hip_yaw.*": 0.3,
        r".*hip_roll.*": 0.05,  # 0.1→0.06→0.05 — hold the 5°-inward stance, stop the leg splay to vertical
        r".*hip_pitch.*": 0.4,
        r".*knee.*": 0.4,
        r".*ankle.*": 0.25, # was 0.15
    }

    site_names = ["left_foot", "right_foot"]

    # Contact sensor for feet - LEFT, RIGHT order
    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=r"^(left_foot_collision|right_foot_collision)$",  # LEFT foot first, RIGHT foot second
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )

    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )

    # mjlab 1.3.0: foot_height obs + foot_clearance/foot_swing_height rewards are
    # now driven by a per-foot terrain-height ray sensor (was site_pos based).
    # Mirrors microban's foot_height_scan.
    foot_height_scan_cfg = TerrainHeightSensorCfg(
        name="foot_height_scan",
        frame=tuple(ObjRef(type="site", name=s, entity="robot") for s in site_names),
        pattern=RingPatternCfg.single_ring(radius=0.04, num_samples=2),
        ray_alignment="yaw",
````

src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py｜原文件第 241–360 行（含新增中文注释）

````python
        max_distance=1.0,
        exclude_parent_body=True,
        include_geom_groups=(0,),
        debug_vis=False,
    )

    foot_frictions_geom_names = (
        "left_foot_collision",
        "right_foot_collision",
    )

    # Base configuration
    cfg = make_velocity_env_cfg()

    # Robot setup
    cfg.scene.entities = {"robot": MICRODUCK_WALK_ROBOT_CFG}
    cfg.scene.sensors = (feet_ground_cfg, self_collision_cfg, foot_height_scan_cfg)
    cfg.viewer.body_name = "trunk_base"

    # Action configuration
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = 1.0

    # === REWARDS ===
    # Pose reward configuration
    # 【解读】设置身体和腿的姿态约束；具体值见下面的参数。
    cfg.rewards["pose"].params["std_standing"] = std_standing  # tight when command=0
    cfg.rewards["pose"].params["std_walking"] = std_walking
    cfg.rewards["pose"].params["std_running"] = std_walking
    # Pose reward operates on LEG joints only. Head/neck are command-driven
    # (head_pose_tracking) — if they were in this reward too, it would pull
    # them to HOME while head_pose_tracking pulls them to the command, and the
    # policy converges to "ignore the command" because pose reward dominates
    # once head_pose_tracking's gradient dies at large commands.
    cfg.rewards["pose"].params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=(r"^(?!passive_|.*neck.*|.*head.*).*",)
    )
    cfg.rewards["pose"].params["walking_threshold"] = 0.01
    cfg.rewards["pose"].weight = 1.0

    # Body-specific reward configurations
    # 【解读】设置身体直立程度；具体值见下面的参数。
    cfg.rewards["upright"].params["asset_cfg"].body_names = ("trunk_base",)
    # upright: deliberately strong (2.0 / std²=0.05, was 1.0 / std²=0.1).
    # 2026-07 pitch-vs-speed eval: the policy walks with a +2-4° steady forward
    # lean (p90 ~6-8°) and ~2/3 of push-induced falls at speed are FORWARD. At
    # weight 1.0 / std²=0.1 a 4° lean cost ~0.05/step — effectively free. At
    # 2.0 / std²=0.05 it costs ~0.19/step: enough gradient to hold the trunk
    # level in steady gait while transient lean (push recovery, accel) stays
    # affordable.
    cfg.rewards["upright"].weight = 2.0
    cfg.rewards["upright"].params["std"] = math.sqrt(0.05)

    # Foot-specific configurations. In mjlab 1.3.0 foot_swing_height is fully
    # sensor-driven (no asset_cfg); only foot_clearance/foot_slip still carry an
    # asset_cfg whose site_names select the feet.
    for reward_name in ["foot_clearance", "foot_slip"]:
        cfg.rewards[reward_name].params["asset_cfg"].site_names = site_names

    # Body-specific configurations
    # 【解读】设置身体角速度约束；具体值见下面的参数。
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)

    # foot_slip deliberately weak (-0.1, not -1.0): -1.0 was too restrictive
    # for this robot's pivot-heavy turning.
    # 【解读】设置脚底打滑惩罚；具体值见下面的参数。
    cfg.rewards["foot_slip"].weight = -0.1
    cfg.rewards["foot_slip"].params["command_threshold"] = 0.01

    cfg.rewards.pop("soft_landing", None)

    # Self-collision penalty: discourages legs from crashing into the trunk
    # battery holder (the self_collision_only-classed geoms on leg, leg_2,
    # battery_holder). With proper joint-range limits the policy can't actually
    # reach the body, but a positive signal here keeps it well clear.
    # 【解读】设置自身碰撞惩罚；具体值见下面的参数。
    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": self_collision_cfg.name},
    )


    # air_time window [0.125, 0.300] s. NOTE: standing still at zero command is
    # taught by the standing_envs curriculum (→25% standing envs by ~iter 2000),
    # not by an explicit stillness/no-stepping term.
    # 【解读】设置脚部离地时间评分；具体值见下面的参数。
    cfg.rewards["air_time"].weight = 3.0
    cfg.rewards["air_time"].params["command_threshold"] = 0.01
    cfg.rewards["air_time"].params["threshold_min"] = 0.125
    cfg.rewards["air_time"].params["threshold_max"] = 0.300

    cfg.rewards["body_ang_vel"].weight = -0.05
    # 【解读】设置角动量约束；具体值见下面的参数。
    cfg.rewards["angular_momentum"].weight = -0.02

    # Velocity tracking rewards
    # 【解读】设置前进与侧移速度跟踪；具体值见下面的参数。
    cfg.rewards["track_linear_velocity"].weight = 2.0
    cfg.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.1)
    # 【解读】设置转向角速度跟踪；具体值见下面的参数。
    cfg.rewards["track_angular_velocity"].weight = 2.0
    cfg.rewards["track_angular_velocity"].params["std"] = math.sqrt(0.5)

    # Action smoothness: stage-0 value; the action_rate_weight curriculum below
    # ramps it -0.1 → -1.0 by iter 1500.
    # 【解读】设置相邻动作变化惩罚；具体值见下面的参数。
    cfg.rewards["action_rate_l2"].weight = -0.1

    # 【解读】设置脚部离地间隙评分；具体值见下面的参数。
    cfg.rewards["foot_clearance"].params["command_threshold"] = 0.01
    cfg.rewards["foot_clearance"].params["target_height"] = 0.02  # Increased from 0.01 to penalize dragging

    # 【解读】设置摆动脚高度评分；具体值见下面的参数。
    cfg.rewards["foot_swing_height"].params["command_threshold"] = 0.01
    cfg.rewards["foot_swing_height"].params["target_height"] = 0.02  # Increased from 0.01 to force foot lifting

    # NOTE: no neck-only action-rate term — the shared action_rate_l2 sums over
    # ALL action dims (neck included), and head_pose_tracking below gives the
    # 4 neck/head DOFs a position objective, so the neck is fully shaped.

    # Events
    # BAM (mjlab_frictionloss branch) writes per-env dof_frictionloss/dof_damping
    # every step; this no-op event registers those fields for per-world expansion.
    # 【解读】设置为每个环境准备可写的 BAM 摩擦字段；具体值见下面的参数。
    cfg.events["expand_bam_friction_fields"] = EventTermCfg(
        func=microduck_mdp.expand_bam_friction_fields,
        mode="startup",
    )

    # 【解读】设置重置动作历史；具体值见下面的参数。
    cfg.events["reset_action_history"] = EventTermCfg(
        func=microduck_mdp.reset_action_history,
````

src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py｜原文件第 361–480 行（含新增中文注释）

````python
        mode="reset",
    )

    # 【解读】设置脚底摩擦随机化；具体值见下面的参数。
    cfg.events["foot_friction"].params[
        "asset_cfg"
    ].geom_names = foot_frictions_geom_names
    cfg.events["foot_friction"].params["ranges"] = (0.7, 1.3)  # Grippier footpad — narrowed from (0.3, 1.2)
    # Terminate environments that have gone numerically unstable (NaN physics).
    # MuJoCo can produce NaN joint positions on extreme contact impulses.
    # Terminating immediately resets to a valid state before NaN propagates
    # into the observation buffer and corrupts network weights.
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=microduck_mdp.robot_state_is_nan,
        time_out=False,
        params={"sensor_names": (feet_ground_cfg.name,)},
    )

    # 【解读】设置机器人开局位置与朝向；具体值见下面的参数。
    cfg.events["reset_base"].params["pose_range"]["z"] = (0.12, 0.13)

    # Velocity-based pushes for robustness training
    # 【解读】只有对应开关为 True，下面这一组配置才会生效。
    if ENABLE_VELOCITY_PUSHES:
        # In play mode, use shorter interval for better visibility
        interval = (0.5, 1.0) if play else VELOCITY_PUSH_INTERVAL_S

        # 【解读】设置外部速度扰动；具体值见下面的参数。
        cfg.events["push_robot"] = EventTermCfg(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=interval,
            params={
                "velocity_range": {
                    "x": VELOCITY_PUSH_RANGE,
                    "y": VELOCITY_PUSH_RANGE,
                },
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )

    # Domain randomization — re-sampled per episode at reset. In mjlab 1.3.0 the
    # stock dr.* ops with operation="add"/"scale" read from the compile-time
    # default field each reset (Operation.uses_defaults=True), so they are
    # NON-accumulating natively — this upstream behavior replaces microduck's old
    # custom restore-then-add functions that worked around the accumulation footgun.
    # 【解读】只有对应开关为 True，下面这一组配置才会生效。
    if ENABLE_COM_RANDOMIZATION:
        # 【解读】设置躯干重心随机化；具体值见下面的参数。
        cfg.events["randomize_com"] = EventTermCfg(
            func=dr.body_ipos,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                "operation": "add",
                "ranges": (-COM_RANDOMIZATION_RANGE, COM_RANDOMIZATION_RANGE),
            },
        )

    # 【解读】只有对应开关为 True，下面这一组配置才会生效。
    if ENABLE_HEAD_COM_RANDOMIZATION:
        # Randomize the CoM of the head assembly bodies (per-body fresh offset each reset).
        # 【解读】设置头部重心随机化；具体值见下面的参数。
        cfg.events["randomize_head_com"] = EventTermCfg(
            func=dr.body_ipos,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=HEAD_BODY_NAMES),
                "operation": "add",
                "ranges": (-HEAD_COM_RANDOMIZATION_RANGE, HEAD_COM_RANDOMIZATION_RANGE),
            },
        )

    # 【解读】只有对应开关为 True，下面这一组配置才会生效。
    if ENABLE_KP_RANDOMIZATION or ENABLE_KD_RANDOMIZATION:
        # Randomize motor PD gains
        # Uses custom function that handles DelayedActuator
        kp_range = KP_RANDOMIZATION_RANGE if ENABLE_KP_RANDOMIZATION else (1.0, 1.0)
        kd_range = KD_RANDOMIZATION_RANGE if ENABLE_KD_RANDOMIZATION else (1.0, 1.0)
        # 【解读】设置舵机控制增益随机化；具体值见下面的参数。
        cfg.events["randomize_motor_gains"] = EventTermCfg(
            func=microduck_mdp.randomize_delayed_actuator_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "operation": "scale",
                "kp_range": kp_range,
                "kd_range": kd_range,
            },
        )

    # 【解读】只有对应开关为 True，下面这一组配置才会生效。
    if ENABLE_MASS_INERTIA_RANDOMIZATION:
        # Physics-consistent mass + inertia randomization via mjlab's pseudo_inertia:
        # alpha scales BOTH mass and inertia by e^(2*alpha) with the CoM unchanged
        # (so it does NOT conflict with randomize_com). alpha_range is derived from
        # the ±5% mass scale range: e^(2*alpha) ∈ [0.95, 1.05].
        # Replaces the old custom randomize_mass_and_inertia, which was a silent
        # no-op under mjlab 1.3.0 (direct per-env body_mass/body_inertia writes are
        # not expanded and collapse to a single shared value). Startup mode = fixed
        # per env for the whole run (standard for mass DR; no accumulation).
        _mi_lo, _mi_hi = MASS_INERTIA_RANDOMIZATION_RANGE
        # 【解读】设置质量和惯量随机化；具体值见下面的参数。
        cfg.events["randomize_mass_inertia"] = EventTermCfg(
            func=dr.pseudo_inertia,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                "alpha_range": (math.log(_mi_lo) / 2.0, math.log(_mi_hi) / 2.0),
            },
        )

    # 【解读】只有对应开关为 True，下面这一组配置才会生效。
    if ENABLE_JOINT_FRICTION_RANDOMIZATION:
        # Joint-friction DR under BAM: scales BAM's velocity-independent friction
        # budget (Coulomb + Stribeck + load) per-env via the FrictionDRBamActuator
        # friction_scale hook. MuJoCo's dof_frictionloss is zeroed under BAM, so the
        # stock dr.dof_frictionloss is a no-op — this is the BAM-native path.
        # 【解读】设置舵机摩擦随机化；具体值见下面的参数。
        cfg.events["randomize_joint_friction"] = EventTermCfg(
            func=microduck_mdp.randomize_bam_friction,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "scale_range": JOINT_FRICTION_RANDOMIZATION_RANGE,
            },
        )

    # 【解读】只有对应开关为 True，下面这一组配置才会生效。
    if ENABLE_JOINT_DAMPING_RANDOMIZATION:
        # Randomize joint damping (lubrication, temperature effects).
        # Custom non-accumulating scaler. NOTE: no-op under BAM (dof_damping
        # zeroed in edit_spec); only affects the XML position actuator.
        # 【解读】设置关节阻尼随机化；具体值见下面的参数。
        cfg.events["randomize_joint_damping"] = EventTermCfg(
            func=microduck_mdp.randomize_dof_field_scaled,
````

src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py｜原文件第 481–600 行（含新增中文注释）

````python
            mode="reset",
            domain_randomization=True,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
                "field": "dof_damping",  # required by domain_randomization=True
                "scale_range": JOINT_DAMPING_RANDOMIZATION_RANGE,
            },
        )

    # 【解读】只有对应开关为 True，下面这一组配置才会生效。
    if ENABLE_ARMATURE_RANDOMIZATION:
        # Randomize reflected rotor inertia (armature), microban-exact
        # (dr.joint_armature, scale, ±10%). Non-accumulating (uses_defaults). DOES
        # affect the BAM actuator — BAM sets dof_armature (~0.0018), it isn't zeroed.
        # 【解读】设置电机转子等效惯量随机化；具体值见下面的参数。
        cfg.events["randomize_armature"] = EventTermCfg(
            func=dr.joint_armature,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
                "operation": "scale",
                "ranges": ARMATURE_RANDOMIZATION_RANGE,
            },
        )

    # IMU orientation randomization (mounting error) is applied at the OBSERVATION
    # level below (per-env constant rotation of projected_gravity + base_ang_vel).
    # The old event-based randomize_imu_orientation wrote site_quat, which under
    # mjlab 1.3.0 is neither per-env expanded nor read by these obs — a no-op.

    # Base orientation randomization (forces reactive behavior)
    # 【解读】只有对应开关为 True，下面这一组配置才会生效。
    if ENABLE_BASE_ORIENTATION_RANDOMIZATION:
        # 【解读】设置开局身体倾斜随机化；具体值见下面的参数。
        cfg.events["randomize_base_orientation"] = EventTermCfg(
            func=microduck_mdp.randomize_base_orientation,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "max_pitch_deg": BASE_ORIENTATION_MAX_PITCH_DEG,
                "max_roll_deg": BASE_ORIENTATION_MAX_ROLL_DEG,
            },
        )

    # Observations
    # 【解读】移除身体线速度观测；具体值见下面的参数。
    del cfg.observations["actor"].terms["base_lin_vel"]
    # mjlab 1.3.0 adds a height_scan term (terrain ray scan) to both groups by
    # default. The microduck has no such body-mounted terrain sensor for the
    # policy, so drop it from both (mirrors microban).
    # 【解读】移除地形高度扫描观测；具体值见下面的参数。
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["critic"].terms["height_scan"]

    # Add base_lin_vel to critic only (privileged information)
    cfg.observations["critic"].terms["base_lin_vel"] = ObservationTermCfg(
        func=mdp.base_lin_vel,
        scale=1.0,
    )

    # Determine gravity/accelerometer term name based on flag
    gravity_term_name = "projected_gravity" if USE_PROJECTED_GRAVITY else "raw_accelerometer"

    # Replace projected_gravity with raw_accelerometer if flag is False
    if not USE_PROJECTED_GRAVITY:
        # Remove projected_gravity and add raw_accelerometer
        # 【解读】移除身体坐标系下的重力方向观测；具体值见下面的参数。
        del cfg.observations["actor"].terms["projected_gravity"]
        # 【解读】设置加速度计观测；具体值见下面的参数。
        cfg.observations["actor"].terms["raw_accelerometer"] = ObservationTermCfg(
            func=microduck_mdp.raw_accelerometer,
            scale=1.0,
        )

    cfg.observations["actor"].terms[gravity_term_name] = deepcopy(
        cfg.observations["actor"].terms[gravity_term_name]
    )
    # 【解读】设置身体角速度观测；具体值见下面的参数。
    cfg.observations["actor"].terms["base_ang_vel"] = deepcopy(
        cfg.observations["actor"].terms["base_ang_vel"]
    )

    cfg.observations["actor"].terms["base_ang_vel"].delay_min_lag = 0
    cfg.observations["actor"].terms["base_ang_vel"].delay_max_lag = 1  # was 3 (=60 ms worst case); real dxl IMU path is fast — ±20 ms envelope (2026-07 audit)
    cfg.observations["actor"].terms["base_ang_vel"].delay_update_period = 64

    cfg.observations["actor"].terms[gravity_term_name].delay_min_lag = 0
    cfg.observations["actor"].terms[gravity_term_name].delay_max_lag = 1  # was 3 (=60 ms worst case); real dxl IMU path is fast — ±20 ms envelope (2026-07 audit)
    cfg.observations["actor"].terms[gravity_term_name].delay_update_period = 64

    # The critic's sensor-derived terms are the one obs path `nan_state` cannot
    # protect (it checks joint + root state; these read raycast/contact sensor
    # data, which MuJoCo can return non-finite for while the state is still
    # clean). A single NaN here kills the whole run via rsl_rl's check_nan —
    # that is the 2026-08-21 Velocity2-Rough-Backlash crash. Critic-only, so
    # sanitizing costs the policy nothing.
    for _term, _safe in (
        ("foot_contact_forces", microduck_mdp.foot_contact_forces_safe),
        ("foot_height", microduck_mdp.foot_height_safe),
        ("foot_air_time", microduck_mdp.foot_air_time_safe),
    ):
        if _term in cfg.observations["critic"].terms:
            cfg.observations["critic"].terms[_term].func = _safe

    # Observation noise configuration (edit these values as needed)
    cfg.observations["actor"].terms["base_ang_vel"].noise = Unoise(n_min=-0.03, n_max=0.03) # was 0.2
    cfg.observations["actor"].terms[gravity_term_name].noise = Unoise(n_min=-0.01, n_max=0.01)  # was 0.15
    # 【解读】设置舵机关节角度观测或动作；具体值见下面的参数。
    cfg.observations["actor"].terms["joint_pos"].noise = Unoise(n_min=-0.001, n_max=0.001)  # was 0.05
    # 【解读】设置舵机关节速度观测；具体值见下面的参数。
    cfg.observations["actor"].terms["joint_vel"].noise = Unoise(n_min=-0.25, n_max=0.25)  # was 2.0

    # IMU mounting-misalignment DR (per-env constant rotation of the IMU-derived
    # observations). Applied to the ACTOR only (the policy sees a slightly rotated
    # IMU frame, like a real mounting error); the critic keeps the true values.
    # 【解读】只有对应开关为 True，下面这一组配置才会生效。
    if ENABLE_IMU_ORIENTATION_RANDOMIZATION:
        av = cfg.observations["actor"].terms["base_ang_vel"]
        av.func = microduck_mdp.base_ang_vel_imu_misaligned
        av.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}
        if USE_PROJECTED_GRAVITY:
            g = cfg.observations["actor"].terms[gravity_term_name]
            g.func = microduck_mdp.projected_gravity_imu_misaligned
            g.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}

    # 1-ctrl-step lag on joint_vel: the Dynamixel firmware computes
    # present_velocity via a moving-average over the previous position-sample
    # window, so the value the policy actually reads is ~1 control period old.
    # Matches reality and stops the policy relying on instantaneous qdot feedback.
    cfg.observations["actor"].terms["joint_vel"] = deepcopy(
        cfg.observations["actor"].terms["joint_vel"]
    )
````

src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py｜原文件第 601–720 行（含新增中文注释）

````python
    cfg.observations["actor"].terms["joint_vel"].delay_min_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_max_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_update_period = 0

    # Exclude passive_* joints (jaw linkage) from joint_pos/vel obs so the
    # observation dim matches the action dim (14) instead of the raw articulation (16).
    # Deepcopy each joint_pos/joint_vel term first — actor and critic share the
    # same term objects/params dicts from the base template, so mutating one would
    # leak into the other (e.g. the encoder-bias `biased` flag below).
    passive_excluded = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))
    for grp in ("actor", "critic"):
        for term in ("joint_pos", "joint_vel"):
            cfg.observations[grp].terms[term] = deepcopy(cfg.observations[grp].terms[term])
            cfg.observations[grp].terms[term].params["asset_cfg"] = deepcopy(passive_excluded)

    # Encoder-bias DR: the base template samples a per-env constant joint-encoder
    # offset (startup event "encoder_bias"), but joint_pos_rel ignores it unless
    # biased=True. Feed the biased joint pos to the ACTOR only (what the real
    # encoders report); the critic keeps the true joint pos (privileged).
    # 【解读】只有对应开关为 True，下面这一组配置才会生效。
    if ENABLE_ENCODER_BIAS:
        # 【解读】设置编码器校准偏差随机化；具体值见下面的参数。
        cfg.events["encoder_bias"].params["bias_range"] = ENCODER_BIAS_RANGE
        cfg.observations["actor"].terms["joint_pos"].params["biased"] = True
        cfg.observations["critic"].terms["joint_pos"].params["biased"] = False
    else:
        cfg.events.pop("encoder_bias", None)

    # Commands — deepcopy to avoid shared-state corruption from other env cfgs
    # (make_velocity_env_cfg() returns objects with shared mutable references;
    # standup/ground_pick envs mutate commands["twist"] in place, zeroing ranges)
    command: UniformVelocityCommandCfg = deepcopy(cfg.commands["twist"])
    cfg.commands["twist"] = command
    command.rel_standing_envs = 0.02  # small but non-zero from the start, ramped up by curriculum
    command.rel_heading_envs = 0.0
    # Modest, FIXED command ranges (no widening curriculum): a ramp to
    # lin ±0.4 / ang ±2.0 outpaced the robot's capability and tracked a
    # post-iter-1000 reward/episode-length decline. ang ±1.0 is the big
    # change — it makes turning learnable.
    command.ranges.lin_vel_x = (-0.4, 0.4)
    command.ranges.lin_vel_y = (-0.3, 0.3)
    command.ranges.ang_vel_z = (-1.0, 1.0)
    command.viz.z_offset = 0.5
    cfg.commands["twist"] = microduck_mdp.VelocityCommandCommandOnlyCfg(**vars(command))
    # Explicit turn-in-place bucket (see TURN_IN_PLACE_FRACTION above).
    cfg.commands["twist"].rel_turn_in_place_envs = TURN_IN_PLACE_FRACTION

    # Head pose command (4D deltas from HOME, in joint order:
    #   neck_pitch, head_pitch, head_yaw, head_roll). Tracked as a primary
    # reward — see "head_pose_tracking" added below. Initial ranges are small
    # non-zero so input neurons stay alive from step 0; curriculum widens them.
    # Per-joint final caps reflect each joint's mechanically reachable delta
    # from HOME (XML limits minus HOME offset, with ~10% safety margin):
    #   neck_pitch / head_pitch: ±1.10 rad (limit ±π/2 with HOME=±20°)
    #   head_yaw                : ±1.40 rad (limit ±π/2 with HOME=0)
    #   head_roll               : ±0.31 rad (limit ±20°)
    # Initial ranges are small non-zero so input neurons stay alive from step 0.
    # 【解读】设置头部四维目标命令；具体值见下面的参数。
    cfg.commands["head_pose"] = microduck_mdp.UniformPoseCommandCfg(
        resampling_time_range=HEAD_POSE_CMD_RESAMPLE_S,
        ranges=(
            (-0.05, 0.05),    # neck_pitch
            (-0.05, 0.05),    # head_pitch
            (-0.07, 0.07),    # head_yaw
            (-0.015, 0.015),  # head_roll (tighter — much smaller mechanical range)
        ),
    )
    # Body pose command (6D delta from nominal standing: [x, y, z, roll, pitch, yaw]).
    # Vel env carries this slot for runtime obs-shape parity; tracked at a tiny
    # weight to keep the input neurons alive but not steer the policy. The
    # standup env raises the weight + widens the ranges.
    # 【解读】设置身体六维目标命令；具体值见下面的参数。
    cfg.commands["body_pose"] = microduck_mdp.UniformPoseCommandCfg(
        resampling_time_range=BODY_POSE_CMD_RESAMPLE_S,
        ranges=(
            (-0.005, 0.005),  # x (m)
            (-0.005, 0.005),  # y (m)
            (-0.005, 0.005),  # z (m)
            (-0.05, 0.05),    # roll (rad)
            (-0.05, 0.05),    # pitch (rad)
            (-0.05, 0.05),    # yaw (rad)
        ),
    )

    # Append head + body command obs terms to both policy and critic groups.
    # Order matters for the runtime obs layout: [twist(3), head_pose(4), body_pose(6)].
    for group in ("actor", "critic"):
        cfg.observations[group].terms["head_command"] = ObservationTermCfg(
            func=mdp.generated_commands,
            params={"command_name": "head_pose"},
        )
        cfg.observations[group].terms["body_command"] = ObservationTermCfg(
            func=mdp.generated_commands,
            params={"command_name": "body_pose"},
        )

    # === Pose tracking rewards ===
    # head_pose: primary objective in vel env — the whole point of the rewrite.
    # std=0.5 with per-joint Gaussian (see head_pose_tracking in mdp.py): at the
    # full ±1.0 rad command, a non-tracking policy still sees per-joint reward
    # exp(-(1/0.5)²)=exp(-4)≈0.018 — a small but non-zero gradient — so the
    # curriculum widening doesn't kill the signal. Final reward is the mean
    # over 4 joints, so partial tracking is partial reward (no all-or-nothing).
    # 【解读】设置头部姿态跟踪奖励；具体值见下面的参数。
    cfg.rewards["head_pose_tracking"] = RewardTermCfg(
        func=microduck_mdp.head_pose_tracking,
        weight=2.0,
        params={"command_name": "head_pose", "std": 0.5},
    )
    # body_pose: infra kept intact but DISABLED (weight 0) — the obs slot and
    # command stay alive for envs that raise the weight (standup).
    # 【解读】设置身体姿态跟踪奖励；具体值见下面的参数。
    cfg.rewards["body_pose_tracking"] = RewardTermCfg(
        func=microduck_mdp.body_pose_tracking_6d,
        weight=0.0,
        params={
            "command_name": "body_pose",
            "nominal_height": 0.095,
            "xy_std": 0.05,
            "z_std": 0.02,
            "angle_std": math.radians(15),
        },
    )

    # Head droop fix (2026-08-20). The head walks pitched ~15° down (measured:
    # run ww1g2198 head_pose_tracking 1.544/2.0 → 14.6° mean joint error).
````

src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py｜原文件第 721–840 行（含新增中文注释）

````python
    # DO NOT fix this by tightening head_pose_tracking's std: run 5yay13u4 tried
    # fine_std=0.1 and the policy stopped walking entirely by iter 300 (air_time
    # 1.01 → 0.02, peak foot height 15 mm → 2 mm, entropy collapsed 10.9 → 1.9).
    # An instantaneous tight tolerance taxes walking 0.77/step — 76% of the whole
    # air_time reward — and is UNESCAPABLE, since a 280 g head (38% of robot
    # mass) must oscillate while stepping. Standing still scored higher, so it
    # stood still.
    # The DC bias, unlike the oscillation, IS escapable (bias the neck command up
    # to cancel gravity sag), so price only that: L1 on a 1 s EMA of the error.
    # At the optimum this costs a walking policy nothing.
    # 【解读】设置头部长期姿态偏差惩罚；具体值见下面的参数。
    cfg.rewards["head_pose_bias"] = RewardTermCfg(
        func=microduck_mdp.head_pose_bias_penalty,
        weight=0.0,  # ramped by the head_pose_bias_weight curriculum below
        params={"command_name": "head_pose", "tau_s": 1.0},
    )

    # Terrain
    if not rough:
        cfg.scene.terrain.terrain_type = "plane"
        cfg.scene.terrain.terrain_generator = None
    else:
        cfg.scene.terrain.terrain_type = "generator"
        # Play changes the grid size/curriculum; never mutate the shared
        # template or a previously constructed training environment.
        cfg.scene.terrain.terrain_generator = deepcopy(MICRODUCK_ROUGH_TERRAINS_CFG)

        # Soften terrain box contacts: adjacent boxes at different heights create
        # hard edges that destabilise the contact solver and produce NaN forces.
        cfg.scene.spec_fn = _soften_terrain_contacts

        # The velocity env default nconmax=35 is tight for rough terrain: when the
        # robot falls and multiple body links hit multiple boxes simultaneously,
        # contacts overflow → some are silently dropped → sudden decompression → NaN.
        cfg.sim.nconmax = 200   # was 35

        # The velocity env uses only 10 solver iterations (vs the default 100),
        # which is too few to resolve edge contacts on rough box terrain.
        # Tripling iterations significantly reduces contact resolution failures
        # with a modest compute cost on GPU (MJWarp parallelises across envs).
        cfg.sim.mujoco.iterations = 30    # was 10
        cfg.sim.mujoco.ls_iterations = 50  # was 20

        if play:
            cfg.scene.terrain.terrain_generator.curriculum = False
            cfg.scene.terrain.terrain_generator.num_cols = 5
            cfg.scene.terrain.terrain_generator.num_rows = 5

    # action_rate weight ramp: gentle smoothing while the gait bootstraps, then
    # tighten to -1.0 by iter 1500.
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.1},
                {"step": 500 * NUM_STEPS_PER_ENV, "weight": -0.2},
                {"step": 750 * NUM_STEPS_PER_ENV, "weight": -0.4},
                {"step": 1000 * NUM_STEPS_PER_ENV, "weight": -0.6},
                {"step": 1250 * NUM_STEPS_PER_ENV, "weight": -0.8},
                {"step": 1500 * NUM_STEPS_PER_ENV, "weight": -1.0},
            ],
        },
    )

    # Gradually increase standing env fraction after walking is established
    # 【解读】设置站立命令环境比例；具体值见下面的参数。
    cfg.curriculum["standing_envs"] = CurriculumTermCfg(
        func=microduck_mdp.standing_envs_curriculum,
        params={
            "command_name": "twist",
            "standing_stages": [
                {"step": 0,           "rel_standing_envs": 0.02},
                {"step": 500 * 24,    "rel_standing_envs": 0.05},
                {"step": 750 * 24,    "rel_standing_envs": 0.1},
                {"step": 1000 * 24,   "rel_standing_envs": 0.15},
                {"step": 1500 * 24,   "rel_standing_envs": 0.2},
                {"step": 2000 * 24,   "rel_standing_envs": 0.25},
            ],
        },
    )

    # NOTE: no velocity-command-range curriculum — ranges are fixed (see the
    # command section above).

    # Head pose command range curriculum — per-joint, scaled to each joint's
    # reachable delta from HOME (with ~10% margin from XML limits). Same 5-stage
    # shape as before (5% → 15% → 35% → 65% → 100% of each joint's final cap).
    # neck/head pitch final ±1.10 rad, head_yaw ±1.40, head_roll ±0.31.
    cfg.curriculum["head_pose_range"] = CurriculumTermCfg(
        func=microduck_mdp.pose_command_range_curriculum,
        params={
            "command_name": "head_pose",
            "range_stages": [
                # step,                ranges = ((neck_pitch), (head_pitch), (head_yaw),  (head_roll))
                {"step": 0,         "ranges": ((-0.05, 0.05),  (-0.05, 0.05),  (-0.07, 0.07),  (-0.015, 0.015))},
                {"step": 500 * 24,  "ranges": ((-0.17, 0.17),  (-0.17, 0.17),  (-0.21, 0.21),  (-0.047, 0.047))},
                {"step": 1000 * 24, "ranges": ((-0.39, 0.39),  (-0.39, 0.39),  (-0.49, 0.49),  (-0.11, 0.11))},
                {"step": 1500 * 24, "ranges": ((-0.72, 0.72),  (-0.72, 0.72),  (-0.91, 0.91),  (-0.20, 0.20))},
                {"step": 2000 * 24, "ranges": ((-1.10, 1.10),  (-1.10, 1.10),  (-1.40, 1.40),  (-0.31, 0.31))},
            ],
        },
    )

    # Body pose command range curriculum: stay small in vel env. Standup env
    # overrides this curriculum with wide ranges + heavy reward weight.
    cfg.curriculum["body_pose_range"] = CurriculumTermCfg(
        func=microduck_mdp.pose_command_range_curriculum,
        params={
            "command_name": "body_pose",
            "range_stages": [
                {"step": 0, "ranges": (
                    (-0.005, 0.005),  # x (m)
                    (-0.005, 0.005),  # y (m)
                    (-0.005, 0.005),  # z (m)
                    (-0.05, 0.05),    # roll
                    (-0.05, 0.05),    # pitch
                    (-0.05, 0.05),    # yaw
                )},
            ],
        },
    )
````

src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py｜原文件第 841–941 行（含新增中文注释）

````python

    # CoM randomization range curriculum - start small, ramp up
    # 【解读】只有对应开关为 True，下面这一组配置才会生效。
    if ENABLE_COM_RANDOMIZATION:
        # 【解读】设置逐步扩大躯干重心扰动范围；具体值见下面的参数。
        cfg.curriculum["com_range"] = CurriculumTermCfg(
            func=microduck_mdp.com_range_curriculum,
            params={
                "event_name": "randomize_com",
                "range_stages": [
                    # Capped at ±15 mm (2026-07 audit): the previous ramp to ±30 mm
                    # exceeded the foot support polygon (heel is only 20 mm behind
                    # the ankle) — the randomized CoM could sit entirely outside
                    # support, forcing a wide/fast hyper-reactive gait and making
                    # BACKWARD balance untrainable. Regression timeline matched the
                    # ramp increases: 0.015 → 0.02 → 0.03 as policies got worse.
                    {"step": 0,          "range": 0.003},
                    {"step": 500 * 24,  "range": 0.005},
                    {"step": 1000 * 24,  "range": 0.01},
                    {"step": 1500 * 24,  "range": 0.015},
                ],
            },
        )

    # Head CoM randomization range curriculum - start small, ramp up
    # 【解读】只有对应开关为 True，下面这一组配置才会生效。
    if ENABLE_HEAD_COM_RANDOMIZATION:
        # 【解读】设置逐步扩大头部重心扰动范围；具体值见下面的参数。
        cfg.curriculum["head_com_range"] = CurriculumTermCfg(
            func=microduck_mdp.com_range_curriculum,
            params={
                "event_name": "randomize_head_com",
                "range_stages": [
                    # Capped at ±10 mm (2026-07 audit — same over-conservatism
                    # concern as trunk CoM; head is a large lever arm).
                    {"step": 0,          "range": 0.003},
                    {"step": 500 * 24,  "range": 0.005},
                    {"step": 1000 * 24,  "range": 0.01},
                ],
            },
        )

    # Disable default curriculum
    if not rough:
        del cfg.curriculum["terrain_levels"]
    del cfg.curriculum["command_vel"]

    # head_pose_bias ramp: OFF until iter 600, then 1.0 → 3.0 by iter 1500.
    # Held at 0 early because a posture-precision term is a distraction before
    # a gait exists. At weight 3.0 a 15° residual bias costs 0.79/step and a
    # 2° bias costs 0.10/step.
    # 【解读】设置逐步增加头部偏差惩罚权重；具体值见下面的参数。
    cfg.curriculum["head_pose_bias_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "head_pose_bias",
            "weight_stages": [
                {"step": 0, "weight": 0.0},
                {"step": 600 * NUM_STEPS_PER_ENV, "weight": 1.0},
                {"step": 1000 * NUM_STEPS_PER_ENV, "weight": 2.0},
                {"step": 1500 * NUM_STEPS_PER_ENV, "weight": 3.0},
            ],
        },
    )

    return cfg


# 【解读】Actor 负责动作，Critic 负责估值；这里配置两套网络和 PPO 更新参数。
MicroduckRlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        },
    ),
    critic=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
    ),
    algorithm=PpoWithSymmetryCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=SYMMETRY_CFG if ENABLE_SYMMETRY else None,
    ),
    wandb_project="mjlab_microduck",
    experiment_name="velocity",  # Directory name
    run_name="velocity",  # Appended to datetime in wandb: <datetime>_velocity
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=50_000,
)
````


#### 13.1.4 xgoduck_physics.py：物理配置：统一时间、舵机和随机化

接收任务配置，复制后设置 XgoDuck 的物理周期、舵机模型和背隙观测。

路径：src/mjlab_microduck/tasks/xgoduck_physics.py；原文件 95 行；原源码 SHA-256：8a22c28303e4a0615cec5c6a70f876a5bf1b7eead7eaae9fd2b3fb8b9f457f07。

先看这里：

1. deepcopy 先复制配置，避免一个任务改坏另一个任务。

2. 0.005 秒是一次物理积分；decimation=4 表示每个动作保持 4 次积分，控制周期是 0.02 秒，即 50 Hz。

3. passive_ 表示没有主动舵机的关节；排除它们，避免观测和奖励把背隙关节重复算进去。

src/mjlab_microduck/tasks/xgoduck_physics.py｜原文件第 1–95 行（含新增中文注释）

````python
"""Shared HLS1910 dynamics for all XgoDuck task families."""
from copy import deepcopy
import math
import re

from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab_microduck.robot.xgoduck_constants import XGODUCK_WALK_ROBOT_CFG
from .backlash import make_backlash_variant

HEAD_BODIES = ("neck", "neck_pitch", "yaw_roll_motion", "jaw_soft")
# 【解读】正则表达式选中名字不以 passive_ 开头的主动舵机关节。
SERVO_JOINTS = (r"^(?!passive_).*",)
FOOT_FRICTION_RANGE = (0.2, 0.8)
SERVO_FRICTION_SCALE_RANGE = (0.9, 1.3)


# 【解读】递归检查奖励的关节选择规则，排除不该重复计分的背隙关节。
def _exclude_backlash(value):
    if isinstance(value, SceneEntityCfg):
        if value.name == "robot" and value.joint_names:
            patterns = (value.joint_names,) if isinstance(value.joint_names, str) else value.joint_names
            value.joint_names = tuple(
                p if "_backlash" in p or re.fullmatch(r"[A-Za-z0-9_]+", p) else r"^(?!passive_.*_backlash)" + p.lstrip("^")
                for p in patterns
            )
    elif isinstance(value, dict):
        for child in value.values():
            _exclude_backlash(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            _exclude_backlash(child)


# 【解读】先复制任务，再统一 5 ms 物理步、4 倍降频、舵机及随机化。
def configure_xgoduck_physics(cfg, *, randomize_mass_inertia: bool = True):
    """Keep task geometry/rewards; use Walk's servo model, timing and mass DR."""
    # Several upstream factories share nested defaults. Never mutate those.
    # 【解读】深复制嵌套对象，后面修改不会污染公共模板。
    cfg = deepcopy(cfg)
    robot = cfg.scene.entities["robot"]
    robot.articulation.actuators = deepcopy(XGODUCK_WALK_ROBOT_CFG.articulation.actuators)
    # 【解读】物理每 5 ms 积分一次。
    cfg.sim.mujoco.timestep = 0.005
    # 【解读】每次控制保持 4 个物理步：5 ms × 4 = 20 ms。
    cfg.decimation = 4
    # Ordinary sole friction shares one range across XgoDuck tasks.
    if "foot_friction" in cfg.events:
        cfg.events["foot_friction"].params.update(
            ranges=FOOT_FRICTION_RANGE, distribution="uniform",
        )
    if "randomize_joint_friction" in cfg.events:
        cfg.events["randomize_joint_friction"].params["scale_range"] = (
            SERVO_FRICTION_SCALE_RANGE
        )
    if "randomize_head_com" in cfg.events:
        cfg.events["randomize_head_com"].params["asset_cfg"].body_names = HEAD_BODIES
    if randomize_mass_inertia:
        cfg.events["randomize_mass_inertia"] = EventTermCfg(
            func=dr.pseudo_inertia, mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                "alpha_range": (math.log(.95) / 2., math.log(1.05) / 2.),
            },
        )
    else:
        cfg.events.pop("randomize_mass_inertia", None)

    reset = cfg.events.get("reset_robot_joints")
    if reset is not None:
        reset.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=SERVO_JOINTS)
        passive_reset = deepcopy(reset)
        passive_reset.params.update(
            asset_cfg=SceneEntityCfg("robot", joint_names=(r"^passive_.*",)),
            position_range=(0., 0.), velocity_range=(0., 0.),
        )
        # Zero passive hinges BEFORE task-specific ground/ball placement events.
        events = {}
        for name, event in cfg.events.items():
            if name in ("reset_backlash_joints", "reset_passive_joints"):
                continue
            events[name] = event
            if name == "reset_robot_joints":
                events["reset_passive_joints"] = passive_reset
        cfg.events = events
    for name in ("encoder_bias", "randomize_armature"):
        if name in cfg.events:
            cfg.events[name].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=SERVO_JOINTS)
    for group in ("actor", "critic"):
        for name in ("joint_pos", "joint_vel"):
            term = cfg.observations[group].terms.get(name)
            if term is not None:
                term.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=SERVO_JOINTS)
    cfg = make_backlash_variant(cfg, robot)
    if "dof_pos_limits" in cfg.rewards:
        cfg.rewards["dof_pos_limits"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=SERVO_JOINTS)
    for reward in cfg.rewards.values():
        if reward is not None:
            _exclude_backlash(reward.params)
    return cfg
````


#### 13.1.5 backlash.py：背隙适配：让反馈包含齿轮的松动

替换机器人配置，并把关节位置、速度观测换成包含背隙的版本。

路径：src/mjlab_microduck/tasks/backlash.py；原文件 92 行；原源码 SHA-256：c2fc78e42576c40f7a6ac8eac034630e780bd1881a843666274e64d424e8dcb4。

先看这里：

1. 背隙就像齿轮换方向时要先走过一点空隙；仿真用额外的被动小关节表示。

2. 动作仍控制 14 个舵机关节；反馈通过主关节加背隙关节计算，不额外增加动作维度。

3. 这个通用文件的旧说明写 ±1°；本课 XgoDuck 模型使用 ±1.5°，具体大小由机器人 XML 决定。

src/mjlab_microduck/tasks/backlash.py｜原文件第 1–92 行（含新增中文注释）

````python
"""Backlash task variants — swap in the backlash robot model + encoder obs.

``make_backlash_variant(cfg)`` turns any microduck env cfg into its backlash
counterpart (task ids ``Mjlab-<Task>-<Flat|Rough>-Backlash-MicroDuck``):

1. Robot → the matching backlash robot cfg (an unactuated
   ``passive_<joint>_backlash`` hinge in series with each of the 14 servo
   joints, ±1° play) driven by BacklashEncoderBamActuator, whose firmware PD
   closes on the encoder READING THROUGH the backlash — like the real servo,
   whose encoder sits on the output side of the gear play. Pass the robot cfg
   that mirrors the base task's model: MICRODUCK_WALK_BACKLASH_ROBOT_CFG for
   Velocity (robot_walk_backlash.xml), the default
   MICRODUCK_BACKLASH_ROBOT_CFG for VelStand/StandUp
   (robot_allcollisions_backlash.xml).
2. joint_pos / joint_vel obs → joint_pos_rel_backlash / joint_vel_rel_backlash:
   the policy observes qpos[servo] + qpos[backlash] (encoder view), keeping the
   encoder-bias DR path (``biased`` param) intact. Obs and action dims are
   unchanged (still 14 joints), so runtime/export need no changes.
3. dof_pos_limits reward is scoped to the servo joints: backlash joints spend
   their life pinned against their ±1° limits (that is the point of backlash),
   which would otherwise feed a permanent out-of-soft-limit penalty.

Everything else (rewards, DR events, curricula) carries over untouched — the
``passive_`` prefix on the backlash joints means every existing
``^(?!passive_).*`` regex (actuators, pose reward, joint obs selection)
already excludes them.
"""

from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab.entity import EntityCfg

from mjlab_microduck.robot.microduck_constants import MICRODUCK_BACKLASH_ROBOT_CFG
from mjlab_microduck.tasks import mdp as microduck_mdp

_SERVO_JOINTS_ONLY = (r"^(?!passive_).*",)


# 【解读】换成背隙模型，替换反馈函数，并把背隙关节排除出限位和姿态奖励。
def make_backlash_variant(
    cfg: ManagerBasedRlEnvCfg,
    robot_cfg: EntityCfg = MICRODUCK_BACKLASH_ROBOT_CFG,
) -> ManagerBasedRlEnvCfg:
    """Convert a microduck env cfg (velocity/velstand/standup/...) to backlash."""
    cfg.scene.entities = {**cfg.scene.entities, "robot": robot_cfg}

    for group in ("actor", "critic"):
        terms = cfg.observations[group].terms
        for term_name, func in (
            ("joint_pos", microduck_mdp.joint_pos_rel_backlash),
            ("joint_vel", microduck_mdp.joint_vel_rel_backlash),
        ):
            term = terms.get(term_name)
            if term is None:
                continue
            term.func = func
            # Envs that never narrowed the selection would otherwise feed the
            # backlash joints themselves into the obs (wrong dim + double count).
            if "asset_cfg" not in term.params:
                term.params["asset_cfg"] = SceneEntityCfg(
                    "robot", joint_names=_SERVO_JOINTS_ONLY
                )

    # Backlash joints legitimately ride their hard limits — exclude them from
    # the soft-limit penalty (its default asset_cfg covers every joint).
    dof_limits = cfg.rewards.get("dof_pos_limits")
    if dof_limits is not None and "asset_cfg" not in dof_limits.params:
        dof_limits.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=_SERVO_JOINTS_ONLY
        )

    # The pose (variable_posture) reward resolves its std dicts against the
    # selected joint names and ERRORS on ambiguous matches — on the backlash
    # model "passive_left_hip_yaw_backlash" matches both ".*hip_yaw.*" and the
    # roller envs' ".*passive_.*" std entry. Prepend a backlash exclusion to
    # the selection; existing lookaheads (velocity's passive/neck/head
    # exclusion) compose fine, and envs that keep wheels selected still get
    # them.
    pose = cfg.rewards.get("pose")
    if pose is not None and "asset_cfg" in pose.params:
        # Deepcopy first — base templates share SceneEntityCfg objects across
        # make() calls; mutating in place would leak into the base tasks.
        ac = deepcopy(pose.params["asset_cfg"])
        ac.joint_names = tuple(
            p if "_backlash" in p else r"^(?!passive_.*_backlash)" + p.lstrip("^")
            for p in ac.joint_names
        )
        pose.params["asset_cfg"] = ac

    return cfg
````


#### 13.1.6 xgoduck_constants.py：机器人定义：身体、HOME 和舵机参数

指定加载哪个机器人 XML、初始站姿、碰撞规则以及 HLS1910 舵机配置。

路径：src/mjlab_microduck/robot/xgoduck_constants.py；原文件 217 行；原源码 SHA-256：34e9b2f33fa6689988338f48a921933c63217442ea329766582d8327cfb2ffd4。

先看这里：

1. HOME 是站姿参考角度；网络输出的关节动作通常在参考角度上加偏移，不是从全零姿态开始。

2. math.radians 把角度转成弧度；这里 22° 约为 0.384 rad。正负号取决于左右关节的定义。

3. 碰撞配置决定哪些部位能接触；本课加载 Walk 背隙模型。舵机默认延迟随后被行走任务覆盖。

src/mjlab_microduck/robot/xgoduck_constants.py｜原文件第 1–120 行（含新增中文注释）

````python
"""XgoDuck robot configs for the shared task stack.

Same joint, body, site, and foot-collision names as the upstream tasks.
Actuator is the HLS1910 BAM model. Speed comes from voltage and back-EMF
(max_velocity=100 disables the firmware goal-slew).

Walk uses a ±22° HOME pose and ±1.5° serial gear play.
All XgoDuck task models use the same ±1.5° servo play and HLS1910 drive.
Trunk heights keep the soles clear of the floor.
"""

from copy import deepcopy
from dataclasses import replace
import math
import os
from pathlib import Path

import mujoco
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from mjlab_microduck.actuator import BacklashEncoderBamActuatorCfg, FrictionDRBamActuatorCfg


_ROBOT_DIR: Path = Path(os.path.dirname(__file__)) / "xgoduck"
_HLS1910_JSON: Path = _ROBOT_DIR / "params" / "1910_m6.json"

XGODUCK_WALK_XML: Path = _ROBOT_DIR / "robot_walk.xml"
XGODUCK_WALK_BACKLASH_XML: Path = _ROBOT_DIR / "robot_walk_backlash.xml"
XGODUCK_ALLCOLLISIONS_XML: Path = _ROBOT_DIR / "robot_allcollisions.xml"
XGODUCK_SITSTAND_BACKLASH_XML: Path = _ROBOT_DIR / "robot_allcollisions_backlash.xml"

assert XGODUCK_WALK_XML.exists(), f"XML not found: {XGODUCK_WALK_XML}"
assert XGODUCK_WALK_BACKLASH_XML.exists(), f"XML not found: {XGODUCK_WALK_BACKLASH_XML}"
assert XGODUCK_ALLCOLLISIONS_XML.exists(), f"XML not found: {XGODUCK_ALLCOLLISIONS_XML}"
assert _HLS1910_JSON.exists(), f"HLS1910 BAM params not found: {_HLS1910_JSON}"

# Trunk z at XGODUCK STAND (hip_pitch/ankle ±22°) so soles sit 1 mm above the floor.
# CAD-zero (all joints 0) is 0.129394 m; the HOME leg bend needs ~10 mm more.
XGODUCK_STAND_Z = 0.139158
# Same kinematic sole-clearance height at the sitstand SIT keyframe
# (knee ±1.35, hip_pitch ±0.4079, ankle/hip_roll 0; neck stays HOME).
XGODUCK_SIT_Z = 0.085868

_DEG22 = math.radians(22)
# 【解读】机器人初始参考姿态：位置用米，关节角用弧度。
XGODUCK_HOME_FRAME = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, XGODUCK_STAND_Z),
    joint_pos={
        r".*hip_yaw.*": 0.0,
        r".*left_hip_roll.*": -0.0873,
        r".*right_hip_roll.*": 0.0873,
        r".*left_hip_pitch.*": -_DEG22,
        r".*right_hip_pitch.*": _DEG22,
        r".*left_knee.*": -0.0049,
        r".*right_knee.*": 0.0049,
        r".*left_ankle.*": _DEG22,
        r".*right_ankle.*": -_DEG22,
        r".*neck_pitch.*": 0.3491,
        r".*head_pitch.*": 0.3491,
        r".*head_yaw.*": 0.0,
        r".*head_roll.*": 0.0,
    },
    joint_vel={".*": 0.0},
)

# Keep Walk HOME independent of tricks and roller configuration.
# At 22 degrees, nominal soles clear the floor by 1 mm.
XGODUCK_WALK_STAND_Z = XGODUCK_STAND_Z
# 【解读】行走自己的 HOME 副本，避免其他任务修改它。
XGODUCK_WALK_HOME_FRAME = deepcopy(XGODUCK_HOME_FRAME)
XGODUCK_WALK_HOME_FRAME.pos = (0.0, 0.0, XGODUCK_WALK_STAND_Z)
# Passive hinges must not match the broad servo HOME patterns.
XGODUCK_WALK_HOME_FRAME.joint_pos = {
    r"^passive_.*_backlash$": 0.0,
    **{r"^(?!passive_)" + pattern.lstrip("^"): value
       for pattern, value in XGODUCK_HOME_FRAME.joint_pos.items()},
}


# Named `*_collision` geoms. Bit 0 = world/floor, bit 1 = head↔base.
# Walk: feet only. Standup: every link has a mesh and hits the floor.
# Feet and other links: contype=1 conaffinity=0 → floor only, no robot-robot.
# trunk_collision (base) and head_collision (head_roll / jaw_soft):
#   contype=3 conaffinity=2 → floor and each other, not the other links.
# 【解读】按几何体名字规定碰撞对象与脚底摩擦。
XGODUCK_COLLISION = CollisionCfg(
    geom_names_expr=[".*_collision"],
    contype={
        r"^(trunk_collision|head_collision)$": 3,
        ".*_collision": 1,
    },
    conaffinity={
        r"^(trunk_collision|head_collision)$": 2,
        ".*_collision": 0,
    },
    condim={r"^(left|right)_foot_collision$": 3, ".*_collision": 1},
    priority={r"^(left|right)_foot_collision$": 1},
    friction={r"^(left|right)_foot_collision$": (1.0,)},
)


# Get-up tasks: preserve every link's ground contact, and allow exactly
# head-trunk plus the head/left-foot/right-foot clique. Bit 0 is floor,
# bit 1 is head-trunk, bit 2 is shared by the head and the two soles.
# 【解读】起身需要更多身体接触；行走模型不因此自动增加碰撞几何。
XGODUCK_GETUP_COLLISION = replace(
    XGODUCK_COLLISION,
    contype={
        r"^head_collision$": 7,
        r"^trunk_collision$": 3,
        r"^(left|right)_foot_collision$": 5,
        ".*_collision": 1,
    },
    conaffinity={
        r"^head_collision$": 6,
        r"^trunk_collision$": 2,
        r"^(left|right)_foot_collision$": 4,
        ".*_collision": 0,
    },
)

# HLS1910 identification (sts3215 firmware). max_velocity=100 disables the
# firmware goal-slew so speed comes from voltage + back-EMF.
````

src/mjlab_microduck/robot/xgoduck_constants.py｜原文件第 121–217 行（含新增中文注释）

````python
# kp_fw=5 matches the real Feetech P. BAM converts XML <position> to motor;
# XML kp is only a viewer companion.
# 【解读】指定 HLS1910 舵机模型、电压和指令延迟；passive_ 关节不由舵机控制。
actuators = BacklashEncoderBamActuatorCfg(
    json_path=str(_HLS1910_JSON),
    target_names_expr=(r"^(?!passive_).*",),
    kp_fw=5.0,
    vin_range=(7.4, 8.0),
    vin_drop_gain_range=(0.0, 0.2),
    vin_min=7.0,  # sag floor below sampled vin (7.4–8.0) so load can still drop V
    # mjlab applies delay through this buffer, not BAM JSON command_delay.
    # Every XgoDuck task uses 0–6 physics steps at 5 ms = 0–30 ms.
    delay_min_lag=0,
    delay_max_lag=6,
)


# 【解读】关闭没有名字的几何体碰撞，避免绕过按名字配置的碰撞规则。
def _disable_unnamed_geoms(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """CollisionCfg looks up geoms by name, so unnamed collision meshes leak."""
    for geom in spec.geoms:
        if not geom.name:
            geom.contype = 0
            geom.conaffinity = 0
    return spec


# 【解读】加载行走背隙 XML，返回 MuJoCo 的机器人描述。
def get_walk_spec() -> mujoco.MjSpec:
    return _disable_unnamed_geoms(mujoco.MjSpec.from_file(str(XGODUCK_WALK_BACKLASH_XML)))


# 【解读】加载起身模型的完整身体描述。
def get_standup_spec() -> mujoco.MjSpec:
    return _disable_unnamed_geoms(mujoco.MjSpec.from_file(str(XGODUCK_SITSTAND_BACKLASH_XML)))


# Shared backlash-servo defaults: 0–6 physics steps for every XgoDuck task.
# 【解读】行走舵机默认配置；最终延迟还会在任务注册函数中覆盖。
_walk_actuators = BacklashEncoderBamActuatorCfg(
    json_path=str(_HLS1910_JSON),
    target_names_expr=(r"^(?!passive_).*",),
    kp_fw=5.0,
    vin_range=(7.4, 8.0),
    vin_drop_gain_range=(0.0, 0.2),
    vin_min=7.0,
    delay_min_lag=0,
    delay_max_lag=6,
)

# 【解读】把 Walk XML、HOME、碰撞和舵机组装成一份机器人配置。
XGODUCK_WALK_ROBOT_CFG = EntityCfg(
    spec_fn=get_walk_spec,
    init_state=XGODUCK_WALK_HOME_FRAME,
    collisions=(XGODUCK_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        # Walk: 0–6 physics steps at 5 ms = 0–30 ms.
        actuators=(replace(_walk_actuators, delay_min_lag=0, delay_max_lag=6),),
        soft_joint_pos_limit_factor=0.9,
    ),
)

XGODUCK_STANDUP_ROBOT_CFG = EntityCfg(
    spec_fn=get_standup_spec,
    init_state=deepcopy(XGODUCK_WALK_HOME_FRAME),
    collisions=(XGODUCK_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)


# 【解读】加载坐站任务使用的完整身体描述。
def get_sitstand_spec() -> mujoco.MjSpec:
    return _disable_unnamed_geoms(mujoco.MjSpec.from_file(str(XGODUCK_SITSTAND_BACKLASH_XML)))


# SitStand needs full-body contacts with the same ±1.5° gear play as Walk.
_sitstand_home = deepcopy(XGODUCK_HOME_FRAME)
_sitstand_home.joint_pos = {
    r"^passive_.*_backlash$": 0.0,
    **{r"^(?!passive_)" + pattern.lstrip("^"): value
       for pattern, value in XGODUCK_HOME_FRAME.joint_pos.items()},
}
XGODUCK_SITSTAND_ROBOT_CFG = deepcopy(XGODUCK_STANDUP_ROBOT_CFG)
XGODUCK_SITSTAND_ROBOT_CFG.spec_fn = get_sitstand_spec
XGODUCK_SITSTAND_ROBOT_CFG.init_state = _sitstand_home
XGODUCK_SITSTAND_ROBOT_CFG.articulation.actuators = (deepcopy(_walk_actuators),)


# 【解读】在起身身体描述上保留翻滚任务自己的躯干重心。
def get_roulade_spec() -> mujoco.MjSpec:
    """Keep the legacy Roulade trunk CoM independent of the Walk model tuning."""
    spec = get_standup_spec()
    trunk = spec.body("trunk_base")
    ipos = list(trunk.ipos)
    ipos[0] = -0.01327575578150381
    trunk.ipos = ipos
    return spec


XGODUCK_ROULADE_ROBOT_CFG = deepcopy(XGODUCK_STANDUP_ROBOT_CFG)
XGODUCK_ROULADE_ROBOT_CFG.spec_fn = get_roulade_spec
XGODUCK_ROULADE_ROBOT_CFG.articulation.actuators = (deepcopy(_walk_actuators),)
````


#### 13.1.7 xgoduck_walk_rewards.py：行走奖励：鼓励合适的抬脚时间

在库的离地时间奖励上加一个中间高、两端低的奖励，并统计关节越限数。

路径：src/mjlab_microduck/tasks/xgoduck_walk_rewards.py；原文件 77 行；原源码 SHA-256：fd9f142ffd22ef0f4b82345fed1b0ddf14812d59b1dcea54f7b0abcc401f12f3。

先看这里：

1. air_time_center_bonus：0.125–0.30 秒之间才有额外奖励，中点 0.2125 秒得到最高 0.5 分/脚。

2. feet_air_time_centered：保留原奖励，并按速度命令决定是否加额外奖励；站立时不鼓励无意义抬脚。

3. joint_pos_soft_limit_count：每个越过软限位的舵机关节计 1；任务权重为 -1，两个越限关节原始贡献 -2，随后按控制 dt 缩放。

src/mjlab_microduck/tasks/xgoduck_walk_rewards.py｜原文件第 1–77 行（含新增中文注释）

````python
"""Reward shaping specific to XgoDuck velocity tasks."""
from __future__ import annotations

import torch


# 【解读】给每只脚的离地时长加抛物线奖励：合适区间中点最高，边界及区间外为零。
def air_time_center_bonus(
    air_time: torch.Tensor,
    threshold_min: float = 0.125,
    threshold_max: float = 0.30,
    center_bonus: float = 0.5,
) -> torch.Tensor:
    """Per-foot bonus, zero at/outside the old strict interval endpoints.

    The original binary reward remains the base. A parabolic bump adds
    center_bonus at the midpoint and tends to zero at both endpoints.
    """
    if threshold_max <= threshold_min:
        raise ValueError("threshold_max must exceed threshold_min")
    if center_bonus < 0:
        raise ValueError("center_bonus must be nonnegative")
    midpoint = (threshold_min + threshold_max) * 0.5
    half_width = (threshold_max - threshold_min) * 0.5
    # 【解读】两个条件都满足才有额外奖励；端点使用严格不等号。
    in_range = (air_time > threshold_min) & (air_time < threshold_max)
    bump = (1.0 - ((air_time - midpoint) / half_width).square()).clamp(min=0.0)
    return bump * in_range * center_bonus


# 【解读】保留库的离地时间奖励，再加中间奖励；按速度命令过滤不需要迈步的情况。
def feet_air_time_centered(
    env,
    sensor_name: str,
    threshold_min: float = 0.125,
    threshold_max: float = 0.30,
    command_name: str | None = None,
    command_threshold: float = 0.5,
    center_bonus: float = 0.5,
) -> torch.Tensor:
    """Keep the upstream base, command gate and air-time logging; add a bump."""
    from mjlab.tasks.velocity.mdp.rewards import feet_air_time

    base = feet_air_time(
        env,
        sensor_name=sensor_name,
        threshold_min=threshold_min,
        threshold_max=threshold_max,
        command_name=command_name,
        command_threshold=command_threshold,
    )
    current_air_time = env.scene[sensor_name].data.current_air_time
    assert current_air_time is not None
    bonus = air_time_center_bonus(
        current_air_time, threshold_min, threshold_max, center_bonus
    ).sum(dim=1)
    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        if command is not None:
            active = (
                torch.linalg.vector_norm(command[:, :2], dim=1)
                + command[:, 2].abs()
            ) > command_threshold
            bonus = bonus * active
    return base + bonus

# 【解读】选中关节越过软限位就计 1；按环境累加越限关节数量。
def joint_pos_soft_limit_count(env, asset_cfg) -> torch.Tensor:
    """Return one per selected joint strictly outside its soft position limits.

    Penalty magnitude is independent of excess distance. The reward term uses
    weight -1, so two violating servo joints contribute -2 before dt scaling.
    """
    asset = env.scene[asset_cfg.name]
    limits = asset.data.soft_joint_pos_limits
    assert limits is not None
    position = asset.data.joint_pos[:, asset_cfg.joint_ids]
    lower = limits[:, asset_cfg.joint_ids, 0]
    upper = limits[:, asset_cfg.joint_ids, 1]
    # 【解读】低于下限或高于上限都算越限；等于边界不算。
    outside = (position < lower) | (position > upper)
    return outside.to(position.dtype).sum(dim=-1)
````


#### 13.1.8 mdp.py：函数工具箱：把配置变成实际计算

实现奖励、观测、命令、重置和课程函数；只在被配置引用时执行，文件顶部补丁在导入时安装。

路径：src/mjlab_microduck/tasks/mdp.py；原文件 7,600 行；原源码 SHA-256：c6c62eaaba49872eaa1114cfff5070a1aa1973c0e6966643065dba07dcdc7b18。

先看这里：

1. 优先读速度命令、IMU、足部传感器、BAM 随机化和背隙观测；其他任务函数也完整收录。

2. Tensor 可理解为一张批量数字表：常见第一维是环境编号；sum(dim=1) 常把同一环境的关节或足部项合并。

3. 文件有两次 pose_target_match 定义，后面的定义覆盖前面的；这里保留真实源码。

4. _safe_compute_returns 先调用原方法，再清理异常数；原方法已经可能做过优势标准化，不能按旧英文注释理解成“标准化前清理”。

| 原行号 | 主要内容 |

| --- | --- |

| 1–157 | 导入时安装数值/导出补丁，随后定义主动舵机关节索引。 |

| 158–3174 | 重置、关节约束，以及起身、蹲下、触地等任务奖励。 |

| 3175–3708 | 负载、BAM 增益/摩擦、质量惯量随机化与训练课程。 |

| 3709–4227 | 重力与 IMU 观测、站立评分、姿态权重。 |

| 4228–4737 | 各种开局状态、动作冻结和延迟扰动。 |

| 4738–5431 | 速度命令、朝向命令、姿态命令；本课主要看速度和姿态命令类。 |

| 5432–6035 | 头部/身体奖励、足部安全观测、姿态课程与重心随机化。 |

| 6036–6483 | 踢球和原地旋转任务函数。 |

| 6484–6572 | 背隙关节匹配及位置/速度反馈；本课重点。 |

| 6573–7600 | 坐站切换、前翻滚和贴地重置。 |

src/mjlab_microduck/tasks/mdp.py｜原文件第 1–120 行（含新增中文注释）

````python
"""MDP functions for microduck tasks"""

import math
from dataclasses import dataclass as _dataclass

import numpy as np
import torch
from typing import TYPE_CHECKING, Optional
import mujoco

from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.reward_manager import RewardManager as _RewardManager
from mjlab.entity import Entity
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp import observations as _velocity_obs
from mjlab.managers.command_manager import CommandTerm
from mjlab.managers import CommandTermCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.utils.lab_api.math import matrix_from_quat, wrap_to_pi, quat_apply, quat_from_angle_axis
from rsl_rl.algorithms.ppo import PPO as _PPO

# ---------------------------------------------------------------------------
# Patch 1: RewardManager.compute — sanitize NaN rewards before they enter the
# PPO buffer.  mjlab computes rewards BEFORE resetting environments, so any
# reward term operating on a NaN physics state returns NaN.  That NaN
# propagates: NaN reward → NaN advantage → NaN loss → NaN gradient →
# NaN/negative std → crash in torch.normal on the next mini-batch.
# ---------------------------------------------------------------------------
_orig_reward_compute = _RewardManager.compute

# 【解读】先调用原奖励计算，再清理奖励和累计指标中的异常数字。
def _nan_safe_reward_compute(self, dt: float) -> torch.Tensor:
    result = _orig_reward_compute(self, dt)
    # _episode_sums is updated inside compute() before nan_to_num can act.
    # Sanitize in-place so per-term metrics don't show NaN.
    for key in self._episode_sums:
        torch.nan_to_num_(self._episode_sums[key], nan=0.0)
    return torch.nan_to_num(result, nan=0.0)

_RewardManager.compute = _nan_safe_reward_compute

# ---------------------------------------------------------------------------
# Patch 2: PPO.compute_returns — sanitize advantages before normalization.
# At a sudden curriculum step (e.g. reward weight ×2.5) the value function is
# badly wrong: all TD errors shift by the same amount, std(advantages) → tiny,
# and (A − mean) / (std + 1e-8) → huge.  That blows up the gradient for std,
# which the optimizer then pushes below zero.  Zeroing NaN/Inf advantages
# before normalization keeps them in a safe range.
# ---------------------------------------------------------------------------
_orig_compute_returns = _PPO.compute_returns

# 【解读】先执行原 PPO 回报计算，再将优势和回报中的 NaN/Inf 置零；实际发生在原方法之后。
def _safe_compute_returns(self, obs) -> None:
    _orig_compute_returns(self, obs)
    st = self.storage
    torch.nan_to_num_(st.advantages, nan=0.0, posinf=0.0, neginf=0.0)
    torch.nan_to_num_(st.returns,    nan=0.0, posinf=0.0, neginf=0.0)

_PPO.compute_returns = _safe_compute_returns

# Patch 3 (ActorCritic._update_distribution std-clamp) was REMOVED in the mjlab
# 1.3.0 migration: rsl_rl 5.0.1 refactored the policy (no ActorCritic class; the
# distribution now lives in rsl_rl.modules.distribution). It was a defensive
# band-aid against std going negative/NaN (microban runs fine without it). If
# std-blowup recurs under 1.3.0, reinstate it against the new GaussianDistribution.

print("[mdp] Patches 1-2 active: NaN-safe reward/advantage")

# ---------------------------------------------------------------------------
# Patch 4: exporter_utils.get_base_metadata — the new microduck model has
# passive joints (jaw linkage closed via equality constraints) that are part
# of the articulation but have no XML actuator.  The upstream exporter
# iterates robot.joint_names (16) and indexes joint_name_to_ctrl_id (14),
# crashing with KeyError on passive_*.  Filter passive joints out of the
# exported metadata so policies stay consistent with the 14-dim action space.
# ---------------------------------------------------------------------------
from mjlab.rl import exporter_utils as _exporter_utils  # noqa: E402
from mjlab.envs.mdp.actions import JointPositionAction as _JointAction  # noqa: E402
from mjlab.envs.mdp.actions import JointPositionActionCfg as _JointActionCfg  # noqa: E402
from mjlab.envs.mdp.events import push_by_setting_velocity as _push_by_setting_velocity  # noqa: E402

# 【解读】导出时只保留主动舵机关节，保证元数据和 14 维动作一致。
def _get_base_metadata_no_passive(env, run_path):
    robot = env.scene["robot"]
    joint_action = env.action_manager.get_term("joint_pos")
    assert isinstance(joint_action, _JointAction)
    full_names = list(robot.joint_names)
    keep_idx = [i for i, n in enumerate(full_names) if not n.startswith("passive_")]
    joint_names = [full_names[i] for i in keep_idx]
    joint_name_to_ctrl_id = {a.target.split("/")[-1]: a.id for a in robot.spec.actuators}
    ctrl_ids = [joint_name_to_ctrl_id[n] for n in joint_names]
    stiffness = env.sim.mj_model.actuator_gainprm[ctrl_ids, 0]
    damping = -env.sim.mj_model.actuator_biasprm[ctrl_ids, 2]
    default_jp = robot.data.default_joint_pos[0].cpu().tolist()
    return {
        "run_path": run_path,
        "joint_names": joint_names,
        "joint_stiffness": stiffness.tolist(),
        "joint_damping": damping.tolist(),
        "default_joint_pos": [default_jp[i] for i in keep_idx],
        "command_names": list(env.command_manager.active_terms),
        "observation_names": env.observation_manager.active_terms["actor"],
        "action_scale": joint_action._scale[0].cpu().tolist()
        if isinstance(joint_action._scale, torch.Tensor)
        else joint_action._scale,
    }

_exporter_utils.get_base_metadata = _get_base_metadata_no_passive
# The velocity runner imports this function by value before tasks load. Keep
# automatic checkpoint exports consistent with scripts/export.py as well.
from mjlab.tasks.velocity.rl import runner as _velocity_runner  # noqa: E402

_velocity_runner.get_base_metadata = _get_base_metadata_no_passive

print("[mdp] Patch 4 active: ONNX export filters passive_* joints")

if TYPE_CHECKING:
    from mjlab.viewer.debug_visualizer import DebugVisualizer


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

````

src/mjlab_microduck/tasks/mdp.py｜原文件第 121–240 行（含新增中文注释）

````python
# Name patterns matching the 4 neck/head actuated joints. Used by head_pose
# tracking reward and by UniformPoseCommand asset hookups.
_NECK_JOINT_PATTERNS = [r".*neck_pitch.*", r".*head_pitch.*", r".*head_yaw.*", r".*head_roll.*"]


# 【解读】按名字找到主动舵机关节并缓存索引，避免被动关节插入后选错列。
def _servo_joint_ids(env: "ManagerBasedRlEnv", asset: Entity) -> list:
    """Entity-local indices of the servo (non-``passive_``) joints, cached.

    All joint-index-based reward/event params in this module (``joint_indices``,
    ``target_overrides``, qpos-column math) are written against the canonical
    14-servo layout. On models with extra unactuated joints — backlash hinges,
    roller wheels, the jaw linkage, all named ``passive_*`` — the entity joint
    array is wider and interleaved, so raw indices would select the wrong
    joints. Index through this list to recover the servo-only view; on plain
    models it is the identity.
    """
    cache = env.__dict__.setdefault("_servo_joint_ids_cache", {})
    key = id(asset)
    ids = cache.get(key)
    if ids is None:
        ids, _ = asset.find_joints(r"^(?!passive_).*")
        cache[key] = ids
    return ids


# 【解读】只取主动舵机关节的位置列。
def _servo_joint_pos(env: "ManagerBasedRlEnv", asset: Entity) -> torch.Tensor:
    return asset.data.joint_pos[:, _servo_joint_ids(env, asset)]


# 【解读】只取主动舵机关节的速度列。
def _servo_joint_vel(env: "ManagerBasedRlEnv", asset: Entity) -> torch.Tensor:
    return asset.data.joint_vel[:, _servo_joint_ids(env, asset)]


# 【解读】只取主动舵机关节的 HOME 参考角度。
def _servo_default_joint_pos(env: "ManagerBasedRlEnv", asset: Entity) -> torch.Tensor:
    return asset.data.default_joint_pos[:, _servo_joint_ids(env, asset)]


# 【解读】重置机器人时给一个前向初速度，供需要这种开局的任务使用。
def reset_with_forward_velocity(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    velocity_range: tuple[float, float] = (0.3, 0.8),
    fraction_stages: list[dict] | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Warm-start a fraction of reset environments with a random forward velocity.

    The robot spawns already moving in its body-forward direction, so it first
    discovers what coasting at speed feels like. The fraction decreases over
    training, forcing it to progressively earn that speed from rest.

    Args:
        velocity_range: (min, max) forward speed in m/s.
        fraction_stages: list of {"step": int, "fraction": float} dicts, sorted by step.
            The fraction active at the current training step is used.
            Example: [{"step":0,"fraction":0.8}, {"step":2000*24,"fraction":0.0}]
        asset_cfg: robot entity config.
    """
    if fraction_stages is None:
        fraction_stages = [{"step": 0, "fraction": 0.8}]

    # Determine current fraction from training step
    step = env.common_step_counter
    fraction = fraction_stages[0]["fraction"]
    for stage in fraction_stages:
        if step >= stage["step"]:
            fraction = stage["fraction"]

    if len(env_ids) == 0 or fraction <= 0.0:
        return

    n_warmstart = max(1, int(len(env_ids) * fraction))
    perm = torch.randperm(len(env_ids), device=env.device)[:n_warmstart]
    warmstart_ids = env_ids[perm]

    lo, hi = velocity_range
    vx = lo + torch.rand(n_warmstart, device=env.device) * (hi - lo)

    # Build horizontal forward direction from yaw only — ignoring pitch/roll.
    # IMPORTANT: read quaternion from qpos, NOT from root_link_quat_w.
    # root_link_quat_w reads xquat which requires sim.forward() to be current.
    # After reset_base writes a new yaw to qpos, xquat is still stale (old episode).
    # qpos is updated immediately by write_root_pose, so it's always fresh.
    asset: Entity = env.scene[asset_cfg.name]
    qpos_q_adr = asset.data.indexing.free_joint_q_adr[3:7]  # quat indices in qpos
    q = asset.data.data.qpos[warmstart_ids][:, qpos_q_adr]  # (n, 4) [w, x, y, z]
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    forward_world = torch.stack([torch.cos(yaw), torch.sin(yaw), torch.zeros_like(yaw)], dim=-1)

    velocities = torch.zeros(n_warmstart, 6, device=env.device)
    velocities[:, :3] = vx.unsqueeze(-1) * forward_world

    asset.write_root_link_velocity_to_sim(velocities, env_ids=warmstart_ids)

    # Spin wheels to match forward velocity — prevents instantaneous no-slip braking.
    # Wheel radius = 0.0175 m (measured).
    # All 4 wheels spin at +ω for forward motion (verified by test_wheel_direction.py).
    _WHEEL_RADIUS = 0.0175
    all_wheel_ids, _ = asset.find_joints(r"^passive_.*")

    if all_wheel_ids:
        joint_pos = asset.data.joint_pos[warmstart_ids].clone()
        joint_vel = asset.data.joint_vel[warmstart_ids].clone()
        omega = vx / _WHEEL_RADIUS  # (n,) rad/s, positive = forward
        joint_vel[:, all_wheel_ids] = omega.unsqueeze(-1).expand(-1, len(all_wheel_ids))
        asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=warmstart_ids)


# 【解读】重置动作历史，避免新一局被上一局的动作差值影响。
def reset_action_history(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
):
    """
    Reset cached action history for environments that are being reset.
    This is critical for action rate and acceleration penalty terms.

    This function should be called in the post_reset callback or at episode termination.

    Args:
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 241–360 行（含新增中文注释）

````python
        env: The environment
        env_ids: Indices of environments being reset
        asset_cfg: Asset configuration
    """
    if len(env_ids) == 0:
        return

    asset: Entity = env.scene[asset_cfg.name]

    # Reset leg action rate cache
    if hasattr(env, '_prev_leg_actions'):
        # Set to current action (or zero if no action yet)
        if hasattr(env, 'action_manager') and env.action_manager.action is not None:
            leg_joint_indices = list(range(0, 5)) + list(range(9, 14))
            env._prev_leg_actions[env_ids] = env.action_manager.action[env_ids][:, leg_joint_indices]
        else:
            env._prev_leg_actions[env_ids] = 0.0

    # Reset neck action rate cache
    if hasattr(env, '_prev_neck_actions'):
        if hasattr(env, 'action_manager') and env.action_manager.action is not None:
            neck_joint_indices = list(range(5, 9))
            env._prev_neck_actions[env_ids] = env.action_manager.action[env_ids][:, neck_joint_indices]
        else:
            env._prev_neck_actions[env_ids] = 0.0

    # Reset leg action acceleration cache
    if hasattr(env, '_prev_leg_actions_for_acc'):
        if hasattr(env, 'action_manager') and env.action_manager.action is not None:
            leg_joint_indices = list(range(0, 5)) + list(range(9, 14))
            current_action = env.action_manager.action[env_ids][:, leg_joint_indices]
            env._prev_leg_actions_for_acc[env_ids] = current_action
            env._prev_prev_leg_actions_for_acc[env_ids] = current_action
        else:
            env._prev_leg_actions_for_acc[env_ids] = 0.0
            env._prev_prev_leg_actions_for_acc[env_ids] = 0.0

    # Reset neck action acceleration cache
    if hasattr(env, '_prev_neck_actions_for_acc'):
        if hasattr(env, 'action_manager') and env.action_manager.action is not None:
            neck_joint_indices = list(range(5, 9))
            current_action = env.action_manager.action[env_ids][:, neck_joint_indices]
            env._prev_neck_actions_for_acc[env_ids] = current_action
            env._prev_prev_neck_actions_for_acc[env_ids] = current_action
        else:
            env._prev_neck_actions_for_acc[env_ids] = 0.0
            env._prev_prev_neck_actions_for_acc[env_ids] = 0.0

    # Reset joint velocity cache for joint accelerations
    if hasattr(asset.data, '_prev_joint_vel'):
        # Get current joint velocities for reset environments
        joint_vel = asset.data.joint_vel[env_ids, :][:, asset_cfg.joint_ids]
        asset.data._prev_joint_vel[env_ids] = joint_vel

    # Reset contact frequency tracking
    if hasattr(env, '_contact_change_count'):
        env._contact_change_count[env_ids] = 0.0
    if hasattr(env, '_contact_change_timer'):
        env._contact_change_timer[env_ids] = 0.0
    if hasattr(env, '_prev_contacts_for_freq'):
        if "feet_ground_contact" in env.scene.sensors:
            contacts = env.scene.sensors["feet_ground_contact"].data.found[env_ids, :2]
            env._prev_contacts_for_freq[env_ids] = contacts

    # Reset foot force smoothness tracking
    if hasattr(env, '_prev_foot_forces'):
        if "feet_ground_contact" in env.scene.sensors:
            forces = env.scene.sensors["feet_ground_contact"].data.found[env_ids, :2].squeeze(-1)
            env._prev_foot_forces[env_ids] = forces

    # Reset actuator torque rate tracking
    if hasattr(env, '_prev_actuator_forces'):
        env._prev_actuator_forces[env_ids] = asset.data.actuator_force[env_ids].clone()


# 【解读】计算关节加速度平方和；配负权重时惩罚突然加速。
def joint_accelerations_l2(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """
    Penalize joint accelerations using L2 squared norm.
    Joint accelerations are computed using finite differences of joint velocities.

    Args:
        env: The environment
        asset_cfg: Asset configuration

    Returns:
        Penalty tensor of shape (num_envs,) - sum of squared joint accelerations
    """
    asset: Entity = env.scene[asset_cfg.name]

    # Get current joint velocities
    joint_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]

    # Get previous joint velocities (stored in asset data)
    # Note: This assumes the environment stores previous joint velocities
    if not hasattr(asset.data, '_prev_joint_vel'):
        # Initialize on first call
        asset.data._prev_joint_vel = joint_vel.clone()
        return torch.zeros(env.num_envs, device=env.device)

    # Compute joint accelerations using finite differences
    dt = env.step_dt
    joint_acc = (joint_vel - asset.data._prev_joint_vel) / dt

    # Store current velocities for next step
    asset.data._prev_joint_vel = joint_vel.clone()

    # Return L2 squared norm
    return torch.sum(torch.square(joint_acc), dim=1)


# 【解读】计算腿部相邻动作差的平方和，鼓励动作连续。
def leg_action_rate_l2(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """
    Penalize the rate of change of leg actions (action_t - action_{t-1}).
    Leg joints are indices 0-4 and 9-13 (10 joints total).

    Args:
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 361–480 行（含新增中文注释）

````python
        env: The environment
        asset_cfg: Asset configuration

    Returns:
        Penalty tensor of shape (num_envs,)
    """
    # Get leg joint indices
    leg_joint_indices = list(range(0, 5)) + list(range(9, 14))

    # Get current and previous actions for leg joints only
    # Actions are stored in env (assuming the action is available)
    if not hasattr(env, 'action_manager'):
        return torch.zeros(env.num_envs, device=env.device)

    # Get the joint position action
    actions = env.action_manager.action
    if actions.shape[1] < 14:
        return torch.zeros(env.num_envs, device=env.device)

    leg_actions = actions[:, leg_joint_indices]

    if not hasattr(env, '_prev_leg_actions'):
        env._prev_leg_actions = leg_actions.clone()
        return torch.zeros(env.num_envs, device=env.device)

    action_rate = leg_actions - env._prev_leg_actions
    env._prev_leg_actions = leg_actions.clone()

    return torch.sum(torch.square(action_rate), dim=1)


# 【解读】计算颈部相邻动作差的平方和，减少抖动。
def neck_action_rate_l2(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """
    Penalize the rate of change of neck actions (action_t - action_{t-1}).
    Neck joints are indices 5-8 (4 joints total).

    Args:
        env: The environment
        asset_cfg: Asset configuration

    Returns:
        Penalty tensor of shape (num_envs,)
    """
    # Get neck joint indices
    neck_joint_indices = list(range(5, 9))

    # Get current and previous actions for neck joints only
    if not hasattr(env, 'action_manager'):
        return torch.zeros(env.num_envs, device=env.device)

    actions = env.action_manager.action
    if actions.shape[1] < 14:
        return torch.zeros(env.num_envs, device=env.device)

    neck_actions = actions[:, neck_joint_indices]

    if not hasattr(env, '_prev_neck_actions'):
        env._prev_neck_actions = neck_actions.clone()
        return torch.zeros(env.num_envs, device=env.device)

    action_rate = neck_actions - env._prev_neck_actions
    env._prev_neck_actions = neck_actions.clone()

    return torch.sum(torch.square(action_rate), dim=1)


# 【解读】计算腿部动作的二阶变化，减少忽快忽慢的指令。
def leg_action_acceleration_l2(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """
    Penalize leg action accelerations (action_t - 2*action_{t-1} + action_{t-2}).
    Leg joints are indices 0-4 and 9-13 (10 joints total).

    Args:
        env: The environment
        asset_cfg: Asset configuration

    Returns:
        Penalty tensor of shape (num_envs,)
    """
    # Get leg joint indices
    leg_joint_indices = list(range(0, 5)) + list(range(9, 14))

    if not hasattr(env, 'action_manager'):
        return torch.zeros(env.num_envs, device=env.device)

    actions = env.action_manager.action
    if actions.shape[1] < 14:
        return torch.zeros(env.num_envs, device=env.device)

    leg_actions = actions[:, leg_joint_indices]

    if not hasattr(env, '_prev_leg_actions_for_acc'):
        env._prev_leg_actions_for_acc = leg_actions.clone()
        env._prev_prev_leg_actions_for_acc = leg_actions.clone()
        return torch.zeros(env.num_envs, device=env.device)

    action_acc = leg_actions - 2 * env._prev_leg_actions_for_acc + env._prev_prev_leg_actions_for_acc

    env._prev_prev_leg_actions_for_acc = env._prev_leg_actions_for_acc.clone()
    env._prev_leg_actions_for_acc = leg_actions.clone()

    return torch.sum(torch.square(action_acc), dim=1)


# 【解读】计算颈部动作的二阶变化，减少指令抖动。
def neck_action_acceleration_l2(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """
    Penalize neck action accelerations (action_t - 2*action_{t-1} + action_{t-2}).
    Neck joints are indices 5-8 (4 joints total).

    Args:
        env: The environment
        asset_cfg: Asset configuration

    Returns:
        Penalty tensor of shape (num_envs,)
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 481–600 行（含新增中文注释）

````python
    """
    # Get neck joint indices
    neck_joint_indices = list(range(5, 9))

    if not hasattr(env, 'action_manager'):
        return torch.zeros(env.num_envs, device=env.device)

    actions = env.action_manager.action
    if actions.shape[1] < 14:
        return torch.zeros(env.num_envs, device=env.device)

    neck_actions = actions[:, neck_joint_indices]

    if not hasattr(env, '_prev_neck_actions_for_acc'):
        env._prev_neck_actions_for_acc = neck_actions.clone()
        env._prev_prev_neck_actions_for_acc = neck_actions.clone()
        return torch.zeros(env.num_envs, device=env.device)

    action_acc = neck_actions - 2 * env._prev_neck_actions_for_acc + env._prev_prev_neck_actions_for_acc

    env._prev_prev_neck_actions_for_acc = env._prev_neck_actions_for_acc.clone()
    env._prev_neck_actions_for_acc = neck_actions.clone()

    return torch.sum(torch.square(action_acc), dim=1)


# 【解读】根据身体状态判断每个环境是否处于倒地状态。
def _fallen_mask(
    env: ManagerBasedRlEnv,
    asset,
    gate_z_below: float,
    gate_tilt_above_deg: float,
) -> torch.Tensor:
    """Per-env float mask: 1.0 where the robot counts as FALLEN — trunk height
    below `gate_z_below` OR tilt beyond `gate_tilt_above_deg`. Used to gate the
    recovery rewards so they only steer while actually fallen and contribute
    exactly zero during clean walking (no walk tax / bounce farming)."""
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    quat = asset.data.root_link_quat_w
    # cos(tilt) = R22 = 1 - 2(qx² + qy²)
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    fallen = (z < gate_z_below) | (cos_tilt < math.cos(math.radians(gate_tilt_above_deg)))
    return fallen.float()


# 【解读】直立条件下才使用离地时间奖励，避免倒地摆腿刷分。
def feet_air_time_upright(
    env: ManagerBasedRlEnv,
    gate_tilt_above_deg: float = 40.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    **air_time_kwargs,
) -> torch.Tensor:
    """velocity template feet_air_time, zeroed while FALLEN (tilt > gate).

    velstand: a robot lying on its trunk can still tap its feet rhythmically
    through the air-time window — the observed "lies there shaking a leg"
    exploit. Air time is only meaningful upright.
    """
    from mjlab.tasks.velocity.mdp import feet_air_time as _template_air_time
    reward = _template_air_time(env, **air_time_kwargs)
    asset: Entity = env.scene[asset_cfg.name]
    upright = 1.0 - _fallen_mask(env, asset, 0.0, gate_tilt_above_deg)
    return reward * upright


# 【解读】恢复与直立部分的辅助函数；只有相应配置引用它时才执行。
def upright_progress(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Potential-based upright shaping: Δcos(tilt) per step.

    Pays for PROGRESS toward upright, charges for progress toward fallen, and
    pays exactly ZERO for holding any pose — so no state can farm it (the gated
    state-reward it replaces was farmed from sitting, lying flat, and a
    head-tripod lean across three velstand runs). Potential-based shaping is
    policy-invariant (Ng et al.): it accelerates learning of recovery without
    creating new optima. A full prone→stand recovery collects Δ≈+1 total
    (× weight); a fall costs the same on the way down.
    """
    asset: Entity = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    cos_tilt = torch.nan_to_num(
        1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2), nan=1.0
    )
    if not hasattr(env, "_upright_potential_prev"):
        env._upright_potential_prev = cos_tilt.clone()
    # Freshly reset envs: no spurious delta from the previous episode's pose.
    fresh = env.episode_length_buf <= 1
    env._upright_potential_prev[fresh] = cos_tilt[fresh]
    delta = cos_tilt - env._upright_potential_prev
    env._upright_potential_prev = cos_tilt.clone()
    return delta


# 【解读】恢复与直立部分的辅助函数；只有相应配置引用它时才执行。
def height_progress(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    ceiling: float = 0.115,
) -> torch.Tensor:
    """Potential-based height shaping: Δ min(trunk z, ceiling) per step.

    The z-axis companion to ``upright_progress`` (velstand crouch-endpoint
    lesson): the last mile of a recovery — extending the knees out of a deep
    crouch — is mostly a HEIGHT change at modest tilt, exactly where the
    Gaussian upright/pose rewards are flat and Δcos(tilt) is tiny. Rising pays,
    falling charges, holding pays zero, so gait bobbing nets zero and nothing
    can farm it. Capped at ``ceiling`` (just below full-stand trunk z ≈ 0.117)
    so hopping above stance height pays nothing extra.
    """
    asset: Entity = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    pot = torch.clamp(z, max=ceiling)
    if not hasattr(env, "_height_potential_prev"):
        env._height_potential_prev = pot.clone()
    fresh = env.episode_length_buf <= 1
    env._height_potential_prev[fresh] = pot[fresh]
    delta = pot - env._height_potential_prev
    env._height_potential_prev = pot.clone()
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 601–720 行（含新增中文注释）

````python
    return delta


# 【解读】恢复与直立部分的辅助函数；只有相应配置引用它时才执行。
def fallen_state_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    gate_tilt_above_deg: float = 40.0,
    release_tilt_below_deg: float | None = None,
    release_z_above: float | None = None,
) -> torch.Tensor:
    """1.0 while FALLEN (weight it negative): a flat per-step tax on staying
    down. Without it, lying still is ~0/step while attempting recovery costs
    action-rate/torque penalties — waiting for the fallen_too_long recycle was
    the rational policy. (Penalties on bad states are safe; it's POSITIVE
    rewards gated on bad states that get farmed.)

    With ``release_*`` set, the tax has HYSTERESIS (velstand crouch-endpoint
    lesson): a fall arms it and it keeps paying until the robot is genuinely
    up (tilt < release_tilt AND z > release_z), not merely under the arming
    gate. Without it, a crouch just below the 40° gate is a zero-cost rest
    state — recoveries learned to park there instead of finishing the stand.
    Arms only on a genuine fall, so gait-cycle tilt wobble is never taxed."""
    asset: Entity = env.scene[asset_cfg.name]
    fallen = _fallen_mask(env, asset, 0.0, gate_tilt_above_deg).bool()
    if release_tilt_below_deg is None:
        return fallen.float()
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    up = cos_tilt > math.cos(math.radians(release_tilt_below_deg))
    if release_z_above is not None:
        up &= z > release_z_above
    if not hasattr(env, "_fallen_tax_armed"):
        env._fallen_tax_armed = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
    fresh = env.episode_length_buf <= 1
    env._fallen_tax_armed[fresh] = False
    env._fallen_tax_armed |= fallen
    env._fallen_tax_armed &= ~up
    return env._fallen_tax_armed.float()


# 【解读】恢复与直立部分的辅助函数；只有相应配置引用它时才执行。
def recovery_success(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    fallen_tilt_deg: float = 40.0,
    min_fallen_s: float = 0.5,
    up_tilt_deg: float = 25.0,
    up_z: float = 0.105,
) -> torch.Tensor:
    """One-shot bounty on a COMPLETED recovery: fires on the frame where an env
    that has been fallen (tilt > fallen_tilt for ≥ min_fallen_s) becomes
    genuinely upright (tilt < up_tilt AND trunk z > up_z). Hysteresis: re-arms
    only by being fallen again, so oscillating around the gate pays nothing.
    Gives the sparse-but-strong endpoint gradient the dense gated terms lack.
    """
    asset: Entity = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    fallen = cos_tilt < math.cos(math.radians(fallen_tilt_deg))
    up = (cos_tilt > math.cos(math.radians(up_tilt_deg))) & (z > up_z)
    if not hasattr(env, "_recovery_fallen_s"):
        env._recovery_fallen_s = torch.zeros(env.num_envs, device=env.device)
        env._recovery_armed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    fresh = env.episode_length_buf <= 1
    env._recovery_fallen_s[fresh] = 0.0
    env._recovery_armed[fresh] = False
    env._recovery_fallen_s = torch.where(
        fallen, env._recovery_fallen_s + env.step_dt, torch.zeros_like(env._recovery_fallen_s)
    )
    env._recovery_armed |= env._recovery_fallen_s >= min_fallen_s
    fired = env._recovery_armed & up
    env._recovery_armed &= ~fired
    return fired.float()


# 【解读】恢复与直立部分的辅助函数；只有相应配置引用它时才执行。
def body_upright_linear(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    gate_z_below: float | None = None,
    gate_tilt_above_deg: float = 40.0,
) -> torch.Tensor:
    """Linear reward for body uprightness — provides gradient at every tilt angle.

    Returns +1 when fully upright, 0 when horizontal (prone/supine), -1 when inverted.
    Unlike flat_orientation (Gaussian), this has non-zero gradient everywhere, so the
    robot always has a signal to rotate toward upright even when starting from prone.

    Computed as the z-component of the body's local Z-axis expressed in world frame,
    which equals R[2,2] = 1 - 2*(qx² + qy²) for quaternion [w, x, y, z].
    """
    asset: Entity = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w  # (N, 4): [w, x, y, z]
    qx = quat[:, 1]
    qy = quat[:, 2]
    reward = 1.0 - 2.0 * (qx * qx + qy * qy)
    if gate_z_below is not None:
        # Recovery-gated variant (velstand): active only while fallen, exactly
        # zero during clean walking so it can't dilute the tracking rewards.
        reward = reward * _fallen_mask(env, asset, gate_z_below, gate_tilt_above_deg)
    return reward


# 【解读】恢复与直立部分的辅助函数；只有相应配置引用它时才执行。
def body_upright_gaussian(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.1,
) -> torch.Tensor:
    """Gaussian reward on tilt magnitude — sharp pull toward fully vertical.

    Complements ``body_upright_linear`` (which is ``cos(tilt)`` and whose
    gradient ``sin(tilt)`` *vanishes* at the target). This Gaussian's
    gradient is non-zero near vertical and tapers as you move away, so it
    creates a strong differential pull in the regime where the linear
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 721–840 行（含新增中文注释）

````python
    version is weakest.

    Uses ``2*(qx² + qy²) = 1 - cos(tilt) ≈ tilt²/2`` as a tilt-squared
    proxy and applies ``exp(-tilt²/std²)``. Default std=0.1 rad ≈ 5.7°.
    """
    asset: Entity = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    qx = quat[:, 1]
    qy = quat[:, 2]
    tilt_sq = 2.0 * (qx * qx + qy * qy)  # ≈ 1 − cos(tilt); small-angle: tilt²/2
    return torch.exp(-tilt_sq / (std * std))


# 【解读】恢复与直立部分的辅助函数；只有相应配置引用它时才执行。
def upright_gaussian_at_height(
    env: ManagerBasedRlEnv,
    std: float,
    height_low: float,
    height_high: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """``body_upright_gaussian`` weighted by smoothstep on trunk z.

    Full Gaussian-upright reward when ``z >= height_high``, zero when
    ``z <= height_low``, smoothstep in between. Use this when the upright
    incentive should only apply at the target standing height — otherwise
    the policy can find a "crouch low and vertical" local optimum that
    collects upright reward without ever rising.
    """
    asset = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    qx = quat[:, 1]
    qy = quat[:, 2]
    tilt_sq = 2.0 * (qx * qx + qy * qy)
    upright_g = torch.exp(-tilt_sq / (std * std))
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    t = torch.clamp((z - height_low) / max(height_high - height_low, 1e-6), 0.0, 1.0)
    smooth = t * t * (3.0 - 2.0 * t)
    return upright_g * smooth


# 【解读】恢复与直立部分的辅助函数；只有相应配置引用它时才执行。
def body_ang_vel_at_height(
    env: ManagerBasedRlEnv,
    height_low: float,
    height_high: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    tilt_full_deg: float | None = None,
    tilt_zero_deg: float = 45.0,
) -> torch.Tensor:
    """Trunk ``sum(ω_xy²)`` penalty gated by trunk z (and optionally tilt).

    Height-gated arrival damper: zero below ``height_low`` (ground recovery —
    flips/rolls need large trunk rotation and must stay free), full above
    ``height_high``. Same formula as mjlab's body_angular_velocity_penalty
    (world-frame ω_xy, z-rotation free) but returns the gated POSITIVE cost;
    use a negative weight.

    ``tilt_full_deg`` (optional but STRONGLY recommended): additionally gate
    by tilt — full cost only when tilt ≤ tilt_full_deg, zero when
    ≥ tilt_zero_deg, smoothstep between. LESSON (2026-07 run that broke
    front-recovery): with a height gate alone, the final straighten of a
    bent-over rise (tilt 60°→0 happening INSIDE the z gate) is itself a
    large trunk rotation — taxing it builds a reward wall right before the
    finish, and the policy parks bent-over below the gate instead. With the
    tilt gate, the approach TO vertical is free; only residual wobble
    AROUND vertical (the overshoot→tip→retry oscillation) is damped.
    """
    asset = env.scene[asset_cfg.name]
    ang_vel = asset.data.body_link_ang_vel_w[:, asset_cfg.body_ids, :].squeeze(1)
    cost = torch.sum(torch.square(ang_vel[:, :2]), dim=1)
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    t = torch.clamp((z - height_low) / max(height_high - height_low, 1e-6), 0.0, 1.0)
    gate = t * t * (3.0 - 2.0 * t)
    if tilt_full_deg is not None:
        quat = asset.data.root_link_quat_w
        cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
        tilt_deg = torch.rad2deg(torch.acos(cos_tilt.clamp(-1.0, 1.0)))
        s = torch.clamp(
            (tilt_zero_deg - tilt_deg) / max(tilt_zero_deg - tilt_full_deg, 1e-6),
            0.0,
            1.0,
        )
        gate = gate * (s * s * (3.0 - 2.0 * s))
    return cost * gate


# 【解读】恢复与直立部分的辅助函数；只有相应配置引用它时才执行。
def standing_composite_score(
    env: ManagerBasedRlEnv,
    target_height: float,
    height_std: float,
    upright_std: float,
    pose_std: float,
    joint_indices: list,
    target_overrides: Optional[dict] = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Smooth multiplicative goal-state score (product of three Gaussians).

    Returns ``height_score * upright_score * pose_score``, each ∈ [0, 1].
    Because the factors *multiply*, a deficiency in any one term collapses
    the whole reward — the policy can't claim 80% of this by being perfect
    on 2-of-3. Gradient is non-zero everywhere, so the score works during
    the rise (not just at the goal like a binary bonus would).

    Use to break Nash-equilibrium compromises (e.g., a "lean trunk at the
    right height" basin that satisfies the additive rewards' partial sums).
    """
    asset = env.scene[asset_cfg.name]

    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    height_score = torch.exp(-((z - target_height) / height_std) ** 2)

    quat = asset.data.root_link_quat_w
    qx = quat[:, 1]
    qy = quat[:, 2]
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 841–960 行（含新增中文注释）

````python
    tilt_sq = 2.0 * (qx * qx + qy * qy)
    upright_score = torch.exp(-tilt_sq / (upright_std * upright_std))

    target = _servo_default_joint_pos(env, asset).clone()
    if target_overrides:
        for idx, val in target_overrides.items():
            target[:, idx] = val
    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    target = target[:, joint_indices]
    pose_err_sq = ((joint_pos - target) ** 2).mean(dim=-1)
    pose_score = torch.exp(-pose_err_sq / (pose_std * pose_std))

    return height_score * upright_score * pose_score


# 【解读】恢复与直立部分的辅助函数；只有相应配置引用它时才执行。
def standing_success_bonus(
    env: ManagerBasedRlEnv,
    target_height: float,
    height_tol: float,
    upright_threshold: float,
    pose_tol: float,
    joint_indices: list,
    target_overrides: Optional[dict] = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Binary bonus: 1.0 iff height, uprightness AND pose are all within tol.

    Creates a discrete goal-state attractor that gradient-based pose/upright/
    height rewards can't fully match by themselves. Surrounding compromises
    (lean trunk to balance head-forward CoM, park 1cm short of target z,
    etc.) collect partial gradient credit but ZERO bonus — the bonus is
    available only at the true goal state, so it changes the policy's
    relative preference once the rest of the rewards have brought it close.
    """
    asset = env.scene[asset_cfg.name]

    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    height_ok = (z - target_height).abs() <= height_tol

    quat = asset.data.root_link_quat_w
    qx = quat[:, 1]
    qy = quat[:, 2]
    upright = 1.0 - 2.0 * (qx * qx + qy * qy)
    upright_ok = upright >= upright_threshold

    target = _servo_default_joint_pos(env, asset).clone()
    if target_overrides:
        for idx, val in target_overrides.items():
            target[:, idx] = val
    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    target = target[:, joint_indices]
    pose_err = (joint_pos - target).abs().max(dim=-1).values  # tightest joint
    pose_ok = pose_err <= pose_tol

    return (height_ok & upright_ok & pose_ok).float()


# 【解读】恢复与直立部分的辅助函数；只有相应配置引用它时才执行。
def com_upward_velocity(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    max_height: float = 0.08,
    gate_z_below: float | None = None,
    gate_tilt_above_deg: float = 40.0,
    max_vz: float | None = None,
) -> torch.Tensor:
    """Reward upward CoM velocity to incentivize dynamic standup motion.

    Gated by height: only active while the CoM is below `max_height` (the
    standing target). Once standing, the reward is zero so the robot has no
    incentive to keep squatting to farm upward-velocity reward.

    ``max_vz`` (optional): cap the rewarded velocity. Uncapped, the reward is
    proportional to vz, which pays MORE per step for an explosive launch —
    a violent-rise incentive. With a cap, any rise ≥ max_vz earns the same,
    so the gentlest rise that reaches the cap is optimal (the |a_z| penalty
    then picks the smooth one). The bootstrap property is preserved: any
    upward motion still pays immediately.
    """
    asset: Entity = env.scene[asset_cfg.name]
    # nan_to_num: MuJoCo can produce NaN on contact instability; treat as z=0
    com_z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    below_target = (com_z < max_height).float()
    reward = torch.clamp(vz, min=0.0, max=max_vz) * below_target
    if gate_z_below is not None:
        # Recovery-gated (velstand): without the gate this pays for dip-and-rise
        # during gait whenever the trunk crosses max_height → bounce incentive.
        reward = reward * _fallen_mask(env, asset, gate_z_below, gate_tilt_above_deg)
    return reward


# 【解读】恢复与直立部分的辅助函数；只有相应配置引用它时才执行。
def fallen_too_long(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    gate_z_below: float = 0.10,
    gate_tilt_above_deg: float = 40.0,
    max_duration_s: float = 5.0,
) -> torch.Tensor:
    """Terminate envs that have been continuously FALLEN for `max_duration_s`.

    For envs that mix walking with fall recovery (velstand): the fell_over
    termination gets disabled by curriculum so the policy can attempt recovery,
    but without a backstop a failed recovery farms recovery-reward for the whole
    20 s episode, starving the walk of data (audit: ~25% walking share). This
    gives every fall a fair recovery window, then recycles the env.
    """
    asset: Entity = env.scene[asset_cfg.name]
    fallen = _fallen_mask(env, asset, gate_z_below, gate_tilt_above_deg).bool()
    if not hasattr(env, "_fallen_timer_s"):
        env._fallen_timer_s = torch.zeros(env.num_envs, device=env.device)
    # Freshly reset envs start with a clean timer.
    env._fallen_timer_s[env.episode_length_buf <= 1] = 0.0
    env._fallen_timer_s = torch.where(
        fallen, env._fallen_timer_s + env.step_dt, torch.zeros_like(env._fallen_timer_s)
    )
    return env._fallen_timer_s >= max_duration_s
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 961–1080 行（含新增中文注释）

````python


# 【解读】检查机器人状态是否包含非有限数；返回需要结束的环境标记。
def robot_state_is_nan(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    sensor_names: tuple[str, ...] = (),
) -> torch.Tensor:
    """Terminate environments where MuJoCo produced NaN joint positions.

    MuJoCo's contact solver can overflow to NaN under extreme penetration or
    impulse (e.g. robot landing at high velocity). A NaN simulation state
    propagates into observations, corrupting the policy network weights.

    Terminating immediately resets the environment before the cascade spreads:
    - The observation returned to the runner is from the valid reset state.
    - NaN rewards are avoided on subsequent steps.

    Note: the reward at THIS terminal step may still be NaN from the simulation;
    mjlab computes rewards before resetting (see manager_based_rl_env.py step()).
    Our custom reward functions guard against NaN internally with nan_to_num,
    but standard mjlab rewards can still be NaN here. One NaN reward is
    tolerable because done=True prevents it propagating backward through GAE.

    Couvre TOUT l'état physique, pas seulement joint_pos : la divergence du
    contact fait souvent exploser le FREE-JOINT de base (position/orientation/
    vitesse) ou les ROUES passives, pas les joints actionnés. Ces quantités
    alimentent des termes d'obs critic (base_lin_vel, base_ang_vel,
    projected_gravity, wheel_vel) ; si on ne les surveille pas, l'env ne se
    reset pas et le NaN atteint l'obs → le check_nan de rsl_rl tue tout
    l'entraînement. On teste la non-finitude (NaN ET inf, l'inf devenant NaN en
    aval lors de la normalisation de projected_gravity).
    """
    asset: Entity = env.scene[asset_cfg.name]
    d = asset.data
    bad = ~torch.isfinite(d.joint_pos).all(dim=1)
    bad |= ~torch.isfinite(d.joint_vel).all(dim=1)
    bad |= ~torch.isfinite(d.root_link_pos_w).all(dim=1)
    bad |= ~torch.isfinite(d.root_link_quat_w).all(dim=1)
    bad |= ~torch.isfinite(d.root_link_lin_vel_w).all(dim=1)
    bad |= ~torch.isfinite(d.root_link_ang_vel_w).all(dim=1)

    # Contact FORCES can blow up a step before qpos/qvel do: MuJoCo resolves a
    # degenerate contact into an inf/NaN impulse while the integrated state is
    # still finite. That force feeds the critic-only `foot_contact_forces` obs
    # (sign(F)*log1p(|F|)), which the state checks above do NOT cover — so the
    # env was not reset and the NaN reached the runner's check_nan, killing the
    # whole run (crash 2026-08-21, Velocity2-Rough-Backlash with hfield slopes).
    for name in sensor_names:
        if name not in env.scene.sensors:
            continue
        force = getattr(env.scene.sensors[name].data, "force", None)
        if force is not None:
            bad |= ~torch.isfinite(force).flatten(start_dim=1).all(dim=1)
    return bad


# 【解读】恢复与直立部分的辅助函数；只有相应配置引用它时才执行。
def root_height_below(
    env: ManagerBasedRlEnv,
    min_height: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Terminate when the trunk drops below ``min_height`` in world z.

    Utilisé par roller_slope comme « tombé dans le vide » : le terrain a un
    plat de sortie au bas de la rampe, donc une descente normale ne passe
    jamais sous le niveau du plat de sortie le plus bas. Choisir min_height
    en dessous de ce niveau => la terminaison ne se déclenche que si le robot
    quitte le solide et chute dans le vide. Indépendant de la géométrie exacte
    de la rampe (longueur/pente).
    """
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.root_link_pos_w[:, 2] < min_height


# 【解读】恢复与直立部分的辅助函数；只有相应配置引用它时才执行。
def descent_speed_reward(
    env: ManagerBasedRlEnv,
    cap: float = 0.8,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Récompense la vitesse d'avance vers le BAS de la pente (monde +x).

    La rampe descend en +x, donc la vitesse linéaire monde en x mesure la
    progression de descente. Plafonnée à ``cap`` m/s : encourage à se laisser
    glisser sans pousser à dévaler de plus en plus vite. Nulle si le robot
    recule/remonte (vx < 0). Sans cette récompense, l'optimum est de rester
    immobile et droit (le robot « freine » au lieu de glisser). NaN-safe.
    """
    asset: Entity = env.scene[asset_cfg.name]
    vx = torch.nan_to_num(
        asset.data.root_link_lin_vel_w[:, 0], nan=0.0, posinf=0.0, neginf=0.0
    )
    return torch.clamp(vx, min=0.0, max=cap)


# 【解读】蹲下与滑行部分的辅助函数；只有相应配置引用它时才执行。
def reset_rolling_entry(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    speed_range: tuple = (0.25, 0.45),
    wheel_radius: float = 0.0175,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Départ en ROULEMENT sans glissement (élan aux roues).

    Tire une vitesse d'avance v par env ; met la vitesse LINÉAIRE de base (x
    monde) = v ET la vitesse de ROTATION des 4 roues passives = v / r, donc
    ω·r = v => zéro glissement au contact. Évite l'à-coup de l'ancienne poussée
    base-seule (base qui bouge, roues immobiles = patinage brutal au 1er pas).
    À exécuter APRÈS reset_base (qui pose la base ; ne plus lui donner de
    velocity_range).
    """
    asset: Entity = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = int(env_ids.shape[0])
    lo, hi = speed_range
    v = torch.rand(n, device=env.device) * (hi - lo) + lo  # (n,) vitesse avant

    # Vitesse de base (monde) : uniquement +x.
    root_vel = torch.zeros(n, 6, device=env.device)
    root_vel[:, 0] = v
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 1081–1200 行（含新增中文注释）

````python
    asset.write_root_link_velocity_to_sim(root_vel, env_ids=env_ids)

    # Rotation des 4 roues passives = v / r (positif = avant, cf. wheel_speed).
    wheel_ids = []
    for name in ("passive_LF_?wheel", "passive_LR_?wheel", "passive_RF_?wheel", "passive_RR_?wheel"):
        ids, _ = asset.find_joints(name)
        wheel_ids.append(ids[0])
    wheel_ids_t = torch.tensor(wheel_ids, device=env.device)
    omega = (v / wheel_radius).unsqueeze(1).repeat(1, len(wheel_ids))  # (n, 4)
    asset.write_joint_velocity_to_sim(omega, joint_ids=wheel_ids_t, env_ids=env_ids)


# 【解读】蹲下与滑行部分的辅助函数；只有相应配置引用它时才执行。
def wheel_glide_reward(
    env: ManagerBasedRlEnv,
    cap_speed: float = 0.35,
    wheel_radius: float = 0.0175,
) -> torch.Tensor:
    """Récompense le ROULEMENT des roues vers l'avant (glisse), plafonné.

    Contrairement à descent_speed (vitesse de la BASE, qu'on peut atteindre en
    "courant"/poussant), on récompense la rotation des ROUES passives = vraie
    glisse par roulement. Indépendant de toute commande (la tâche pente a une
    commande nulle : la glisse vient de la gravité). Plafonné à ``cap_speed``
    (m/s de vitesse de roulement) -> AUCUNE incitation à accélérer au-delà ; nul
    si les roues reculent (remontée). NaN-safe.
    """
    asset: Entity = env.scene["robot"]
    lf, _ = asset.find_joints("passive_LF_?wheel")
    lr, _ = asset.find_joints("passive_LR_?wheel")
    rf, _ = asset.find_joints("passive_RF_?wheel")
    rr, _ = asset.find_joints("passive_RR_?wheel")
    vel = asset.data.joint_vel
    # Les 4 roues tournent en positif pour l'avant (cf. wheel_speed_reward).
    omega = (vel[:, lf[0]] + vel[:, lr[0]] + vel[:, rf[0]] + vel[:, rr[0]]) / 4.0
    speed = torch.nan_to_num(omega * wheel_radius, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.clamp(speed, min=0.0, max=cap_speed)


# 【解读】恢复与直立部分的辅助函数；只有相应配置引用它时才执行。
def is_alive(env: ManagerBasedRlEnv) -> torch.Tensor:
    """
    Reward for staying alive (not terminated)

    Args:
        env: The environment

    Returns:
        Reward tensor of shape (num_envs,) - ones for all envs
    """
    return torch.ones(env.num_envs, device=env.device)


# 【解读】恢复与直立部分的辅助函数；只有相应配置引用它时才执行。
def com_height_target(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    target_height_min: float = 0.1,
    target_height_max: float = 0.15,
) -> torch.Tensor:
    """
    Reward for keeping the center of mass within a target height range.
    Returns positive reward when in range, negative penalty when outside.

    Args:
        env: The environment
        asset_cfg: Asset configuration
        target_height_min: Minimum target height for CoM (meters)
        target_height_max: Maximum target height for CoM (meters)

    Returns:
        Reward tensor of shape (num_envs,)
    """
    asset: Entity = env.scene[asset_cfg.name]

    # Height above terrain spawn origin (world z minus terrain z).
    # env_origins[:, 2] is 0 for flat ground, so this is safe unconditionally.
    # nan_to_num: MuJoCo can produce NaN on contact instability; treat as z=0
    # so the penalty is finite (small, since 0 is near the target range).
    com_height = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )

    # Reward when in range, penalty when outside
    # Use smooth penalty that increases quadratically with distance from range
    below_min = com_height < target_height_min
    above_max = com_height > target_height_max
    in_range = ~(below_min | above_max)

    # Compute penalties for being outside range
    penalty_below = torch.square(com_height - target_height_min) * below_min.float()
    penalty_above = torch.square(com_height - target_height_max) * above_max.float()

    # Reward: +1 when in range, -squared_distance when outside
    reward = in_range.float() - (penalty_below + penalty_above)

    return reward


# 【解读】蹲下与滑行部分的辅助函数；只有相应配置引用它时才执行。
def crouch_height_target(
    phase: torch.Tensor,
    height_low: float,
    height_high: float,
    hold_lo: float = 0.375,
    hold_hi: float = 0.625,
) -> torch.Tensor:
    """Cible de hauteur du tronc « en trapèze » le long de la phase [0,1).

    phase ∈ [0, hold_lo)      : descente   height_high -> height_low
    phase ∈ [hold_lo, hold_hi): palier      height_low   (la glisse accroupie)
    phase ∈ [hold_hi, 1.0)    : remontée    height_low  -> height_high

    Args:
        phase: (B,) phase par env, dans [0, 1).
        height_low: hauteur du tronc accroupi (m).
        height_high: hauteur du tronc debout (m).
        hold_lo, hold_hi: bornes du palier bas en fraction de phase.
    Returns:
        (B,) hauteur-cible en mètres.
    """
    descend = phase < hold_lo
    hold = (phase >= hold_lo) & (phase < hold_hi)

````

src/mjlab_microduck/tasks/mdp.py｜原文件第 1201–1320 行（含新增中文注释）

````python
    frac_d = phase / hold_lo
    t_descend = height_high + (height_low - height_high) * frac_d

    t_hold = torch.full_like(phase, height_low)

    frac_r = (phase - hold_hi) / (1.0 - hold_hi)
    t_rise = height_low + (height_high - height_low) * frac_r

    return torch.where(descend, t_descend, torch.where(hold, t_hold, t_rise))


# 【解读】蹲下与滑行部分的辅助函数；只有相应配置引用它时才执行。
def crouch_glide_reward_from_values(
    com_height: torch.Tensor,
    cmd_cos: torch.Tensor,
    cmd_sin: torch.Tensor,
    height_low: float,
    height_high: float,
    hold_lo: float = 0.375,
    hold_hi: float = 0.625,
    std: float = 0.02,
) -> torch.Tensor:
    """Récompense gaussienne du suivi de la cible de hauteur (fonction pure).

    Décode la phase depuis [cos, sin] puis compare la hauteur mesurée à la
    cible-trapèze. Retourne exp(-((h - cible)/std)^2) ∈ (0, 1].
    """
    phase = (torch.atan2(cmd_sin, cmd_cos) / (2 * torch.pi)) % 1.0
    target = crouch_height_target(phase, height_low, height_high, hold_lo, hold_hi)
    return torch.exp(-((com_height - target) / std) ** 2)


# 【解读】蹲下与滑行部分的辅助函数；只有相应配置引用它时才执行。
def crouch_glide_height_by_phase(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    height_low: float = 0.075,
    height_high: float = 0.11,
    hold_lo: float = 0.375,
    hold_hi: float = 0.625,
    std: float = 0.02,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward principale : suit la cible de hauteur du tronc le long de la phase.

    La hauteur du CoM est calculée comme dans `com_height_target` (world z moins
    l'origine du terrain, nan->0). La phase provient de la commande GroundPick.
    """
    asset: Entity = env.scene[asset_cfg.name]
    com_height = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    cmd = env.command_manager.get_command(command_name)
    return crouch_glide_reward_from_values(
        com_height, cmd[:, 0], cmd[:, 1],
        height_low, height_high, hold_lo, hold_hi, std,
    )


# 【解读】蹲下与滑行部分的辅助函数；只有相应配置引用它时才执行。
def forward_speed_reward(
    env: ManagerBasedRlEnv,
    vel_ref: float = 0.2,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Récompense la vitesse avant du tronc (conserver l'élan / ne pas freiner).

    Indépendante de la commande (la commande porte la phase, pas la vitesse).
    tanh(clamp(vx, 0)/vel_ref) → sature à ~1, ne récompense jamais reculer.
    """
    asset: Entity = env.scene[asset_cfg.name]
    vx = asset.data.root_link_lin_vel_b[:, 0]
    return torch.tanh(torch.clamp(vx, min=0.0) / vel_ref)


# 【解读】蹲下与滑行部分的辅助函数；只有相应配置引用它时才执行。
def crouch_pose_blend(
    phase: torch.Tensor,
    descent_end: float,
    hold_end: float,
    rise_end: float,
) -> torch.Tensor:
    """Blend 0..1 le long de la phase [0,1) — 0 = pose debout, 1 = pose accroupie.

    [0, descent_end)      : 0 -> 1  (se baisser)
    [descent_end, hold_end): 1      (bas / accroupi)
    [hold_end, rise_end)  : 1 -> 0  (se lever)
    [rise_end, 1.0)       : 0       (haut / debout, repos)
    """
    b = torch.zeros_like(phase)
    descend = phase < descent_end
    b = torch.where(descend, phase / descent_end, b)
    low = (phase >= descent_end) & (phase < hold_end)
    b = torch.where(low, torch.ones_like(phase), b)
    rise = (phase >= hold_end) & (phase < rise_end)
    b = torch.where(rise, 1.0 - (phase - hold_end) / (rise_end - hold_end), b)
    return b


# 【解读】蹲下与滑行部分的辅助函数；只有相应配置引用它时才执行。
def _crouch_pose_error(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    crouch_pose: dict,
    descent_end: float,
    hold_end: float,
    rise_end: float,
    stand_pose: Optional[dict] = None,
):
    """(cur, target) joint tensors for the phase-interpolated crouch pose.

    Target interpolates per joint STAND <-> crouch_pose by the 4-segment blend
    b(phase) in [0,1] (0 = standing, 1 = crouch). STAND is `stand_pose` where
    given, else the model DEFAULT (HOME). Joints are resolved BY NAME so the
    passive-wheel interspersing on the roller robot never shifts an index.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    phase = (torch.atan2(cmd[:, 1], cmd[:, 0]) / (2 * torch.pi)) % 1.0  # (B,)
    blend = crouch_pose_blend(phase, descent_end, hold_end, rise_end)   # (B,) 0..1

    names = list(crouch_pose.keys())
    ids = [int(asset.find_joints([n])[0][0]) for n in names]
    default = asset.data.default_joint_pos[:, ids]                     # (B,k)
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 1321–1440 行（含新增中文注释）

````python

    stand = default.clone()                                            # source pose
    if stand_pose:
        for j, n in enumerate(names):
            if n in stand_pose:
                stand[:, j] = stand_pose[n]
    crouch = torch.tensor(
        [crouch_pose[n] for n in names], device=env.device, dtype=default.dtype
    ).unsqueeze(0)                                                     # (1,k)

    target = stand + blend.unsqueeze(-1) * (crouch - stand)           # (B,k)
    cur = asset.data.joint_pos[:, ids]                                # (B,k)
    return cur, target


# 【解读】蹲下与滑行部分的辅助函数；只有相应配置引用它时才执行。
def crouch_glide_pose_by_phase(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    crouch_pose: Optional[dict] = None,
    stand_pose: Optional[dict] = None,
    std: float = 0.4,
    descent_end: float = 0.10,
    hold_end: float = 0.50,
    rise_end: float = 0.60,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Gaussian match to a phase-interpolated joint pose (stand <-> crouch).

    Directive reward: tells the robot the exact joint configuration to be in at
    each phase. Standing back up (target = stand_pose) is rewarded exactly like
    crouching (target = crouch_pose) — symmetric by construction.
    """
    cur, target = _crouch_pose_error(
        env, asset_cfg, command_name, crouch_pose or {},
        descent_end, hold_end, rise_end, stand_pose,
    )
    return torch.exp(-((cur - target) / std) ** 2).mean(dim=-1)


# 【解读】蹲下与滑行部分的辅助函数；只有相应配置引用它时才执行。
def crouch_glide_pose_l1(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    crouch_pose: Optional[dict] = None,
    stand_pose: Optional[dict] = None,
    descent_end: float = 0.10,
    hold_end: float = 0.50,
    rise_end: float = 0.60,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """L1 bootstrap toward the phase-interpolated crouch pose (negative penalty).

    Constant gradient everywhere — gives the policy a direction to the target
    pose even when the Gaussian above has saturated to ~0 far from it.
    """
    cur, target = _crouch_pose_error(
        env, asset_cfg, command_name, crouch_pose or {},
        descent_end, hold_end, rise_end, stand_pose,
    )
    return -(cur - target).abs().mean(dim=-1)


# 【解读】蹲下与滑行部分的辅助函数；只有相应配置引用它时才执行。
def crouch_forward_lean(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    target_pitch: float = 0.08,
    std: float = 0.1,
    descent_end: float = 0.10,
    hold_end: float = 0.50,
    rise_end: float = 0.60,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("trunk_base",)),
) -> torch.Tensor:
    """Léger penché AVANT du tronc pendant l'accroupi (gaté par le blend crouch).

    Contre la bascule arrière induite par la flexion rapide des hanches. Proxy de
    pitch = projected_gravity_b[:,0] (positif = vers l'avant, vérifié). La porte
    (blend) vaut 1 pendant descente+bas, 0 debout → ne biaise QUE l'accroupi.
    target_pitch petit = "de très peu".
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    phase = (torch.atan2(cmd[:, 1], cmd[:, 0]) / (2 * torch.pi)) % 1.0
    gate = crouch_pose_blend(phase, descent_end, hold_end, rise_end)
    lean = asset.data.projected_gravity_b[:, 0]
    return gate * torch.exp(-((lean - target_pitch) ** 2) / std ** 2)


# 【解读】关节与接触约束部分的辅助函数；只有相应配置引用它时才执行。
def neck_joint_vel_l2(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """
    Penalize neck joint velocities to keep head stable.
    Neck joints are indices 5-8 (4 joints total).

    Args:
        env: The environment
        asset_cfg: Asset configuration

    Returns:
        Penalty tensor of shape (num_envs,)
    """
    asset: Entity = env.scene[asset_cfg.name]

    # Get neck joint indices (neck_pitch, head_pitch, head_yaw, head_roll).
    # Servo view: passive_* joints (backlash, wheels) don't shift the indices.
    neck_joint_indices = list(range(5, 9))
    joint_vel = _servo_joint_vel(env, asset)
    neck_joint_vel = joint_vel[:, neck_joint_indices]

    # Return L2 squared norm of neck joint velocities
    return torch.sum(torch.square(neck_joint_vel), dim=1)


# 【解读】关节与接触约束部分的辅助函数；只有相应配置引用它时才执行。
def leg_joint_vel_l2(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """
    Penalize leg joint velocities to encourage smoother, less dynamic motion.
    Leg joints are indices 0-4 and 9-13 (10 joints total).

    Args:
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 1441–1560 行（含新增中文注释）

````python
        env: The environment
        asset_cfg: Asset configuration

    Returns:
        Penalty tensor of shape (num_envs,)
    """
    asset: Entity = env.scene[asset_cfg.name]

    # Get leg joint indices (left hip-ankle: 0-4, right hip-ankle: 9-13).
    # Servo view: passive_* joints (backlash, wheels) don't shift the indices.
    leg_joint_indices = list(range(0, 5)) + list(range(9, 14))
    joint_vel = _servo_joint_vel(env, asset)
    leg_joint_vel = joint_vel[:, leg_joint_indices]

    # Return L2 squared norm of leg joint velocities
    return torch.sum(torch.square(leg_joint_vel), dim=1)

_NECK_JOINT_CFG = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*(neck|head).*",))
_HIP_PITCH_KNEE_CFG = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*(hip_pitch|knee).*",))
_ROLLER_FEET_SITE_CFG = SceneEntityCfg("robot", site_names=("left_foot", "right_foot"))


# 【解读】关节与接触约束部分的辅助函数；只有相应配置引用它时才执行。
def feet_flat_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _ROLLER_FEET_SITE_CFG,
    sensor_name: str | None = None,
) -> torch.Tensor:
    """Penalize foot sites not being parallel to the ground.

    The foot site frame has Z+ pointing up when flat. We project a unit gravity
    vector (pointing down) into each foot site's local frame. When flat, gravity
    maps to [0,0,-1] in site frame (xy=0, penalty=0). Any tilt rotates Z away
    from world-up, giving nonzero xy components.

    Max value ≈ 2.0 per foot (foot fully sideways), total ≈ 4.0.

    When ``sensor_name`` is given, each foot's penalty is GATED by that foot's own
    ground contact: the airborne (swing) foot is free to tilt, only the stance
    blade is asked to stay flat (so its wheels keep gripping). Without this gate
    the penalty punishes the recovery-foot lift a stride needs — it is minimised
    by keeping BOTH blades flat on the ground, i.e. the swizzle. Assumes the site
    order (left, right) matches the sensor slot order (ankle_l_v1,
    ankle_r_v1) — both left-first in this model.

    Bug note: must normalize gravity PER ENV with dim=-1. Using torch.norm()
    without dim computes a scalar over all envs × 3 dims, making the vector
    ~1/sqrt(num_envs) in magnitude → penalty ~num_envs times too small.
    """
    from mjlab.utils.lab_api.math import quat_apply_inverse
    import torch.nn.functional as F

    asset: Entity = env.scene[asset_cfg.name]
    gravity_w_n = F.normalize(asset.data.gravity_vec_w, dim=-1)  # (B, 3), unit vector per env

    foot_quats = asset.data.site_quat_w[:, asset_cfg.site_ids, :]  # (B, N_feet, 4)
    per_foot = torch.zeros(env.num_envs, foot_quats.shape[1], device=env.device)
    for i in range(foot_quats.shape[1]):
        proj = quat_apply_inverse(foot_quats[:, i, :], gravity_w_n)  # (B, 3)
        per_foot[:, i] = torch.sum(torch.square(proj[:, :2]), dim=1)  # xy² only

    if sensor_name is not None:
        from mjlab.sensor import ContactSensor
        sensor: ContactSensor = env.scene[sensor_name]
        contact_time = sensor.data.current_contact_time  # (B, N_feet)
        assert contact_time is not None
        per_foot = per_foot * (contact_time > 0.0).float()

    return per_foot.sum(dim=1)


# 【解读】关节与接触约束部分的辅助函数；只有相应配置引用它时才执行。
def feet_tiptoe_alignment(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _ROLLER_FEET_SITE_CFG,
    command_name: str = "twist",
    command_threshold: float = 0.01,
) -> torch.Tensor:
    """Reward each foot site's local x-axis pointing downward — tiptoe stance.

    When flat, foot site x points roughly forward (horizontal). Pitching the
    foot forward (heel up, toe down) rotates x toward world -Z. We reward the
    z-component of the foot x-axis being -1 (perfectly downward).

    Per foot: alignment ∈ [-1, 1], summed over both feet ∈ [-2, 2].

    Gated on |vel_cmd_xy| > command_threshold so the policy isn't required to
    stand on tiptoes at rest — only while walking. The companion
    feet_flat_penalty is NOT used in this task; the two would fight.
    """
    asset: Entity = env.scene[asset_cfg.name]
    quats = asset.data.site_quat_w[:, asset_cfg.site_ids, :]  # (B, N, 4) [w, x, y, z]
    w, qx, qy, qz = quats[:, :, 0], quats[:, :, 1], quats[:, :, 2], quats[:, :, 3]
    x_axis_z = 2.0 * (qx * qz - w * qy)  # (B, N) — z-component of local x-axis in world
    alignment = (-x_axis_z).sum(dim=-1)  # +1 per foot when pointing straight down

    cmd = env.command_manager.get_command(command_name)
    cmd_mag = torch.linalg.norm(cmd[:, :2], dim=1)
    active = (cmd_mag > command_threshold).float()
    return alignment * active


# 【解读】关节与接触约束部分的辅助函数；只有相应配置引用它时才执行。
def hip_pitch_knee_vel_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _HIP_PITCH_KNEE_CFG,
) -> torch.Tensor:
    """Penalize hip_pitch and knee joint velocities (L2 squared).

    Walking requires rapid oscillation of these sagittal-plane joints.
    Skating uses hip_roll laterally and glides with minimal sagittal movement.
    This penalizes the oscillation without preventing static balance adjustments.
    """
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)


# 【解读】关节与接触约束部分的辅助函数；只有相应配置引用它时才执行。
def neck_joint_pos_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _NECK_JOINT_CFG,
    pattern: str = r".*(neck|head).*",
) -> torch.Tensor:
    """Penalize neck/head joint position deviation from default (L2 squared).
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 1561–1680 行（含新增中文注释）

````python

    Uses find_joints() every call to avoid stale cached indices when the same
    SceneEntityCfg singleton is reused across robots with different joint layouts
    (e.g. walk robot vs rollers robot where passive wheels shift neck indices).

    ``pattern`` sélectionne les joints comptés (défaut : toute la nuque + la tête).
    La tâche spin passe un motif qui EXCLUT `head_yaw`, pour laisser la tête servir
    de volant d'inertie au lancement de la rotation.
    """
    asset: Entity = env.scene[asset_cfg.name]
    # Exclude passive_* joints (backlash hinges also contain "neck"/"head").
    if not pattern.startswith(r"^(?!passive_)"):
        pattern = r"^(?!passive_)" + pattern.lstrip("^")
    joint_ids, _ = asset.find_joints(pattern)
    error = asset.data.joint_pos[:, joint_ids] - asset.data.default_joint_pos[:, joint_ids]
    return torch.sum(torch.square(error), dim=1)


# 【解读】关节与接触约束部分的辅助函数；只有相应配置引用它时才执行。
def joint_torques_l2(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """
    Penalize actuator forces (torques) to encourage energy-efficient motion.

    Args:
        env: The environment
        asset_cfg: Asset configuration

    Returns:
        Penalty tensor of shape (num_envs,) - sum of squared actuator forces
    """
    asset: Entity = env.scene[asset_cfg.name]

    # Get actuator forces (scalar actuation in actuation space)
    actuator_forces = asset.data.actuator_force

    # Return L2 squared norm
    return torch.sum(torch.square(actuator_forces), dim=1)


# 【解读】关节与接触约束部分的辅助函数；只有相应配置引用它时才执行。
def joint_torque_rate_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize rate of change in actuator torques (proxy for gearbox shock).

    Sudden torque spikes occur when the robot impacts the ground and actuators
    resist the impulse. Penalising this rate encourages soft landings and smooth
    force transitions that protect gearboxes.

    Returns the sum of squared torque differences from the previous step.
    """
    asset: Entity = env.scene[asset_cfg.name]
    current = asset.data.actuator_force  # (num_envs, num_actuators)

    if not hasattr(env, '_prev_actuator_forces'):
        env._prev_actuator_forces = current.clone()
        return torch.zeros(env.num_envs, device=env.device)

    rate = current - env._prev_actuator_forces
    env._prev_actuator_forces = current.clone()
    return torch.sum(torch.square(rate), dim=1)


# 【解读】关节与接触约束部分的辅助函数；只有相应配置引用它时才执行。
def feet_grounded_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str,
) -> torch.Tensor:
    """Positive reward for feet contacting the ground (0, +0.5, or +1.0).

    Uses the contact sensor's `found` field. For the feet_ground_contact sensor
    which has 2 primary foot geoms, `found` has shape (num_envs, 2) with per-foot
    binary contact. We sum and normalize to [0, 1].
    """
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    sensor = env.scene.sensors[sensor_name]
    found = sensor.data.found  # (num_envs, num_feet) or (num_envs, 1)
    if found.dim() > 1:
        found = found.sum(dim=-1)  # collapse foot dimension
    return torch.clamp(found, 0.0, 2.0) / 2.0


# 【解读】关节与接触约束部分的辅助函数；只有相应配置引用它时才执行。
def body_impact_cost(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Penalize terrain contact forces above a threshold on protected body parts.

    Used to discourage slamming the trunk shell or head into the ground during
    falls. The sensor should cover the relevant body or subtree with
    reduce='netforce'. Forces below threshold are free; above that the penalty
    grows linearly.

    Args:
        sensor_name: Name of a ContactSensorCfg with fields=("force",),
            reduce="netforce".
        threshold: Contact force (N) below which no penalty is applied.

    Returns:
        Penalty tensor (num_envs,) — N above threshold per step.
    """
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)

    sensor = env.scene.sensors[sensor_name]
    forces = sensor.data.force  # (num_envs, N_bodies, 3)
    total_force = forces.sum(dim=1)  # sum over bodies in the subtree
    force_mag = torch.norm(total_force, dim=1)
    return torch.clamp(force_mag - threshold, min=0.0)


# 【解读】蹲下与滑行部分的辅助函数；只有相应配置引用它时才执行。
def wheel_speed_reward(
    env: ManagerBasedRlEnv,
    command_name: str,
    wheel_radius: float = 0.0175,
    vel_scale: float = 0.5,
    bidirectional: bool = False,
) -> torch.Tensor:
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 1681–1800 行（含新增中文注释）

````python
    """Reward wheel spin proportional to commanded push.

    All 4 wheels spin positive for forward motion (verified visually).
    tanh saturation at vel_scale m/s equivalent prevents runaway.

    - ``bidirectional=False`` (default): forward only — reward forward spin for
      cmd_x > 0, silent otherwise (cmd_x < 0 handled by the braking reward).
    - ``bidirectional=True``: reward wheel spin in the COMMANDED direction —
      forward for cmd_x > 0, backward for cmd_x < 0 — with magnitude |cmd_x|.
      Lets cmd_x < 0 mean "go backward" instead of "brake".
    """
    cmd_x = env.command_manager.get_command(command_name)[:, 0]  # (B,)

    asset: Entity = env.scene["robot"]
    lf_ids, _ = asset.find_joints("passive_LF_?wheel")
    lr_ids, _ = asset.find_joints("passive_LR_?wheel")
    rf_ids, _ = asset.find_joints("passive_RF_?wheel")
    rr_ids, _ = asset.find_joints("passive_RR_?wheel")

    vel = asset.data.joint_vel
    # All 4 wheels spin positive for forward motion (verified by test_wheel_direction.py)
    forward_omega = (vel[:, lf_ids[0]] + vel[:, lr_ids[0]] + vel[:, rf_ids[0]] + vel[:, rr_ids[0]]) / 4.0

    omega_scale = vel_scale / wheel_radius
    if bidirectional:
        # spin aligned with the command sign (fwd for +, back for -)
        aligned = torch.sign(cmd_x) * forward_omega
        return torch.abs(cmd_x) * torch.tanh(torch.clamp(aligned, min=0.0) / omega_scale)
    return torch.clamp(cmd_x, min=0.0) * torch.tanh(torch.clamp(forward_omega, min=0.0) / omega_scale)


# 【解读】蹲下与滑行部分的辅助函数；只有相应配置引用它时才执行。
def skating_body_speed_reward(
    env: ManagerBasedRlEnv,
    command_name: str,
    vel_scale: float = 0.3,
    bidirectional: bool = False,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward actual forward translation, on the wheel-speed reward's scale.

    Commands are push intensity, not a velocity target. Motion opposite the
    command and stationary wheel spinning earn no body-speed reward.
    """
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    asset: Entity = env.scene[asset_cfg.name]
    forward_speed = torch.nan_to_num(
        asset.data.root_link_lin_vel_b[:, 0], nan=0.0, posinf=0.0, neginf=0.0
    )
    if bidirectional:
        aligned_speed = torch.sign(cmd_x) * forward_speed
        command_magnitude = torch.abs(cmd_x)
    else:
        aligned_speed = forward_speed
        command_magnitude = torch.clamp(cmd_x, min=0.0)
    return command_magnitude * torch.tanh(torch.clamp(aligned_speed, min=0.0) / vel_scale)


# 【解读】蹲下与滑行部分的辅助函数；只有相应配置引用它时才执行。
def coasting_reward(
    env: ManagerBasedRlEnv,
    command_name: str,
    vel_std: float = 0.3,
    stillness_std: float = 5.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=(r".*(hip|knee|ankle).*",)),
) -> torch.Tensor:
    """Reward coasting: low leg-joint velocity while at target speed.

    Returns exp(-vel_error / vel_std²) × exp(-sum(joint_vel²) / stillness_std²).
    Both factors must be high simultaneously — robot is rewarded for being at
    target speed AND keeping its legs still (gliding), not for either alone.

    Typical values when coasting well: ~0.7–1.0.  When actively stomping at
    speed the joint_vel term suppresses the reward toward 0.
    """
    cmd = env.command_manager.get_command(command_name)
    vel_b = env.scene["robot"].data.root_link_lin_vel_b[:, :2]
    vel_error = torch.sum(torch.square(cmd[:, :2] - vel_b), dim=1)
    at_speed = torch.exp(-vel_error / vel_std ** 2)

    asset: Entity = env.scene[asset_cfg.name]
    joint_vel_sq = torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)
    stillness = torch.exp(-joint_vel_sq / stillness_std ** 2)

    return at_speed * stillness


# 【解读】蹲下与滑行部分的辅助函数；只有相应配置引用它时才执行。
def braking_reward(
    env: ManagerBasedRlEnv,
    command_name: str,
    vel_std: float = 0.3,
) -> torch.Tensor:
    """Reward coming to a stop when cmd_x < 0 (brake commanded).

    Returns clamp(-cmd_x, 0) * exp(-fwd_vel² / vel_std²).
    - Silent when cmd_x ≥ 0 (coast or push).
    - At cmd_x = -1 and vel = 0: reward = 1.0 (full stop achieved).
    - At cmd_x = -1 and vel = vel_std: reward ≈ 0.37 (strong gradient).
    vel_std=0.3 m/s gives meaningful gradient down to walking-pace speeds.
    """
    cmd = env.command_manager.get_command(command_name)
    cmd_x = cmd[:, 0]
    braking_strength = torch.clamp(-cmd_x, min=0.0)
    fwd_vel = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    stopped = torch.exp(-(fwd_vel.clamp(min=0.0) ** 2) / (vel_std ** 2))
    return braking_strength * stopped


# 【解读】关节与接触约束部分的辅助函数；只有相应配置引用它时才执行。
def contact_frequency_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    max_contact_changes_per_sec: float = 4.0,
    command_threshold: float = 0.01,
) -> torch.Tensor:
    """
    Penalize high frequency of contact changes to encourage slower stepping.
    Tracks the number of contact state changes per second and penalizes when above threshold.

    Args:
        env: The environment
        sensor_name: Name of the contact sensor
        max_contact_changes_per_sec: Maximum allowed contact changes per second
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 1801–1920 行（含新增中文注释）

````python
        command_threshold: Minimum command magnitude to apply penalty

    Returns:
        Penalty tensor of shape (num_envs,) - negative when exceeding threshold
    """
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)

    # Check if command is above threshold
    if "twist" in env.command_manager._terms:
        cmd = env.command_manager.get_command("twist")
        cmd_vel = cmd[:, :3]
        cmd_norm = torch.linalg.norm(cmd_vel, dim=1)
        active_mask = cmd_norm > command_threshold
    else:
        active_mask = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)

    sensor = env.scene.sensors[sensor_name]
    contacts = sensor.data.found[:, :2]  # (num_envs, 2)

    # Initialize tracking if needed
    if not hasattr(env, '_contact_change_count'):
        env._contact_change_count = torch.zeros(env.num_envs, device=env.device)
        env._contact_change_timer = torch.zeros(env.num_envs, device=env.device)
        env._prev_contacts_for_freq = contacts.clone()
        return torch.zeros(env.num_envs, device=env.device)

    # Detect any contact changes (either foot)
    contact_changed = torch.any(contacts != env._prev_contacts_for_freq, dim=1)

    # Increment change counter
    env._contact_change_count += contact_changed.float()

    # Update timer
    env._contact_change_timer += env.step_dt

    # Calculate current frequency (changes per second)
    # Avoid division by zero
    freq = env._contact_change_count / torch.clamp(env._contact_change_timer, min=0.01)

    # Reset counter and timer every 1 second
    reset_mask = env._contact_change_timer >= 1.0
    env._contact_change_count[reset_mask] = 0.0
    env._contact_change_timer[reset_mask] = 0.0

    # Penalize when frequency exceeds maximum
    # Use quadratic penalty for frequencies above threshold
    excess_freq = torch.clamp(freq - max_contact_changes_per_sec, min=0.0)
    penalty = -torch.square(excess_freq)

    # Update previous contacts
    env._prev_contacts_for_freq = contacts.clone()

    # Apply command threshold mask
    penalty = penalty * active_mask.float()

    return penalty


# ==============================================================================
# Ground Pick Rewards
# ==============================================================================

# 【解读】触地取物与坐姿部分的辅助函数；只有相应配置引用它时才执行。
def mouth_ground_proximity(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=["mouth_tip"]),
    std: float = 0.03,
    target_height: float = 0.0,
    command_name: str = "twist",
) -> torch.Tensor:
    """Reward for mouth tip approaching the ground, weighted by the approach phase.

    The command for the ground pick task is [cos(2π*phase), sin(2π*phase), 0].
    The approach phase is the first half-cycle (sin > 0, phase ∈ [0, 0.5]),
    smoothly weighted by max(0, sin(2π*phase)).

    Args:
        std: Gaussian std on mouth_tip height (m). 0.03 m gives strong gradient.
        target_height: Target z-height for the mouth tip (m). 0 = ground level.
    """
    asset = env.scene[asset_cfg.name]
    mouth_z = asset.data.site_pos_w[:, asset_cfg.site_ids[0], 2]  # (num_envs,)
    proximity = torch.exp(-((mouth_z - target_height) / std) ** 2)

    # Approach weight: max(0, sin(2π*phase)) — peaks at 1 at phase=0.25, zero at 0 and 0.5
    cmd = env.command_manager.get_command(command_name)
    approach_weight = torch.clamp(cmd[:, 1], min=0.0)

    return approach_weight * proximity


# 【解读】触地取物与坐姿部分的辅助函数；只有相应配置引用它时才执行。
def mouth_perpendicular_to_ground(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=["mouth_tip"]),
    command_name: str = "twist",
) -> torch.Tensor:
    """Reward the mouth tip x-axis being vertical (pointing down) during the approach phase.

    A perfectly perpendicular contact gives alignment=1; horizontal gives 0; pointing up gives -1.
    Weighted by max(0, sin(2π*phase)) so it only applies during the descent.
    """
    asset = env.scene[asset_cfg.name]
    # site_quat_w: (num_envs, num_sites, 4) as [w, x, y, z]
    q = asset.data.site_quat_w[:, asset_cfg.site_ids[0], :]  # (num_envs, 4)
    w, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    # z-component of the site x-axis in world frame (first column of rotation matrix)
    x_axis_z = 2.0 * (qx * qz - w * qy)
    # dot with [0, 0, -1]: 1 = perfectly downward, -1 = upward
    alignment = -x_axis_z

    cmd = env.command_manager.get_command(command_name)
    approach_weight = torch.clamp(cmd[:, 1], min=0.0)

    return approach_weight * alignment


# 【解读】触地取物与坐姿部分的辅助函数；只有相应配置引用它时才执行。
def sit_grounded(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: Optional[str] = None,
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 1921–2040 行（含新增中文注释）

````python
    sin_threshold: float = 0.7,
    min_progress_frac: float = 0.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    upright_cos_threshold: float = 0.5,
) -> torch.Tensor:
    """Positive reward for trunk-ground contact WHILE upright.

    Gated additionally on the trunk's body-frame +Z axis pointing in roughly the
    world-up direction (cosine >= ``upright_cos_threshold``, default 0.5 → up to
    60° tilt accepted). Without this gate, the policy can earn the contact
    bonus by tipping sideways or face-forward — the trunk hits the ground in
    those weird poses, sit_grounded fires, and the policy converges to a
    "fallen" mode that competes with the actual sit pose.

    When ``command_name`` is provided, the reward is gated to the sit window of
    a phase command. Otherwise it's always-on, optionally gated to the late
    part of the episode via ``min_progress_frac``.
    """
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    sensor = env.scene.sensors[sensor_name]
    found = sensor.data.found
    if found.dim() > 1:
        found = found.sum(dim=-1)
    has_contact = (found > 0).float()

    # Upright check: trunk body's +Z (world frame, third column of rotation matrix
    # derived from the trunk quaternion) dot world-up = trunk's body-up · world-up.
    # Equivalently: 1 - 2*(qx² + qy²) for a unit quaternion (w, x, y, z).
    asset: Entity = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w  # (N, 4) = (w, x, y, z)
    qx, qy = quat[:, 1], quat[:, 2]
    upright_cos = 1.0 - 2.0 * (qx * qx + qy * qy)
    is_upright = (upright_cos >= upright_cos_threshold).float()

    contact_upright = has_contact * is_upright

    if command_name is None:
        if min_progress_frac > 0.0:
            progress = env.episode_length_buf.float() / float(env.max_episode_length)
            late_enough = (progress >= min_progress_frac).float()
            return late_enough * contact_upright
        return contact_upright
    cmd = env.command_manager.get_command(command_name)
    in_sit_window = (cmd[:, 1] > sin_threshold).float()
    return in_sit_window * contact_upright


# 【解读】触地取物与坐姿部分的辅助函数；只有相应配置引用它时才执行。
def sit_stability(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    command_name: Optional[str] = None,
    ang_vel_std: float = 0.5,
    sin_threshold: float = 0.7,
    min_progress_frac: float = 0.0,
) -> torch.Tensor:
    """Bonus for low body angular velocity.

    Phase-gated when ``command_name`` is set (sit window of a phase command).
    Always-on otherwise, optionally restricted to the late part of the episode
    via ``min_progress_frac``. Encourages a stable rest pose.
    """
    asset = env.scene[asset_cfg.name]
    ang_vel_norm = asset.data.root_link_ang_vel_w.norm(dim=-1)
    stillness = torch.exp(-((ang_vel_norm / ang_vel_std) ** 2))
    if command_name is None:
        if min_progress_frac > 0.0:
            progress = env.episode_length_buf.float() / float(env.max_episode_length)
            late_enough = (progress >= min_progress_frac).float()
            return late_enough * stillness
        return stillness
    cmd = env.command_manager.get_command(command_name)
    in_sit_window = (cmd[:, 1] > sin_threshold).float()
    return in_sit_window * stillness


# 【解读】关节与接触约束部分的辅助函数；只有相应配置引用它时才执行。
def joint_deviation_l1(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """L1 penalty for joint positions deviating from their default (HOME).

    Returns sum of |joint_pos - default| over the selected joints. Unlike the
    Gaussian `pose` reward (which saturates near 1.0 for any small deviation),
    this gives a *linear* gradient at all deviation magnitudes — useful as a
    focused penalty on a subset of joints (e.g. hip_yaw / hip_roll) to prevent
    them drifting to wide-base stances even when other joints are near HOME.
    """
    asset = env.scene[asset_cfg.name]
    jnt_ids = asset_cfg.joint_ids
    err = asset.data.joint_pos[:, jnt_ids] - asset.data.default_joint_pos[:, jnt_ids]
    return torch.sum(torch.abs(err), dim=-1)


# 【解读】关节与接触约束部分的辅助函数；只有相应配置引用它时才执行。
def joint_pos_limit_proximity(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    margin: float = 0.15,
) -> torch.Tensor:
    """L1 penalty for joint positions entering a ``margin`` (rad) band next to
    their *hard* range limits.

    The base ``joint_pos_limits`` reward only fires past the *soft* limit
    (global ``soft_joint_pos_limit_factor`` = 0.9 → roughly the last 7.5% of
    range) and only by the radians-overshoot magnitude, so it's near-useless
    against a joint parked on its stop. This term instead reads the *hard*
    limits directly and lets each reward set its own wide margin, scoped to
    specific joints.

    Motivating case: with a low-kp position servo and wide ctrlrange the policy
    can command far past a joint's limit "for free" (no command-side cost) and
    park the joint on its hard stop — e.g. hip_yaw slammed to ±limit so the foot
    slides/pivots. The overshoot is *intended* (it's how a low-kp servo reaches
    its target), so the deterrent must live on the qpos side and bite well
    before the stop.

    For each selected joint with hard limits ``[lo, hi]``::

        soft_lo = lo + margin,  soft_hi = hi - margin
        penalty = relu(soft_lo - q) + relu(q - soft_hi)
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 2041–2160 行（含新增中文注释）

````python

    summed over joints: zero in the interior, ramping linearly toward each stop.
    """
    asset = env.scene[asset_cfg.name]
    jnt_ids = asset_cfg.joint_ids
    q = asset.data.joint_pos[:, jnt_ids]
    hard = asset.data.joint_pos_limits[:, jnt_ids]  # (num_envs, num_sel_joints, 2)
    soft_lo = hard[..., 0] + margin
    soft_hi = hard[..., 1] - margin
    below = (soft_lo - q).clip(min=0.0)
    above = (q - soft_hi).clip(min=0.0)
    return torch.sum(below + above, dim=-1)


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def phase_height_track(
    env: ManagerBasedRlEnv,
    command_name: str,
    stand_z: float,
    sit_z: float,
    std: float = 0.02,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward trunk_z tracking a sin-interpolated target between stand and sit heights.

    Used for the sitstand task instead of joint-angle matching for the sit pose —
    rewards the END STATE (low trunk) without prescribing HOW the robot gets there.
    The policy is free to find any motion strategy (deep squat, head-supported
    descent, etc.).

    Command (from GroundPickPhaseCommand): cmd[:, 1] = sin(2π·phase).
    sin = +1 at phase 0.25 (sit peak) → target = sit_z.
    sin = -1 at phase 0.75 (stand peak) → target = stand_z.
    sin = 0 at transitions → target = midpoint.
    """
    cmd = env.command_manager.get_command(command_name)
    sin_phase = cmd[:, 1]
    target_z = (stand_z + sit_z) * 0.5 - (stand_z - sit_z) * 0.5 * sin_phase
    asset = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    return torch.exp(-((z - target_z) / std) ** 2)


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def pose_target_match(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.3,
    joint_indices: Optional[list] = None,
    target_overrides: Optional[dict] = None,
) -> torch.Tensor:
    """Always-on Gaussian on joint positions vs a target pose.

    Non-phase analog of ``phase_pose_match``: useful for episodic tasks (e.g.
    the sit env) where there's no cyclic command to weight the reward by, and
    the target pose is constant for the whole episode.

    Args:
        std: Gaussian std per joint (rad).
        joint_indices: Optional subset of joints to evaluate.
        target_overrides: ``{joint_index: angle_rad}``. Joints not listed default
            to ``asset.data.default_joint_pos`` (the home/standing pose).
    """
    asset = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)
    target = _servo_default_joint_pos(env, asset).clone()
    if target_overrides:
        for idx, val in target_overrides.items():
            target[:, idx] = val
    if joint_indices is not None:
        joint_pos = joint_pos[:, joint_indices]
        target = target[:, joint_indices]
    return torch.exp(-((joint_pos - target) / std) ** 2).mean(dim=-1)


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def interpolated_pose_target_match(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.3,
    joint_indices: Optional[list] = None,
    source_overrides: Optional[dict] = None,
    target_overrides: Optional[dict] = None,
    ramp_start_frac: float = 0.0,
    ramp_end_frac: float = 1.0,
) -> torch.Tensor:
    """Gaussian on joint positions vs a time-interpolated target pose.

    Tracks a target that linearly interpolates from a source pose to a target
    pose over the episode, between progress fractions ``ramp_start_frac`` and
    ``ramp_end_frac``. Before/after the ramp the target is clamped to source /
    final target respectively.

    The point is to enforce smooth descent: snapping to the final target early
    leaves the robot *off-target* relative to where the interpolated target
    currently is, costing pose reward for the duration of the mismatch.

    Args:
        std: Gaussian std per joint (rad).
        joint_indices: Optional subset of joints to evaluate.
        source_overrides: ``{joint_index: angle_rad}`` defining the source pose
            (start of the ramp). ``None`` = default/HOME pose.
        target_overrides: same, for the target pose (end of the ramp).
        ramp_start_frac, ramp_end_frac: episode-progress window in [0, 1] over
            which the target moves from source to target.
    """
    asset = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)
    source = _servo_default_joint_pos(env, asset).clone()
    target = _servo_default_joint_pos(env, asset).clone()
    if source_overrides:
        for idx, val in source_overrides.items():
            source[:, idx] = val
    if target_overrides:
        for idx, val in target_overrides.items():
            target[:, idx] = val

    progress = env.episode_length_buf.float() / float(env.max_episode_length)
    span = max(ramp_end_frac - ramp_start_frac, 1e-6)
    tau = ((progress - ramp_start_frac) / span).clamp(0.0, 1.0).unsqueeze(-1)
    interp = source * (1.0 - tau) + target * tau
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 2161–2280 行（含新增中文注释）

````python

    if joint_indices is not None:
        joint_pos = joint_pos[:, joint_indices]
        interp = interp[:, joint_indices]
    return torch.exp(-((joint_pos - interp) / std) ** 2).mean(dim=-1)


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def interpolated_pose_l1_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    joint_indices: Optional[list] = None,
    source_overrides: Optional[dict] = None,
    target_overrides: Optional[dict] = None,
    ramp_start_frac: float = 0.0,
    ramp_end_frac: float = 1.0,
) -> torch.Tensor:
    """L1 distance from a time-interpolated target pose (negative — used as penalty).

    Same interpolation schedule as ``interpolated_pose_target_match`` but
    returns ``-mean(|joint_pos - interp|)`` instead of a Gaussian. The L1
    gradient is constant everywhere — useful as a bootstrap signal when the
    Gaussian variant saturates to zero far from target and leaves the policy
    no gradient to discover the target direction.
    """
    asset = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)
    source = _servo_default_joint_pos(env, asset).clone()
    target = _servo_default_joint_pos(env, asset).clone()
    if source_overrides:
        for idx, val in source_overrides.items():
            source[:, idx] = val
    if target_overrides:
        for idx, val in target_overrides.items():
            target[:, idx] = val

    progress = env.episode_length_buf.float() / float(env.max_episode_length)
    span = max(ramp_end_frac - ramp_start_frac, 1e-6)
    tau = ((progress - ramp_start_frac) / span).clamp(0.0, 1.0).unsqueeze(-1)
    interp = source * (1.0 - tau) + target * tau

    if joint_indices is not None:
        joint_pos = joint_pos[:, joint_indices]
        interp = interp[:, joint_indices]
    return -torch.abs(joint_pos - interp).mean(dim=-1)


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def interpolated_height_l1_penalty(
    env: ManagerBasedRlEnv,
    start_height: float,
    end_height: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    ramp_start_frac: float = 0.0,
    ramp_end_frac: float = 1.0,
) -> torch.Tensor:
    """L1 distance from a time-interpolated target height (negative — penalty).

    Same role as ``interpolated_pose_l1_penalty`` but on trunk z. Provides a
    constant gradient toward the target height regardless of how far off the
    current z is, complementing the Gaussian ``interpolated_height_target``.
    """
    progress = env.episode_length_buf.float() / float(env.max_episode_length)
    span = max(ramp_end_frac - ramp_start_frac, 1e-6)
    tau = ((progress - ramp_start_frac) / span).clamp(0.0, 1.0)
    target_z = start_height * (1.0 - tau) + end_height * tau

    asset = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    return -torch.abs(z - target_z)


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def interpolated_height_target(
    env: ManagerBasedRlEnv,
    start_height: float,
    end_height: float,
    std: float = 0.02,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    ramp_start_frac: float = 0.0,
    ramp_end_frac: float = 1.0,
) -> torch.Tensor:
    """Gaussian on trunk z vs a time-interpolated target height.

    Companion to ``interpolated_pose_target_match`` — same time-interpolation
    logic applied to the trunk height.
    """
    progress = env.episode_length_buf.float() / float(env.max_episode_length)
    span = max(ramp_end_frac - ramp_start_frac, 1e-6)
    tau = ((progress - ramp_start_frac) / span).clamp(0.0, 1.0)
    target_z = start_height * (1.0 - tau) + end_height * tau

    asset = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    return torch.exp(-((z - target_z) / std) ** 2)


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def bilateral_symmetry_penalty(
    env: ManagerBasedRlEnv,
    left_indices: list,
    right_indices: list,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """L1 penalty on left/right leg asymmetry.

    For a bilaterally-symmetric robot the leg HOME and any symmetric target
    (FOLD, SIT) satisfy ``q_left + q_right == 0`` on each matched joint pair
    (because the left/right joints use mirrored sign conventions). This term
    penalises departures from that constraint.

    Useful when ``mean()`` of pose-target rewards lets the policy get away
    with one-leg-correct solutions (you collect ~half the reward for free
    and the gradient toward fixing the second leg is too weak to escape that
    local minimum). The penalty here has constant L1 gradient regardless of
    magnitude, so any asymmetry pays a cost and the unique zero is the
    fully-symmetric configuration.

    Returns ``-sum_i |q[left_i] + q[right_i]|`` averaged over the N pairs.
    """
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 2281–2400 行（含新增中文注释）

````python
    asset: Entity = env.scene[asset_cfg.name]
    pos = asset.data.joint_pos
    left = pos[:, left_indices]
    right = pos[:, right_indices]
    return -torch.abs(left + right).mean(dim=-1)


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def _multistage_target_pose(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    waypoints,
) -> torch.Tensor:
    """Compute the time-interpolated joint target across N waypoints.

    waypoints: ordered list of dicts {"frac": float in [0,1],
                                       "overrides": dict[int,float] | None}.
    First waypoint should have frac=0.0 (typically HOME, overrides=None).
    Subsequent waypoints define milestones. Between two waypoints the target
    linearly interpolates. Before the first / after the last it clamps.

    Returns a (num_envs, num_joints) tensor of target joint angles.
    """
    asset = env.scene[asset_cfg.name]
    default = _servo_default_joint_pos(env, asset)

    def build_pose(overrides):
        pose = default.clone()
        if overrides:
            for idx, val in overrides.items():
                pose[:, idx] = val
        return pose

    progress = env.episode_length_buf.float() / float(env.max_episode_length)
    # Find which segment we're in (broadcast over envs).
    out = build_pose(waypoints[0]["overrides"])
    for i in range(1, len(waypoints)):
        f0 = waypoints[i - 1]["frac"]
        f1 = waypoints[i]["frac"]
        span = max(f1 - f0, 1e-6)
        tau = ((progress - f0) / span).clamp(0.0, 1.0).unsqueeze(-1)
        prev_pose = build_pose(waypoints[i - 1]["overrides"])
        next_pose = build_pose(waypoints[i]["overrides"])
        seg = prev_pose * (1.0 - tau) + next_pose * tau
        # Take this segment's value when progress is in [f0, f1] or past it.
        mask = (progress >= f0).float().unsqueeze(-1)
        out = torch.where(mask > 0, seg, out)
    return out


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def _multistage_target_height(
    env: ManagerBasedRlEnv,
    waypoints,
) -> torch.Tensor:
    """Same logic as _multistage_target_pose but for trunk z height.

    waypoints: [{"frac": float, "height": float}, ...].
    """
    progress = env.episode_length_buf.float() / float(env.max_episode_length)
    out = torch.full_like(progress, waypoints[0]["height"])
    for i in range(1, len(waypoints)):
        f0 = waypoints[i - 1]["frac"]
        f1 = waypoints[i]["frac"]
        span = max(f1 - f0, 1e-6)
        tau = ((progress - f0) / span).clamp(0.0, 1.0)
        seg = waypoints[i - 1]["height"] * (1.0 - tau) + waypoints[i]["height"] * tau
        mask = (progress >= f0).float()
        out = torch.where(mask > 0, seg, out)
    return out


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def multistage_pose_target_match(
    env: ManagerBasedRlEnv,
    waypoints: list,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.3,
    joint_indices: Optional[list] = None,
) -> torch.Tensor:
    """Multi-waypoint variant of interpolated_pose_target_match.

    waypoints: [{"frac": 0.0, "overrides": None},
                {"frac": 0.4, "overrides": FOLD_OVERRIDES},
                {"frac": 0.7, "overrides": SIT_OVERRIDES}]

    Use this to enforce a curriculum-style trajectory through one or more
    intermediate poses (e.g. stand → fold → sit). Same per-joint Gaussian
    semantics as the single-stage version.
    """
    asset = env.scene[asset_cfg.name]
    target = _multistage_target_pose(env, asset_cfg, waypoints)
    joint_pos = _servo_joint_pos(env, asset)
    if joint_indices is not None:
        joint_pos = joint_pos[:, joint_indices]
        target = target[:, joint_indices]
    return torch.exp(-((joint_pos - target) / std) ** 2).mean(dim=-1)


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def multistage_pose_l1_penalty(
    env: ManagerBasedRlEnv,
    waypoints: list,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    joint_indices: Optional[list] = None,
) -> torch.Tensor:
    """L1 companion to multistage_pose_target_match."""
    asset = env.scene[asset_cfg.name]
    target = _multistage_target_pose(env, asset_cfg, waypoints)
    joint_pos = _servo_joint_pos(env, asset)
    if joint_indices is not None:
        joint_pos = joint_pos[:, joint_indices]
        target = target[:, joint_indices]
    return -torch.abs(joint_pos - target).mean(dim=-1)


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def multistage_height_target(
    env: ManagerBasedRlEnv,
    waypoints: list,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.03,
) -> torch.Tensor:
    """Multi-waypoint Gaussian on trunk z."""
    target_z = _multistage_target_height(env, waypoints)
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 2401–2520 行（含新增中文注释）

````python
    asset = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    return torch.exp(-((z - target_z) / std) ** 2)


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def multistage_height_l1_penalty(
    env: ManagerBasedRlEnv,
    waypoints: list,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """L1 companion to multistage_height_target."""
    target_z = _multistage_target_height(env, waypoints)
    asset = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    return -torch.abs(z - target_z)


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def pose_target_match(
    env: ManagerBasedRlEnv,
    target_overrides: Optional[dict] = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.3,
    joint_indices: Optional[list] = None,
) -> torch.Tensor:
    """Gaussian pose-match against a single fixed target.

    target = ``default_joint_pos`` with the per-index overrides applied. No
    waypoints, no episode-progress interpolation — the same target is rewarded
    from t=0 to the end of the episode.
    """
    asset = env.scene[asset_cfg.name]
    target = _servo_default_joint_pos(env, asset).clone()
    if target_overrides:
        for idx, val in target_overrides.items():
            target[:, idx] = val
    joint_pos = _servo_joint_pos(env, asset)
    if joint_indices is not None:
        joint_pos = joint_pos[:, joint_indices]
        target = target[:, joint_indices]
    return torch.exp(-((joint_pos - target) / std) ** 2).mean(dim=-1)


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def pose_l1_penalty(
    env: ManagerBasedRlEnv,
    target_overrides: Optional[dict] = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    joint_indices: Optional[list] = None,
) -> torch.Tensor:
    """L1 companion to ``pose_target_match`` (constant gradient toward target)."""
    asset = env.scene[asset_cfg.name]
    target = _servo_default_joint_pos(env, asset).clone()
    if target_overrides:
        for idx, val in target_overrides.items():
            target[:, idx] = val
    joint_pos = _servo_joint_pos(env, asset)
    if joint_indices is not None:
        joint_pos = joint_pos[:, joint_indices]
        target = target[:, joint_indices]
    return -torch.abs(joint_pos - target).mean(dim=-1)


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def height_target_gaussian(
    env: ManagerBasedRlEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.02,
) -> torch.Tensor:
    """Gaussian on trunk z against a single fixed target."""
    asset = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    return torch.exp(-((z - target_height) / std) ** 2)


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def height_l1_penalty(
    env: ManagerBasedRlEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """L1 companion to ``height_target_gaussian``."""
    asset = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    return -torch.abs(z - target_height)


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def trunk_vertical_accel_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalty proportional to ``|a_z|`` of the trunk (finite-diff of v_z).

    Captures hard impacts (large deceleration spike on landing) AND incentivises
    a smooth quasi-static descent (constant velocity → a_z ≈ 0). At rest a_z is
    zero so the seated robot pays no cost.

    State is kept on the env in ``_prev_trunk_vz``; at episode reset the
    accel is zeroed to avoid a transient from the previous episode's final
    state leaking into the new one.
    """
    asset = env.scene[asset_cfg.name]
    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    prev = getattr(env, "_prev_trunk_vz", None)
    if prev is None or prev.shape[0] != vz.shape[0]:
        prev = vz.detach().clone()
    a_z = (vz - prev) / env.step_dt
    # Zero out a_z at reset steps to suppress the cross-episode transient.
    if hasattr(env, "episode_length_buf"):
        reset_mask = env.episode_length_buf <= 1
        a_z = torch.where(reset_mask, torch.zeros_like(a_z), a_z)
    env._prev_trunk_vz = vz.detach().clone()
    return -torch.abs(a_z)


````

src/mjlab_microduck/tasks/mdp.py｜原文件第 2521–2640 行（含新增中文注释）

````python
# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def trunk_downward_velocity_penalty(
    env: ManagerBasedRlEnv,
    max_down_vel: float = 0.05,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalty on downward trunk velocity beyond ``max_down_vel``.

    Caps descent SPEED, which ``trunk_vertical_accel_penalty`` alone cannot:
    a fast constant-velocity drop has a_z ≈ 0 the whole way down and pays only
    one impact spike at the bottom — cheap relative to arriving at the target
    pose sooner. This term makes every step of a too-fast descent cost reward,
    so the gentlest descent that stays under the cap is optimal. Zero at rest
    and for any motion slower than the cap (including all upward motion).
    """
    asset = env.scene[asset_cfg.name]
    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    return -torch.clamp(-vz - max_down_vel, min=0.0)


# 【解读】触地取物与坐姿部分的辅助函数；只有相应配置引用它时才执行。
def seated_stillness(
    env: ManagerBasedRlEnv,
    height_full: float = 0.06,
    height_zero: float = 0.08,
    vel_std: float = 0.05,
    tilt_full_deg: float = 25.0,
    tilt_zero_deg: float = 60.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward trunk stillness while seated UPRIGHT: |v| Gaussian, z- and tilt-gated.

    exp(-(|v|/vel_std)²) · smoothstep(z) · smoothstep(tilt). The z gate is full
    below ``height_full`` and zero above ``height_zero`` (inactive during the
    descent). The tilt gate is full below ``tilt_full_deg`` and zero above
    ``tilt_zero_deg`` — WITHOUT it, "lie still on your back" scores as well as
    "sit still upright" (the trunk on its back is inside the seated z band and
    perfectly motionless), which is exactly the exploit run 2 converged to.
    Makes "rest quietly, upright, at the seated height" the only rewarded rest.
    """
    asset = env.scene[asset_cfg.name]
    v = torch.nan_to_num(asset.data.root_link_lin_vel_w, nan=0.0).norm(dim=-1)
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    t = torch.clamp((height_zero - z) / max(height_zero - height_full, 1e-6), 0.0, 1.0)
    z_gate = t * t * (3.0 - 2.0 * t)
    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    cos_full = math.cos(math.radians(tilt_full_deg))
    cos_zero = math.cos(math.radians(tilt_zero_deg))
    u = torch.clamp((cos_tilt - cos_zero) / max(cos_full - cos_zero, 1e-6), 0.0, 1.0)
    tilt_gate = u * u * (3.0 - 2.0 * u)
    return torch.exp(-((v / vel_std) ** 2)) * z_gate * tilt_gate


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def upright_while_tall(
    env: ManagerBasedRlEnv,
    height_low: float,
    height_high: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Linear upright reward weighted by a smoothstep on trunk z.

    Returns ``body_upright_linear * smoothstep((z - low)/(high - low))`` so the
    upright incentive is full while the robot is still standing tall, and
    fades to zero once it has committed to the lower sit configuration (where
    butt-on-ground orientation is fine). Prevents the policy from learning to
    tip backward while still high (which would otherwise farm the descent
    reward via a controlled fall).
    """
    asset = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    qx = quat[:, 1]
    qy = quat[:, 2]
    upright = 1.0 - 2.0 * (qx * qx + qy * qy)
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    t = torch.clamp((z - height_low) / max(height_high - height_low, 1e-6), 0.0, 1.0)
    smooth = t * t * (3.0 - 2.0 * t)
    return upright * smooth


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def phase_pose_blend(
    phase: torch.Tensor,
    descent_end: float,
    hold_end: float,
    rise_end: float,
) -> torch.Tensor:
    """Blend 0..1 le long de la phase [0,1) — 0 = pose STAND, 1 = pose DOWN.

    [0, descent_end)       : 0 -> 1  (se baisser)
    [descent_end, hold_end): 1       (bas)
    [hold_end, rise_end)   : 1 -> 0  (se lever)
    [rise_end, 1.0)        : 0       (haut / repos)
    """
    b = torch.zeros_like(phase)
    descend = phase < descent_end
    b = torch.where(descend, phase / descent_end, b)
    low = (phase >= descent_end) & (phase < hold_end)
    b = torch.where(low, torch.ones_like(phase), b)
    rise = (phase >= hold_end) & (phase < rise_end)
    b = torch.where(rise, 1.0 - (phase - hold_end) / (rise_end - hold_end), b)
    return b


# 【解读】踢球部分的辅助函数；只有相应配置引用它时才执行。
def kick_pose_target(
    phase: torch.Tensor,
    stand: torch.Tensor,
    back: torch.Tensor,
    forward: torch.Tensor,
    windup_end: float,
    kick_end: float,
    return_end: float,
) -> torch.Tensor:
    """Cible articulaire interpolée d'un geste de shoot à 4 keyframes.

    phase (B,) ∈ [0,1). stand/back/forward (k,) ou (1,k). Retour (B,k).

    [0, windup_end)        STAND   -> BACK     (armement)
    [windup_end, kick_end) BACK    -> FORWARD  (frappe sèche)
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 2641–2760 行（含新增中文注释）

````python
    [kick_end, return_end) FORWARD -> STAND    (retour)
    [return_end, 1.0)      STAND             (repos)
    """
    p = phase.unsqueeze(-1)  # (B,1)

    def interp(a, b, s):
        return a + s * (b - a)

    s1 = (p / windup_end).clamp(0.0, 1.0)
    s2 = ((p - windup_end) / (kick_end - windup_end)).clamp(0.0, 1.0)
    s3 = ((p - kick_end) / (return_end - kick_end)).clamp(0.0, 1.0)

    seg1 = interp(stand, back, s1)
    seg2 = interp(back, forward, s2)
    seg3 = interp(forward, stand, s3)  # à s3=1 (phase>=return_end) => STAND

    out = seg1
    out = torch.where(p >= windup_end, seg2, out)
    out = torch.where(p >= kick_end, seg3, out)
    return out


# 【解读】踢球部分的辅助函数；只有相应配置引用它时才执行。
def _kick_pose_error(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    stand_pose: dict,
    back_pose: dict,
    forward_pose: dict,
    windup_end: float,
    kick_end: float,
    return_end: float,
    joint_names: Optional[list] = None,
):
    """(cur, target) pour le geste de shoot, joints résolus PAR NOM.

    Les 3 poses partagent les mêmes clés (14 joints). L'ordre des noms est
    donné par `stand_pose` (ou par `joint_names` si fourni — un sous-ensemble
    des clés, ex. jambe droite + cou d'un côté, jambe gauche de l'autre, pour
    appliquer des std différents au geste vs à la jambe d'appui).
    """
    if not stand_pose:
        raise ValueError("_kick_pose_error requires a non-empty stand_pose dict")
    asset: Entity = env.scene[asset_cfg.name]
    names = list(joint_names) if joint_names is not None else list(stand_pose.keys())
    ids = [int(asset.find_joints([n])[0][0]) for n in names]

    def vec(d):
        return torch.tensor([d[n] for n in names], device=env.device,
                            dtype=asset.data.joint_pos.dtype)

    stand_v, back_v, fwd_v = vec(stand_pose), vec(back_pose), vec(forward_pose)

    cmd = env.command_manager.get_command(command_name)
    phase = (torch.atan2(cmd[:, 1], cmd[:, 0]) / (2 * torch.pi)) % 1.0  # (B,)
    target = kick_pose_target(phase, stand_v, back_v, fwd_v,
                              windup_end, kick_end, return_end)          # (B,k)
    cur = asset.data.joint_pos[:, ids]                                   # (B,k)
    return cur, target


# 【解读】踢球部分的辅助函数；只有相应配置引用它时才执行。
def kick_pose_track(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    stand_pose: Optional[dict] = None,
    back_pose: Optional[dict] = None,
    forward_pose: Optional[dict] = None,
    std: float = 0.4,
    windup_end: float = 0.35,
    kick_end: float = 0.45,
    return_end: float = 0.75,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    joint_names: Optional[list] = None,
) -> torch.Tensor:
    """Gaussienne sur la pose articulaire vs cible interpolée du shoot.

    Reward directif et symétrique : chaque phase impose la config articulaire
    exacte. Résolution PAR NOM. `joint_names` restreint l'évaluation à un
    sous-ensemble (ex. jambe droite + cou tracés serré, jambe gauche d'appui
    tracée lâche pour la laisser équilibrer).
    """
    cur, target = _kick_pose_error(
        env, asset_cfg, command_name, stand_pose or {}, back_pose or {},
        forward_pose or {}, windup_end, kick_end, return_end, joint_names,
    )
    return torch.exp(-((cur - target) / std) ** 2).mean(dim=-1)


# 【解读】踢球部分的辅助函数；只有相应配置引用它时才执行。
def kick_pose_track_l1(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    stand_pose: Optional[dict] = None,
    back_pose: Optional[dict] = None,
    forward_pose: Optional[dict] = None,
    windup_end: float = 0.35,
    kick_end: float = 0.45,
    return_end: float = 0.75,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    joint_names: Optional[list] = None,
) -> torch.Tensor:
    """Bootstrap L1 vers la cible interpolée (gradient constant, pénalité<=0)."""
    cur, target = _kick_pose_error(
        env, asset_cfg, command_name, stand_pose or {}, back_pose or {},
        forward_pose or {}, windup_end, kick_end, return_end, joint_names,
    )
    return -(cur - target).abs().mean(dim=-1)


# 【解读】踢球部分的辅助函数；只有相应配置引用它时才执行。
def kick_engagement(
    phase: torch.Tensor,
    windup_end: float,
    return_end: float,
) -> torch.Tensor:
    """Gate d'engagement du geste ∈ [0,1] (pur) — pour pondérer les rewards
    d'équilibre unipède qui ne doivent s'appliquer que hors du repos STAND.

    [0, windup_end)        : 0 -> 1  (montée pendant l'armement)
    [windup_end, return_end): 1       (phase de frappe = appui unipède attendu)
    [return_end, 1.0)      : 0        (repos STAND, appui bipède, CoM centré OK)
    """
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 2761–2880 行（含新增中文注释）

````python
    g = torch.zeros_like(phase)
    ramp = phase < windup_end
    g = torch.where(ramp, phase / windup_end, g)
    hold = (phase >= windup_end) & (phase < return_end)
    g = torch.where(hold, torch.ones_like(phase), g)
    return g


# 【解读】踢球部分的辅助函数；只有相应配置引用它时才执行。
def com_over_support_foot(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str = "twist",
    std: float = 0.04,
    windup_end: float = 0.35,
    return_end: float = 0.75,
) -> torch.Tensor:
    """Reward gaussien : projection horizontale du CoM proche du pied d'appui,
    gaté sur la phase de frappe (kick_engagement).

    Apprend le transfert latéral du poids sur le pied d'appui (support). Sans
    ça, un geste à un pied issu de poses relevées en appui bipède garde le CoM
    centré entre les deux pieds → bascule et chute dès que l'autre pied se lève.
    Au repos STAND le gate est 0 (appui bipède, CoM centré autorisé).

    `asset_cfg` doit cibler le site du pied d'appui (ex. site_names=["left_foot"]).
    `std` en mètres (rayon de tolérance CoM↔pied, ~taille du pied).
    """
    asset: Entity = env.scene[asset_cfg.name]
    com_xy = asset.data.root_com_pos_w[:, :2]
    foot_id = asset_cfg.site_ids[0]
    foot_xy = asset.data.site_pos_w[:, foot_id, :2]
    dist2 = ((com_xy - foot_xy) ** 2).sum(dim=-1)
    reward = torch.exp(-dist2 / (std ** 2))

    cmd = env.command_manager.get_command(command_name)
    phase = (torch.atan2(cmd[:, 1], cmd[:, 0]) / (2 * torch.pi)) % 1.0
    gate = kick_engagement(phase, windup_end, return_end)
    return gate * reward


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def _phase_pose_error(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    target_pose: dict,
    descent_end: float,
    hold_end: float,
    rise_end: float,
    source_pose: Optional[dict] = None,
):
    """(cur, target) pour la pose interpolée par la phase, résolue PAR NOM.

    Cible = source + blend(phase)·(target_pose - source), source = STAND
    (`source_pose` si fourni, sinon le DEFAULT/HOME du modèle). blend ∈ [0,1]
    (0 = STAND, 1 = target_pose) via `phase_pose_blend`.
    """
    if not target_pose:
        raise ValueError("_phase_pose_error requires a non-empty target_pose dict")

    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    phase = (torch.atan2(cmd[:, 1], cmd[:, 0]) / (2 * torch.pi)) % 1.0  # (B,)
    blend = phase_pose_blend(phase, descent_end, hold_end, rise_end)     # (B,)

    names = list(target_pose.keys())
    ids = [int(asset.find_joints([n])[0][0]) for n in names]
    default = asset.data.default_joint_pos[:, ids]                       # (B,k)

    source = default.clone()
    if source_pose:
        for j, n in enumerate(names):
            if n in source_pose:
                source[:, j] = source_pose[n]
    target_vec = torch.tensor(
        [target_pose[n] for n in names], device=env.device, dtype=default.dtype
    ).unsqueeze(0)                                                       # (1,k)

    target = source + blend.unsqueeze(-1) * (target_vec - source)        # (B,k)
    cur = asset.data.joint_pos[:, ids]                                   # (B,k)
    return cur, target


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def phase_pose_track(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    target_pose: Optional[dict] = None,
    source_pose: Optional[dict] = None,
    std: float = 0.3,
    descent_end: float = 0.15,
    hold_end: float = 0.50,
    rise_end: float = 0.65,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Gaussienne sur la pose articulaire vs cible interpolée STAND<->DOWN.

    Reward directif : indique la config articulaire exacte à chaque phase. Se
    relever (cible → STAND) est récompensé exactement comme se baisser (cible →
    DOWN) — symétrique par construction. Résolution PAR NOM.
    """
    cur, target = _phase_pose_error(
        env, asset_cfg, command_name, target_pose or {},
        descent_end, hold_end, rise_end, source_pose,
    )
    return torch.exp(-((cur - target) / std) ** 2).mean(dim=-1)


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def phase_pose_track_l1(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    target_pose: Optional[dict] = None,
    source_pose: Optional[dict] = None,
    descent_end: float = 0.15,
    hold_end: float = 0.50,
    rise_end: float = 0.65,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Bootstrap L1 vers la cible interpolée (pénalité négative).

    Gradient constant partout — donne une direction vers la cible même quand la
    gaussienne ci-dessus a saturé à ~0 loin de la cible.
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 2881–3000 行（含新增中文注释）

````python
    """
    cur, target = _phase_pose_error(
        env, asset_cfg, command_name, target_pose or {},
        descent_end, hold_end, rise_end, source_pose,
    )
    return -(cur - target).abs().mean(dim=-1)


# 【解读】姿态与分阶段目标部分的辅助函数；只有相应配置引用它时才执行。
def phase_pose_match(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.3,
    command_name: str = "twist",
    joint_indices: Optional[list] = None,
    target_overrides: Optional[dict] = None,
    phase: str = "approach",
) -> torch.Tensor:
    """Reward matching a target pose, weighted by phase-cycle command.

    Generic helper for phase-conditioned tasks (e.g. sit/stand). The command
    encodes phase as [cos(2π·phase), sin(2π·phase), 0]:
      - "approach" weight = max(0, sin(2π·phase)) — peaks at phase 0.25.
      - "return"   weight = max(0,-sin(2π·phase)) — peaks at phase 0.75.

    Args:
        std: Gaussian std per joint (rad).
        joint_indices: Optional subset of joints to evaluate (rest ignored).
        target_overrides: {joint_index: angle_rad}. Joints not listed default
            to asset.data.default_joint_pos (the home/standing pose).
        phase: "approach" or "return".
    """
    asset = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)
    target = _servo_default_joint_pos(env, asset).clone()
    if target_overrides:
        for idx, val in target_overrides.items():
            target[:, idx] = val
    if joint_indices is not None:
        joint_pos = joint_pos[:, joint_indices]
        target = target[:, joint_indices]
    pose_reward = torch.exp(-((joint_pos - target) / std) ** 2).mean(dim=-1)

    cmd = env.command_manager.get_command(command_name)
    if phase == "approach":
        weight = torch.clamp(cmd[:, 1], min=0.0)
    else:
        weight = torch.clamp(-cmd[:, 1], min=0.0)
    return weight * pose_reward


# 【解读】触地取物与坐姿部分的辅助函数；只有相应配置引用它时才执行。
def ground_pick_return_pose(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.3,
    command_name: str = "twist",
    joint_indices: Optional[list] = None,
) -> torch.Tensor:
    """Reward for returning to the standing pose after ground pick, weighted by the return phase.

    The return phase is the second half-cycle (sin < 0, phase ∈ [0.5, 1.0]),
    smoothly weighted by max(0, -sin(2π*phase)).

    Args:
        std: Gaussian std per joint (rad).
        joint_indices: Subset of joints to evaluate. Use to apply different stds
            to leg joints vs neck/head joints (call this reward twice).
    """
    asset = env.scene[asset_cfg.name]
    joint_pos  = _servo_joint_pos(env, asset)        # (num_envs, n_servo_joints)
    default_pos = _servo_default_joint_pos(env, asset)

    if joint_indices is not None:
        joint_pos   = joint_pos[:, joint_indices]
        default_pos = default_pos[:, joint_indices]

    pose_reward = torch.exp(-((joint_pos - default_pos) / std) ** 2).mean(dim=-1)

    # Return weight: max(0, -sin(2π*phase)) — peaks at 1 at phase=0.75, zero at 0.5 and 1
    cmd = env.command_manager.get_command(command_name)
    return_weight = torch.clamp(-cmd[:, 1], min=0.0)

    return return_weight * pose_reward


# 【解读】触地取物与坐姿部分的辅助函数；只有相应配置引用它时才执行。
def ground_pick_return_upright(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.4,
    command_name: str = "twist",
) -> torch.Tensor:
    """Reward trunk verticality, weighted by the RETURN phase (stand-up aid).

    Same return weighting as ``ground_pick_return_pose`` (``max(0, -sin(2π·phase))``)
    so it only rewards being upright during the stand-up, never fighting the
    forward lean of the approach. Verticality = ``exp(-tilt²/std²)`` with the same
    tilt proxy as ``body_upright_gaussian`` (``2*(qx²+qy²) ≈ 1-cos(tilt)``). A broad
    std (0.4 rad ≈ 23°) gives gradient even from a fairly tilted crouch.
    """
    asset: Entity = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    tilt_sq = 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)  # qx² + qy²
    upright = torch.exp(-tilt_sq / (std * std))
    cmd = env.command_manager.get_command(command_name)
    return_weight = torch.clamp(-cmd[:, 1], min=0.0)
    return return_weight * upright


# --------------------------------------------------------------------------- #
# Ground-pick : gating de phase SEGMENTÉ (durées descente/palier/remontée/repos #
# indépendantes, au lieu de la pondération sinusoïdale max(0,±sin)).            #
#   down-gate  = phase_pose_blend(phase, descent_end, hold_end, rise_end)       #
#               0 (haut) -> 1 (descente) -> 1 (palier bas) -> 0 (remontée/repos) #
#   up-gate    = phase_rise_gate(phase, hold_end, rise_end)                      #
#               0 avant la remontée -> 0..1 (remontée) -> 1 (repos debout)       #
# --------------------------------------------------------------------------- #
# 【解读】触地取物与坐姿部分的辅助函数；只有相应配置引用它时才执行。
def phase_rise_gate(
    phase: torch.Tensor, hold_end: float, rise_end: float
) -> torch.Tensor:
    """Gate montante pour le RETOUR : 0 avant hold_end, 0->1 sur [hold_end,
    rise_end), 1 après (repos debout)."""
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 3001–3120 行（含新增中文注释）

````python
    g = torch.zeros_like(phase)
    rising = (phase >= hold_end) & (phase < rise_end)
    g = torch.where(rising, (phase - hold_end) / (rise_end - hold_end), g)
    g = torch.where(phase >= rise_end, torch.ones_like(phase), g)
    return g


# 【解读】触地取物与坐姿部分的辅助函数；只有相应配置引用它时才执行。
def _gp_phase(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    return (torch.atan2(cmd[:, 1], cmd[:, 0]) / (2 * torch.pi)) % 1.0


# 【解读】触地取物与坐姿部分的辅助函数；只有相应配置引用它时才执行。
def mouth_ground_proximity_phased(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=["mouth_tip"]),
    std: float = 0.10,
    target_height: float = 0.0,
    command_name: str = "twist",
    descent_end: float = 0.25,
    hold_end: float = 0.35,
    rise_end: float = 0.60,
) -> torch.Tensor:
    """mouth_ground_proximity gaté par la down-gate segmentée (descente+palier)."""
    asset = env.scene[asset_cfg.name]
    mouth_z = asset.data.site_pos_w[:, asset_cfg.site_ids[0], 2]
    proximity = torch.exp(-((mouth_z - target_height) / std) ** 2)
    gate = phase_pose_blend(_gp_phase(env, command_name), descent_end, hold_end, rise_end)
    return gate * proximity


# 【解读】触地取物与坐姿部分的辅助函数；只有相应配置引用它时才执行。
def mouth_perpendicular_phased(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=["mouth_tip"]),
    command_name: str = "twist",
    descent_end: float = 0.25,
    hold_end: float = 0.35,
    rise_end: float = 0.60,
) -> torch.Tensor:
    """mouth_perpendicular_to_ground gaté par la down-gate segmentée."""
    asset = env.scene[asset_cfg.name]
    q = asset.data.site_quat_w[:, asset_cfg.site_ids[0], :]
    w, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    x_axis_z = 2.0 * (qx * qz - w * qy)
    alignment = -x_axis_z  # 1 = bouche pointe droit vers le bas
    gate = phase_pose_blend(_gp_phase(env, command_name), descent_end, hold_end, rise_end)
    return gate * alignment


# 【解读】触地取物与坐姿部分的辅助函数；只有相应配置引用它时才执行。
def ground_pick_return_pose_phased(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.3,
    command_name: str = "twist",
    joint_indices: Optional[list] = None,
    hold_end: float = 0.35,
    rise_end: float = 0.60,
) -> torch.Tensor:
    """ground_pick_return_pose gaté par la up-gate segmentée (remontée+repos)."""
    asset = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)
    default_pos = _servo_default_joint_pos(env, asset)
    if joint_indices is not None:
        joint_pos = joint_pos[:, joint_indices]
        default_pos = default_pos[:, joint_indices]
    pose_reward = torch.exp(-((joint_pos - default_pos) / std) ** 2).mean(dim=-1)
    gate = phase_rise_gate(_gp_phase(env, command_name), hold_end, rise_end)
    return gate * pose_reward


# 【解读】触地取物与坐姿部分的辅助函数；只有相应配置引用它时才执行。
def ground_pick_return_upright_phased(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.4,
    command_name: str = "twist",
    hold_end: float = 0.35,
    rise_end: float = 0.60,
) -> torch.Tensor:
    """ground_pick_return_upright gaté par la up-gate segmentée."""
    asset: Entity = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    tilt_sq = 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    upright = torch.exp(-tilt_sq / (std * std))
    gate = phase_rise_gate(_gp_phase(env, command_name), hold_end, rise_end)
    return gate * upright


# 【解读】触地取物与坐姿部分的辅助函数；只有相应配置引用它时才执行。
def joint_home_gaussian(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.15,
) -> torch.Tensor:
    """Gaussian on selected joints around default (command / residual 0).

    ``std=0.15`` rad is looser than the walking hip_roll pose std (0.05).
    """
    asset = env.scene[asset_cfg.name]
    err = (
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    )
    return torch.exp(-((err / std) ** 2)).mean(dim=-1)


# 【解读】触地取物与坐姿部分的辅助函数；只有相应配置引用它时才执行。
def ground_pick_gravity_x_phased(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    max_forward: float = 0.65,
    descent_end: float = 0.25,
    hold_end: float = 0.35,
    rise_end: float = 0.60,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("trunk_base",)),
) -> torch.Tensor:
    """Descent upright via body-frame gravity x (forward lean proxy).

    ``projected_gravity_b[:,0]`` is positive when the trunk leans forward
    (verified). The reward *is* that value: backward lean (negative) is a
    penalty, 0..max_forward is rewarded, and anything past ``max_forward``
    is gated to 0. Down-gate only — does not fight the return-phase upright
    term. max_forward=0.65 covers the measured send_conf crouch (gx≈0.54,
    ~33° forward) with a little headroom.
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 3121–3240 行（含新增中文注释）

````python
    """
    asset: Entity = env.scene[asset_cfg.name]
    gx = asset.data.projected_gravity_b[:, 0]
    raw = torch.where(gx > max_forward, torch.zeros_like(gx), gx)
    gate = phase_pose_blend(
        _gp_phase(env, command_name), descent_end, hold_end, rise_end
    )
    return gate * raw


# 【解读】触地取物与坐姿部分的辅助函数；只有相应配置引用它时才执行。
def ground_pick_gravity_y_abs_phased(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    descent_end: float = 0.25,
    hold_end: float = 0.35,
    rise_end: float = 0.60,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("trunk_base",)),
) -> torch.Tensor:
    """|projected_gravity_b y| during descent+hold (use with a negative weight).

    Zero gy is the balanced send_conf crouch; side lean is |gy|.
    """
    asset: Entity = env.scene[asset_cfg.name]
    gy = asset.data.projected_gravity_b[:, 1]
    gate = phase_pose_blend(
        _gp_phase(env, command_name), descent_end, hold_end, rise_end
    )
    return gate * gy.abs()


# 【解读】触地取物与坐姿部分的辅助函数；只有相应配置引用它时才执行。
def neck_vel_descent_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    command_name: str = "twist",
    joint_indices: Optional[list] = None,
    hold_end: float = 0.35,
) -> torch.Tensor:
    """Pénalise la vitesse des joints du cou pendant la DESCENTE+palier (freine le
    piqué de la tête).

    Coût = mean(joint_vel²) sur les joints donnés, gaté à 1 pour phase < hold_end
    (descente + palier bas) et 0 ensuite (remontée + repos) -> ne gêne PAS le
    relever du cou. Retourne un coût positif ; à utiliser avec un poids négatif.
    """
    asset = env.scene[asset_cfg.name]
    vel = _servo_joint_vel(env, asset)
    if joint_indices is not None:
        vel = vel[:, joint_indices]
    cost = (vel ** 2).mean(dim=-1)
    phase = _gp_phase(env, command_name)
    gate = (phase < hold_end).to(vel.dtype)  # descente + palier bas uniquement
    return gate * cost


# 【解读】触地取物与坐姿部分的辅助函数；只有相应配置引用它时才执行。
def sample_mouth_payload(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    min_kg: float = 0.01,
    max_kg: float = 0.04,
) -> None:
    """Event de reset : tire une masse d'objet 'tenu dans la bouche' par env (kg),
    stockée sur env._mouth_payload_kg. Utilisée par apply_mouth_payload_force."""
    buf = getattr(env, "_mouth_payload_kg", None)
    if buf is None:
        buf = torch.zeros(env.num_envs, device=env.device)
        env._mouth_payload_kg = buf
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    buf[env_ids] = torch.rand(len(env_ids), device=env.device) * (max_kg - min_kg) + min_kg


# 【解读】触地取物与坐姿部分的辅助函数；只有相应配置引用它时才执行。
def apply_mouth_payload_force(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["jaw_soft"], site_names=["mouth_tip"]
    ),
    command_name: str = "twist",
    hold_end: float = 0.35,
    ramp: float = 0.05,
    gravity: float = 9.81,
) -> torch.Tensor:
    """Hook par-step (utilisé comme reward de poids 0) : applique le POIDS de
    l'objet tenu dans la bouche comme force externe verticale au mouth_tip, gaté
    sur la remontée (phase >= hold_end, rampe rapide au moment du 'grab').

    Émule une masse ponctuelle au bout de la bouche pendant le relever : la force
    m·g est appliquée au CoM du corps + le couple (p_mouth - p_com) × F, ce qui
    équivaut à l'appliquer au mouth_tip (bon bras de levier pour le cou). Retourne
    0 (ce n'est pas une vraie récompense — juste le hook d'application)."""
    asset: Entity = env.scene[asset_cfg.name]
    payload = getattr(env, "_mouth_payload_kg", None)
    if payload is None:
        return torch.zeros(env.num_envs, device=env.device)
    phase = _gp_phase(env, command_name)
    gate = ((phase - hold_end) / ramp).clamp(0.0, 1.0)  # 0 avant grab -> 1 après
    fz = -(gate * payload) * gravity                     # (N,) force verticale (bas)

    bid = int(asset_cfg.body_ids[0])
    sid = int(asset_cfg.site_ids[0])
    p_mouth = asset.data.site_pos_w[:, sid, :]           # (N,3)
    p_com = asset.data.body_com_pos_w[:, bid, :]         # (N,3)
    F = torch.zeros((env.num_envs, 3), device=env.device, dtype=p_mouth.dtype)
    F[:, 2] = fz
    tau = torch.cross(p_mouth - p_com, F, dim=-1)        # applique F au mouth_tip
    asset.write_external_wrench_to_sim(
        forces=F.unsqueeze(1), torques=tau.unsqueeze(1), body_ids=[bid],
    )
    return torch.zeros(env.num_envs, device=env.device)


# ==============================================================================
# Domain Randomization Events
# ==============================================================================


# 【解读】重置 BAM 增益缩放后重新采样，避免每一局都乘上旧系数而越变越大。
def randomize_delayed_actuator_gains(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    kp_range: tuple[float, float],
    kd_range: tuple[float, float],
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 3241–3360 行（含新增中文注释）

````python
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    operation: str = "scale",
):
    """Randomize firmware PD gains per episode (NON-accumulating).

    Under the canonical BAM actuator (``bam.mjlab.BamActuator``) gains are scaled
    per-env via ``set_gains``/``reset_gains`` (the actuator owns ``kp_scale``/
    ``kd_scale``), so we never touch the MuJoCo model — no accumulation risk. The
    sampled per-joint factors are averaged into a single scalar per env (the
    actuator applies one scale across its joints), matching the previous behavior.
    Non-BAM actuators are skipped (e.g. the roller XmlActuator, which doesn't
    expose set_gains).

    Args:
        env: The environment
        env_ids: Environment IDs to randomize (None = all envs)
        kp_range: (min, max) for kp randomization
        kd_range: (min, max) for kd randomization
        asset_cfg: Asset configuration
        operation: unused (kept for cfg compatibility; scaling is always applied)
    """
    del operation
    from bam.mjlab import BamActuator

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.int)

    asset: Entity = env.scene[asset_cfg.name]

    for actuator in asset.actuators:
        if not isinstance(actuator, BamActuator):
            continue
        n_joints = len(actuator.ctrl_ids)
        kp_samples = torch.rand(len(env_ids), n_joints, device=env.device) * (kp_range[1] - kp_range[0]) + kp_range[0]
        kd_samples = torch.rand(len(env_ids), n_joints, device=env.device) * (kd_range[1] - kd_range[0]) + kd_range[0]
        # Restore nominal first (prevents accumulation), then apply fresh scale.
        actuator.reset_gains(env_ids)
        actuator.set_gains(
            env_ids,
            kp_scale=kp_samples.mean(dim=1, keepdim=True),
            kd_scale=kd_samples.mean(dim=1, keepdim=True),
        )


@requires_model_fields("dof_frictionloss", "dof_damping")
# 【解读】函数体不计算；装饰器要求把摩擦参数扩展成每环境一份，供 BAM 写入。
def expand_bam_friction_fields(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
):
    """No-op startup event whose only purpose is the decorator above.

    bam's BamActuator (mjlab_frictionloss branch) writes a per-env friction
    budget into MuJoCo's dof_frictionloss/dof_damping every step, which
    requires those model fields to be expanded per world. mjlab expands
    exactly the fields declared by event functions via requires_model_fields,
    so every env using the BAM actuator must register this event.
    """


# 【解读】每局重新采样 BAM 摩擦缩放，模拟不同舵机阻力。
def randomize_bam_friction(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    scale_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
):
    """Per-episode joint-friction randomization for the BAM actuator (NON-accumulating).

    Under BAM, MuJoCo's dof_frictionloss is zeroed (BAM computes friction in
    compute()), so stock dr.dof_frictionloss is a no-op. Instead this samples a
    per-env scalar in ``scale_range`` and applies it to the FrictionDRBamActuator's
    ``friction_scale``, which multiplies BAM's velocity-independent friction budget
    (Coulomb + Stribeck + load). Restores nominal (1.0) first to avoid accumulation.
    No-op on actuators without a friction_scale hook.
    """
    from mjlab_microduck.actuator.friction_dr_bam import FrictionDRBamActuator

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.int)

    asset: Entity = env.scene[asset_cfg.name]
    lo, hi = scale_range
    for actuator in asset.actuators:
        if isinstance(actuator, FrictionDRBamActuator):
            actuator.reset_friction_scale(env_ids)
            samples = torch.rand(len(env_ids), 1, device=env.device) * (hi - lo) + lo
            actuator.set_friction_scale(env_ids, samples)


# 【解读】同时改变质量和惯量，让策略适应身体参数误差。
def randomize_mass_and_inertia(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    scale_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
):
    """Randomize body mass and inertia together with the same scaling factor.

    This maintains physical consistency - mass and inertia must scale together
    to avoid creating invalid inertia tensors that cause simulation instability.

    Args:
        env: The environment
        env_ids: Environment IDs to randomize
        scale_range: (min, max) scaling factor applied to both mass and inertia
        asset_cfg: Asset configuration specifying which bodies to randomize
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.int)

    asset: Entity = env.scene[asset_cfg.name]

    # Get body indices
    body_ids = asset_cfg.body_ids
    if isinstance(body_ids, slice):
        body_ids = list(range(asset.num_bodies))[body_ids]
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 3361–3480 行（含新增中文注释）

````python
    body_indices = asset.indexing.body_ids[body_ids]

    # Sample ONE random scale per environment (applied to both mass and inertia)
    num_envs = len(env_ids)
    num_bodies = len(body_indices)
    scales = torch.rand(num_envs, num_bodies, device=env.device) * (scale_range[1] - scale_range[0]) + scale_range[0]

    # Store original values on first call
    if not hasattr(env, '_original_mass_inertia'):
        env._original_mass_inertia = {
            'mass': env.sim.model.body_mass[0, body_indices].clone(),
            'inertia': env.sim.model.body_inertia[0, body_indices].clone(),
        }

    # Reset to original first (to prevent accumulation)
    original = env._original_mass_inertia
    env.sim.model.body_mass[env_ids[:, None], body_indices] = original['mass'].unsqueeze(0).expand(num_envs, -1)
    env.sim.model.body_inertia[env_ids[:, None], body_indices] = original['inertia'].unsqueeze(0).expand(num_envs, -1, -1)

    # Apply same scale to both mass and inertia
    env.sim.model.body_mass[env_ids[:, None], body_indices] *= scales
    env.sim.model.body_inertia[env_ids[:, None], body_indices] *= scales.unsqueeze(-1)  # Scale all 3 inertia components


# 【解读】随训练进度改变收到站立命令的环境比例。
def standing_envs_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str,
    standing_stages: list[dict],
) -> torch.Tensor:
    """Update the relative number of standing environments based on training progress.

    Args:
        env: The RL environment
        env_ids: Environment IDs (unused, but required by curriculum interface)
        command_name: Name of the velocity command term
        standing_stages: List of dicts with 'step' and 'rel_standing_envs' keys
            Example: [
                {"step": 0, "rel_standing_envs": 0.02},
                {"step": 1000, "rel_standing_envs": 0.1},
                {"step": 2000, "rel_standing_envs": 0.2},
            ]

    Returns:
        Current rel_standing_envs value as a tensor
    """
    del env_ids  # Unused

    from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
    from typing import cast

    command_term = env.command_manager.get_term(command_name)
    assert command_term is not None, f"Command term '{command_name}' not found"

    cfg = cast(UniformVelocityCommandCfg, command_term.cfg)

    # Update rel_standing_envs based on current step
    for stage in standing_stages:
        if env.common_step_counter > stage["step"]:
            cfg.rel_standing_envs = stage["rel_standing_envs"]

    return torch.tensor([cfg.rel_standing_envs])


# 【解读】随训练进度改变速度跟踪奖励容差。
def velocity_tracking_std_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    reward_name: str,
    std_stages: list[dict],
) -> torch.Tensor:
    """Update velocity tracking std parameter based on training progress.

    Starts with loose std (easy rewards) to learn basic walking, then gradually
    tightens to improve velocity tracking accuracy.

    Args:
        env: The RL environment
        env_ids: Environment IDs (unused, but required by curriculum interface)
        reward_name: Name of the reward term (e.g., "track_linear_velocity")
        std_stages: List of dicts with 'step' and 'std' keys
            Example: [
                {"step": 0, "std": 0.5},      # Start loose - learn to walk
                {"step": 250, "std": 0.3},     # Moderate - refine gait
                {"step": 500, "std": 0.2},     # Strict - accurate tracking
            ]

    Returns:
        Current std value as a tensor
    """
    del env_ids  # Unused

    # Get reward term configuration
    reward_term_cfg = env.reward_manager.get_term_cfg(reward_name)

    # Update std based on current step
    current_std = std_stages[0]["std"]  # Default to first stage

    for stage in std_stages:
        if env.common_step_counter > stage["step"]:
            current_std = stage["std"]

    # Update the reward term's std parameter
    reward_term_cfg.params["std"] = current_std

    return torch.tensor([current_std])


# 【解读】随训练进度改变速度扰动范围。
def push_velocity_linear_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str,
    max_velocity_range: dict[str, tuple[float, float]],
    end_step: int,
) -> torch.Tensor:
    """Linearly ramp additive world-frame velocity kicks using total env steps."""
    del env_ids
    progress = min(1.0, max(0.0, float(env.common_step_counter) / end_step))
    term = env.event_manager.get_term_cfg(event_name)
    term.params["velocity_range"] = {
        axis: (lo * progress, hi * progress)
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 3481–3600 行（含新增中文注释）

````python
        for axis, (lo, hi) in max_velocity_range.items()
    }
    return torch.tensor([progress], device=env.device)


# 【解读】分阶段调整外部速度扰动强度。
def push_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str,
    push_stages: list[dict],
) -> torch.Tensor:
    """Update push velocity range based on training progress.

    Starts with no/small pushes to learn clean walking, then gradually increases
    to build robustness without disrupting early learning.

    Args:
        env: The RL environment
        env_ids: Environment IDs (unused, but required by curriculum interface)
        event_name: Name of the push event term (e.g., "push_robot")
        push_stages: List of dicts with 'step' and 'velocity_range' keys
            Example: [
                {"step": 0, "velocity_range": {"x": (0.0, 0.0), "y": (0.0, 0.0)}},
                {"step": 250, "velocity_range": {"x": (-0.15, 0.15), "y": (-0.15, 0.15)}},
                {"step": 500, "velocity_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3)}},
            ]

    Returns:
        Current max push magnitude as a tensor
    """
    del env_ids  # Unused

    # NOTE: must update the live EventManager term_cfg, not env.cfg.events —
    # EventManager.__init__ does deepcopy(cfg), so mutating env.cfg.events is a no-op.
    event_cfg = env.event_manager.get_term_cfg(event_name)

    # Update velocity_range based on current step
    current_range = push_stages[0]["velocity_range"]  # Default to first stage

    for stage in push_stages:
        if env.common_step_counter > stage["step"]:
            current_range = stage["velocity_range"]

    # Update the event configuration's velocity_range parameter
    event_cfg.params["velocity_range"] = current_range

    # Return max magnitude for logging
    max_push = max(abs(current_range["x"][0]), abs(current_range["x"][1]))
    return torch.tensor([max_push])


# 【解读】随训练进度改变轮子摩擦；属于滑行任务。
def wheel_friction_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str,
    ranges_stages: list[dict],
) -> torch.Tensor:
    """Update wheel friction based on training step stages."""
    del env_ids  # Unused

    current_ranges = ranges_stages[0]["ranges"]
    for stage in ranges_stages:
        if env.common_step_counter > stage["step"]:
            current_ranges = stage["ranges"]

    env.event_manager.get_term_cfg(event_name).params["ranges"] = current_ranges
    return torch.tensor([current_ranges[0]])


# 【解读】按控制步数选择奖励权重阶段；它改评分规则，不是直接改网络权重。
def reward_weight(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    reward_name: str,
    weight_stages: list[dict],
) -> torch.Tensor:
    """Step-staged reward weight curriculum.

    mjlab 1.3.0 dropped the built-in ``mdp.reward_weight`` helper, so microduck
    provides its own. ``weight_stages`` is a list of ``{"step": int, "weight":
    float}`` dicts; the weight of the latest stage whose step has elapsed is
    applied. Mutates the live RewardManager term cfg (not env.cfg, which is a
    deepcopy at manager init).
    """
    del env_ids
    term_cfg = env.reward_manager.get_term_cfg(reward_name)
    for stage in weight_stages:
        if env.common_step_counter > stage["step"]:
            term_cfg.weight = stage["weight"]
    return torch.tensor([term_cfg.weight])


# 【解读】随控制步数扩大重心随机化范围，逐渐增加难度。
def com_range_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str,
    range_stages: list[dict],
) -> torch.Tensor:
    """Update CoM randomization range based on training progress.

    Gradually increases the CoM offset range so the robot first learns to walk
    with a small CoM uncertainty, then progressively larger.

    Args:
        env: The RL environment
        env_ids: Environment IDs (unused)
        event_name: Name of the CoM randomization event (e.g., "randomize_com")
        range_stages: List of dicts with 'step' and 'range' keys (range in meters)
            Example: [
                {"step": 0,          "range": 0.003},
                {"step": 1000 * 24,  "range": 0.005},
                {"step": 2000 * 24,  "range": 0.008},
            ]

    Returns:
        Current range value as a tensor (for logging)
    """
    del env_ids

    # NOTE: must update the live EventManager term_cfg, not env.cfg.events —
    # EventManager.__init__ does deepcopy(cfg), so mutating env.cfg.events is a no-op.
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 3601–3720 行（含新增中文注释）

````python
    event_cfg = env.event_manager.get_term_cfg(event_name)

    current_range = range_stages[0]["range"]
    for stage in range_stages:
        if env.common_step_counter > stage["step"]:
            current_range = stage["range"]

    event_cfg.params["ranges"] = (-current_range, current_range)
    return torch.tensor([current_range])


# 【解读】地形与朝向部分的辅助函数；只有相应配置引用它时才执行。
def slope_move_masks(distance: "torch.Tensor", size_x: float):
    """Masques de promotion/rétrogradation du curriculum de pente.

    move_up   : a parcouru plus de 40% de la tuile → il a dévalé la rampe,
                on la rend plus raide. Aligné sur la termination
                terrain_edge_reached (~3.8 m, threshold_fraction=0.95 par
                défaut sur size_x=8.0), qui termine l'épisode avant le seuil
                de moitié (4.0 m) — sans cet alignement un traverseur réussi
                n'est jamais promu.
    move_down : a à peine avancé (< 20% de la tuile) → chute/blocage précoce,
                on adoucit la rampe.
    """
    move_up = distance > size_x * 0.4
    move_down = (distance < size_x * 0.2) & (~move_up)
    return move_up, move_down


# 【解读】地形与朝向部分的辅助函数；只有相应配置引用它时才执行。
def terrain_levels_slope(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> torch.Tensor:
    """Curriculum de raideur pour roller_slope (pas de vitesse commandée).

    Progression basée sur la distance en x parcourue depuis l'origine de spawn.
    """
    asset = env.scene["robot"]
    terrain = env.scene.terrain
    assert terrain is not None
    terrain_generator = terrain.cfg.terrain_generator
    assert terrain_generator is not None

    distance = (
        asset.data.root_link_pos_w[env_ids, 0] - env.scene.env_origins[env_ids, 0]
    )
    move_up, move_down = slope_move_masks(distance, terrain_generator.size[0])
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


# 【解读】按阶段改变速度命令范围。
def velocity_command_ranges_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str,
    velocity_stages: list[dict],
    update_lin_vel_y: bool = True,
    update_ang_vel_z: bool = True,
    forward_only: bool = False,
) -> torch.Tensor:
    """Update velocity command ranges based on training progress.

    Gradually increases the commanded velocity ranges to allow the robot to learn
    higher speeds progressively. Starts with smaller ranges for stable learning,
    then expands to more challenging velocities.

    Args:
        env: The RL environment
        env_ids: Environment IDs (unused, but required by curriculum interface)
        command_name: Name of the velocity command term (e.g., "twist")
        velocity_stages: List of dicts with 'step', 'lin_vel_range', and 'ang_vel_range' keys
            Example: [
                {"step": 0, "lin_vel_range": 0.3, "ang_vel_range": 1.5},
                {"step": 500 * 24, "lin_vel_range": 0.4, "ang_vel_range": 1.75},
                {"step": 1000 * 24, "lin_vel_range": 0.5, "ang_vel_range": 2.0},
            ]

    Returns:
        Current max linear velocity as a tensor
    """
    del env_ids  # Unused

    from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
    from typing import cast

    command_term = env.command_manager.get_term(command_name)
    assert command_term is not None, f"Command term '{command_name}' not found"

    cfg = cast(UniformVelocityCommandCfg, command_term.cfg)

    # Update velocity ranges based on current step
    current_lin_vel = velocity_stages[0]["lin_vel_range"]
    current_ang_vel = velocity_stages[0]["ang_vel_range"]

    for stage in velocity_stages:
        if env.common_step_counter > stage["step"]:
            current_lin_vel = stage["lin_vel_range"]
            current_ang_vel = stage["ang_vel_range"]

    # Update command ranges
    if forward_only:
        cfg.ranges.lin_vel_x = (0.0, current_lin_vel)
    else:
        cfg.ranges.lin_vel_x = (-current_lin_vel, current_lin_vel)
    if update_lin_vel_y:
        cfg.ranges.lin_vel_y = (-current_lin_vel, current_lin_vel)
    if update_ang_vel_z:
        cfg.ranges.ang_vel_z = (-current_ang_vel, current_ang_vel)

    return torch.tensor([current_lin_vel])


# 【解读】把重力方向投影到机器人坐标系，让策略感知身体倾斜。
def projected_gravity(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Projected gravity vector in body frame.

    Returns the gravity vector projected into the robot's body frame,
    representing pure orientation without linear acceleration.
    This is simpler than raw accelerometer and only depends on orientation.

    Returns:
        torch.Tensor: Projected gravity in body frame (num_envs, 3)
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 3721–3840 行（含新增中文注释）

````python
    """
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.projected_gravity_b


# 【解读】为每个环境生成并缓存 IMU 安装偏转；四元数用来表示旋转。
def _imu_misalignment_quat(env: ManagerBasedRlEnv, max_angle_rad: float) -> torch.Tensor:
    """Per-env constant IMU mounting-misalignment rotation (sampled once).

    Models a fixed small mounting/calibration error of the IMU on each robot.
    Sampled lazily on first use and cached — constant per env for the whole run
    (like a startup randomization), so it's a *systematic per-robot bias*, not
    per-step noise. Replaces the old randomize_imu_orientation event, which wrote
    site_quat (not per-env expanded under mjlab 1.3.0, and not read by the
    projected_gravity / base_ang_vel observations anyway).

    Returns a (num_envs, 4) unit quaternion (w, x, y, z).
    """
    q = getattr(env, "_imu_misalign_quat", None)
    if q is None:
        n = env.num_envs
        axis = torch.randn(n, 3, device=env.device)
        axis = axis / (torch.norm(axis, dim=-1, keepdim=True) + 1e-8)
        angle = torch.rand(n, device=env.device) * max_angle_rad  # [0, max]
        q = quat_from_angle_axis(angle, axis)
        env._imu_misalign_quat = q
    return q


# 【解读】用模拟的 IMU 安装偏差旋转重力方向，输出姿态观测。
def projected_gravity_imu_misaligned(
    env: ManagerBasedRlEnv,
    max_angle_deg: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """projected_gravity with a per-env constant IMU mounting misalignment."""
    asset: Entity = env.scene[asset_cfg.name]
    q = _imu_misalignment_quat(env, math.radians(max_angle_deg))
    return quat_apply(q, asset.data.projected_gravity_b)


# 【解读】用同一 IMU 安装偏差旋转身体角速度，保持两种观测一致。
def base_ang_vel_imu_misaligned(
    env: ManagerBasedRlEnv,
    max_angle_deg: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """base angular velocity with the SAME per-env IMU misalignment as gravity."""
    asset: Entity = env.scene[asset_cfg.name]
    q = _imu_misalignment_quat(env, math.radians(max_angle_deg))
    return quat_apply(q, asset.data.root_link_ang_vel_b)


# 【解读】根据身体运动与重力构造加速度计观测。
def raw_accelerometer(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Raw accelerometer reading (includes gravity + linear acceleration).

    Returns normalized raw accelerometer which mimics what a real IMU measures.
    This is different from pure projected_gravity which only reflects orientation.
    Reads from the MuJoCo accelerometer sensor "imu_accel".

    Returns:
        torch.Tensor: Normalized raw accelerometer reading (num_envs, 3)
    """
    asset: Entity = env.scene[asset_cfg.name]

    # Access the model to find the sensor address
    # The accelerometer sensor is the 5th sensor (index 4) in robot.xml
    # Sensors: framequat, gyro, gyro, velocimeter, accelerometer, subtreeangmom
    mj_model = asset.data.model

    # Get sensor address from model arrays (sensor_adr is torch tensor)
    sensor_adr_array = mj_model.sensor_adr  # This is a TorchArray/tensor
    sensor_id = 4  # imu_accel is the 5th sensor (0-indexed)
    sensor_adr = int(sensor_adr_array[sensor_id].item())  # Convert to Python int

    # Read accelerometer data (specific force measured by sensor)
    # Shape: (num_envs, 3)
    accel_raw = asset.data.data.sensordata[:, sensor_adr:sensor_adr+3]

    # MuJoCo accelerometer measures specific force (like real sensor)
    # Negate to match convention: when at rest upright, should point down
    accel_negated = -accel_raw

    # Normalize to unit vector
    accel_norm = torch.norm(accel_negated, dim=-1, keepdim=True)
    accel_normalized = torch.where(
        accel_norm > 0.1,
        accel_negated / accel_norm,
        asset.data.projected_gravity_b  # Fallback to projected gravity
    )

    return accel_normalized

# 【解读】给 IMU 方向加入随机安装偏差。
def randomize_imu_orientation(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    max_angle_deg: float = 2.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
):
    """Randomize IMU sensor mounting orientation by small angles.

    Simulates slight mounting errors or calibration offsets in the real robot.
    The IMU orientation is randomized by rotating around random axes by up to max_angle_deg.

    Args:
        env: The environment
        env_ids: Environment IDs to randomize
        max_angle_deg: Maximum rotation angle in degrees (default 2.0°)
        asset_cfg: Asset configuration
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.int)

    asset: Entity = env.scene[asset_cfg.name]

    # IMU site is the first site (index 0) in robot.xml
    # Sites: imu (0), left_foot (1), right_foot (2)
    site_id = 0
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 3841–3960 行（含新增中文注释）

````python

    # Store original orientation on first call
    if not hasattr(env, '_original_imu_quat'):
        env._original_imu_quat = env.sim.model.site_quat[0, site_id].clone()

    # Generate random rotations for each environment
    num_envs = len(env_ids)
    max_angle_rad = max_angle_deg * torch.pi / 180.0

    # Random rotation angles [-max_angle, +max_angle] for each axis
    angles = (torch.rand(num_envs, 3, device=env.device) * 2 - 1) * max_angle_rad

    # Convert Euler angles to quaternions (small angle approximation for efficiency)
    # For small angles: quat ≈ [1, θx/2, θy/2, θz/2]
    half_angles = angles / 2.0
    quats_delta = torch.zeros(num_envs, 4, device=env.device)
    quats_delta[:, 0] = 1.0  # w component
    quats_delta[:, 1:] = half_angles  # x, y, z components

    # Normalize the quaternion
    quats_delta = quats_delta / torch.norm(quats_delta, dim=1, keepdim=True)

    # Get original quaternion and apply delta rotation
    original_quat = env._original_imu_quat.unsqueeze(0).expand(num_envs, -1)

    # Quaternion multiplication: q_new = q_delta * q_original
    # q1 * q2 = [w1*w2 - dot(v1,v2), w1*v2 + w2*v1 + cross(v1,v2)]
    w1, x1, y1, z1 = quats_delta[:, 0], quats_delta[:, 1], quats_delta[:, 2], quats_delta[:, 3]
    w2, x2, y2, z2 = original_quat[:, 0], original_quat[:, 1], original_quat[:, 2], original_quat[:, 3]

    new_quat = torch.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,  # w
        w1*x2 + x1*w2 + y1*z2 - z1*y2,  # x
        w1*y2 - x1*z2 + y1*w2 + z1*x2,  # y
        w1*z2 + x1*y2 - y1*x2 + z1*w2,  # z
    ], dim=1)

    # Apply to the selected environments
    env.sim.model.site_quat[env_ids, site_id] = new_quat


# 【解读】判断当前是否是站立命令阶段。
def standing_phase(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Simple time-based phase for standing task.

    Returns a scalar phase value that cycles from 0 to 1 based on time.
    This allows the policy to have a sense of time progression even when standing.

    Args:
        env: The RL environment
        asset_cfg: Not used, but kept for API consistency

    Returns:
        Phase value [0, 1] as tensor of shape (num_envs, 1)
    """
    # Simple time-based phase that cycles every 2 seconds
    # This gives the policy a time-varying signal
    phase_period = 2.0  # seconds
    time = env.episode_length_buf * env.step_dt
    phase = (time % phase_period) / phase_period

    return phase.unsqueeze(-1)  # Shape: (num_envs, 1)


# 【解读】根据命令状态调整离地时间评分。
def air_time_adaptive(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str = "twist",
    command_threshold: float = 0.01,    # below this: no reward (standing)
    running_threshold: float = 0.5,     # above this: use running air-time window
    walk_threshold_min: float = 0.10,
    walk_threshold_max: float = 0.25,
    run_threshold_min: float = 0.05,
    run_threshold_max: float = 0.25,
) -> torch.Tensor:
    """Air-time reward with separate swing-time windows for walking vs running.

    - command < command_threshold  → 0 (standing, no reward)
    - command_threshold–running_threshold → walk window [walk_min, walk_max]
    - command > running_threshold  → run  window [run_min,  run_max]

    This lets the walking gait keep its deliberate 100–250 ms swing while
    running can use a faster 50–250 ms cadence.
    """
    sensor = env.scene.sensors[sensor_name]
    current_air_time = sensor.data.current_air_time  # (num_envs, num_feet)
    assert current_air_time is not None

    command = env.command_manager.get_command(command_name)
    total_speed = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])

    is_walking = ((total_speed >= command_threshold) & (total_speed < running_threshold)).float()  # (num_envs,)
    is_running = (total_speed >= running_threshold).float()

    # Per-env thresholds broadcast over feet
    tmin = (is_walking * walk_threshold_min + is_running * run_threshold_min).unsqueeze(1)
    tmax = (is_walking * walk_threshold_max + is_running * run_threshold_max).unsqueeze(1)

    in_range = (current_air_time > tmin) & (current_air_time < tmax)
    reward = torch.sum(in_range.float(), dim=1)  # sum over feet

    # Zero reward when standing
    active = (total_speed >= command_threshold).float()
    return reward * active


# 【解读】速度命令为零时奖励静止，避免不该动时也迈步。
def stillness_at_zero_command(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    command_name: str = "twist",
    command_threshold: float = 0.01,
    vel_std: float = 0.1,
) -> torch.Tensor:
    """Reward staying still when command is near zero.

    Returns exp(-body_vel² / vel_std²) when command < threshold, else 0.
    This is monotonically decreasing with body speed — moving faster is always
    less rewarding. There is no threshold the robot can cross to 'escape' it,
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 3961–4080 行（含新增中文注释）

````python
    unlike gate-based stepping penalties.
    """
    asset: Entity = env.scene[asset_cfg.name]

    command = env.command_manager.get_command(command_name)
    total_speed = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    is_standing_cmd = (total_speed < command_threshold).float()

    body_vel = torch.norm(asset.data.root_link_vel_w[:, :2], dim=1)
    stillness = torch.exp(-body_vel ** 2 / vel_std ** 2)

    return is_standing_cmd * stillness


# 【解读】分别设置转向与俯仰/侧倾角速度容差，避免一起收紧。
def track_angular_velocity_split_std(
    env: ManagerBasedRlEnv,
    std: float,
    xy_std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Track yaw speed with its own tolerance, retaining XY rate regularization."""
    command = env.command_manager.get_command(command_name)
    actual = env.scene[asset_cfg.name].data.root_link_ang_vel_b
    yaw_error = torch.square(command[:, 2] - actual[:, 2]) / std**2
    xy_error = torch.sum(torch.square(actual[:, :2]), dim=-1) / xy_std**2
    return torch.exp(-yaw_error - xy_error)


# 【解读】低速度命令时计算关节偏离 HOME 的绝对值，帮助站稳。
def joint_pos_l1_when_standing(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    command_name: str = "twist",
    linear_threshold: float = 0.03,
    angular_threshold: float = 1e-6,
) -> torch.Tensor:
    """L1 joint deviation from HOME below the commanded translation threshold.

    A nonzero turn command disables the cost. Gate on commands, not measured
    motion: stopping at a joint limit must not make the position cost disappear.
    """
    command = env.command_manager.get_command(command_name)
    low_speed = torch.linalg.vector_norm(command[:, :2], dim=-1) < linear_threshold
    no_turn = command[:, 2].abs() <= angular_threshold
    asset: Entity = env.scene[asset_cfg.name]
    error = (
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    )
    return error.abs().sum(dim=-1) * (low_speed & no_turn)


# 【解读】站立命令时计算关节速度平方和，抑制乱动。
def joint_vel_l2_when_standing(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    command_name: str = "twist",
    command_threshold: float = 0.01,
) -> torch.Tensor:
    """Penalise leg joint velocities only when command is near zero.

    Targets the standing-shake problem: the policy makes rapid oscillating
    corrections around the home pose when standing. Gated on command so it
    does not affect the walking gait at all.
    """
    asset: Entity = env.scene[asset_cfg.name]

    command = env.command_manager.get_command(command_name)
    total_speed = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    is_standing_cmd = (total_speed < command_threshold).float()

    leg_indices = list(range(0, 5)) + list(range(9, 14))
    joint_vel = asset.data.joint_vel[:, leg_indices]
    vel_sq = torch.sum(joint_vel ** 2, dim=-1)

    return is_standing_cmd * vel_sq


# 【解读】站立命令时计算额外迈步惩罚。
def foot_step_penalty_when_standing(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    command_name: str = "twist",
    command_threshold: float = 0.01,
    body_vel_threshold: float = 0.2,
    air_time_threshold: float = 0.05,
) -> torch.Tensor:
    """Penalise stepping when at zero command and the body is not being pushed.

    Symmetric counterpart to the air_time reward:
    - air_time gives  +reward for stepping when command > threshold  (walk)
    - this gives      -reward for stepping when command < threshold  (stand)

    The body-velocity gate prevents penalising recovery steps after a push:
    if the robot is already moving fast (pushed), no penalty is applied so it
    can still take steps to catch itself.

    Returns a value in [0, 1] (use a negative weight in the config).
    """
    asset: Entity = env.scene[asset_cfg.name]
    contact_sensor = env.scene.sensors["feet_ground_contact"]

    # Was either foot recently lifted? (last completed air phase > threshold)
    air_time = contact_sensor.data.last_air_time[:, :2]  # (num_envs, 2)
    any_foot_stepped = (air_time > air_time_threshold).any(dim=1).float()

    # Are we in standing mode? (command near zero)
    command = env.command_manager.get_command(command_name)
    total_speed = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    is_standing = (total_speed < command_threshold).float()

    # Is the body still? (not being pushed)
    body_vel = torch.norm(asset.data.root_link_vel_w[:, :2], dim=1)
    is_still = (body_vel < body_vel_threshold).float()

    return any_foot_stepped * is_standing * is_still


# 【解读】倒地恢复阶段奖励有助于起身的迈步。
def recovery_stepping_reward(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    command_name: str = "twist",
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 4081–4200 行（含新增中文注释）

````python
    command_threshold: float = 0.01,
    velocity_threshold: float = 0.3,
    air_time_threshold: float = 0.05,
) -> torch.Tensor:
    """Reward foot air time only when at zero command AND robot has high velocity (recovering from push).

    This encourages the robot to take steps to recover balance when pushed,
    but does NOT fire during normal walking (command > threshold).

    Args:
        env: The RL environment
        asset_cfg: Asset configuration (unused but kept for API consistency)
        command_name: Name of the velocity command in the command manager
        command_threshold: Speed below which the robot is considered to be in standing mode
        velocity_threshold: Linear velocity threshold to activate stepping reward (m/s)
        air_time_threshold: Minimum air time to count as a step (seconds)

    Returns:
        Reward tensor of shape (num_envs,)
    """
    asset: Entity = env.scene[asset_cfg.name]

    # Only fire for standing envs (command near zero)
    command = env.command_manager.get_command(command_name)
    total_speed = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    is_standing_cmd = (total_speed < command_threshold).float()

    # Get base linear velocity magnitude
    base_lin_vel = asset.data.root_link_vel_w[:, :3]  # (num_envs, 3)
    vel_magnitude = torch.norm(base_lin_vel[:, :2], dim=1)  # Only XY plane

    # Only reward stepping when velocity is high (being pushed)
    should_step = vel_magnitude > velocity_threshold

    # Get foot air time from contact sensor
    contact_sensor = env.scene.sensors["feet_ground_contact"]
    air_time = contact_sensor.data.last_air_time[:, :2]  # (num_envs, 2) - left and right foot

    # Reward if either foot has been in air recently
    foot_in_air = (air_time > air_time_threshold).any(dim=1)  # (num_envs,)

    # Only give reward when: standing command AND high body velocity AND foot stepped
    reward = is_standing_cmd * should_step.float() * foot_in_air.float()

    return reward


# 【解读】按运动状态调整姿态约束的强度。
def adaptive_pose_weight(
    env: ManagerBasedRlEnv,
    base_pose_reward: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    velocity_threshold: float = 0.3,
    min_weight: float = 0.3,
) -> torch.Tensor:
    """Reduce pose tracking weight when robot has high velocity (recovering from push).

    This gives the robot freedom to deviate from the standing pose when taking
    recovery steps, while maintaining strict pose tracking when standing still.

    Args:
        env: The RL environment
        base_pose_reward: The original pose reward (before weighting)
        asset_cfg: Asset configuration (unused but kept for API consistency)
        velocity_threshold: Linear velocity threshold to start reducing weight (m/s)
        min_weight: Minimum weight multiplier (0-1) at high velocities

    Returns:
        Weighted reward tensor of shape (num_envs,)
    """
    asset: Entity = env.scene[asset_cfg.name]

    # Get base linear velocity magnitude
    base_lin_vel = asset.data.root_link_vel_w[:, :3]  # (num_envs, 3)
    vel_magnitude = torch.norm(base_lin_vel[:, :2], dim=1)  # Only XY plane

    # Compute weight: 1.0 when stationary, min_weight at high velocity
    # Use smooth transition via sigmoid-like function
    weight = min_weight + (1.0 - min_weight) * torch.exp(
        -((vel_magnitude - velocity_threshold) / velocity_threshold).clamp(min=0.0) ** 2
    )

    return base_pose_reward * weight


# 【解读】开局状态与扰动部分的辅助函数；只有相应配置引用它时才执行。
def randomize_base_orientation(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    max_pitch_deg: float = 10.0,
    max_roll_deg: float = 5.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
):
    """Randomize base orientation at episode start to force reactive behavior.

    Adds random pitch and roll to the robot's base orientation at the start of
    each episode. This prevents the policy from memorizing a single initial state
    and forces it to use feedback to adapt to different orientations.

    Args:
        env: The environment
        env_ids: Environment IDs to randomize
        max_pitch_deg: Maximum pitch angle in degrees (forward/backward tilt)
        max_roll_deg: Maximum roll angle in degrees (side-to-side tilt)
        asset_cfg: Asset configuration
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.int)

    asset: Entity = env.scene[asset_cfg.name]
    num_envs = len(env_ids)

    # Generate random pitch and roll angles
    max_pitch_rad = max_pitch_deg * torch.pi / 180.0
    max_roll_rad = max_roll_deg * torch.pi / 180.0

    pitch = (torch.rand(num_envs, device=env.device) * 2 - 1) * max_pitch_rad
    roll = (torch.rand(num_envs, device=env.device) * 2 - 1) * max_roll_rad
    yaw = torch.zeros(num_envs, device=env.device)  # Keep yaw at 0

````

src/mjlab_microduck/tasks/mdp.py｜原文件第 4201–4320 行（含新增中文注释）

````python
    # Convert Euler angles (roll, pitch, yaw) to quaternion
    # Using the standard aerospace sequence (ZYX)
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)
    cp = torch.cos(pitch * 0.5)
    sp = torch.sin(pitch * 0.5)
    cr = torch.cos(roll * 0.5)
    sr = torch.sin(roll * 0.5)

    quat_w = cr * cp * cy + sr * sp * sy
    quat_x = sr * cp * cy - cr * sp * sy
    quat_y = cr * sp * cy + sr * cp * sy
    quat_z = cr * cp * sy - sr * sp * cy

    new_quat = torch.stack([quat_w, quat_x, quat_y, quat_z], dim=1)

    # Normalize quaternion
    new_quat = new_quat / torch.norm(new_quat, dim=1, keepdim=True)

    # Get root position index (freejoint starts at qpos index 0)
    # Freejoint: [x, y, z, qw, qx, qy, qz]
    root_quat_idx = 3  # Quaternion starts at index 3

    # Apply the randomized orientation to selected environments
    env.sim.data.qpos[env_ids, root_quat_idx:root_quat_idx+4] = new_quat


# 【解读】开局状态与扰动部分的辅助函数；只有相应配置引用它时才执行。
def set_face_down_orientation(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
):
    """Set the robot to a prone (belly-down) orientation for stand-up training.

    Rotates the robot 90° forward around the pitch axis (Y) so the front/belly
    faces the ground and legs point upward. Combined with a random yaw.

    Quaternion derivation:
        quat_pitch90 = [s, 0, s, 0]   where s = sqrt(2)/2  (90° around Y)
        quat_yaw     = [cy, 0, 0, sy]
        combined     = quat_yaw * quat_pitch90 = [s*cy, -s*sy, s*cy, s*sy]
    """
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.int)
    num = len(env_ids)

    yaw = torch.rand(num, device=env.device) * 2 * np.pi - np.pi
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)
    s = 2.0 ** -0.5  # sqrt(2)/2

    new_quat = torch.stack(
        [
            s * cy,   # w
            -s * sy,  # x
            s * cy,   # y
            s * sy,   # z
        ],
        dim=1,
    )

    # Freejoint qpos: [x, y, z, qw, qx, qy, qz, ...]
    env.sim.data.qpos[env_ids, 3:7] = new_quat
    env.sim.data.qvel[env_ids, :6] = 0.0


# 【解读】开局状态与扰动部分的辅助函数；只有相应配置引用它时才执行。
def set_random_prone_orientation(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    face_down_prob: float = 0.5,
):
    """Randomly initialize each env as face-down (belly) or face-up (back), with random yaw.

    Face-down:  +90° pitch → quat = [s*cy, -s*sy,  s*cy,  s*sy]
    Face-up:    -90° pitch → quat = [s*cy,  s*sy, -s*cy,  s*sy]

    Args:
        face_down_prob: probability of sampling face-down (vs face-up). A curriculum
            can ramp this from a high initial value (easier task) toward 0.5.
    """
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.int)
    num = len(env_ids)

    yaw = torch.rand(num, device=env.device) * 2 * np.pi - np.pi
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)
    s = 2.0 ** -0.5  # sqrt(2)/2

    face_down = torch.stack([ s * cy, -s * sy,  s * cy,  s * sy], dim=1)
    face_up   = torch.stack([ s * cy,  s * sy, -s * cy,  s * sy], dim=1)

    mask = torch.rand(num, device=env.device) < face_down_prob  # True → face-down
    new_quat = torch.where(mask.unsqueeze(1), face_down, face_up)

    env.sim.data.qpos[env_ids, 3:7] = new_quat
    env.sim.data.qvel[env_ids, :6] = 0.0


# 【解读】开局状态与扰动部分的辅助函数；只有相应配置引用它时才执行。
def set_random_ground_state(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    face_down_prob: float = 0.4,
    face_up_prob: float = 0.4,
    sitting_prob: float = 0.2,
    standing_prob: float = 0.0,
    prone_z_min: float = 0.20,
    prone_z_max: float = 0.25,
    sitting_z_min: float = 0.07,
    sitting_z_max: float = 0.09,
    standing_z_min: float = 0.11,
    standing_z_max: float = 0.12,
    sitting_joint_overrides: Optional[dict] = None,
    sitting_joint_noise_std: float = 0.0,
    sitting_tilt_max: float = 0.0,
    face_up_roll_max: float = 0.0,
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 4321–4440 行（含新增中文注释）

````python
):
    """Reset to a random ground state: face-down, face-up, sitting, or standing.

    Broader than ``set_random_prone_orientation`` — used by the stand-up env so
    the policy learns to recover from any plausible pose, including the sitting
    keyframe (rest state of the sit policy) and an already-standing pose (so it
    also learns to *hold* a stand, not only to rise).

    Modes (probabilities are normalized; they need not sum to 1.0):
      - face-down (belly to floor): +90° pitch, random yaw, z in [prone_z_min, prone_z_max].
      - face-up   (back to floor):  -90° pitch, random yaw, z in [prone_z_min, prone_z_max].
      - sitting:                    upright (±sitting_tilt_max), random yaw, z low,
                                    joints set to ``sitting_joint_overrides``.
      - standing:                   upright (±sitting_tilt_max), random yaw, z in
                                    [standing_z_min, standing_z_max], joints left at
                                    HOME (whatever ``reset_robot_joints`` set).

    Args:
        sitting_joint_overrides: ``{qpos_joint_index: angle_rad}`` to write into
            ``qpos[7+idx]`` for envs sampled into the sitting bucket. ``None``
            keeps joints at whatever ``reset_robot_joints`` already set.
    """
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.int)
    num = len(env_ids)

    total = face_down_prob + face_up_prob + sitting_prob + standing_prob
    p_fd  = face_down_prob / total
    p_fu  = (face_down_prob + face_up_prob) / total
    p_sit = (face_down_prob + face_up_prob + sitting_prob) / total

    yaw = torch.rand(num, device=env.device) * 2 * np.pi - np.pi
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)
    s = 2.0 ** -0.5  # sqrt(2)/2

    face_down = torch.stack([ s * cy, -s * sy,  s * cy,  s * sy], dim=1)
    face_up   = torch.stack([ s * cy,  s * sy, -s * cy,  s * sy], dim=1)
    # Upright sitting: yaw-only by default, with optional ±sitting_tilt_max
    # pitch/roll noise so the policy doesn't overfit to perfectly-upright starts.
    if sitting_tilt_max > 0.0:
        pitch = (torch.rand(num, device=env.device) * 2 - 1) * sitting_tilt_max
        roll  = (torch.rand(num, device=env.device) * 2 - 1) * sitting_tilt_max
        cp = torch.cos(pitch * 0.5); sp = torch.sin(pitch * 0.5)
        cr = torch.cos(roll  * 0.5); sr = torch.sin(roll  * 0.5)
        # ZYX intrinsic Euler → quaternion (yaw * pitch * roll).
        sit_w = cr * cp * cy + sr * sp * sy
        sit_x = sr * cp * cy - cr * sp * sy
        sit_y = cr * sp * cy + sr * cp * sy
        sit_z = cr * cp * sy - sr * sp * cy
        sitting = torch.stack([sit_w, sit_x, sit_y, sit_z], dim=1)
    else:
        sitting = torch.stack([cy, torch.zeros_like(cy), torch.zeros_like(cy), sy], dim=1)

    u = torch.rand(num, device=env.device)
    is_fd    = u < p_fd
    is_fu    = (u >= p_fd) & (u < p_fu)
    is_sit   = (u >= p_fu) & (u < p_sit)
    is_stand = u >= p_sit

    # Face-up partial-roll noise: rotate the supine pose about the body's long
    # axis by uniform ±face_up_roll_max. WHY (2026-07, back-recovery was
    # seed-lucky): the reward landscape between supine and prone is FLAT —
    # upright_linear (cos tilt) is ≈0 through the whole roll, height doesn't
    # change — so rolling off the back only pays via the front-rise path that
    # follows, a long-horizon dependency that noisy exploration rarely finds
    # from a perfectly flat supine start. With roll noise, a fraction of
    # face-up spawns start near-on-side (partway along the roll): the policy
    # learns roll-completion from easy starts and generalizes back to flat
    # supine — a built-in reverse curriculum. Uniform sampling keeps every
    # difficulty represented (flat back |roll|<15° ≈ 17% at ±90°), so no
    # annealing schedule is needed, and varied post-fall poses are realistic
    # DR for deployment anyway.
    if face_up_roll_max > 0.0:
        theta = (torch.rand(num, device=env.device) * 2 - 1) * face_up_roll_max
        ct = torch.cos(theta * 0.5)
        st = torch.sin(theta * 0.5)
        # Log-roll = rotation about the body's LONG axis, which is body z (the
        # spine: trunk z is up when standing → horizontal when lying). NOT body
        # x — supine leaves body x pointing skyward, so an x-roll would only
        # spin the robot in place like the yaw noise already does.
        # Body-frame rotation → right-multiply: q_fu ⊗ [ct, 0, 0, st].
        w, x, y, z = face_up[:, 0], face_up[:, 1], face_up[:, 2], face_up[:, 3]
        face_up = torch.stack(
            [
                w * ct - z * st,
                x * ct + y * st,
                y * ct - x * st,
                w * st + z * ct,
            ],
            dim=1,
        )

    # Sitting and standing share the same upright orientation (identity + optional
    # ±sitting_tilt_max); they differ only in trunk height and joint pose.
    new_quat = face_down.clone()
    new_quat[is_fu]    = face_up[is_fu]
    new_quat[is_sit]   = sitting[is_sit]
    new_quat[is_stand] = sitting[is_stand]

    # Random z per env: prone heights for face-down/up, low for sit, ~standing for stand.
    z_prone = torch.rand(num, device=env.device) * (prone_z_max - prone_z_min) + prone_z_min
    z_sit   = torch.rand(num, device=env.device) * (sitting_z_max - sitting_z_min) + sitting_z_min
    z_stand = torch.rand(num, device=env.device) * (standing_z_max - standing_z_min) + standing_z_min
    new_z = z_prone.clone()
    new_z = torch.where(is_sit, z_sit, new_z)
    new_z = torch.where(is_stand, z_stand, new_z)

    env.sim.data.qpos[env_ids, 2]   = new_z
    env.sim.data.qpos[env_ids, 3:7] = new_quat
    env.sim.data.qvel[env_ids, :6]  = 0.0

    # Sitting-bucket joint overrides (e.g. knee/ankle bent to keyframe).
    # Override keys are SERVO indices (14-joint layout); translate to entity
    # joint indices so models with interleaved passive_* joints (backlash)
    # write the intended joints. qpos column = 7 + entity joint index
    # (robot free joint first, all hinges 1-dof).
    asset: Entity = env.scene[asset_cfg.name]
    servo_ids = _servo_joint_ids(env, asset)
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 4441–4560 行（含新增中文注释）

````python
    if sitting_joint_overrides:
        sit_env_ids = env_ids[is_sit]
        if len(sit_env_ids) > 0:
            for jnt_idx, angle in sitting_joint_overrides.items():
                env.sim.data.qpos[sit_env_ids, 7 + servo_ids[jnt_idx]] = angle

    # Joint noise for sitting envs: Gaussian noise on every actuated joint
    # so the policy sees a distribution of plausible "sit" starts rather than
    # a single canonical pose. Captures real-world transfer where the robot's
    # joint angles won't match the SIT keyframe exactly when the standup
    # policy takes over from the sit policy.
    if sitting_joint_noise_std > 0.0:
        sit_env_ids = env_ids[is_sit]
        if len(sit_env_ids) > 0:
            # Servo joints only: passive_* joints (backlash hinges) have tiny
            # ranges and must stay at 0 on reset.
            n_sit = len(sit_env_ids)
            cols = torch.tensor([7 + j for j in servo_ids], device=env.device, dtype=torch.long)
            noise = torch.randn(n_sit, len(cols), device=env.device) * sitting_joint_noise_std
            env.sim.data.qpos[sit_env_ids.unsqueeze(1).long(), cols.unsqueeze(0)] += noise


# 【解读】开局状态与扰动部分的辅助函数；只有相应配置引用它时才执行。
def set_random_drop_state(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    drop_z_min: float = 0.23,
    drop_z_max: float = 0.25,
    euler_abs_max: float = math.pi,
):
    """Reset to a free-fall: HOME joints, random ±euler ZYX, trunk at drop_z.

    Used by XGODUCK standup so every episode starts in the air and lands in an
    unknown pose. Joints stay at whatever ``reset_robot_joints`` wrote (HOME).
    Root linear/angular velocity is zeroed so the fall is from rest.
    """
    del asset_cfg  # signature matches other reset events; pose is written on qpos.
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.int)
    num = len(env_ids)

    roll = (torch.rand(num, device=env.device) * 2 - 1) * euler_abs_max
    pitch = (torch.rand(num, device=env.device) * 2 - 1) * euler_abs_max
    yaw = (torch.rand(num, device=env.device) * 2 - 1) * euler_abs_max
    cr = torch.cos(roll * 0.5)
    sr = torch.sin(roll * 0.5)
    cp = torch.cos(pitch * 0.5)
    sp = torch.sin(pitch * 0.5)
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)
    # ZYX intrinsic Euler → quaternion (yaw * pitch * roll).
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    quat = torch.stack([w, x, y, z], dim=1)
    quat = quat / torch.linalg.norm(quat, dim=1, keepdim=True).clamp_min(1e-8)

    drop_z = (
        torch.rand(num, device=env.device) * (drop_z_max - drop_z_min) + drop_z_min
    )
    env.sim.data.qpos[env_ids, 2] = drop_z
    env.sim.data.qpos[env_ids, 3:7] = quat
    env.sim.data.qvel[env_ids, :6] = 0.0


@_dataclass(kw_only=True)
# 【解读】保存先冻结再执行动作的配置。
class FreezeThenJointPositionActionCfg(_JointActionCfg):
    """Joint-position action that holds HOME for the first ``freeze_s`` seconds."""

    freeze_s: float = 2.0

    # 【解读】根据这份配置创建实际执行的对象。
    def build(self, env: ManagerBasedRlEnv) -> "FreezeThenJointPositionAction":
        return FreezeThenJointPositionAction(self, env)


# 【解读】先冻结一小段时间，再允许关节动作；用于跌落或起身训练。
class FreezeThenJointPositionAction(_JointAction):
    """Zero raw actions (→ HOME targets) until ``episode_length`` reaches freeze_s."""

    cfg: FreezeThenJointPositionActionCfg

    # 【解读】处理网络动作，并按本动作类规则限制或转换。
    def process_actions(self, actions: torch.Tensor) -> None:
        freeze = (
            self._env.episode_length_buf.float() * float(self._env.step_dt)
        ) < float(self.cfg.freeze_s)
        if freeze.any():
            actions[freeze] = 0.0
            self._env.action_manager._action[freeze] = 0.0
        super().process_actions(actions)


# 【解读】等待指定时间后再施加速度扰动。
def push_by_setting_velocity_after_delay(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    delay_s: float = 2.0,
    **kwargs,
) -> None:
    """Same as mjlab ``push_by_setting_velocity``, skipped during the freeze window."""
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device)
    t = env.episode_length_buf.float() * float(env.step_dt)
    ready = env_ids[t[env_ids.long()] >= delay_s]
    if len(ready) == 0:
        return
    _push_by_setting_velocity(env, ready, **kwargs)


# Deep-crouch anchor pose (velstand run-5): the "stuck" mid-recovery basin —
# knees folded under the body, trunk pitched forward, feet flat. Values chosen
# by extending the HOME zig-zag (hip fwd / knee back / ankle fwd, sign
# conventions per the SIT keyframe fold directions) to deep flexion, inside
# the ±1.57 joint limits. hip_yaw/hip_roll/neck stay at HOME.
_CROUCH_ANCHOR_BY_NAME = {
    "left_hip_pitch": -1.15,
    "left_knee": 1.25,
    "left_ankle": 1.05,
    "right_hip_pitch": 1.15,
    "right_knee": -1.25,
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 4561–4680 行（含新增中文注释）

````python
    "right_ankle": -1.05,
}


# 【解读】开局状态与扰动部分的辅助函数；只有相应配置引用它时才执行。
def set_random_crouch_state(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    depth_min: float = 0.35,
    depth_max: float = 1.0,
    pitch_max_deg: float = 55.0,
    joint_noise: float = 0.12,
    z_stand: float = 0.115,
    z_deep: float = 0.06,
):
    """Reset selected envs into a random mid-recovery crouch.

    Reverse curriculum for the recovery last mile (velstand run-5 lesson):
    prone-init episodes spend most of their fallen budget getting TO the deep
    crouch and are recycled shortly after reaching it, so the crouch→stand
    mile gets almost no on-policy data — the policy converged to parking
    there. Seeding resets ACROSS that mile (depth λ ∈ [depth_min, depth_max]
    between standing and the deep-crouch anchor, trunk pitch and z scaled
    with λ) makes the frontier dense from step 0 of the episode.
    """
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.long)
    num = len(env_ids)
    asset: Entity = env.scene[asset_cfg.name]

    lam = torch.rand(num, device=env.device) * (depth_max - depth_min) + depth_min

    # Joints: lerp HOME → anchor on the leg pitch chain, uniform noise on the
    # servo joints only (passive_* backlash hinges have ±1° ranges — noise
    # there would spawn them pinned outside their limits).
    joints = asset.data.default_joint_pos[env_ids].clone()
    for name, anchor in _CROUCH_ANCHOR_BY_NAME.items():
        ids, _ = asset.find_joints(f"^{name}$")
        j = ids[0]
        joints[:, j] = joints[:, j] + lam * (anchor - joints[:, j])
    noise_mask = torch.zeros(joints.shape[1], device=joints.device)
    noise_mask[_servo_joint_ids(env, asset)] = 1.0
    joints += (torch.rand_like(joints) * 2 - 1) * joint_noise * noise_mask

    # Base orientation: forward pitch scaled with depth (the stuck basin is a
    # forward crouch from both fall directions), random yaw, small roll noise.
    pitch = lam * math.radians(pitch_max_deg) \
        + (torch.rand(num, device=env.device) * 2 - 1) * math.radians(10.0)
    pitch = torch.clamp(pitch, min=math.radians(5.0))
    roll = (torch.rand(num, device=env.device) * 2 - 1) * math.radians(8.0)
    yaw = torch.rand(num, device=env.device) * 2 * np.pi - np.pi
    cy = torch.cos(yaw * 0.5); sy = torch.sin(yaw * 0.5)
    cp = torch.cos(pitch * 0.5); sp = torch.sin(pitch * 0.5)
    cr = torch.cos(roll * 0.5); sr = torch.sin(roll * 0.5)
    # ZYX intrinsic Euler → quaternion (yaw * pitch * roll), as in
    # set_random_ground_state's sitting branch.
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    quat = torch.stack([qw, qx, qy, qz], dim=1)

    # Trunk height scaled with depth, small upward margin to settle cleanly.
    z = z_stand + lam * (z_deep - z_stand) \
        + torch.rand(num, device=env.device) * 0.01

    env.sim.data.qpos[env_ids, 2] = z
    env.sim.data.qpos[env_ids, 3:7] = quat
    env.sim.data.qpos[env_ids, 7:] = joints
    env.sim.data.qvel[env_ids, :] = 0.0


# 【解读】开局状态与扰动部分的辅助函数；只有相应配置引用它时才执行。
def maybe_set_random_prone_orientation(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    prone_prob: float = 0.0,
    face_down_prob: float = 0.5,
    prone_z_min: float = 0.20,
    prone_z_max: float = 0.25,
    crouch_prob: float = 0.0,
):
    """Reset event that overrides orientation to prone with probability `prone_prob`.

    With prob `prone_prob`, replaces the upright orientation (already set by
    reset_base) with a prone orientation; otherwise leaves it upright. Among the
    overridden envs, `face_down_prob` picks face-down (belly) vs face-up (back).

    Also lifts z to [prone_z_min, prone_z_max] for the overridden envs so the
    head/neck clearance is sufficient — the vel-env reset z (~0.125) would
    clip the head through the ground at 90° pitch.

    At prone_prob=2/3 and face_down_prob=0.5 you get a balanced 33/33/33 split
    of upright/face-down/face-up resets, which is the standard mixture for
    learning fall recovery alongside normal upright start.

    With ``crouch_prob`` > 0, an additional exclusive slice of envs is reset
    into a random mid-recovery crouch via ``set_random_crouch_state`` (reverse
    curriculum for the recovery last mile — see its docstring).
    """
    if prone_prob <= 0.0 and crouch_prob <= 0.0:
        return
    # env_ids=None means "all envs" (the initial global reset passes None —
    # the old early-return silently skipped prone init there).
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if len(env_ids) == 0:
        return
    env_ids_t = env_ids.to(env.device, dtype=torch.long) if isinstance(env_ids, torch.Tensor) else torch.tensor(env_ids, device=env.device, dtype=torch.long)
    # One draw partitions envs into exclusive prone / crouch / untouched slices.
    u = torch.rand(len(env_ids_t), device=env.device)
    selected = env_ids_t[u < prone_prob]
    crouch_selected = env_ids_t[(u >= prone_prob) & (u < prone_prob + crouch_prob)]
    if len(selected) > 0:
        set_random_prone_orientation(
            env, selected, asset_cfg=asset_cfg, face_down_prob=face_down_prob
        )
        # Override z so the prone body has head/neck clearance when settling.
        z = torch.rand(len(selected), device=env.device) * (prone_z_max - prone_z_min) + prone_z_min
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 4681–4800 行（含新增中文注释）

````python
        env.sim.data.qpos[selected, 2] = z
    if len(crouch_selected) > 0:
        set_random_crouch_state(env, crouch_selected, asset_cfg=asset_cfg)


# 【解读】按训练阶段修改事件参数。
def event_param_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str,
    param_stages: list[dict],
) -> torch.Tensor:
    """Mutate an event term's params at scheduled steps.

    Mirror of termination_param_curriculum but for events. Uses the live
    EventManager term cfg via get_term_cfg, since env.cfg.events is a deepcopy.
    param_stages: list of {step: int, params: dict}. Shallow-merged into the
    live event term's params at the latest matching stage.
    """
    del env_ids
    event_cfg = env.event_manager.get_term_cfg(event_name)
    current = param_stages[0]["params"]
    for stage in param_stages:
        if env.common_step_counter >= stage["step"]:
            current = stage["params"]
    event_cfg.params.update(current)
    first_val = next(iter(current.values()))
    return torch.tensor(float(first_val) if isinstance(first_val, (int, float)) else 0.0)


# 【解读】逐步改变面朝下开局的比例。
def face_down_prob_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str,
    prob_stages: list[dict],
) -> torch.Tensor:
    """Ramp face_down_prob on a reset event over training.

    Args:
        event_name: name of the event term using set_random_prone_orientation
        prob_stages: list of {step: int, prob: float}. Higher prob = more
            face-down resets (easier task); ramp toward 0.5 as training proceeds.
    """
    del env_ids

    # NOTE: must update the live EventManager term_cfg, not env.cfg.events —
    # EventManager.__init__ does deepcopy(cfg), so mutating env.cfg.events is a no-op.
    event_cfg = env.event_manager.get_term_cfg(event_name)

    current_prob = prob_stages[0]["prob"]
    for stage in prob_stages:
        if env.common_step_counter > stage["step"]:
            current_prob = stage["prob"]

    event_cfg.params["face_down_prob"] = current_prob
    return torch.tensor([current_prob])


# 【解读】速度命令类：扩展采样方式，只画命令箭头。
class VelocityCommandCommandOnly(UniformVelocityCommand):
    """Like UniformVelocityCommand but only draws the command arrows (no actual velocity arrows)."""

    # 【解读】给选中的环境抽取新目标；目标命令与机器人实际速度是两回事。
    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        p = getattr(self.cfg, "independent_command_fraction", 0.0)
        if p > 0.0:
            if p > 1.0 / 7.0:
                raise ValueError("Seven independent command fractions must sum to <= 1")
            ranges = (self.cfg.ranges.lin_vel_x, self.cfg.ranges.lin_vel_y,
                      self.cfg.ranges.ang_vel_z)
            # Replace base forward/standing assignments as well: the mixed
            # remainder must stay a full, unbiased three-axis uniform sample.
            for axis, bounds in enumerate(ranges):
                self.vel_command_b[env_ids, axis] = torch.empty(
                    len(env_ids), device=self.device).uniform_(*bounds)
            # 0..5: forward/backward/left/right/left turn/right turn;
            # 6: stand; >=7: mixed. One draw makes the buckets disjoint.
            bucket = (torch.rand(len(env_ids), device=self.device) / p).long()
            self.vel_command_b[env_ids[bucket < 7]] = 0.0
            for kind in range(6):
                ids = env_ids[bucket == kind]
                axis = kind // 2
                sign = 1.0 if kind % 2 == 0 else -1.0
                maximum = ranges[axis][1] if sign > 0 else -ranges[axis][0]
                if maximum <= 0:
                    raise ValueError("Independent commands require signed velocity ranges")
                # Avoid nearly-zero commands in the independent practice sets.
                self.vel_command_b[ids, axis] = sign * torch.empty(
                    len(ids), device=self.device).uniform_(0.4 * maximum, maximum)
            self.is_standing_env[env_ids] = bucket == 6
            self.is_heading_env[env_ids] = False
            self.is_world_env[env_ids] = False
            self.is_forward_env[env_ids] = False
            self.vel_command_w[env_ids] = self.vel_command_b[env_ids]
            return
        # Turn-in-place practice: for a fraction of envs, zero the linear velocity
        # and force a meaningful (away-from-zero) yaw command. Independent uniform
        # sampling almost never produces "lin≈0, |ang| large" (~2% of samples), so
        # spinning on the spot was effectively untrained → slow/unstable real-robot
        # turning. Mirrors the base rel_forward_envs mechanism.
        p = getattr(self.cfg, "rel_turn_in_place_envs", 0.0)
        if p > 0.0:
            # Keep the standing curriculum's samples standing. Otherwise the
            # turn override silently consumes part of every standing bucket.
            eligible = env_ids[~self.is_standing_env[env_ids]]
            r = torch.empty(len(eligible), device=self.device)
            turn_ids = eligible[r.uniform_(0.0, 1.0) < p]
            self.vel_command_b[turn_ids, 0] = 0.0
            self.vel_command_b[turn_ids, 1] = 0.0
            lo, hi = self.cfg.ranges.ang_vel_z
            maxr = max(abs(lo), abs(hi))
            rr = torch.empty(len(turn_ids), device=self.device)
            sign = torch.where(rr.uniform_(0.0, 1.0) < 0.5, -1.0, 1.0)
            mag = torch.empty(len(turn_ids), device=self.device).uniform_(0.4 * maxr, maxr)
            self.vel_command_b[turn_ids, 2] = sign * mag
            self.is_standing_env[turn_ids] = False
            self.is_heading_env[turn_ids] = False
            self.is_world_env[turn_ids] = False
            self.is_forward_env[turn_ids] = False
            self.vel_command_w[turn_ids] = self.vel_command_b[turn_ids]

        # Optional straight-backward practice. Apply after the forward/turn
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 4801–4920 行（含新增中文注释）

````python
        # buckets so subsequent command updates cannot turn it into a mixed
        # heading/world command. Preserve environments assigned to stand still.
        p_back = getattr(self.cfg, "rel_backward_envs", 0.0)
        if p_back <= 0.0:
            return
        eligible = env_ids[~self.is_standing_env[env_ids]]
        backward_ids = eligible[
            torch.rand(len(eligible), device=self.device) < p_back
        ]
        if len(backward_ids) == 0:
            return
        lo = max(self.cfg.backward_speed_range[0], self.cfg.ranges.lin_vel_x[0])
        hi = min(self.cfg.backward_speed_range[1], self.cfg.ranges.lin_vel_x[1])
        if not lo < hi < 0.0:
            raise ValueError("Backward practice requires a nonempty negative speed range")
        self.vel_command_b[backward_ids, 0] = torch.empty(
            len(backward_ids), device=self.device
        ).uniform_(lo, hi)
        self.vel_command_b[backward_ids, 1:] = 0.0
        self.is_heading_env[backward_ids] = False
        self.is_world_env[backward_ids] = False
        self.is_forward_env[backward_ids] = False
        self.vel_command_w[backward_ids] = self.vel_command_b[backward_ids]

    # 【解读】画出调试箭头，帮助观察命令或状态。
    def _debug_vis_impl(self, visualizer: "DebugVisualizer") -> None:
        batch = visualizer.env_idx
        if batch >= self.num_envs:
            return

        cmds = self.command.cpu().numpy()
        base_pos_ws = self.robot.data.root_link_pos_w.cpu().numpy()
        base_quat_w = self.robot.data.root_link_quat_w
        base_mat_ws = matrix_from_quat(base_quat_w).cpu().numpy()

        base_pos_w = base_pos_ws[batch]
        base_mat_w = base_mat_ws[batch]
        cmd = cmds[batch]

        if np.linalg.norm(base_pos_w) < 1e-6:
            return

        def local_to_world(vec: np.ndarray) -> np.ndarray:
            return base_pos_w + base_mat_w @ vec

        scale = self.cfg.viz.scale * 2.0
        z_offset = self.cfg.viz.z_offset

        # Command linear velocity arrow (blue).
        cmd_lin_from = local_to_world(np.array([0, 0, z_offset]) * scale)
        cmd_lin_to = local_to_world(
            (np.array([0, 0, z_offset]) + np.array([cmd[0], cmd[1], 0])) * scale
        )
        visualizer.add_arrow(cmd_lin_from, cmd_lin_to, color=(0.2, 0.2, 0.6, 0.6), width=0.015)


@_dataclass(kw_only=True)
# 【解读】速度命令配置；build 把参数交给对应命令对象。
class VelocityCommandCommandOnlyCfg(UniformVelocityCommandCfg):
    # Per-bucket probability for six single-axis directions plus standing.
    # Remaining probability samples all three axes independently. 0 disables.
    independent_command_fraction: float = 0.0
    # Fraction of envs commanded to turn in place (lin=0, |ang| forced to
    # [0.4·max, max]) each resample. 0 = disabled (base uniform sampling only).
    rel_turn_in_place_envs: float = 0.0
    # Fraction of non-standing resamples assigned straight backward motion.
    # Disabled by default so the original MicroDuck recipes stay unchanged.
    rel_backward_envs: float = 0.0
    backward_speed_range: tuple[float, float] = (-0.15, -0.05)

    # 【解读】根据这份配置创建实际执行的对象。
    def build(self, env: ManagerBasedRlEnv) -> "VelocityCommandCommandOnly":
        return VelocityCommandCommandOnly(self, env)


# 【解读】相对朝向命令：以开局方向为参考控制转向。
class RelativeHeadingVelocityCommand(VelocityCommandCommandOnly):
    """Velocity command where cmd[2] is the heading error in the robot's body frame.

    cmd[0] = lin_vel_x  (throttle: 0=coast, +push, -brake)
    cmd[1] = lin_vel_y  (unused, 0)
    cmd[2] = heading_error  (+ = target is to the right/CW, - = to the left/CCW)
             0 → go straight, ±max = target is max_angle rad to the right/left

    During training: a random world-frame heading is sampled at each episode reset.
    At every step, cmd[2] = clamp(wrap(current_yaw - target_yaw), ±max_angle).
    Positive when the robot is pointing CCW (left) of the target → needs to turn right.

    At inference: the user feeds cmd[2] directly.  Holding cmd[2] = constant gives
    a proportional heading correction = approximately constant turn rate.

    Set heading_command=False and rel_heading_envs=0.0 in the cfg (we handle
    heading internally).  ang_vel_z range in cfg is used as the clip limit for cmd[2].
    """

    # 【解读】创建对象并准备配置、状态或缓存；self 表示这个对象本身。
    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        # Sampled target heading per env, world frame (rad)
        self._target_heading_w = torch.zeros(self.num_envs, device=self.device)
        # Clip limit for cmd[2]: use ang_vel_z[1] from cfg (the positive bound)
        ang_rng = cfg.ranges.ang_vel_z
        self._heading_max = float(ang_rng[1]) if ang_rng else 1.0

    # 【解读】给选中的环境抽取新目标；目标命令与机器人实际速度是两回事。
    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        n = len(env_ids)
        # Sample random world-frame target heading uniformly in [-π, π]
        self._target_heading_w[env_ids] = (
            torch.rand(n, device=self.device) * 2.0 * math.pi - math.pi
        )
        # Zero ang_vel slot; _update_command will fill it each step
        self.vel_command_b[env_ids, 2] = 0.0

    # 【解读】更新当前命令的内部状态。
    def _update_command(self) -> None:
        # Do NOT call super()._update_command() — it would run the heading
        # proportional controller and overwrite cmd[2] with a yaw rate.
        # Instead recompute heading error from scratch each step.
        quat = self.robot.data.root_link_quat_w  # (N, 4) [w, x, y, z]
        w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        current_yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        # Positive = target is CCW (left) of robot → turn left. Standard convention.
        delta = self._target_heading_w - current_yaw
        heading_error = torch.atan2(torch.sin(delta), torch.cos(delta))
        self.vel_command_b[:, 2] = heading_error.clamp(-self._heading_max, self._heading_max)
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 4921–5040 行（含新增中文注释）

````python

    # 【解读】更新命令相关的统计指标。
    def _update_metrics(self) -> None:
        pass  # No velocity tracking metrics for heading command


# 【解读】相对朝向命令配置。
class RelativeHeadingVelocityCommandCfg(UniformVelocityCommandCfg):
    # 【解读】根据这份配置创建实际执行的对象。
    def build(self, env: ManagerBasedRlEnv) -> "RelativeHeadingVelocityCommand":
        return RelativeHeadingVelocityCommand(self, env)


# 【解读】地形与朝向部分的辅助函数；只有相应配置引用它时才执行。
def heading_tracking_reward(
    env: ManagerBasedRlEnv,
    command_name: str,
    std: float = 0.5,
) -> torch.Tensor:
    """Reward for reducing heading error when cmd[2] encodes heading error.

    Returns exp(-cmd[2]² / std²).
    - At error = 0 (on heading): reward = 1.0.
    - At error = std: reward ≈ 0.37 (strong gradient).
    - At error = 1.0 rad with std=0.5: reward ≈ 0.018 (nearly zero).

    std=0.5 rad (≈28°) gives a meaningful gradient across the expected range.
    """
    cmd = env.command_manager.get_command(command_name)
    heading_error = cmd[:, 2]
    return torch.exp(-(heading_error ** 2) / (std ** 2))


# 【解读】蹲下与滑行部分的辅助函数；只有相应配置引用它时才执行。
def skating_air_time_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    threshold_min: float = 0.05,
    threshold_max: float = 0.4,
    vel_gate_ref: float = 0.0,
) -> torch.Tensor:
    """Reward feet air time only when pushing (cmd_x > 0).

    Encourages the robot to lift each foot during the recovery phase of the
    skating stroke rather than dragging it on the ground.
    Scaled by cmd_x so the incentive grows with push intensity.

    When ``vel_gate_ref`` > 0 the reward is also multiplied by a forward-speed
    gate so lifting feet without propelling the body (tap-dancing on the spot)
    earns nothing. ``threshold_min`` sets the shortest swing that counts — raise
    it to forbid a frantic high-cadence flutter.
    """
    from mjlab.sensor import ContactSensor
    sensor: ContactSensor = env.scene[sensor_name]
    current_air_time = sensor.data.current_air_time
    assert current_air_time is not None

    in_range = (current_air_time > threshold_min) & (current_air_time < threshold_max)
    reward = torch.sum(in_range.float(), dim=1)

    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    reward = reward * torch.clamp(cmd_x, min=0.0)
    gate = _forward_progress_gate(env, vel_gate_ref)
    if gate is not None:
        reward = reward * gate
    return reward


# 【解读】蹲下与滑行部分的辅助函数；只有相应配置引用它时才执行。
def _forward_progress_gate(env: ManagerBasedRlEnv, v_ref: float) -> torch.Tensor | None:
    """0→1 ramp in body forward speed: 0 when standing still, 1 at/above v_ref.

    Used to gate stride-shaping rewards so that stepping which does NOT propel
    the body (e.g. tap-dancing on the spot) earns nothing — the reward for the
    FORM of a stride is only paid when the stride actually does its JOB (moving
    forward). Returns None when disabled (v_ref <= 0)."""
    if v_ref <= 0.0:
        return None
    v_fwd = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    return (v_fwd.clamp(min=0.0) / v_ref).clamp(max=1.0)


# 【解读】蹲下与滑行部分的辅助函数；只有相应配置引用它时才执行。
def single_support_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    vel_gate_ref: float = 0.0,
    double_penalty: float = 0.25,
) -> torch.Tensor:
    """Reward single-support (a skating stride), mildly discourage the swizzle.

    Real skating is a STRIDE: push off one blade while the other swings, i.e.
    single support that alternates left/right. A symmetric swizzle keeps BOTH
    blades grounded the whole time and still spins the wheels, so wheel_speed
    alone converges to it.

    Per step, counting blades in contact:
      - exactly 1 blade down (stride)  → + clamp(cmd_x,0) · gate
      - 2 blades down    (double supp) → − double_penalty · clamp(cmd_x,0)
      - 0 blades down    (flight/hop)  →  0

    The POSITIVE single-support reward is gated by forward speed (``vel_gate_ref``)
    so stepping in place (no propulsion) earns nothing — kills the tap-dance hack.
    The double-support penalty is small and UNGATED: brief double support during
    weight transfer / push-off is NORMAL skating, so we only lightly discourage
    PERMANENT double support (the swizzle) rather than forbid it. The real
    anti-swizzle signal is skating_air_time — the swizzle never lifts a foot.
    """
    from mjlab.sensor import ContactSensor
    sensor: ContactSensor = env.scene[sensor_name]
    contact_time = sensor.data.current_contact_time  # (num_envs, num_feet)
    assert contact_time is not None

    n_contact = torch.sum((contact_time > 0.0).float(), dim=1)  # (num_envs,)
    single = (n_contact == 1).float()
    double = (n_contact >= 2).float()

    cmd_x = torch.clamp(env.command_manager.get_command(command_name)[:, 0], min=0.0)
    single_r = single * cmd_x
    gate = _forward_progress_gate(env, vel_gate_ref)
    if gate is not None:
        single_r = single_r * gate
    return single_r - double_penalty * double * cmd_x


````

src/mjlab_microduck/tasks/mdp.py｜原文件第 5041–5160 行（含新增中文注释）

````python
# 【解读】蹲下与滑行部分的辅助函数；只有相应配置引用它时才执行。
def glide_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    vel_ref: float = 0.2,
    stillness_std: float = 5.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", joint_names=(r".*(hip|knee|ankle).*",)
    ),
) -> torch.Tensor:
    """Reward the GLIDE phase of a stride: coast on ONE blade with quiet legs.

    Nothing else rewards gliding — skating_air_time pays each swing, so the policy
    maximises swing FREQUENCY (frantic kicking). This term pays staying on one
    foot and coasting, giving the policy a reason to slow down and commit to each
    stroke:

        reward = single_support · forward_gate · stillness · (cmd_x >= 0)

    - single_support: exactly ONE blade in contact. REQUIRED — this is the fix vs
      the earlier broken glide, which omitted it and let a two-blade swizzle-coast
      farm the reward and regress the gait.
    - forward_gate = clamp(v_fwd,0,vel_ref)/vel_ref → 0 when not moving forward.
    - stillness = exp(-Σ leg_joint_vel² / stillness_std²) → high only when legs
      are quiet; a kick (fast joint motion) gets ~0, so only a real glide pays.
    - active on push/coast only (cmd_x >= 0); silent on brake.
    """
    from mjlab.sensor import ContactSensor
    sensor: ContactSensor = env.scene[sensor_name]
    contact_time = sensor.data.current_contact_time  # (num_envs, num_feet)
    assert contact_time is not None
    single = (torch.sum((contact_time > 0.0).float(), dim=1) == 1).float()

    forward_gate = _forward_progress_gate(env, vel_ref)
    if forward_gate is None:
        forward_gate = torch.ones(env.num_envs, device=env.device)

    asset: Entity = env.scene[asset_cfg.name]
    joint_vel_sq = torch.sum(
        torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1
    )
    stillness = torch.exp(-joint_vel_sq / stillness_std ** 2)

    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    active = (cmd_x >= 0.0).float()
    return single * forward_gate * stillness * active


# 【解读】关节与接触约束部分的辅助函数；只有相应配置引用它时才执行。
def leg_symmetry_reward(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    joint_bases: tuple = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"),
) -> torch.Tensor:
    """Reward left/right legs mirroring — the swizzle's defining symmetry.

    The robot uses mirrored L/R sign conventions, so a bilaterally-symmetric config
    satisfies q_left + q_right ≈ 0 per matched joint pair. Returns
    ``-mean_pairs |q_left + q_right|`` (L1, constant gradient); use with a POSITIVE
    weight so asymmetry is penalised and the symmetric swizzle is favoured. L/R index
    pairs are resolved once by name and cached on env.
    """
    asset: Entity = env.scene[asset_cfg.name]
    if not hasattr(env, "_leg_sym_ids"):
        left, right = [], []
        for base in joint_bases:
            li, _ = asset.find_joints([f"left_{base}"])
            ri, _ = asset.find_joints([f"right_{base}"])
            left.append(li[0])
            right.append(ri[0])
        env._leg_sym_ids = (
            torch.tensor(left, device=env.device),
            torch.tensor(right, device=env.device),
        )
    lids, rids = env._leg_sym_ids
    q = asset.data.joint_pos
    return -torch.abs(q[:, lids] + q[:, rids]).mean(dim=-1)


# 【解读】蹲下与滑行部分的辅助函数；只有相应配置引用它时才执行。
def four_wheels_grounded_reward(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """Small bonus only when all four tires simultaneously touch terrain."""
    found = env.scene[sensor_name].data.found
    assert found is not None
    return (found > 0).all(dim=1).float()


# 【解读】蹲下与滑行部分的辅助函数；只有相应配置引用它时才执行。
def grounded_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
) -> torch.Tensor:
    """Reward BOTH blades in contact — a classic swizzle stays grounded (no lifting).

    Mirror of single_support_reward but rewarding double support (n_contact >= 2),
    scaled by |cmd_x| so it shapes the push phase in EITHER direction (forward or
    backward — the swizzle env drives cmd_x < 0 as "go backward").
    """
    from mjlab.sensor import ContactSensor
    sensor: ContactSensor = env.scene[sensor_name]
    contact_time = sensor.data.current_contact_time  # (num_envs, num_feet)
    assert contact_time is not None
    n_contact = torch.sum((contact_time > 0.0).float(), dim=1)
    grounded = (n_contact >= 2).float()
    cmd_x = torch.abs(env.command_manager.get_command(command_name)[:, 0])
    return grounded * cmd_x


# 【解读】关节与接触约束部分的辅助函数；只有相应配置引用它时才执行。
def gait_symmetry_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str,
) -> torch.Tensor:
    """Penalize lopsided left/right foot usage (one blade doing most of the work).

    With symmetry augmentation OFF, nothing stops the policy learning an asymmetric
    stride that pushes mostly with one leg — which veers and destabilises (esp. at
    launch). Accumulates per-foot swing time over the episode and penalises the
    normalised imbalance |L - R| / (L + R):
      - balanced alternating stride  -> ~0 (no penalty)
      - one foot swinging much more   -> ~1 (max penalty)
    Only the CUMULATIVE imbalance is penalised — the instantaneous single-support
    asymmetry of a real stride (one foot swinging now) is fine.
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 5161–5280 行（含新增中文注释）

````python
    """
    from mjlab.sensor import ContactSensor
    sensor: ContactSensor = env.scene[sensor_name]
    air = sensor.data.current_air_time  # (N, num_feet)
    assert air is not None

    if not hasattr(env, "_swing_accum") or env._swing_accum.shape[0] != env.num_envs:
        env._swing_accum = torch.zeros(env.num_envs, air.shape[1], device=env.device)
    reset = env.episode_length_buf <= 1
    env._swing_accum[reset] = 0.0
    env._swing_accum += (air > 0.0).float() * env.step_dt

    L = env._swing_accum[:, 0]
    R = env._swing_accum[:, 1]
    return torch.abs(L - R) / (L + R + 1e-3)


# 【解读】地形与朝向部分的辅助函数；只有相应配置引用它时才执行。
def heading_hold_reward(
    env: ManagerBasedRlEnv,
    std: float = 0.4,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward holding the SPAWN heading (go straight) — corrective, angle-based.

    Rewards the yaw ANGLE staying near the heading captured at reset:
        reward = exp(-wrap(yaw - yaw_spawn)² / std²)

    This is the RIGHT way to go straight (vs penalising yaw-RATE, which just tells
    the policy 'never turn' → it can't steer back and drifts open-loop). Here a
    drift lowers the reward, and the policy is free to yaw back to recover it.

    The spawn heading is captured per-env on the first step(s) after reset
    (episode_length_buf <= 1), when the robot is still ~at its spawn pose. Reads
    root_link_quat_w, which is fresh at reward time (post physics step). Heading-
    invariant: the reference is each env's own random spawn yaw, so it works with
    the full-circle yaw randomisation at reset.
    """
    asset: Entity = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w  # (N, 4) [w, x, y, z]
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    if not hasattr(env, "_heading_ref") or env._heading_ref.shape[0] != env.num_envs:
        env._heading_ref = yaw.clone()
    just_reset = env.episode_length_buf <= 1
    env._heading_ref = torch.where(just_reset, yaw, env._heading_ref)

    err = yaw - env._heading_ref
    err = torch.atan2(torch.sin(err), torch.cos(err))  # wrap to [-π, π]
    return torch.exp(-(err ** 2) / std ** 2)


# 【解读】关节与接触约束部分的辅助函数；只有相应配置引用它时才执行。
def action_over_limit_penalty(
    env: ManagerBasedRlEnv,
    action_name: str = "joint_pos",
    overshoot: float = 0.3,
) -> torch.Tensor:
    """Penalise commanding a joint target beyond its hard limit (+ overshoot).

    Policy-side deterrent against over-driving a joint onto its mechanical stop:
    e.g. hip_roll has a ±0.38 rad limit but a ±10 rad ctrlrange, so the low-kp
    servo can be commanded far past the stop to slam it with max torque — a
    fragile sim-only trick that will not transfer.

    Reads the commanded target (raw_action · scale + offset) and penalises only
    the part BEYOND (hard_limit + overshoot):

        penalty = Σ relu(target - (hi + overshoot)) + relu((lo - overshoot) - target)

    Unlike a qpos-limit penalty, this fires on the COMMAND, not the joint
    position — so the joint may still reach its full range (command ≈ limit) and
    no usable amplitude is stolen. Because it constrains the policy's OUTPUT, the
    learned behaviour is baked into the network and transfers to deployment
    WITHOUT any env-side action clip (which would only exist in sim → mismatch).
    ``overshoot`` gives the low-kp servo the headroom to reach near-limit targets
    under load; only the wild over-drive past that is penalised.
    """
    term = env.action_manager.get_term(action_name)
    target = term.raw_action * term.scale + term.offset  # (B, action_dim) abs targets
    jnt_ids = term.target_ids
    hard = env.scene["robot"].data.joint_pos_limits[:, jnt_ids]  # (B, action_dim, 2)
    lo = hard[..., 0] - overshoot
    hi = hard[..., 1] + overshoot
    over = (target - hi).clip(min=0.0) + (lo - target).clip(min=0.0)
    return torch.sum(over, dim=-1)


# 【解读】关节与接触约束部分的辅助函数；只有相应配置引用它时才执行。
def forward_lean_reward(
    env: ManagerBasedRlEnv,
    command_name: str,
    target_pitch: float = 0.08,
    std: float = 0.08,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("trunk_base",)),
) -> torch.Tensor:
    """Reward leaning slightly forward when pushing, to counteract the backward
    torque from skating strokes.

    Uses projected_gravity_b x-component as a pitch proxy:
      forward_lean = -gravity_b[:, 0]  (positive when leaning forward)

    Only fires when cmd_x > 0. Peaks at target_pitch radians of forward lean.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    forward_lean = asset.data.projected_gravity_b[:, 0]
    push = torch.clamp(cmd_x, min=0.0)
    return push * torch.exp(-((forward_lean - target_pitch) ** 2) / (std ** 2))


# 【解读】用时间阶段控制触地、回升等动作目标；行走课可以跳过。
class GroundPickPhaseCommand(UniformVelocityCommand):
    """Phase-encoding command for the ground pick / sit-stand tasks.

    Replaces the velocity command with a cyclic phase signal:
        command = [cos(2π*phase), sin(2π*phase), 0]

    Phase ∈ [0, 0.5]: approach (go down).
    Phase ∈ [0.5, 1.0]: return (come back up).

    Phase is randomized per environment on episode reset to decorrelate envs.
    Period defaults to 4s; override via the cfg.period field (sitstand uses 8s
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 5281–5400 行（含新增中文注释）

````python
    for a slower, gentler sit-down).
    """

    PERIOD: float = 4.0  # default; cfg.period overrides

    # 【解读】创建对象并准备配置、状态或缓存；self 表示这个对象本身。
    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._gp_phase = torch.zeros(self.num_envs, device=self.device)
        self._period = float(getattr(cfg, "period", self.PERIOD))
        # When False, each episode starts at phase 0 (standing) instead of a
        # random phase. Matches the runtime, where the button starts the cycle
        # at phase 0 from standing. Default True keeps the historical ground_pick
        # behavior (random phase to decorrelate envs).
        self._randomize_phase = bool(getattr(cfg, "randomize_phase", True))

    @property
    # 【解读】返回当前目标命令，供观测或奖励读取。
    def command(self) -> torch.Tensor:
        return self.vel_command_b

    # 【解读】按时间推进当前对象的状态。
    def compute(self, dt: float) -> None:
        self._gp_phase = (self._gp_phase + dt / self._period) % 1.0
        self.vel_command_b[:, 0] = torch.cos(2 * torch.pi * self._gp_phase)
        self.vel_command_b[:, 1] = torch.sin(2 * torch.pi * self._gp_phase)
        self.vel_command_b[:, 2] = 0.0

    # 【解读】重置选中的环境或内部状态，开始新的回合。
    def reset(self, env_ids: torch.Tensor | None) -> dict:
        if env_ids is not None and len(env_ids) > 0:
            if self._randomize_phase:
                self._gp_phase[env_ids] = torch.rand(len(env_ids), device=self.device)
            else:
                self._gp_phase[env_ids] = 0.0
        return {}

    # 【解读】给选中的环境抽取新目标；目标命令与机器人实际速度是两回事。
    def _resample_command(self, env_ids: torch.Tensor) -> None:
        pass  # Phase is continuous; no resampling needed

    # 【解读】更新当前命令的内部状态。
    def _update_command(self) -> None:
        pass  # Updated in compute()

    # 【解读】更新命令相关的统计指标。
    def _update_metrics(self) -> None:
        pass  # No velocity tracking metrics for ground pick


from dataclasses import dataclass as _dataclass

@_dataclass(kw_only=True)
# 【解读】保存触地任务的阶段命令参数。
class GroundPickPhaseCommandCfg(UniformVelocityCommandCfg):
    class_type: type = GroundPickPhaseCommand
    period: float = 4.0  # cycle length in seconds; sitstand uses 8.0
    randomize_phase: bool = True  # False -> each episode starts at phase 0 (standing)

    # 【解读】根据这份配置创建实际执行的对象。
    def build(self, env: ManagerBasedRlEnv) -> "GroundPickPhaseCommand":
        return GroundPickPhaseCommand(self, env)


# --------------------------------------------------------------------------- #
# Unified pose command machinery                                               #
# --------------------------------------------------------------------------- #
#
# Background: we deprecated the old NeckOffsetJointPositionAction +
# disturbance-randomization approach (where head/body movement was an external
# perturbation the policy was supposed to be robust to). That trained a weak,
# indirect signal — see `project_neck_offset_decoupling.md` for the
# post-mortem.
#
# Replacement: head and body pose are now *commands* — direct, dense policy
# inputs with tracking rewards. At deployment, the runtime feeds those slots
# with whatever pose the user requests; at training, they're sampled uniformly
# from per-dim ranges (kept non-zero from step 0 so input neurons stay alive)
# and ramped via curriculum.
#
# Layout, unified across all microduck policies for runtime obs compatibility:
#   command vector (13D) = [vx, vy, vtheta,           ← "twist" (velocity)
#                           neck_pitch, head_pitch,   ← "head_pose" (deltas)
#                           head_yaw, head_roll,
#                           body_x, body_y, body_z,   ← "body_pose" (deltas)
#                           body_roll, body_pitch, body_yaw]
# Total policy obs becomes 61D (51 - 3 + 13).
# --------------------------------------------------------------------------- #


from dataclasses import dataclass, field


# 【解读】在配置范围内抽取头部或身体姿态目标。
class UniformPoseCommand(CommandTerm):
    """Generic N-dim uniform pose command.

    Samples each dim independently uniform in cfg.ranges[i] = (lo, hi) and holds
    the value between resamples. No metrics, no debug viz — keep it lightweight
    since we have many of these.
    """

    cfg: "UniformPoseCommandCfg"

    # 【解读】创建对象并准备配置、状态或缓存；self 表示这个对象本身。
    def __init__(self, cfg: "UniformPoseCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.dim = len(cfg.ranges)
        self._command = torch.zeros(self.num_envs, self.dim, device=self.device)

    @property
    # 【解读】返回当前目标命令，供观测或奖励读取。
    def command(self) -> torch.Tensor:
        return self._command

    # 【解读】更新命令相关的统计指标。
    def _update_metrics(self) -> None:
        pass

    # 【解读】更新当前命令的内部状态。
    def _update_command(self) -> None:
        pass

    # 【解读】给选中的环境抽取新目标；目标命令与机器人实际速度是两回事。
    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        r = torch.empty(n, device=self.device)
        for i, (lo, hi) in enumerate(self.cfg.ranges):
            self._command[env_ids, i] = r.uniform_(lo, hi)
        # Explicit zero-command bucket. Uniform sampling essentially never
        # produces the all-zero command, so the deployment idle case ("hold the
        # nominal pose") would otherwise be absent from training (velocity
        # body-control run-1 lesson: the policy only stood still when a command
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 5401–5520 行（含新增中文注释）

````python
        # was present).
        if self.cfg.zero_command_prob > 0.0:
            zero_mask = torch.rand(n, device=self.device) < self.cfg.zero_command_prob
            self._command[env_ids[zero_mask]] = 0.0


@dataclass(kw_only=True)
# 【解读】保存姿态命令维度、采样范围和归零概率。
class UniformPoseCommandCfg(CommandTermCfg):
    """Per-dim uniform ranges; builds a UniformPoseCommand."""
    # Tuple of (lo, hi) per dim. Length defines the command dim.
    ranges: tuple[tuple[float, float], ...] = ()
    # Probability that a resample yields the exact all-zero command.
    zero_command_prob: float = 0.0

    # 【解读】根据这份配置创建实际执行的对象。
    def build(self, env: ManagerBasedRlEnv) -> "UniformPoseCommand":
        return UniformPoseCommand(self, env)


# 【解读】补充零命令，保持观测输入维度一致。
def zero_command_padding(
    env: ManagerBasedRlEnv,
    dim: int,
) -> torch.Tensor:
    """Constant-zero obs term of width `dim`.

    Used by envs that don't actively track head/body commands (e.g. sitstand,
    ground_pick) but still need the unified 61D obs shape so the runtime can
    feed all policies with the same buffer layout.
    """
    return torch.zeros(env.num_envs, dim, device=env.device)


# 【解读】比较头部关节与 HOME 加命令偏移后的目标，误差越小奖励越高。
def head_pose_tracking(
    env: ManagerBasedRlEnv,
    command_name: str = "head_pose",
    std: float = 0.5,
    fine_std: float | None = None,
    fine_weight: float = 0.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Per-joint Gaussian reward for matching commanded neck/head deltas.

    Mean over the 4 neck/head joints of exp(-(err/std)^2). Result is (N,) in
    [0, 1]. Mean form (vs sum-of-squares) keeps gradient alive when only one
    joint is off — vs SOS where a single big error kills the whole reward.

    `std` is the per-joint tolerance: at err=std the per-joint reward is 1/e
    (~0.37). Pick std on the order of the command range so the gradient
    doesn't die as the curriculum widens.

    `fine_std` (optional) blends in a second, narrow Gaussian:
    (1-fine_weight)·exp(-(err/std)²) + fine_weight·exp(-(err/fine_std)²).
    Rationale: a single wide std (0.5 rad ≈ 29°) makes small errors nearly
    free — a 10° gravity sag on the heavy head costs ~0.03 reward, so the
    policy lets it droop. The narrow component (~0.1 rad) prices those small
    errors while the wide one keeps gradient alive at far commands during
    curriculum widening.

    cmd has shape (N, 4) = deltas from default joint positions in the order
    [neck_pitch, head_pitch, head_yaw, head_roll].

    On backlash models the measured angle is qpos[servo] + qpos[backlash] —
    the OUTPUT link, which is also what the encoder obs
    (joint_pos_rel_backlash) reports. Measuring the servo alone would let the
    head droop the backlash play reward-free AND penalize the policy for
    compensating it (servo biased up = servo-side "error"). On models without
    passive_*_backlash joints the mask is 0 and this reduces to the servo.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)  # (N, 4)

    if not hasattr(env, "_head_pose_neck_ids"):
        ids, names = asset.find_joints_by_actuator_names(_NECK_JOINT_PATTERNS)
        env._head_pose_neck_ids = torch.tensor(ids, device=env.device, dtype=torch.long)
        name_to_id = {n: i for i, n in enumerate(asset.joint_names)}
        bl = [name_to_id.get(f"passive_{n}_backlash") for n in names]
        env._head_pose_bl_ids = torch.tensor(
            [0 if b is None else b for b in bl], device=env.device, dtype=torch.long
        )
        env._head_pose_bl_mask = torch.tensor(
            [0.0 if b is None else 1.0 for b in bl], device=env.device
        )

    neck_ids = env._head_pose_neck_ids
    joint_pos = asset.data.joint_pos
    measured = (
        joint_pos[:, neck_ids]
        + joint_pos[:, env._head_pose_bl_ids] * env._head_pose_bl_mask
    )
    actual = measured - asset.data.default_joint_pos[:, neck_ids]
    err = actual - cmd
    per_joint = torch.exp(-(err / std) ** 2)
    if fine_std is not None:
        per_joint = (1.0 - fine_weight) * per_joint + fine_weight * torch.exp(
            -(err / fine_std) ** 2
        )
    return per_joint.mean(dim=-1)


# ─────────────────────────────────────────────────────────────────────────────
# NaN-safe wrappers for the sensor-derived critic observations.
#
# `robot_state_is_nan` covers joint + root state, so every obs derived from
# those is protected by the reset it triggers. The three terms below are NOT:
# they read sensor data (raycast heights, contact air-time, contact forces),
# which MuJoCo can return non-finite for while the integrated robot state is
# still clean. They are critic-only, so a single sanitized step costs the
# policy nothing, whereas letting the value through kills the entire run via
# rsl_rl's check_nan. Sanitizing here does not hide real physics blowups —
# those still terminate through nan_state and show up as
# Episode_Termination/nan_state in wandb.
# ─────────────────────────────────────────────────────────────────────────────


# 【解读】把 NaN 和正负无穷替换为零，避免异常数传给网络。
def _finite(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


# 【解读】读取足部接触力，再清理非有限数，供观测使用。
def foot_contact_forces_safe(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """NaN-safe `foot_contact_forces` (see note above)."""
    return _finite(_velocity_obs.foot_contact_forces(env, sensor_name))
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 5521–5640 行（含新增中文注释）

````python


# 【解读】读取足部高度，再清理非有限数，供观测使用。
def foot_height_safe(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """NaN-safe `foot_height` (see note above)."""
    return _finite(_velocity_obs.foot_height(env, sensor_name))


# 【解读】读取足部离地时间，再清理非有限数，供观测使用。
def foot_air_time_safe(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """NaN-safe `foot_air_time` (see note above)."""
    return _finite(_velocity_obs.foot_air_time(env, sensor_name))


# 【解读】计算颈部姿态偏差惩罚。
def neck_pose_bias_penalty(
    env: ManagerBasedRlEnv,
    command_name: str = "head_pose",
    tau_s: float = 1.0,
    deadband_rad: float = math.radians(3.0),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Negative sustained neck-pitch error outside a symmetric deadband.

    Commands are deltas from HOME, just like head_pose_tracking. Average the
    signed error before taking its magnitude so stride oscillation can cancel.
    This has its own state: evaluating it must not advance head_pose_bias's EMA.
    """
    asset: Entity = env.scene[asset_cfg.name]
    if not hasattr(env, "_head_pose_neck_ids"):
        head_pose_tracking(env, command_name=command_name, asset_cfg=asset_cfg)
    # The shared head-joint cache is ordered neck_pitch, head_pitch, yaw, roll.
    neck_id = env._head_pose_neck_ids[0]
    measured = asset.data.joint_pos[:, neck_id] + (
        asset.data.joint_pos[:, env._head_pose_bl_ids[0]]
        * env._head_pose_bl_mask[0]
    )
    cmd = env.command_manager.get_command(command_name)[:, 0]
    err = measured - asset.data.default_joint_pos[:, neck_id] - cmd
    if not hasattr(env, "_neck_pose_bias_ema"):
        env._neck_pose_bias_ema = torch.zeros_like(err)
    fresh = env.episode_length_buf <= 1
    env._neck_pose_bias_ema[fresh] = 0.0
    alpha = min(1.0, float(env.step_dt) / max(tau_s, 1e-6))
    env._neck_pose_bias_ema = (
        (1.0 - alpha) * env._neck_pose_bias_ema + alpha * err
    )
    return -(env._neck_pose_bias_ema.abs() - deadband_rad).clamp(min=0.0)


# 【解读】平滑头部误差后惩罚长期偏差，减少把正常步行摆动当成错误。
def head_pose_bias_penalty(
    env: ManagerBasedRlEnv,
    command_name: str = "head_pose",
    tau_s: float = 1.0,
    gate_height_low: float | None = None,
    gate_height_high: float = 0.11,
    gate_tilt_full_deg: float = 20.0,
    gate_tilt_zero_deg: float = 45.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize the time-averaged (DC) neck/head tracking error: -mean(|EMA(err)|).

    Companion to ``head_pose_tracking``, which scores the INSTANTANEOUS error.
    Why a separate DC term instead of just tightening that Gaussian's std:
    walking unavoidably shakes a head that is 38% of the robot's mass, so an
    instantaneous tight-tolerance term is a permanent tax on walking that no
    policy can escape — measured at ~0.77/step against an air_time reward of
    ~1.01/step, which is exactly what made velocity run 2026-08-20 abandon
    stepping altogether (wandb 5yay13u4). The steady-state droop IS escapable:
    the policy can bias its neck command up to cancel gravity sag. Averaging
    over ``tau_s`` lets the oscillation cancel and prices only the bias.

    L1 (not Gaussian) on purpose: the gradient stays constant at large bias,
    where a tight Gaussian would be flat and dead.

    On backlash models the measured angle reads through the play, matching
    head_pose_tracking and the encoder obs.

    ``gate_height_low`` (optional): upright gate for recovery envs (standup /
    velstand), same smoothstep shape and semantics as body_ang_vel_at_height —
    zero below gate_height_low or above gate_tilt_zero_deg tilt, full above
    gate_height_high and below gate_tilt_full_deg. The gate multiplies the
    ERROR feeding the EMA (not just the output): while fallen/rising the EMA
    sees zero and decays, so arriving upright starts the bias clock from ~0
    instead of charging the whole ground phase's accumulated error at the
    finish line — that would be a reward wall right before recovery completes,
    the exact failure mode of the retired head_impact_penalty. The output is
    gated too, so a fresh fall stops the charge immediately.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)  # (N, 4)

    if not hasattr(env, "_head_pose_neck_ids"):
        # Share the id cache with head_pose_tracking (either may run first).
        head_pose_tracking(env, command_name=command_name, asset_cfg=asset_cfg)

    neck_ids = env._head_pose_neck_ids
    joint_pos = asset.data.joint_pos
    measured = (
        joint_pos[:, neck_ids]
        + joint_pos[:, env._head_pose_bl_ids] * env._head_pose_bl_mask
    )
    err = (measured - asset.data.default_joint_pos[:, neck_ids]) - cmd

    if gate_height_low is not None:
        z = torch.nan_to_num(
            asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
            nan=0.0,
        )
        t = torch.clamp(
            (z - gate_height_low) / max(gate_height_high - gate_height_low, 1e-6),
            0.0, 1.0,
        )
        gate = t * t * (3.0 - 2.0 * t)
        quat = asset.data.root_link_quat_w
        cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
        tilt_deg = torch.rad2deg(torch.acos(cos_tilt.clamp(-1.0, 1.0)))
        st = torch.clamp(
            (gate_tilt_zero_deg - tilt_deg)
            / max(gate_tilt_zero_deg - gate_tilt_full_deg, 1e-6),
            0.0, 1.0,
        )
        gate = gate * (st * st * (3.0 - 2.0 * st))
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 5641–5760 行（含新增中文注释）

````python
        err = err * gate.unsqueeze(-1)
    else:
        gate = None

    if not hasattr(env, "_head_bias_ema"):
        env._head_bias_ema = torch.zeros_like(err)
    # Freshly reset envs: drop the previous episode's accumulated bias.
    fresh = env.episode_length_buf <= 1
    env._head_bias_ema[fresh] = 0.0

    alpha = min(1.0, float(env.step_dt) / max(tau_s, 1e-6))
    env._head_bias_ema = (1.0 - alpha) * env._head_bias_ema + alpha * err
    out = -env._head_bias_ema.abs().mean(dim=-1)
    if gate is not None:
        out = out * gate
    return out


# 【解读】比较身体三维位置和三维角度与目标的差异。
def body_pose_tracking_6d(
    env: ManagerBasedRlEnv,
    command_name: str = "body_pose",
    nominal_height: float = 0.095,
    xy_std: float = 0.02,
    z_std: float = 0.01,
    angle_std: float = math.radians(8),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Mean of 6 per-axis Gaussian rewards for tracking commanded body pose.

    cmd has shape (N, 6) = [x, y, z, roll, pitch, yaw] all as deltas from the
    nominal standing pose (xy delta from spawn origin, z delta from
    nominal_height, angles delta from upright = 0).
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)  # (N, 6)
    dx, dy, dz = cmd[:, 0], cmd[:, 1], cmd[:, 2]
    droll, dpitch, dyaw = cmd[:, 3], cmd[:, 4], cmd[:, 5]

    # Position relative to env spawn origin. nan_to_num because MuJoCo can
    # produce NaN on contact instability and we don't want to taint the reward.
    pos_w = asset.data.root_link_pos_w
    origin = env.scene.terrain.env_origins
    rel = torch.nan_to_num(pos_w - origin, nan=0.0)
    x_err = rel[:, 0] - dx
    y_err = rel[:, 1] - dy
    z_err = rel[:, 2] - (nominal_height + dz)

    # ZYX Euler from quat.
    quat = asset.data.root_link_quat_w
    qw, qx, qy, qz = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    roll  = torch.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    pitch = torch.asin(torch.clamp(2.0 * (qw * qy - qz * qx), -1.0, 1.0))
    yaw   = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

    roll_err  = roll  - droll
    pitch_err = pitch - dpitch
    yaw_err   = wrap_to_pi(yaw - dyaw)

    r_x = torch.exp(-(x_err / xy_std) ** 2)
    r_y = torch.exp(-(y_err / xy_std) ** 2)
    r_z = torch.exp(-(z_err / z_std) ** 2)
    r_r = torch.exp(-(roll_err  / angle_std) ** 2)
    r_p = torch.exp(-(pitch_err / angle_std) ** 2)
    r_w = torch.exp(-(yaw_err   / angle_std) ** 2)

    return (r_x + r_y + r_z + r_r + r_p + r_w) / 6.0


# 【解读】按训练阶段改变结束条件的参数。
def termination_param_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    term_name: str,
    param_stages: list[dict],
) -> torch.Tensor:
    """Mutate a termination term's params at scheduled steps.

    TerminationManager keeps its own deepcopy of the cfg dict, so the live
    term_cfgs list must be edited directly — env.cfg.terminations is a no-op.
    Useful for disabling a termination later in training (e.g. set
    bad_orientation's limit_angle to pi at iter N so the robot can fall over
    without ending the episode and learn to recover).

    param_stages: list of {step: int, params: dict}. The dict is shallow-merged
    into the live term_cfg.params at the latest matching stage.
    """
    del env_ids
    tm = env.termination_manager
    if term_name not in tm._term_names:
        # Term was removed (e.g. play mode disables fell_over entirely).
        return torch.tensor(0.0)
    idx = tm._term_names.index(term_name)
    term_cfg = tm._term_cfgs[idx]

    current = param_stages[0]["params"]
    for stage in param_stages:
        if env.common_step_counter >= stage["step"]:
            current = stage["params"]
    term_cfg.params.update(current)

    first_val = next(iter(current.values()))
    return torch.tensor(float(first_val) if isinstance(first_val, (int, float)) else 0.0)


# 【解读】为移动中的身体姿态计算跟踪奖励。
def body_pose_tracking_locomotion(
    env: ManagerBasedRlEnv,
    command_name: str = "body_pose",
    nominal_height: float = 0.105,
    xy_std: float = 0.02,
    z_std: float = 0.03,
    angle_std: float = math.radians(30),
    axis_weights: tuple[float, float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    vel_gate_command_name: str | None = None,
    vel_gate_std: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    feet_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
) -> torch.Tensor:
    """Locomotion-aware 6D body pose tracking.

    Same shape as body_pose_tracking_6d (6D cmd, mean of 6 Gaussians), but
    x/y/yaw are measured *relative to the feet support polygon*, not the spawn
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 5761–5880 行（含新增中文注释）

````python
    origin. This makes the reward meaningful while the robot walks (or stands):

      x, y  : trunk position − feet-centroid, rotated into trunk body frame.
              dx = +0.02 means "lean trunk 2 cm forward of foot centroid."
      z     : trunk world height (− nominal_height) — locomotion-neutral.
      roll  : trunk world roll                     — locomotion-neutral.
      pitch : trunk world pitch                    — locomotion-neutral.
      yaw   : trunk world yaw − circular-mean(feet site yaws). dyaw = +0.3 rad
              means "twist the trunk 17° relative to where the feet point."

    The body_pose_tracking_6d reward measures x/y/yaw vs spawn origin / world
    yaw, which kills the gradient as soon as the robot translates or turns. This
    version stays meaningful regardless of where in the world the robot is.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)  # (N, 6)
    dx, dy, dz = cmd[:, 0], cmd[:, 1], cmd[:, 2]
    droll, dpitch, dyaw = cmd[:, 3], cmd[:, 4], cmd[:, 5]

    pos_w = asset.data.root_link_pos_w
    quat = asset.data.root_link_quat_w
    qw, qx, qy, qz = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    trunk_yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    roll  = torch.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    pitch = torch.asin(torch.clamp(2.0 * (qw * qy - qz * qx), -1.0, 1.0))

    # Feet centroid in world frame.
    foot_pos = asset.data.site_pos_w[:, feet_cfg.site_ids]   # (N, 2, 3)
    foot_quat = asset.data.site_quat_w[:, feet_cfg.site_ids] # (N, 2, 4)
    feet_centroid = foot_pos.mean(dim=1)                     # (N, 3)

    # Trunk xy in body frame relative to feet centroid (rotate world Δxy by −yaw).
    dx_w = pos_w[:, 0] - feet_centroid[:, 0]
    dy_w = pos_w[:, 1] - feet_centroid[:, 1]
    cos_y = torch.cos(trunk_yaw)
    sin_y = torch.sin(trunk_yaw)
    x_body =  cos_y * dx_w + sin_y * dy_w
    y_body = -sin_y * dx_w + cos_y * dy_w

    # Z relative to spawn-origin terrain height (still in world).
    origin = env.scene.terrain.env_origins
    z_world = torch.nan_to_num(pos_w[:, 2] - origin[:, 2], nan=0.0)

    # Feet yaws → circular mean. NOTE: this depends on the site orientation
    # matching the foot pointing direction; if the site frame is rotated, this
    # yaw reference may have an offset (constant per-env, so dyaw=0 still maps
    # to "feet-aligned").
    fqw, fqx, fqy, fqz = foot_quat[..., 0], foot_quat[..., 1], foot_quat[..., 2], foot_quat[..., 3]
    foot_yaws = torch.atan2(2.0 * (fqw * fqz + fqx * fqy), 1.0 - 2.0 * (fqy * fqy + fqz * fqz))  # (N, 2)
    mean_foot_yaw = torch.atan2(torch.sin(foot_yaws).mean(dim=1), torch.cos(foot_yaws).mean(dim=1))

    x_err     = x_body - dx
    y_err     = y_body - dy
    z_err     = z_world - (nominal_height + dz)
    roll_err  = roll  - droll
    pitch_err = pitch - dpitch
    yaw_err   = wrap_to_pi(trunk_yaw - mean_foot_yaw - dyaw)

    r_x = torch.exp(-(x_err / xy_std) ** 2)
    r_y = torch.exp(-(y_err / xy_std) ** 2)
    r_z = torch.exp(-(z_err / z_std) ** 2)
    r_r = torch.exp(-(roll_err  / angle_std) ** 2)
    r_p = torch.exp(-(pitch_err / angle_std) ** 2)
    r_w = torch.exp(-(yaw_err   / angle_std) ** 2)

    # Per-axis weighted mean. Pass axis_weights=(0,0,1,1,1,1) to disable xy
    # tracking — useful when xy lean is mechanically coupled to pitch/roll on
    # the robot, making independent xy commands a noise source rather than a
    # learnable objective.
    wx, wy, wz, wr, wp, wyaw = axis_weights
    total_w = wx + wy + wz + wr + wp + wyaw
    reward = (wx*r_x + wy*r_y + wz*r_z + wr*r_r + wp*r_p + wyaw*r_w) / max(total_w, 1e-6)

    # Optional gate: when vel_gate_command_name is set, scale the reward by a
    # Gaussian on the velocity command's magnitude. With vel_gate_std ≈ 0.1,
    # the gate is ~1 when commanded velocity is 0 and decays to ~exp(-9)≈0
    # by |vel_cmd|≥0.3 — body tracking only meaningfully contributes when the
    # robot is supposed to be standing still. Avoids the tracking vs walking
    # conflict that prevented the previous run from learning either well.
    if vel_gate_command_name is not None:
        # Gate on commanded LINEAR velocity only (xy) — turning in place still
        # leaves body pose meaningful, but walking forward/sideways doesn't.
        vel_cmd = env.command_manager.get_command(vel_gate_command_name)  # (N, 3)
        vel_mag = torch.linalg.vector_norm(vel_cmd[:, :2], dim=-1)
        gate = torch.exp(-(vel_mag / vel_gate_std) ** 2)
        reward = reward * gate

    return reward


# 【解读】按控制步数修改正在运行的命令对象范围，下次采样时生效。
def pose_command_range_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str,
    range_stages: list[dict],
) -> torch.Tensor:
    """Ramp a UniformPoseCommand's per-dim ranges over training.

    range_stages: list of {step: int, ranges: tuple[(lo, hi), ...]}.
    The first stage applies before its step; latest passed stage wins.
    Always uses the live CommandManager term cfg (NOT env.cfg.commands) so
    updates take effect — CommandManager keeps its own term refs and reads
    `term.cfg.ranges` each resample.
    """
    del env_ids

    term = env.command_manager.get_term(command_name)
    assert term is not None, f"Command term '{command_name}' not found"
    cfg = term.cfg  # type: ignore[assignment]

    current = range_stages[0]["ranges"]
    for stage in range_stages:
        if env.common_step_counter >= stage["step"]:
            current = stage["ranges"]

    cfg.ranges = tuple(current)
    # Return the max abs range as a scalar for wandb visibility.
    max_abs = max((max(abs(lo), abs(hi)) for lo, hi in current), default=0.0)
    return torch.tensor(max_abs)

````

src/mjlab_microduck/tasks/mdp.py｜原文件第 5881–6000 行（含新增中文注释）

````python

# ─────────────────────────────────────────────────────────────────────────────
# Gait-shaping penalties ported from mjlab_microban (microban velocity recipe).
# ─────────────────────────────────────────────────────────────────────────────
# 【解读】对不符合迈步要求的接触状态计分，配合步态奖励使用。
def no_stepping_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str = "twist",
    command_threshold: float = 0.01,
) -> torch.Tensor:
    """Penalize feet in the air when the commanded speed is below threshold.

    Discourages marching in place when the robot should stand still. Returns the
    count of airborne feet per environment (use with a negative weight).
    Ported from mjlab_microban.
    """
    command = env.command_manager.get_command(command_name)  # (N, 3)
    cmd_speed = torch.norm(command[:, :2], dim=-1) + torch.abs(command[:, 2])
    below_threshold = cmd_speed < command_threshold

    sensor = env.scene.sensors[sensor_name]
    found = sensor.data.found  # (N, num_feet) or (N, num_feet, num_slots)
    if found.dim() == 3:
        found = found.any(dim=-1)  # (N, num_feet)
    in_air = ~found.bool()

    return in_air.float().sum(dim=-1) * below_threshold.float()


# 【解读】计算双脚距离惩罚，约束不合适的脚间距。
def feet_distance_penalty(
    env: ManagerBasedRlEnv,
    min_dist: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize the feet getting too close to each other in the horizontal plane.

    Returns ``clamp(min_dist - d, min=0)`` per env (use with a negative weight),
    where ``d`` is the horizontal (xy) distance between the two foot sites.
    Ported from mjlab_microban. Not wired into velocity yet — pinned for later.
    """
    asset: Entity = env.scene[asset_cfg.name]
    foot_pos_xy = asset.data.site_pos_w[:, asset_cfg.site_ids, :2]  # (N, 2, 2)
    dist = torch.norm(foot_pos_xy[:, 0] - foot_pos_xy[:, 1], dim=-1)  # (N,)
    return torch.clamp(min_dist - dist, min=0.0)


# ─────────────────────────────────────────────────────────────────────────────
# Non-accumulating domain randomization (restore-nominal-then-apply).
#
# The stock mdp.randomize_field with operation="add"/"scale" + mode="reset"
# reads the CURRENT model value and applies the op to it, with no restore to
# nominal — so on every episode reset the perturbation STACKS on the previous
# one and the parameter random-walks away from nominal over training. For
# body_ipos (CoM) this was the long-standing microduck instability: the CoM
# drifted centimeters off-center over hundreds of resets → progressively
# unbalanced robot → falls more → reward/episode-length collapse after the early
# peak. These functions mirror randomize_mass_and_inertia: cache the nominal
# once, restore it before each draw, then apply a freshly-sampled perturbation —
# so it is re-sampled per episode but never accumulates.
# ─────────────────────────────────────────────────────────────────────────────
# 【解读】随机改变身体重心位置。
def randomize_com(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    ranges: tuple[float, float],
    field: str = "body_ipos",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Randomize body CoM (body_ipos) per episode WITHOUT accumulating.

    Drop-in replacement for the buggy mdp.randomize_field(add, body_ipos, reset).
    ``ranges`` is (lo, hi) applied to all 3 CoM axes; the com_range curriculum
    updates this same ``ranges`` param. ``field`` is declared so the event can run
    with ``domain_randomization=True`` (mjlab reads params["field"] to expand that
    model field per-env).
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.int)

    asset: Entity = env.scene[asset_cfg.name]
    body_ids = asset_cfg.body_ids
    if isinstance(body_ids, slice):
        body_ids = list(range(asset.num_bodies))[body_ids]
    body_indices = asset.indexing.body_ids[body_ids]

    mf = getattr(env.sim.model, field)
    # Key the cache by (field, body set): multiple randomize_com events can share
    # the same field (e.g. trunk + head both randomize body_ipos) and must NOT
    # collide on a single _original_body_ipos attr — their body counts differ.
    _bidx = body_indices.tolist() if hasattr(body_indices, "tolist") else list(body_indices)
    cache_attr = f"_original_{field}_" + "_".join(str(int(i)) for i in _bidx)
    # Cache nominal on first call (model[0] is still nominal at that point).
    if not hasattr(env, cache_attr):
        setattr(env, cache_attr, mf[0, body_indices].clone())
    nominal = getattr(env, cache_attr)

    num_envs = len(env_ids)
    num_bodies = len(body_indices)

    # Restore nominal first (prevents accumulation), then add a fresh offset.
    mf[env_ids[:, None], body_indices] = nominal.unsqueeze(0).expand(num_envs, -1, -1)
    lo, hi = ranges
    offsets = torch.rand(num_envs, num_bodies, 3, device=env.device) * (hi - lo) + lo
    mf[env_ids[:, None], body_indices] += offsets
    return torch.tensor(float(hi))


# 【解读】把关节物理参数按基准值随机缩放。
def randomize_dof_field_scaled(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    field: str,
    scale_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Scale a per-dof model field (e.g. dof_frictionloss/dof_damping) per episode
    WITHOUT accumulating: restore nominal, then apply a fresh scale.

    ``field`` doubles as the domain_randomization field name. NOTE: under the BAM
    actuator, dof_frictionloss and dof_damping are zeroed in edit_spec (BAM models
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 6001–6120 行（含新增中文注释）

````python
    friction itself), so scaling them is a no-op — these only matter with the XML
    position actuator. Kept correct to avoid the accumulation footgun if re-enabled.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.int)

    asset: Entity = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    if isinstance(joint_ids, slice):
        joint_ids = list(range(len(asset.indexing.joint_ids)))[joint_ids]
    dof_indices = asset.indexing.joint_v_adr[joint_ids]

    mf = getattr(env.sim.model, field)
    cache_attr = f"_original_{field}"
    if not hasattr(env, cache_attr):
        setattr(env, cache_attr, mf[0, dof_indices].clone())
    nominal = getattr(env, cache_attr)

    num_envs = len(env_ids)
    num_dofs = len(dof_indices)

    mf[env_ids[:, None], dof_indices] = nominal.unsqueeze(0).expand(num_envs, -1)
    lo, hi = scale_range
    scales = torch.rand(num_envs, num_dofs, device=env.device) * (hi - lo) + lo
    mf[env_ids[:, None], dof_indices] *= scales
    return torch.tensor(float(hi))


# =============================================================================
# BallKick task — ball reset event, kick rewards, critic-only ball observations
# =============================================================================


# 【解读】踢球部分的辅助函数；只有相应配置引用它时才执行。
def _ball_kick_dir(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Per-env world-frame kick direction (XY unit vector), lazily allocated.

    Set by ``reset_ball_in_front_of_foot`` to the robot's forward direction at
    episode reset. Frozen for the episode so the policy can't redefine "forward"
    by turning after the kick.
    """
    if not hasattr(env, "_ball_kick_dir_w"):
        env._ball_kick_dir_w = torch.zeros(env.num_envs, 2, device=env.device)
        env._ball_kick_dir_w[:, 0] = 1.0
    return env._ball_kick_dir_w


# 【解读】踢球部分的辅助函数；只有相应配置引用它时才执行。
def reset_ball_in_front_of_foot(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    offset: tuple = (0.09, -0.042),
    noise_xy: float = 0.015,
    ball_radius: float = 0.035,
    asset_name: str = "ball",
):
    """Place the ball in front of the (right) foot; store the kick direction.

    ``offset`` is the nominal ball-center position in the robot's yaw frame:
    at HOME the right foot is centered at (0, -0.042) with the toe tip at
    x≈0.034, so (0.08, -0.042) puts a 35mm-radius ball ~1cm in front of the
    toe. ``noise_xy`` (uniform ± per axis) is the placement DR: the policy is
    BLIND to the ball, so this is what forces a swing that works across the
    real-world placement error.

    Reads the robot root from qpos directly (root_link_pos_w lags until the
    next forward()); must be registered AFTER reset_base / set_ground_state
    (events run in dict insertion order) so the robot pose is final.
    """
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device)
    robot: Entity = env.scene["robot"]
    ball: Entity = env.scene[asset_name]

    root = env.sim.data.qpos[env_ids][:, robot.indexing.free_joint_q_adr]
    qw, qx, qy, qz = root[:, 3], root[:, 4], root[:, 5], root[:, 6]
    yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    cos_y, sin_y = torch.cos(yaw), torch.sin(yaw)

    n = len(env_ids)
    off = torch.tensor(offset, device=env.device, dtype=torch.float).repeat(n, 1)
    off += (torch.rand(n, 2, device=env.device) * 2.0 - 1.0) * noise_xy

    pose = torch.zeros(n, 7, device=env.device)
    pose[:, 0] = root[:, 0] + cos_y * off[:, 0] - sin_y * off[:, 1]
    pose[:, 1] = root[:, 1] + sin_y * off[:, 0] + cos_y * off[:, 1]
    pose[:, 2] = env.scene.terrain.env_origins[env_ids, 2] + ball_radius
    pose[:, 3] = 1.0  # identity quat
    ball.write_root_link_pose_to_sim(pose, env_ids)
    ball.write_root_link_velocity_to_sim(
        torch.zeros(n, 6, device=env.device), env_ids
    )

    kick_dir = _ball_kick_dir(env)
    kick_dir[env_ids, 0] = cos_y
    kick_dir[env_ids, 1] = sin_y


# 【解读】踢球部分的辅助函数；只有相应配置引用它时才执行。
def ball_forward_velocity(
    env: ManagerBasedRlEnv,
    asset_name: str = "ball",
    max_speed: float = 5.0,
) -> torch.Tensor:
    """Ball XY velocity along the per-env kick direction, clamped to [0, max].

    Dense and linear-in-speed up to ``max_speed``: every extra bit of forward
    ball speed pays more every step the ball keeps rolling, so exploration
    nudges bootstrap the kick with no peak-detection machinery. Backward /
    lateral ball motion earns 0 rather than a penalty — a mis-hit shouldn't
    scare the policy away from contacting the ball at all.

    With ``max_speed`` set to a TARGET speed (rather than a large cap), pair
    with ``ball_speed_overshoot_penalty``: the reward saturating at the target
    alone does NOT remove "harder is better" — a harder kick keeps the ball
    at/above the cap for more steps, so the rolling-time integral still grows
    with strike speed. The overshoot penalty is what makes the target the
    actual optimum.
    """
    ball: Entity = env.scene[asset_name]
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 6121–6240 行（含新增中文注释）

````python
    vel_xy = ball.data.root_link_lin_vel_w[:, :2]
    fwd = (vel_xy * _ball_kick_dir(env)).sum(dim=1)
    return torch.nan_to_num(fwd, nan=0.0).clamp(0.0, max_speed)


# 【解读】踢球部分的辅助函数；只有相应配置引用它时才执行。
def ball_speed_overshoot_penalty(
    env: ManagerBasedRlEnv,
    asset_name: str = "ball",
    target_speed: float = 1.0,
    max_penalty: float = 5.0,
) -> torch.Tensor:
    """Ball forward speed in excess of ``target_speed`` (linear, ≥ 0).

    Companion to ``ball_forward_velocity`` for a target-speed kick: below the
    target this is 0 (the capped linear reward provides the upward gradient);
    above it, each m/s of overshoot costs linearly every step it persists.
    Keep this term's |weight| BELOW the capped reward's weight so the combined
    landscape peaks at the target with a gentler slope on the overshoot side —
    erring slightly hard must stay cheaper than not kicking at all.
    """
    ball: Entity = env.scene[asset_name]
    vel_xy = ball.data.root_link_lin_vel_w[:, :2]
    fwd = (vel_xy * _ball_kick_dir(env)).sum(dim=1)
    over = torch.nan_to_num(fwd, nan=0.0) - target_speed
    return over.clamp(0.0, max_penalty)


# 【解读】踢球部分的辅助函数；只有相应配置引用它时才执行。
def single_foot_grounded_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str,
) -> torch.Tensor:
    """Binary reward: 1 while the sensed foot touches the terrain.

    Single-foot variant of ``feet_grounded_reward`` — used to pin the SUPPORT
    foot during the kick (anti-hop): swinging the right leg is free, lifting
    the left foot costs this reward every step.
    """
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    found = env.scene.sensors[sensor_name].data.found
    if found.dim() > 1:
        found = found.sum(dim=-1)
    return torch.clamp(found, 0.0, 1.0)


# 【解读】踢球部分的辅助函数；只有相应配置引用它时才执行。
def ball_pos_in_base(
    env: ManagerBasedRlEnv,
    asset_name: str = "ball",
) -> torch.Tensor:
    """Ball position relative to the robot root, in the robot's base frame.

    CRITIC-ONLY observation (asymmetric actor-critic): the deployed policy has
    no ball sensing, so the actor must stay blind to the ball — the critic can
    still use it to predict the kick payoff.
    """
    robot: Entity = env.scene["robot"]
    ball: Entity = env.scene[asset_name]
    rel = ball.data.root_link_pos_w - robot.data.root_link_pos_w
    rot = matrix_from_quat(robot.data.root_link_quat_w)
    return torch.bmm(rot.transpose(1, 2), rel.unsqueeze(-1)).squeeze(-1)


# 【解读】踢球部分的辅助函数；只有相应配置引用它时才执行。
def ball_vel_in_base(
    env: ManagerBasedRlEnv,
    asset_name: str = "ball",
) -> torch.Tensor:
    """Ball linear velocity in the robot's base frame. CRITIC-ONLY (see above)."""
    robot: Entity = env.scene["robot"]
    ball: Entity = env.scene[asset_name]
    rot = matrix_from_quat(robot.data.root_link_quat_w)
    vel = ball.data.root_link_lin_vel_w
    return torch.bmm(rot.transpose(1, 2), vel.unsqueeze(-1)).squeeze(-1)


# --------------------------------------------------------------------------- #
# Tâche SPIN — rotation rapide sur place sur rollers                            #
# --------------------------------------------------------------------------- #
# Enveloppe de phase : la commande du slot bouton porte une phase, qui pilote
# une VITESSE DE LACET cible en trapèze (et non une pose comme le crouch).
#   [0, accel_end)        0.5 s   0 -> rate_max    (lancement)
#   [accel_end, hold_end) 1.6 s   rate_max         (régime)
#   [hold_end, brake_end) 0.5 s   rate_max -> 0    (freinage)
#   [brake_end, 1.0)      1.4 s   0                (repos debout)
# Aire sous l'enveloppe sur un cycle = 2.1 * SPIN_RATE_MAX rad. À 3.0 rad/s :
# 2.1 * 3.0 = 6.3 rad ~ 1 tour (et non ~2, comme avec l'ancienne cible 6.0).
SPIN_PERIOD = 4.0
SPIN_RATE_MAX = 3.0
SPIN_ACCEL_END = 0.125
SPIN_HOLD_END = 0.525
SPIN_BRAKE_END = 0.650


# 【解读】原地旋转部分的辅助函数；只有相应配置引用它时才执行。
def spin_rate_by_phase(
    phase: torch.Tensor,
    rate_max: float = SPIN_RATE_MAX,
    accel_end: float = SPIN_ACCEL_END,
    hold_end: float = SPIN_HOLD_END,
    brake_end: float = SPIN_BRAKE_END,
) -> torch.Tensor:
    """Vitesse de lacet cible (rad/s, positive = anti-horaire) le long de la phase."""
    w = torch.zeros_like(phase)
    accel = phase < accel_end
    w = torch.where(accel, rate_max * phase / accel_end, w)
    hold = (phase >= accel_end) & (phase < hold_end)
    w = torch.where(hold, torch.full_like(phase, rate_max), w)
    brake = (phase >= hold_end) & (phase < brake_end)
    w = torch.where(
        brake, rate_max * (1.0 - (phase - hold_end) / (brake_end - hold_end)), w
    )
    return w


# 【解读】原地旋转部分的辅助函数；只有相应配置引用它时才执行。
def spin_gate_by_phase(
    phase: torch.Tensor,
    rate_max: float = SPIN_RATE_MAX,
    accel_end: float = SPIN_ACCEL_END,
    hold_end: float = SPIN_HOLD_END,
    brake_end: float = SPIN_BRAKE_END,
) -> torch.Tensor:
    """Porte de shaping dans [0,1] = enveloppe normalisée.
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 6241–6360 行（含新增中文注释）

````python

    Vaut 0 sur tout le segment de repos : les amorces (ciseau des jambes,
    différentiel des roues) ne s'appliquent que pendant lancement + régime, donc
    le robot revient en station neutre avant de rendre la main à la policy roller.
    """
    return spin_rate_by_phase(phase, rate_max, accel_end, hold_end, brake_end) / rate_max


# 【解读】原地旋转部分的辅助函数；只有相应配置引用它时才执行。
def spin_phase_from_command(cmd: torch.Tensor) -> torch.Tensor:
    """Récupère la phase [0,1) depuis la commande [cos(2πφ), sin(2πφ), 0] du slot."""
    return (torch.atan2(cmd[:, 1], cmd[:, 0]) / (2 * torch.pi)) % 1.0


# 【解读】原地旋转部分的辅助函数；只有相应配置引用它时才执行。
def _spin_target_rate(
    env: ManagerBasedRlEnv,
    command_name: str,
    rate_max: float,
    accel_end: float,
    hold_end: float,
    brake_end: float,
) -> torch.Tensor:
    phase = spin_phase_from_command(env.command_manager.get_command(command_name))
    return spin_rate_by_phase(phase, rate_max, accel_end, hold_end, brake_end)


# 【解读】原地旋转部分的辅助函数；只有相应配置引用它时才执行。
def _spin_gate(
    env: ManagerBasedRlEnv,
    command_name: str,
    rate_max: float,
    accel_end: float,
    hold_end: float,
    brake_end: float,
) -> torch.Tensor:
    phase = spin_phase_from_command(env.command_manager.get_command(command_name))
    return spin_gate_by_phase(phase, rate_max, accel_end, hold_end, brake_end)


# 【解读】原地旋转部分的辅助函数；只有相应配置引用它时才执行。
def spin_rate_reward_from_values(
    omega_z: torch.Tensor, omega_target: torch.Tensor, std: float
) -> torch.Tensor:
    """Gaussienne sur l'erreur de vitesse de lacet (fonction pure, testable)."""
    return torch.exp(-(((omega_z - omega_target) / std) ** 2))


# 【解读】原地旋转部分的辅助函数；只有相应配置引用它时才执行。
def spin_rate_track(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    std: float = 1.5,
    rate_max: float = SPIN_RATE_MAX,
    accel_end: float = SPIN_ACCEL_END,
    hold_end: float = SPIN_HOLD_END,
    brake_end: float = SPIN_BRAKE_END,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Objectif principal du spin : suivre la vitesse de lacet cible ω*(φ).

    ω_z est pris en repère corps (c'est ce que voit le gyro de l'IMU, donc ce que
    la policy observe). Une rotation dans le mauvais sens est plus punie que
    l'immobilité, la gaussienne étant centrée sur une cible positive.
    """
    asset: Entity = env.scene[asset_cfg.name]
    omega_z = asset.data.root_link_ang_vel_b[:, 2]
    target = _spin_target_rate(env, command_name, rate_max, accel_end, hold_end, brake_end)
    return spin_rate_reward_from_values(omega_z, target, std)


# 【解读】原地旋转部分的辅助函数；只有相应配置引用它时才执行。
def spin_rate_l1(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    rate_max: float = SPIN_RATE_MAX,
    accel_end: float = SPIN_ACCEL_END,
    hold_end: float = SPIN_HOLD_END,
    brake_end: float = SPIN_BRAKE_END,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Bootstrap L1 : gradient constant vers la cible même quand la gaussienne
    de `spin_rate_track` sature loin de la cible. À utiliser avec un poids
    POSITIF (la valeur retournée est déjà négative)."""
    asset: Entity = env.scene[asset_cfg.name]
    omega_z = asset.data.root_link_ang_vel_b[:, 2]
    target = _spin_target_rate(env, command_name, rate_max, accel_end, hold_end, brake_end)
    return -torch.abs(omega_z - target)


SPIN_LAUNCH_DRIFT_SCALE = 0.2  # atténuation du coût de dérive pendant le lancement


# 【解读】原地旋转部分的辅助函数；只有相应配置引用它时才执行。
def spin_stay_in_place(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    launch_scale: float = SPIN_LAUNCH_DRIFT_SCALE,
    accel_end: float = SPIN_ACCEL_END,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Coût ‖v_xy‖² du tronc : tourner SUR PLACE, et tuer l'élan d'entrée.

    Pas d'état de référence (contrairement à une dérive mesurée depuis le reset),
    donc reste valide sur les 5 cycles d'un épisode. À utiliser avec un poids
    NÉGATIF.

    ATTÉNUÉ PENDANT LE LANCEMENT : sur `[0, accel_end)` le robot doit pousser au
    sol pour s'injecter du moment angulaire, et l'état d'entrée lui donne jusqu'à
    0.3 m/s qu'il est censé CONVERTIR en rotation. Facturer la translation à plein
    tarif à cet instant s'oppose donc directement à l'objectif. Le coût est
    multiplié par `launch_scale` sur ce seul segment, et vaut plein tarif ensuite
    (régime, freinage, repos) où « sur place » est le vrai critère.

    Contrairement aux autres amorces du spin, ce terme n'est PAS éteint par
    `spin_gate_by_phase` : pendant le repos on veut justement qu'il reste plein,
    puisque c'est là que le robot doit être immobile.
    """
    asset: Entity = env.scene[asset_cfg.name]
    v_xy = asset.data.root_link_lin_vel_b[:, :2]
    cost = torch.sum(torch.square(v_xy), dim=1)

    phase = spin_phase_from_command(env.command_manager.get_command(command_name))
    scale = torch.where(
        phase < accel_end,
        torch.full_like(cost, launch_scale),
        torch.ones_like(cost),
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 6361–6480 行（含新增中文注释）

````python
    )
    return cost * scale


# Demi-voie mesurée sur le modèle rollers (pose HOME, sites left_foot/right_foot) :
# 0.0499 m, contre 0.03 m estimé au spec. Conséquence mécanique de SPIN_RATE_MAX
# (A1) : différentiel attendu = 2*SPIN_RATE_MAX*demi_voie/r, r = 0.0175 m.
# À l'ancienne cible 6.0 rad/s : 2*6.0*0.0499/0.0175 = 34.2 rad/s (retenu comme
# 34.0, soit +71% par rapport aux 20.0 estimés au spec -> seuil de 30% dépassé).
# À la nouvelle cible 3.0 rad/s : 2*3.0*0.0499/0.0175 = 17.1 rad/s. Laisser 34.0
# ici plafonnerait le terme à tanh(17.1/34) = 0.47 de son propre maximum, ce qui
# affaiblirait exactement le shaping qu'on veut renforcer (cf. spin_stay_in_place).
SPIN_WHEEL_OMEGA_SCALE = 17.0  # rad/s ; recalibré sur la demi-voie mesurée et SPIN_RATE_MAX = 3.0


# 【解读】原地旋转部分的辅助函数；只有相应配置引用它时才执行。
def spin_wheel_differential_from_values(
    diff: torch.Tensor, gate: torch.Tensor, omega_scale: float
) -> torch.Tensor:
    """Fonction pure : tanh du différentiel de roues, portée par gate, clampée ≥ 0."""
    return gate * torch.tanh(torch.clamp(diff, min=0.0) / omega_scale)


# 【解读】原地旋转部分的辅助函数；只有相应配置引用它时才执行。
def spin_wheel_differential(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    omega_scale: float = SPIN_WHEEL_OMEGA_SCALE,
    rate_max: float = SPIN_RATE_MAX,
    accel_end: float = SPIN_ACCEL_END,
    hold_end: float = SPIN_HOLD_END,
    brake_end: float = SPIN_BRAKE_END,
) -> torch.Tensor:
    """Récompense la rotation EN ROULEMENT (et non en patinage).

    Pour un spin anti-horaire, le patin gauche recule et le droit avance ; les 4
    roues tournant positif en marche avant, cela donne ω_D − ω_G > 0. Le tanh
    sature à `omega_scale` pour éviter la course à la vitesse de roue.
    """
    asset: Entity = env.scene["robot"]
    lf_ids, _ = asset.find_joints("passive_LF_?wheel")
    lr_ids, _ = asset.find_joints("passive_LR_?wheel")
    rf_ids, _ = asset.find_joints("passive_RF_?wheel")
    rr_ids, _ = asset.find_joints("passive_RR_?wheel")

    vel = asset.data.joint_vel
    omega_left = (vel[:, lf_ids[0]] + vel[:, lr_ids[0]]) / 2.0
    omega_right = (vel[:, rf_ids[0]] + vel[:, rr_ids[0]]) / 2.0
    gate = _spin_gate(env, command_name, rate_max, accel_end, hold_end, brake_end)
    return spin_wheel_differential_from_values(
        omega_right - omega_left, gate, omega_scale
    )


# 【解读】原地旋转部分的辅助函数；只有相应配置引用它时才执行。
def spin_grounded(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str = "twist",
    rate_max: float = SPIN_RATE_MAX,
    accel_end: float = SPIN_ACCEL_END,
    hold_end: float = SPIN_HOLD_END,
    brake_end: float = SPIN_BRAKE_END,
) -> torch.Tensor:
    """Les deux lames au sol pendant le spin — empêche « je saute et je vrille ».

    Variante de `grounded_reward` du swizzle, qui n'est pas réutilisable ici :
    elle se pondère par cmd_x, qui vaut cos(2πφ) sur la commande de phase.
    """
    from mjlab.sensor import ContactSensor

    sensor: ContactSensor = env.scene[sensor_name]
    contact_time = sensor.data.current_contact_time  # (num_envs, num_feet)
    assert contact_time is not None
    n_contact = torch.sum((contact_time > 0.0).float(), dim=1)
    grounded = (n_contact >= 2).float()
    gate = _spin_gate(env, command_name, rate_max, accel_end, hold_end, brake_end)
    return grounded * gate


# 【解读】原地旋转部分的辅助函数；只有相应配置引用它时才执行。
def leg_antisymmetry(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    joint_bases: tuple = ("hip_pitch", "knee"),
    rate_max: float = SPIN_RATE_MAX,
    accel_end: float = SPIN_ACCEL_END,
    hold_end: float = SPIN_HOLD_END,
    brake_end: float = SPIN_BRAKE_END,
) -> torch.Tensor:
    """Amorce le CISEAU des jambes (une avant / une arrière) pendant le spin.

    Le robot a des conventions de signe MIROIR gauche/droite : une pose
    symétrique satisfait q_G + q_D ≈ 0 (cf. `leg_symmetry_reward`), donc le
    ciseau satisfait q_G ≈ q_D. On retourne `gate(φ) · (−mean|q_G − q_D|)` — à
    utiliser avec un poids POSITIF, décroissant par curriculum : l'amorce
    s'efface pour laisser la policy affiner son propre geste.
    """
    asset: Entity = env.scene[asset_cfg.name]
    left, right = [], []
    for base in joint_bases:
        li, _ = asset.find_joints([f"left_{base}"])
        ri, _ = asset.find_joints([f"right_{base}"])
        left.append(li[0])
        right.append(ri[0])
    lids = torch.tensor(left, device=env.device)
    rids = torch.tensor(right, device=env.device)

    q = asset.data.joint_pos
    scissor = -torch.abs(q[:, lids] - q[:, rids]).mean(dim=-1)
    gate = _spin_gate(env, command_name, rate_max, accel_end, hold_end, brake_end)
    return gate * scissor


# =============================================================================
# Backlash model — encoder-through-backlash joint observations
# =============================================================================
# The backlash model (robot_allcollisions_backlash.xml) puts an unactuated
# ``passive_<joint>_backlash`` hinge in series with each servo joint. The link
# angle is qpos[servo] + qpos[backlash], and the real encoder sits on the
# OUTPUT side of the play — it reads the sum. These obs replace joint_pos_rel /
# joint_vel_rel in backlash tasks (see tasks/backlash.py) so the policy sees
# exactly what the runtime will feed it. The asset_cfg regex is expected to
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 6481–6600 行（含新增中文注释）

````python
# select only the servo joints (the usual ``^(?!passive_).*``).


# 【解读】找到主关节与对应背隙关节；没有背隙的关节用 mask=0，并缓存结果。
def _backlash_encoder_ids(
    env: "ManagerBasedRlEnv",
    asset: Entity,
    asset_cfg: SceneEntityCfg,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(main_ids, backlash_ids, mask) — cached per (entity, joint selection).

    mask is 1.0 where a matching passive_<name>_backlash joint exists, so the
    same obs functions run unchanged on models without backlash joints.
    """
    key = (asset_cfg.name, str(asset_cfg.joint_ids))
    cache = env.__dict__.setdefault("_backlash_encoder_cache", {})
    hit = cache.get(key)
    if hit is not None:
        return hit

    names = asset.joint_names
    jnt_ids = asset_cfg.joint_ids
    if isinstance(jnt_ids, slice):
        main_ids = list(range(len(names)))[jnt_ids]
    else:
        main_ids = [int(i) for i in jnt_ids]
    name_to_id = {n: i for i, n in enumerate(names)}
    bl_ids, mask = [], []
    for i in main_ids:
        bl = name_to_id.get(f"passive_{names[i]}_backlash")
        bl_ids.append(0 if bl is None else bl)
        mask.append(0.0 if bl is None else 1.0)

    device = asset.data.joint_pos.device
    out = (
        torch.tensor(main_ids, dtype=torch.long, device=device),
        torch.tensor(bl_ids, dtype=torch.long, device=device),
        torch.tensor(mask, dtype=torch.float32, device=device),
    )
    cache[key] = out
    return out


# 【解读】输出 主关节角 + 背隙角 - HOME；biased=True 时加上编码器校准偏差。
def joint_pos_rel_backlash(
    env: "ManagerBasedRlEnv",
    biased: bool = False,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """joint_pos_rel where the encoder reads through the backlash hinge.

    Returns (qpos[servo] + qpos[backlash]) - default[servo]. With biased=True
    the per-env encoder-calibration bias is applied to the servo reading (one
    encoder per servo → one bias per joint; the backlash summand stays raw).
    """
    asset: Entity = env.scene[asset_cfg.name]
    main_ids, bl_ids, mask = _backlash_encoder_ids(env, asset, asset_cfg)
    joint_pos = asset.data.joint_pos_biased if biased else asset.data.joint_pos
    pos = joint_pos[:, main_ids] + asset.data.joint_pos[:, bl_ids] * mask
    default_joint_pos = asset.data.default_joint_pos
    assert default_joint_pos is not None
    return pos - default_joint_pos[:, main_ids]


# 【解读】输出主关节速度加背隙速度，表示输出侧实际运动。
def joint_vel_rel_backlash(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """joint_vel_rel where the encoder reads through the backlash hinge.

    The firmware derives present_velocity from encoder positions, so it also
    sees the backlash motion: qvel[servo] + qvel[backlash].
    """
    asset: Entity = env.scene[asset_cfg.name]
    main_ids, bl_ids, mask = _backlash_encoder_ids(env, asset, asset_cfg)
    vel = asset.data.joint_vel[:, main_ids] + asset.data.joint_vel[:, bl_ids] * mask
    default_joint_vel = asset.data.default_joint_vel
    assert default_joint_vel is not None
    return vel - default_joint_vel[:, main_ids]


# ─────────────────────────────────────────────────────────────────────────────
# Sit↔Stand posture command + posture-conditioned rewards (sitstand env).
#
# One policy, both directions: the command is a single sit/stand flag carried
# in the twist slot (cmd = [sit_flag, 0, 0], so "stand" is the all-zero
# command — same deployment idle as every other policy). All task rewards
# below select their target (SIT keyframe + SIT_Z vs HOME + STAND_Z) from the
# live command, per env, so the same reward stack drives the descent, the
# seated rest, the rise and the standing rest. Uses the _servo_* helpers →
# backlash-model compatible.
# ─────────────────────────────────────────────────────────────────────────────


# 【解读】坐站切换部分的辅助函数；只有相应配置引用它时才执行。
class SitStandCommand(UniformVelocityCommand):
    """Posture command: cmd = [sit_flag, 0, 0] with dwell-time resampling and a
    SLEWED internal target blend.

    sit_flag ∈ {0.0, 1.0}. Resampled by the command manager on the cfg's
    resampling_time_range (the dwell time in each posture) and on episode
    reset. cfg.sit_prob is the probability a resample commands SIT; with the
    reset-state mix this trains all four (start-state × command) combinations,
    including "hold what you're already doing".

    ``alpha`` (0 = STAND target, 1 = SIT target) slews toward the flag at a
    constant rate (full transition in cfg.ramp_s seconds) and is what the
    posture_* rewards track. THE anti-crash mechanism: with a binary target,
    arriving early pays the full goal-state jackpot for every step saved,
    while the linear speed-cap penalties integrate to a bounded excess-
    distance cost — an instant drop beat a 1 s descent by ~7×. With the
    slewed target, being AHEAD of the ramp scores ~0 on the height/composite
    stack (z far from the commanded height), so tracking the slow setpoint IS
    the argmax; the caps remain as backstops for overshoot/bounce. The OBS
    stays the raw binary flag (deployment: runtime writes 0/1; the trained
    response to a flip is the ~ramp_s glide).

    On episode reset, alpha is initialised from the robot's ACTUAL trunk
    height, not the flag — a seated spawn must not be dragged upward by a
    stand-initialised ramp (and vice versa).
    """

    # 【解读】创建对象并准备配置、状态或缓存；self 表示这个对象本身。
    def __init__(self, cfg, env: ManagerBasedRlEnv):
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 6601–6720 行（含新增中文注释）

````python
        super().__init__(cfg, env)
        self._sit_prob = float(getattr(cfg, "sit_prob", 0.5))
        self._ramp_s = float(getattr(cfg, "ramp_s", 2.0))
        self._sit_z = float(getattr(cfg, "sit_z", 0.060))
        self._stand_z = float(getattr(cfg, "stand_z", 0.115))
        self._env_ref = env
        self._alpha = torch.zeros(self.num_envs, device=self.device)

    @property
    # 【解读】返回当前目标命令，供观测或奖励读取。
    def command(self) -> torch.Tensor:
        return self.vel_command_b

    @property
    # 【解读】返回坐站切换的进度比例。
    def alpha(self) -> torch.Tensor:
        """Slewed target blend: 0 = STAND target, 1 = SIT target."""
        return self._alpha

    # 【解读】给选中的环境抽取新目标；目标命令与机器人实际速度是两回事。
    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        sit = (torch.rand(n, device=self.device) < self._sit_prob).float()
        self.vel_command_b[env_ids] = 0.0
        self.vel_command_b[env_ids, 0] = sit

    def _alpha_from_height(self) -> torch.Tensor:
        z = torch.nan_to_num(
            self.robot.data.root_link_pos_w[:, 2]
            - self._env_ref.scene.terrain.env_origins[:, 2],
            nan=self._stand_z,
        )
        return torch.clamp(
            (self._stand_z - z) / max(self._stand_z - self._sit_z, 1e-6), 0.0, 1.0
        )

    # 【解读】按时间推进当前对象的状态。
    def compute(self, dt: float) -> None:
        super().compute(dt)
        # Episode-start re-init of the blend from the ACTUAL trunk height.
        # Done here (not in reset()) because the command manager resets BEFORE
        # the set_ground_state event teleports the robot, so reset() would read
        # the pre-teleport height. On the first compute of an episode the spawn
        # state is in place.
        fresh = self._env_ref.episode_length_buf <= 1
        if fresh.any():
            self._alpha = torch.where(fresh, self._alpha_from_height(), self._alpha)
        # Constant-rate slew of the target blend toward the commanded flag.
        step = dt / max(self._ramp_s, 1e-6)
        delta = self.vel_command_b[:, 0] - self._alpha
        self._alpha += torch.clamp(delta, -step, step)

    # 【解读】更新当前命令的内部状态。
    def _update_command(self) -> None:
        pass  # No heading controller / standing-env machinery.

    # 【解读】更新命令相关的统计指标。
    def _update_metrics(self) -> None:
        pass  # No velocity-tracking metrics for a posture flag.


@_dataclass(kw_only=True)
# 【解读】坐站切换部分的辅助函数；只有相应配置引用它时才执行。
class SitStandCommandCfg(UniformVelocityCommandCfg):
    class_type: type = SitStandCommand
    # Probability that a resample commands SIT (vs STAND).
    sit_prob: float = 0.5
    # Seconds for the internal target blend to traverse STAND↔SIT in full.
    ramp_s: float = 2.0
    # Rest heights, used to initialise the blend from the spawn state.
    sit_z: float = 0.060
    stand_z: float = 0.115

    # 【解读】根据这份配置创建实际执行的对象。
    def build(self, env: ManagerBasedRlEnv) -> "SitStandCommand":
        return SitStandCommand(self, env)


# 【解读】坐站切换部分的辅助函数；只有相应配置引用它时才执行。
def _posture_blend(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Target blend ∈ [0, 1] (0 = STAND, 1 = SIT) for the posture rewards.

    Uses the SitStandCommand's slewed ``alpha`` (the moving setpoint) when the
    term exposes it; falls back to the raw binary flag otherwise.
    """
    term = env.command_manager.get_term(command_name)
    alpha = getattr(term, "alpha", None)
    if alpha is not None:
        return alpha
    return env.command_manager.get_command(command_name)[:, 0]


# 【解读】坐站切换部分的辅助函数；只有相应配置引用它时才执行。
def _posture_targets(
    env: ManagerBasedRlEnv,
    asset: Entity,
    command_name: str,
    sit_overrides: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(target blend, per-env joint target) for the commanded posture.

    STAND target = default_joint_pos (HOME); SIT target = HOME with the
    keyframe overrides applied; the SLEWED blend interpolates between them,
    so mid-ramp the rewarded pose folds in sync with the descending height.
    """
    blend = _posture_blend(env, command_name)
    stand_target = _servo_default_joint_pos(env, asset)
    sit_target = stand_target.clone()
    for idx, val in sit_overrides.items():
        sit_target[:, idx] = val
    target = stand_target + blend.unsqueeze(-1) * (sit_target - stand_target)
    return blend, target


# 【解读】坐站切换部分的辅助函数；只有相应配置引用它时才执行。
def _posture_height(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_z: float,
    stand_z: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(slewed target trunk z, actual trunk z) per env."""
    blend = _posture_blend(env, command_name)
    target_z = stand_z + blend * (sit_z - stand_z)
    asset = env.scene["robot"]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    return target_z, z
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 6721–6840 行（含新增中文注释）

````python


# 【解读】坐站切换部分的辅助函数；只有相应配置引用它时才执行。
def posture_pose_match(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_overrides: dict,
    joint_indices: list,
    std: float = 0.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Gaussian pose-match against the commanded posture's target pose."""
    asset = env.scene[asset_cfg.name]
    _, target = _posture_targets(env, asset, command_name, sit_overrides)
    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    target = target[:, joint_indices]
    return torch.exp(-((joint_pos - target) / std) ** 2).mean(dim=-1)


# 【解读】坐站切换部分的辅助函数；只有相应配置引用它时才执行。
def posture_pose_l1(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_overrides: dict,
    joint_indices: list,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """L1 companion to ``posture_pose_match`` (constant gradient to target)."""
    asset = env.scene[asset_cfg.name]
    _, target = _posture_targets(env, asset, command_name, sit_overrides)
    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    target = target[:, joint_indices]
    return -torch.abs(joint_pos - target).mean(dim=-1)


# 【解读】坐站切换部分的辅助函数；只有相应配置引用它时才执行。
def posture_height_gaussian(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_z: float,
    stand_z: float,
    std: float = 0.02,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Gaussian on trunk z against the commanded posture's target height."""
    del asset_cfg  # trunk z read via _posture_height
    target_z, z = _posture_height(env, command_name, sit_z, stand_z)
    return torch.exp(-((z - target_z) / std) ** 2)


# 【解读】坐站切换部分的辅助函数；只有相应配置引用它时才执行。
def posture_height_l1(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_z: float,
    stand_z: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """L1 companion to ``posture_height_gaussian`` — the transition driver.

    While the robot rests in the *wrong* posture this charges a constant
    per-step cost (~|Δz| = 55 mm), which is what makes "ignore the command"
    a net-negative strategy in both directions.
    """
    del asset_cfg
    target_z, z = _posture_height(env, command_name, sit_z, stand_z)
    return -torch.abs(z - target_z)


# 【解读】坐站切换部分的辅助函数；只有相应配置引用它时才执行。
def posture_composite(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_overrides: dict,
    joint_indices: list,
    sit_z: float,
    stand_z: float,
    height_std: float = 0.03,
    upright_std: float = 0.40,
    pose_std: float = 0.40,
    head_std: float | None = None,
    head_command_name: str = "head_pose",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Multiplicative goal score vs the commanded posture (height·upright·pose
    [·head]).

    The posture-conditioned version of ``standing_composite_score``: a
    deficiency in any factor collapses the whole term, so partial-sum
    compromises (plank, flop, lean) never pay. Both rest states demand an
    upright trunk, so the upright factor is posture-independent.

    ``head_std`` (optional): adds a fourth factor on the neck/head joints vs
    the ``head_pose`` command (same error convention as head_pose_tracking).
    Without it the goal state is head-blind: the trained policy rested with
    the head dangling to the floor — trunk upright, legs in pose, z on target
    all held while the head hung, costing only the light tracking term. With
    the factor, "arrived" REQUIRES the head at its commanded pose, so head
    assist stays free mid-transition (composite is ≈0 there anyway) but must
    be retracted to collect the goal reward.
    """
    asset = env.scene[asset_cfg.name]
    _, target = _posture_targets(env, asset, command_name, sit_overrides)
    target_z, z = _posture_height(env, command_name, sit_z, stand_z)

    height_score = torch.exp(-((z - target_z) / height_std) ** 2)

    quat = asset.data.root_link_quat_w
    tilt_sq = 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    upright_score = torch.exp(-tilt_sq / (upright_std * upright_std))

    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    pose_err_sq = ((joint_pos - target[:, joint_indices]) ** 2).mean(dim=-1)
    pose_score = torch.exp(-pose_err_sq / (pose_std * pose_std))

    score = height_score * upright_score * pose_score

    if head_std is not None:
        if not hasattr(env, "_head_pose_neck_ids"):
            ids, _ = asset.find_joints_by_actuator_names(_NECK_JOINT_PATTERNS)
            env._head_pose_neck_ids = torch.tensor(ids, device=env.device, dtype=torch.long)
        neck_ids = env._head_pose_neck_ids
        head_cmd = env.command_manager.get_command(head_command_name)
        actual = asset.data.joint_pos[:, neck_ids] - asset.data.default_joint_pos[:, neck_ids]
        head_err_sq = ((actual - head_cmd) ** 2).mean(dim=-1)
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 6841–6960 行（含新增中文注释）

````python
        score = score * torch.exp(-head_err_sq / (head_std * head_std))

    return score


# 【解读】坐站切换部分的辅助函数；只有相应配置引用它时才执行。
def posture_stillness(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_z: float,
    stand_z: float,
    band_full: float = 0.012,
    band_zero: float = 0.03,
    vel_std: float = 0.05,
    tilt_full_deg: float = 25.0,
    tilt_zero_deg: float = 60.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward trunk stillness while AT the commanded posture, upright.

    Generalizes ``seated_stillness`` to both rest states: exp(-(|v|/std)²)
    gated by a smoothstep on |z − commanded z| (full inside ``band_full``,
    zero beyond ``band_zero`` → inactive during transitions) and by trunk
    tilt (a tilted rest — back/face/side — earns nothing). Additionally gated
    on the target ramp being COMPLETE (|flag − alpha| small), so stillness
    never pays mid-transition. Makes "rest quietly, upright, at the commanded
    height" the peak of the stack.
    """
    asset = env.scene[asset_cfg.name]
    target_z, z = _posture_height(env, command_name, sit_z, stand_z)
    v = torch.nan_to_num(asset.data.root_link_lin_vel_w, nan=0.0).norm(dim=-1)

    flag = env.command_manager.get_command(command_name)[:, 0]
    blend = _posture_blend(env, command_name)
    ramp_done = ((flag - blend).abs() < 0.02).float()

    err = torch.abs(z - target_z)
    t = torch.clamp((band_zero - err) / max(band_zero - band_full, 1e-6), 0.0, 1.0)
    z_gate = t * t * (3.0 - 2.0 * t)

    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    cos_full = math.cos(math.radians(tilt_full_deg))
    cos_zero = math.cos(math.radians(tilt_zero_deg))
    u = torch.clamp((cos_tilt - cos_zero) / max(cos_full - cos_zero, 1e-6), 0.0, 1.0)
    tilt_gate = u * u * (3.0 - 2.0 * u)

    return torch.exp(-((v / vel_std) ** 2)) * z_gate * tilt_gate * ramp_done


# 【解读】坐站切换部分的辅助函数；只有相应配置引用它时才执行。
def posture_rise_bootstrap(
    env: ManagerBasedRlEnv,
    command_name: str,
    max_height: float,
    max_vz: float | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Upward-vz reward, active only when STAND is commanded and z < max_height.

    The standup-env lesson: destination-only rewards have zero gradient at
    zero motion, so "stay seated and eat the L1" is a local optimum — paying
    for the rise *motion* itself makes any attempt immediately positive.
    Gated off above ``max_height`` (set just ABOVE the stand target so the
    final cm still pays; gating at exactly STAND_Z parks the policy short).
    Zero whenever SIT is commanded, so it can never fight the descent.
    ``max_vz`` caps the rewarded speed (any rise ≥ the cap earns the same, so
    an explosive launch can't out-earn a gentle one).
    """
    asset = env.scene[asset_cfg.name]
    sit = env.command_manager.get_command(command_name)[:, 0]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    return torch.clamp(vz, min=0.0, max=max_vz) * (z < max_height).float() * (1.0 - sit)


# 【解读】坐站切换部分的辅助函数；只有相应配置引用它时才执行。
def trunk_upward_velocity_penalty(
    env: ManagerBasedRlEnv,
    max_up_vel: float = 0.08,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalty on upward trunk velocity beyond ``max_up_vel``.

    Mirror of ``trunk_downward_velocity_penalty`` for the rise: charges every
    step of a too-fast (violent) stand-up, so the explosive rise can't be
    amortised against arriving-standing reward. Zero at rest, for any rise
    slower than the cap, and for all downward motion. Introduce via
    curriculum AFTER the rise is discovered (attempt-tax lesson).
    """
    asset = env.scene[asset_cfg.name]
    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    return -torch.clamp(vz - max_up_vel, min=0.0)
# ==============================================================================
# Roulade (forward roll) task — episodic dynamic maneuver
# ==============================================================================
#
# Third attempt at the roulade. What the first two taught us:
#   • origin/roulade (phase-clock + time-windowed reward stages): plateaued
#     face-down at ~90° — time windows are keyframes-in-time, campable local
#     optima (the sit/standup lesson exactly). Also integrated -ω_y as forward
#     progress, which by this codebase's own convention (face-down = +90° pitch
#     = rotation about +y, see set_random_ground_state) is the WRONG SIGN — the
#     progress reward paid for backward rotation.
#   • origin/roulade later commits (keyframe imitation): same waypoint-camping
#     family, dropped per feedback-episodic-pose-landing.
#
# This design uses the proven episodic recipe instead:
#   • ONE dense progress signal: paid INCREMENTS of the max-so-far cumulative
#     forward rotation (potential-based — a camping policy earns zero/step, a
#     full roll earns exactly 2π worth no matter the path or speed).
#   • Landing rewards (composite product, upright, height, rise velocity) are
#     gated on ROLL COMPLETION (max rotation ≥ threshold) — state-based gates,
#     not clock-based. "Do nothing" earns nothing; standing at spawn earns
#     nothing; only rolling opens the standing-attractor annuity.
#   • Reverse curriculum via mid-roll spawns (the face-up partial-roll trick
#     that fixed back-recovery): a slice of episodes starts pitched 50°–185°
#     into the roll, tucked, optionally with forward angular momentum, and the
#     rotation accumulator is initialized to the spawn angle so the progress
#     accounting stays consistent.
#
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 6961–7080 行（含新增中文注释）

````python
# RUN-1 LESSON (2026-08): with unsupported rotation counting and uncapped
# paid rate, the optimal policy is a violent ballistic whip ("breakdance") —
# same 2π, finishes sooner, more discounted annuity. Doesn't transfer. Fixes:
#   • SUPPORT GATE: the accumulator only integrates while some robot geom
#     touches the terrain (robot_ground_contact sensor) — a real roulade never
#     leaves the ground; airborne rotation now earns nothing and cannot open
#     the completion gate.
#   • HEAD LATCH: the landing annuity additionally requires head-ground
#     contact to have occurred while accum was in the first-quadrant window —
#     "went over the head" is a requirement, not a 0.5-weight suggestion.
#   • PAID-RATE CAP: progress increments are capped at max_paid_rate; rotation
#     faster than the cap FORFEITS the excess (not deferred), so speed no
#     longer pays. An explicit overspeed penalty backs this up.
#
# Per-env state on the env object (created lazily, reset by
# reset_roulade_state):
#   env._roulade_accum      — supported-only integral of forward pitch rate (rad)
#   env._roulade_max        — max(accum) so far this episode (progress frontier)
#   env._roulade_paid       — frontier already paid out by roulade_progress
#   env._roulade_head_latch — True once the head touched ground mid-first-quadrant

# Forward-roll sign: face-down is +90° pitch = rotation about body +y
# (set_random_ground_state convention), so forward roll = POSITIVE body-frame
# ω_y. Verified empirically (see claude_experiments smoke test): a positive
# qvel about +y pitches the robot nose-down/forward and drives accum upward.
_ROULADE_FWD_SIGN = 1.0

# Sensor names read by the accumulator update (must match the env cfg).
_ROULADE_SUPPORT_SENSOR = "robot_ground_contact"
_ROULADE_HEAD_SENSOR = "head_ground_contact"

# Head-latch window: head-ground contact while accum is inside this window
# marks the episode as a genuine over-the-head roll. In a real roulade the
# head plants at ~60–120° of body rotation; the window is generous around it.
_HEAD_LATCH_LO = math.radians(20.0)
_HEAD_LATCH_HI = math.radians(170.0)

# Head-top axis in jaw_soft's LOCAL frame (measured empirically 2026-08-13:
# world-up expressed in jaw_soft's frame with the robot settled at HOME).
# The latch requires this axis to point DOWN at contact — "the flat top of
# the head on the floor", not the face or the side of the shell (run-5 fix:
# the run-4 policy rolled over the shoulder, which still touched jaw_soft).
_HEAD_TOP_AXIS = (0.882, 0.0, 0.471)
# dot(top_axis_world, -z) threshold. Measured landmarks (trunk pitched 110°):
# passive face-plant (neck at HOME) reads +0.6, full chin-tuck (neck_pitch −1,
# head_pitch +1) reads −0.99 — 0.3 accepts partial tucks while staying far
# from any face/side contact.
_HEAD_TOP_DOWN_MIN = 0.3

# Sagittal flatness gate on the accumulator (run-5): in a clean forward roll
# the body's LATERAL axis stays horizontal the whole way — its world-z
# component is 2(q_y·q_z + q_w·q_x) ≈ 0 for ANY amount of pure pitch, and
# grows toward ±1 as the roll goes over the shoulder instead. Full rotation
# credit while the lateral axis is within ~30° of horizontal, zero beyond
# ~60°: a side roll does not count as rotation, earns no progress, and never
# opens the landing gate.
_FLAT_FULL = 0.5    # |lateral_axis_z| = sin(30°): full credit below
_FLAT_ZERO = 0.866  # sin(60°): zero credit above


# 【解读】前翻滚部分的辅助函数；只有相应配置引用它时才执行。
def _lateral_axis_z(quat: torch.Tensor) -> torch.Tensor:
    """World-z component of the body's lateral (y) axis. 0 = flat/sagittal."""
    return 2.0 * (quat[:, 2] * quat[:, 3] + quat[:, 0] * quat[:, 1])


# 【解读】前翻滚部分的辅助函数；只有相应配置引用它时才执行。
def _head_top_down(env: ManagerBasedRlEnv, asset: Entity) -> torch.Tensor:
    """True where the head-top axis points at the floor (dot with -z > min)."""
    if not hasattr(env, "_roulade_head_body_id"):
        ids, _ = asset.find_bodies("jaw_soft")
        env._roulade_head_body_id = ids[0]
    q = asset.data.body_link_quat_w[:, env._roulade_head_body_id]
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    a, b, c = getattr(env, "_roulade_head_top_axis", _HEAD_TOP_AXIS)
    # z-component of R(q) @ axis_local
    axis_world_z = (
        2.0 * (x * z - w * y) * a + 2.0 * (y * z + w * x) * b + (1.0 - 2.0 * (x * x + y * y)) * c
    )
    return axis_world_z < -_HEAD_TOP_DOWN_MIN


# 【解读】前翻滚部分的辅助函数；只有相应配置引用它时才执行。
def _sensor_any_contact(env: ManagerBasedRlEnv, name: str) -> torch.Tensor | None:
    if name not in env.scene.sensors:
        return None
    found = env.scene.sensors[name].data.found
    return (found.view(found.shape[0], -1) > 0).any(dim=-1)


# 【解读】前翻滚部分的辅助函数；只有相应配置引用它时才执行。
def _roulade_state(env: ManagerBasedRlEnv) -> tuple:
    if not hasattr(env, "_roulade_accum"):
        z = torch.zeros(env.num_envs, device=env.device)
        env._roulade_accum = z.clone()
        env._roulade_max = z.clone()
        env._roulade_paid = z.clone()
        env._roulade_head_latch = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env._roulade_last_update_step = -1
    return env._roulade_accum, env._roulade_max, env._roulade_paid


# 【解读】前翻滚部分的辅助函数；只有相应配置引用它时才执行。
def _update_roulade_accum(env: ManagerBasedRlEnv, asset: Entity) -> None:
    """Integrate forward pitch rate into the per-env rotation accumulator.

    Step-guarded so that multiple reward terms reading the accumulator in the
    same control step don't double-integrate. The frontier (max) only moves
    forward; backward rocking (wind-up) neither pays nor un-pays.

    SUPPORT GATE (run-1 fix): rotation is integrated only while the robot
    touches the terrain — a roulade is a supported motion; ballistic flips
    accumulate nothing, so they neither get paid nor open the completion gate.

    Also latches env._roulade_head_latch when the head touches the ground
    while accum is inside the first-quadrant window — the landing annuity
    requires this, making "over the head" a hard requirement of the task.
    """
    _roulade_state(env)
    step = int(env.common_step_counter)
    if step != env._roulade_last_update_step:
        omega_fwd = _ROULADE_FWD_SIGN * asset.data.root_link_ang_vel_b[:, 1]
        delta = torch.nan_to_num(omega_fwd, nan=0.0) * env.step_dt
        supported = _sensor_any_contact(env, _ROULADE_SUPPORT_SENSOR)
        if supported is not None:
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 7081–7200 行（含新增中文注释）

````python
            delta = delta * supported.float()
        # Sagittal flatness gate (run-5): side/shoulder rolls don't count.
        y_z = torch.nan_to_num(_lateral_axis_z(asset.data.root_link_quat_w), nan=1.0).abs()
        t = torch.clamp((_FLAT_ZERO - y_z) / (_FLAT_ZERO - _FLAT_FULL), 0.0, 1.0)
        delta = delta * (t * t * (3.0 - 2.0 * t))
        env._roulade_accum = env._roulade_accum + delta
        env._roulade_max = torch.maximum(env._roulade_max, env._roulade_accum)

        head_contact = _sensor_any_contact(env, _ROULADE_HEAD_SENSOR)
        if head_contact is not None:
            in_window = (env._roulade_accum > _HEAD_LATCH_LO) & (
                env._roulade_accum < _HEAD_LATCH_HI
            )
            # Run-5: contact must be with the FLAT TOP of the head (top axis
            # pointing at the floor) — face/side shell contacts don't latch.
            env._roulade_head_latch = env._roulade_head_latch | (
                head_contact & in_window & _head_top_down(env, asset)
            )
        env._roulade_last_update_step = step


# 【解读】前翻滚部分的辅助函数；只有相应配置引用它时才执行。
def _roulade_completion_gate(
    env: ManagerBasedRlEnv,
    gate_lo: float,
    gate_hi: float,
    require_head: bool = False,
) -> torch.Tensor:
    """Smoothstep on the progress frontier: 0 below gate_lo rad, 1 above gate_hi.

    State-based replacement for the old phase-clock landing window — it can
    only be opened by actually rotating (while SUPPORTED — the accumulator is
    contact-gated), so neither pre-roll standing nor a ballistic flip collects.
    With require_head=True the gate additionally requires the head latch —
    the episode must have rolled over the head to unlock the landing annuity.
    """
    _, max_accum, _ = _roulade_state(env)
    t = torch.clamp((max_accum - gate_lo) / max(gate_hi - gate_lo, 1e-6), 0.0, 1.0)
    gate = t * t * (3.0 - 2.0 * t)
    if require_head:
        gate = gate * env._roulade_head_latch.float()
    return gate


# 【解读】前翻滚部分的辅助函数；只有相应配置引用它时才执行。
def reset_roulade_state(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    standing_prob: float = 0.5,
    midroll_prob: float = 0.5,
    standing_z_min: float = 0.11,
    standing_z_max: float = 0.12,
    standing_tilt_max: float = 0.0,
    forward_vel_range: tuple = (0.0, 0.0),
    midroll_pitch_min: float = math.radians(50.0),
    midroll_pitch_max: float = math.radians(185.0),
    midroll_z_min: float = 0.05,
    midroll_z_max: float = 0.10,
    midroll_omega_range: tuple = (0.0, 0.0),
    tuck_overrides: Optional[dict] = None,
    tuck_factor_range: tuple = (0.3, 1.0),
    joint_noise_std: float = 0.0,
    head_top_axis: tuple[float, float, float] = _HEAD_TOP_AXIS,
):
    """Reset to a standing start or a mid-roll state (reverse curriculum).

    Standing bucket: upright (±standing_tilt_max pitch/roll noise), random yaw,
    HOME joints (left from reset_robot_joints), z in [standing_z_min, _max].
    ``forward_vel_range`` is the élan hook: a per-env forward base velocity
    (body x, mapped to world through the spawn yaw) sampled uniformly — 0 for
    a standstill roll, widen it later to train rolls out of a walk.

    Mid-roll bucket: pitched ``midroll_pitch_min..max`` into the roll (90° =
    on the head, 180° = on the back), random yaw, legs lerped HOME→tuck by a
    per-env factor in ``tuck_factor_range``, z in [midroll_z_min, _max],
    optional forward angular momentum from ``midroll_omega_range``. The
    rotation accumulator is initialized to the spawn pitch so progress
    accounting (and the completion gates) stay consistent: a 170° spawn only
    gets paid for the remaining ~190°.
    """
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.long)
    num = len(env_ids)
    asset: Entity = env.scene[asset_cfg.name]
    # Per-environment axis: robot variants must not mutate the shared default.
    env._roulade_head_top_axis = head_top_axis
    accum, max_accum, paid = _roulade_state(env)

    total = standing_prob + midroll_prob
    is_mid = torch.rand(num, device=env.device) < (midroll_prob / max(total, 1e-6))

    yaw = torch.rand(num, device=env.device) * 2 * np.pi - np.pi
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)

    # Pitch per bucket: small noise for standing, mid-roll angle otherwise.
    pitch = (torch.rand(num, device=env.device) * 2 - 1) * standing_tilt_max
    mid_pitch = (
        torch.rand(num, device=env.device) * (midroll_pitch_max - midroll_pitch_min)
        + midroll_pitch_min
    )
    pitch = torch.where(is_mid, mid_pitch, pitch)
    roll = (torch.rand(num, device=env.device) * 2 - 1) * max(standing_tilt_max, math.radians(5.0))

    cp = torch.cos(pitch * 0.5); sp = torch.sin(pitch * 0.5)
    cr = torch.cos(roll * 0.5); sr = torch.sin(roll * 0.5)
    # ZYX intrinsic Euler → quaternion (yaw * pitch * roll), as in
    # set_random_ground_state.
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    quat = torch.stack([qw, qx, qy, qz], dim=1)

    z_stand = torch.rand(num, device=env.device) * (standing_z_max - standing_z_min) + standing_z_min
    z_mid = torch.rand(num, device=env.device) * (midroll_z_max - midroll_z_min) + midroll_z_min
    new_z = torch.where(is_mid, z_mid, z_stand)

    env.sim.data.qpos[env_ids, 2] = new_z
    env.sim.data.qpos[env_ids, 3:7] = quat
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 7201–7320 行（含新增中文注释）

````python
    env.sim.data.qvel[env_ids, :6] = 0.0

    servo_ids = _servo_joint_ids(env, asset)

    # Mid-roll joints: lerp HOME → tuck on the overridden joints, noise on all
    # servo joints (passive_* backlash hinges must stay at 0).
    mid_env_ids = env_ids[is_mid]
    if len(mid_env_ids) > 0 and tuck_overrides:
        u = (
            torch.rand(len(mid_env_ids), device=env.device)
            * (tuck_factor_range[1] - tuck_factor_range[0])
            + tuck_factor_range[0]
        )
        for jnt_idx, angle in tuck_overrides.items():
            col = 7 + servo_ids[jnt_idx]
            home = env.sim.data.qpos[mid_env_ids, col]
            env.sim.data.qpos[mid_env_ids, col] = home + u * (angle - home)
    if len(mid_env_ids) > 0 and joint_noise_std > 0.0:
        cols = torch.tensor([7 + j for j in servo_ids], device=env.device, dtype=torch.long)
        noise = torch.randn(len(mid_env_ids), len(cols), device=env.device) * joint_noise_std
        env.sim.data.qpos[mid_env_ids.unsqueeze(1), cols.unsqueeze(0)] += noise

    # Mid-roll forward angular momentum: rotation about body +y. MuJoCo free
    # joint qvel[3:6] is the angular velocity in the BODY frame, so [0, ω, 0]
    # is the forward-roll axis regardless of spawn yaw (verified in the smoke
    # test — a yawed spawn still rolls straight ahead in its own frame).
    if len(mid_env_ids) > 0 and midroll_omega_range[1] > 0.0:
        omega = (
            torch.rand(len(mid_env_ids), device=env.device)
            * (midroll_omega_range[1] - midroll_omega_range[0])
            + midroll_omega_range[0]
        )
        env.sim.data.qvel[mid_env_ids, 4] = _ROULADE_FWD_SIGN * omega

    # Élan hook: forward base velocity for STANDING spawns, body x → world xy
    # through the spawn yaw. (0, 0) = standstill start, disabled.
    stand_env_ids = env_ids[~is_mid]
    if len(stand_env_ids) > 0 and forward_vel_range[1] > 0.0:
        vx = (
            torch.rand(len(stand_env_ids), device=env.device)
            * (forward_vel_range[1] - forward_vel_range[0])
            + forward_vel_range[0]
        )
        yaw_s = yaw[~is_mid]
        env.sim.data.qvel[stand_env_ids, 0] = vx * torch.cos(yaw_s)
        env.sim.data.qvel[stand_env_ids, 1] = vx * torch.sin(yaw_s)

    # Progress accounting: standing starts at 0, mid-roll at the spawn pitch.
    spawn_angle = torch.where(is_mid, mid_pitch, torch.zeros_like(mid_pitch))
    accum[env_ids] = spawn_angle
    max_accum[env_ids] = spawn_angle
    paid[env_ids] = spawn_angle
    # Head latch: mid-roll spawns are considered already past the head phase
    # (the reverse curriculum teaches roll COMPLETION; requiring a latch they
    # never had the chance to earn would keep their landing gate shut forever).
    # Standing spawns must earn it by actually rolling over the head.
    env._roulade_head_latch[env_ids] = is_mid


# 【解读】前翻滚部分的辅助函数；只有相应配置引用它时才执行。
def roulade_progress(
    env: ManagerBasedRlEnv,
    target_angle: float = 2 * math.pi,
    max_paid_rate: float = 3.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Pay increments of the progress frontier, up to one full roll.

    reward = Δ(min(max_accum, target)) / (step_dt · target), CAPPED at
    max_paid_rate rad/s of paid rotation. Nothing to farm by camping
    face-down (0/step), rocking below the frontier (0/step), or spinning past
    2π (clamped). The accumulator is support-gated, so airborne rotation pays
    nothing either.

    max_paid_rate (run-1 fix): rotation faster than the cap FORFEITS the
    excess — the paid pointer still jumps to the frontier, it just pays the
    capped amount. A violent whip therefore collects LESS total progress
    reward than a controlled ≤cap roll, instead of the same total sooner.
    """
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    _, max_accum, paid = _roulade_state(env)
    new_paid = torch.clamp(max_accum, max=target_angle)
    delta = torch.clamp(new_paid - torch.clamp(paid, max=target_angle), min=0.0)
    delta = torch.clamp(delta, max=max_paid_rate * env.step_dt)
    env._roulade_paid = torch.maximum(paid, new_paid)
    return delta / (env.step_dt * target_angle)


# 【解读】前翻滚部分的辅助函数；只有相应配置引用它时才执行。
def roulade_head_pivot(
    env: ManagerBasedRlEnv,
    sensor_name: str = "head_ground_contact",
    angle_lo: float = math.radians(30.0),
    angle_hi: float = math.radians(240.0),
    rate_norm: float = 2.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward head-ground contact while rotating forward mid-roll.

    contact × window(accum ∈ [angle_lo, angle_hi]) × clamp(ω_fwd/rate_norm, 0, 1)
    × (0.3 + 0.7·top_down).
    The rate factor is the anti-camping guard: a face-planted robot resting its
    head on the floor has ω_fwd ≈ 0 and earns nothing — the term only pays for
    pivoting OVER the head. The top_down factor (run-5) aligns this dense
    shaping with the latch: any head contact mid-roll pays 30%, contact on the
    FLAT TOP (chin tucked) pays full — the gradient that teaches the tuck.
    """
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    accum, _, _ = _roulade_state(env)

    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    found = env.scene.sensors[sensor_name].data.found
    contact = (found.view(found.shape[0], -1) > 0).any(dim=-1).float()

    in_window = ((accum > angle_lo) & (accum < angle_hi)).float()
    omega_fwd = _ROULADE_FWD_SIGN * asset.data.root_link_ang_vel_b[:, 1]
    rate = torch.clamp(torch.nan_to_num(omega_fwd, nan=0.0) / rate_norm, 0.0, 1.0)
    top = 0.3 + 0.7 * _head_top_down(env, asset).float()
    return contact * in_window * rate * top
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 7321–7440 行（含新增中文注释）

````python


# 【解读】前翻滚部分的辅助函数；只有相应配置引用它时才执行。
def roulade_landing_composite(
    env: ManagerBasedRlEnv,
    target_height: float,
    height_std: float,
    upright_std: float,
    pose_std: float,
    joint_indices: list,
    gate_lo: float = math.radians(260.0),
    gate_hi: float = math.radians(330.0),
    target_overrides: Optional[dict] = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """standing_composite_score × completion gate.

    The big annuity: once the roll is (nearly) complete, every step spent
    standing at HOME pose pays — finishing on the feet and staying there
    dominates every partial outcome. Zero before gate_lo of rotation, so the
    standing spawn cannot farm it by doing nothing.
    """
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    score = standing_composite_score(
        env,
        target_height=target_height,
        height_std=height_std,
        upright_std=upright_std,
        pose_std=pose_std,
        joint_indices=joint_indices,
        target_overrides=target_overrides,
        asset_cfg=asset_cfg,
    )
    return score * _roulade_completion_gate(env, gate_lo, gate_hi, require_head=True)


# 【解读】前翻滚部分的辅助函数；只有相应配置引用它时才执行。
def roulade_upright_after_roll(
    env: ManagerBasedRlEnv,
    gate_lo: float = math.radians(260.0),
    gate_hi: float = math.radians(330.0),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Linear cos(tilt) × completion gate — bootstrap pull toward vertical.

    Gradient from ANY orientation (the composite is near-zero far from the
    goal), but only after the roll: before gate_lo it is exactly zero, so it
    cannot oppose the flip the way the old always-on upright term did.
    """
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    quat = asset.data.root_link_quat_w
    upright = 1.0 - 2.0 * (quat[:, 1].pow(2) + quat[:, 2].pow(2))
    return torch.clamp(upright, min=0.0) * _roulade_completion_gate(
        env, gate_lo, gate_hi, require_head=True
    )


# 【解读】前翻滚部分的辅助函数；只有相应配置引用它时才执行。
def roulade_height_after_roll(
    env: ManagerBasedRlEnv,
    target_height: float,
    std: float = 0.04,
    gate_lo: float = math.radians(260.0),
    gate_hi: float = math.radians(330.0),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Broad height Gaussian × completion gate — pull up to standing height."""
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    g = torch.exp(-((z - target_height) / std) ** 2)
    return g * _roulade_completion_gate(env, gate_lo, gate_hi, require_head=True)


# 【解读】前翻滚部分的辅助函数；只有相应配置引用它时才执行。
def roulade_landing_sharp(
    env: ManagerBasedRlEnv,
    target_height: float,
    height_std: float = 0.015,
    upright_std: float = 0.3,
    gate_lo: float = math.radians(260.0),
    gate_hi: float = math.radians(330.0),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Tight-std upright × height Gaussians × completion gate — the last mile.

    Run-4 fix for the 27°-lean / 1-cm-crouch end basin: the broad landing
    composite (upright_std 0.40) scores ~0.5 at that pose, so the policy
    parks there. This is standup's two-layer lesson — the broad layers reach,
    the sharp layers finish. At 27° tilt this term scores ~0.1 (real
    gradient); at vertical it pays ~1.
    """
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    quat = asset.data.root_link_quat_w
    tilt_sq = 2.0 * (quat[:, 1].pow(2) + quat[:, 2].pow(2))
    upright_g = torch.exp(-tilt_sq / (upright_std * upright_std))
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    height_g = torch.exp(-((z - target_height) / height_std) ** 2)
    gate = _roulade_completion_gate(env, gate_lo, gate_hi, require_head=True)
    return upright_g * height_g * gate


# 【解读】前翻滚部分的辅助函数；只有相应配置引用它时才执行。
def roulade_stand_tax(
    env: ManagerBasedRlEnv,
    target_height: float,
    gate_lo: float = math.radians(260.0),
    gate_hi: float = math.radians(330.0),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """SELF-NEGATING height L1 below target, active only after roll completion.

    Returns −max(0, target − z) × completion_gate — use a POSITIVE weight
    (penalty sign convention). The run-3 fix for post-roll crumple-camping:
    the gated landing rewards made standing better than lying in a heap, but
    the heap itself was FREE — with only positive gated terms, "stay crumpled"
    collects ≈0/step, a comfortable basin (the standup static-sit lesson:
    the basin must be net NEGATIVE to force the rise). The gate keeps the
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 7441–7560 行（含新增中文注释）

````python
    roll itself untaxed, and requires the head latch so a no-roll episode
    can't be punished into weird avoidance behaviors.
    """
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    shortfall = torch.clamp(target_height - z, min=0.0)
    return -shortfall * _roulade_completion_gate(env, gate_lo, gate_hi, require_head=True)


# 【解读】前翻滚部分的辅助函数；只有相应配置引用它时才执行。
def roulade_rise_velocity(
    env: ManagerBasedRlEnv,
    max_height: float = 0.125,
    gate_lo: float = math.radians(180.0),
    gate_hi: float = math.radians(260.0),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """com_upward_velocity × late-roll gate — bootstrap the exit rise.

    The second half of a roulade (supine → sitting-up → standing) is the
    face-up recovery problem, and the standup env proved end-state rewards
    alone have zero gradient at zero motion there: pay for rising vz directly.
    Gated to open from ~180° (on the back) so pre-roll bobbing earns nothing,
    and gated off above max_height so it can't be farmed by hopping.
    """
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    reward = torch.clamp(vz, min=0.0) * (z < max_height).float()
    return reward * _roulade_completion_gate(env, gate_lo, gate_hi, require_head=True)


# 【解读】前翻滚部分的辅助函数；只有相应配置引用它时才执行。
def roulade_overspeed_penalty(
    env: ManagerBasedRlEnv,
    omega_max: float = 4.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """max(0, |ω_y| − omega_max)² — quadratic tax on whip-speed rotation.

    Positive quantity; use a negative weight. Complements the paid-rate cap
    in roulade_progress: the cap removes the INCENTIVE to rotate faster than
    ~3 rad/s, this adds an explicit COST above omega_max, so "violent" is
    strictly worse than "controlled" rather than merely not-better. A
    controlled full roll (~2–3 rad/s average) never touches it.
    """
    asset: Entity = env.scene[asset_cfg.name]
    omega_y = torch.nan_to_num(asset.data.root_link_ang_vel_b[:, 1], nan=0.0)
    excess = torch.clamp(omega_y.abs() - omega_max, min=0.0)
    return excess.pow(2)


# 【解读】前翻滚部分的辅助函数；只有相应配置引用它时才执行。
def roulade_flatness_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """(lateral-axis world-z)² — dense gradient toward a sagittal roll.

    Positive quantity; use a negative weight. Zero when standing, zero
    through an arbitrarily deep CLEAN forward roll (pure pitch keeps the
    lateral axis horizontal), up to 1 when tipped fully onto a shoulder.
    The accumulator's flatness gate makes side rolls unprofitable; this term
    adds the per-step gradient that steers back toward the plane.
    """
    asset: Entity = env.scene[asset_cfg.name]
    return torch.nan_to_num(_lateral_axis_z(asset.data.root_link_quat_w), nan=0.0).pow(2)


# 【解读】前翻滚部分的辅助函数；只有相应配置引用它时才执行。
def roulade_sagittal_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Rotation out of the sagittal plane: body-frame ω_x² + ω_z² (positive;
    use a negative weight). ω_y is the roll axis and stays free."""
    asset: Entity = env.scene[asset_cfg.name]
    omega_b = asset.data.root_link_ang_vel_b
    return torch.nan_to_num(omega_b[:, 0].pow(2) + omega_b[:, 2].pow(2), nan=0.0)


# 【解读】前翻滚部分的辅助函数；只有相应配置引用它时才执行。
def roulade_lateral_velocity_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Body-frame lateral (y) linear velocity² — keeps the roll straight."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.nan_to_num(asset.data.root_link_lin_vel_b[:, 1].pow(2), nan=0.0)


# 【解读】开局状态与扰动部分的辅助函数；只有相应配置引用它时才执行。
def reset_root_to_ground(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    clearance: float = 0.0005,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Ground the final joint/orientation reset using collision support points.

    Convex-hull vertices preserve the exact minimum of mesh support while
    keeping reset work small. Only kinematics is evaluated at the temporary
    reset height; no contact solve is run with deeply penetrating geometry.
    """
    if env_ids is None or len(env_ids) == 0:
        return
    import mujoco_warp as mjwarp
    import warp as wp
    from scipy.spatial import ConvexHull, QhullError

    asset = env.scene[asset_cfg.name]
    cache = env.__dict__.setdefault("_ground_support_cache", {})
    if id(asset) not in cache:
        model = env.sim.mj_model
        geometry = []
        for g in asset.data.indexing.geom_ids.tolist():
            if not (model.geom_contype[g] or model.geom_conaffinity[g]):
                continue
            kind = int(model.geom_type[g])
            points = None
````

src/mjlab_microduck/tasks/mdp.py｜原文件第 7561–7600 行（含新增中文注释）

````python
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[g]
                start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                vertices = model.mesh_vert[start:start + count].copy()
                if count > 128:
                    try:
                        vertices = vertices[ConvexHull(vertices).vertices]
                    except QhullError:
                        pass
                points = torch.tensor(vertices, dtype=torch.float32, device=env.device)
            geometry.append((g, kind, points,
                             torch.tensor(model.geom_size[g], device=env.device, dtype=torch.float32)))
        if not geometry:
            raise ValueError("Grounded reset requires collision geometry")
        cache[id(asset)] = geometry

    with wp.ScopedDevice(env.sim.wp_device):
        mjwarp.kinematics(env.sim.wp_model, env.sim.wp_data)
    bottom = torch.full((len(env_ids),), torch.inf, device=env.device)
    for g, kind, points, size in cache[id(asset)]:
        row = env.sim.data.geom_xmat[env_ids, g].reshape(-1, 3, 3)[:, 2, :]
        z = env.sim.data.geom_xpos[env_ids, g, 2]
        if points is not None:
            z = z + (row @ points.T).amin(dim=-1)
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            z = z - size[0]
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            z = z - (row.abs() * size).sum(dim=-1)
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            z = z - size[0] - row[:, 2].abs() * size[1]
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            z = z - size[0] * row[:, :2].norm(dim=-1) - size[1] * row[:, 2].abs()
        elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            z = z - (row * size).norm(dim=-1)
        else:
            raise ValueError(f"Unsupported robot collision geometry type: {kind}")
        bottom = torch.minimum(bottom, z)
    root_z = int(asset.data.indexing.free_joint_q_adr[2])
    ground_z = env.scene.terrain.env_origins[env_ids, 2]
    env.sim.data.qpos[env_ids, root_z] += ground_z + clearance - bottom
````


#### 13.1.9 train.py：训练启动：创建环境和训练器

读取任务配置、选设备、建环境、套 wrapper、创建 runner，最后调用 learn。

路径：mjlab/scripts/train.py；原文件 258 行；原源码 SHA-256：4d6f27a4b0c6ea9303d85e015462a2849110d21d8eea7bdfc984ccb5086ca021。

先看这里：

1. run_train 做一次真正的训练启动；launch_training 负责日志目录和进程启动，main 负责命令行。

2. wrapper 把环境接口整理成 RSL-RL 接口；runner 才组织采样和网络更新。

3. 文件中的运动跟踪素材、录像、多 GPU 等是通用能力，不代表本课都启用了。

mjlab/scripts/train.py｜原文件第 1–120 行（含新增中文注释）

````python
"""Script to train RL agent with RSL-RL."""

import logging
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, cast

import tyro

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlBaseRunnerCfg, RslRlVecEnvWrapper
from mjlab.scripts._cli import maybe_print_top_level_help
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.gpu import select_gpus
from mjlab.utils.os import dump_yaml, get_checkpoint_path, get_wandb_checkpoint_path
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wandb import add_wandb_tags
from mjlab.utils.wrappers import VideoRecorder


@dataclass(frozen=True)
# 【解读】保存命令行可以覆盖的环境和训练参数。
class TrainConfig:
  env: ManagerBasedRlEnvCfg
  agent: RslRlBaseRunnerCfg
  registry_name: str | None = None
  video: bool = False
  video_length: int = 200
  video_interval: int = 2000
  enable_nan_guard: bool = False
  torchrunx_log_dir: str | None = None
  wandb_run_path: str | None = None
  wandb_checkpoint_name: str | None = None
  """Optional checkpoint name within the W&B run to load (e.g. 'model_4000.pt')."""
  gpu_ids: list[int] | Literal["all"] | None = field(default_factory=lambda: [0])

  @staticmethod
  # 【解读】按任务名字读取默认环境和 PPO 配置。
  def from_task(task_id: str) -> "TrainConfig":
    env_cfg = load_env_cfg(task_id)
    agent_cfg = load_rl_cfg(task_id)
    return TrainConfig(env=env_cfg, agent=agent_cfg)


# 【解读】设置设备和种子，建环境及 wrapper，创建 runner 并调用 learn。
def run_train(task_id: str, cfg: TrainConfig, log_dir: Path) -> None:
  cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
  if cuda_visible == "":
    device = "cpu"
    seed = cfg.agent.seed
    rank = 0
  else:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    # Set EGL device to match the CUDA device.
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(local_rank)
    device = f"cuda:{local_rank}"
    # Set seed to have diversity in different processes.
    seed = cfg.agent.seed + local_rank

  configure_torch_backends()

  cfg.agent.seed = seed
  cfg.env.seed = seed

  print(f"[INFO] Training with: device={device}, seed={seed}, rank={rank}")

  registry_name: str | None = None

  # Check if this is a tracking task by checking for motion command.
  is_tracking_task = "motion" in cfg.env.commands and isinstance(
    cfg.env.commands["motion"], MotionCommandCfg
  )

  if is_tracking_task:
    motion_cmd = cfg.env.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)

    # Check if motion_file is already set (e.g., via CLI --env.commands.motion.motion-file).
    if motion_cmd.motion_file and Path(motion_cmd.motion_file).exists():
      print(f"[INFO] Using local motion file: {motion_cmd.motion_file}")
    elif cfg.registry_name:
      # Download from WandB registry.
      registry_name = cast(str, cfg.registry_name)
      if ":" not in registry_name:
        registry_name = registry_name + ":latest"
      import wandb

      api = wandb.Api()
      artifact = api.artifact(registry_name)
      motion_cmd.motion_file = str(Path(artifact.download()) / "motion.npz")
    else:
      raise ValueError(
        "For tracking tasks, provide either:\n"
        "  --registry-name your-org/motions/motion-name (download from WandB)\n"
        "  --env.commands.motion.motion-file /path/to/motion.npz (local file)"
      )

  # Enable NaN guard if requested.
  if cfg.enable_nan_guard:
    cfg.env.sim.nan_guard.enabled = True
    print(f"[INFO] NaN guard enabled, output dir: {cfg.env.sim.nan_guard.output_dir}")

  if rank == 0:
    print(f"[INFO] Logging experiment in directory: {log_dir}")

  env = ManagerBasedRlEnv(
    cfg=cfg.env, device=device, render_mode="rgb_array" if cfg.video else None
  )

  log_root_path = log_dir.parent  # Go up from specific run dir to experiment dir.

  resume_path: Path | None = None
  if cfg.agent.resume:
    if cfg.wandb_run_path is not None:
      # Load checkpoint from W&B.
      resume_path, was_cached = get_wandb_checkpoint_path(
        log_root_path, Path(cfg.wandb_run_path), cfg.wandb_checkpoint_name
      )
````

mjlab/scripts/train.py｜原文件第 121–240 行（含新增中文注释）

````python
      if rank == 0:
        run_id = resume_path.parent.name
        checkpoint_name = resume_path.name
        cached_str = "cached" if was_cached else "downloaded"
        print(
          f"[INFO]: Loading checkpoint from W&B: {checkpoint_name} "
          f"(run: {run_id}, {cached_str})"
        )
    else:
      # Load checkpoint from local filesystem.
      resume_path = get_checkpoint_path(
        log_root_path, cfg.agent.load_run, cfg.agent.load_checkpoint
      )

  # Only record videos on rank 0 to avoid multiple workers writing to the same files.
  if cfg.video and rank == 0:
    env = VideoRecorder(
      env,
      video_folder=Path(log_dir) / "videos" / "train",
      step_trigger=lambda step: step % cfg.video_interval == 0,
      video_length=cfg.video_length,
      disable_logger=True,
    )
    print("[INFO] Recording videos during training.")

  env = RslRlVecEnvWrapper(env, clip_actions=cfg.agent.clip_actions)

  agent_cfg = asdict(cfg.agent)
  env_cfg = asdict(cfg.env)

  runner_cls = load_runner_cls(task_id)
  if runner_cls is None:
    runner_cls = MjlabOnPolicyRunner

  runner_kwargs = {}
  if is_tracking_task:
    runner_kwargs["registry_name"] = registry_name

  # Write config files before runner creation, since the runner mutates agent_cfg
  # in-place (e.g., injecting non-serializable objects).
  if rank == 0:
    dump_yaml(log_dir / "params" / "env.yaml", env_cfg)
    dump_yaml(log_dir / "params" / "agent.yaml", agent_cfg)

  runner = runner_cls(env, agent_cfg, str(log_dir), device, **runner_kwargs)

  add_wandb_tags(cfg.agent.wandb_tags)
  runner.add_git_repo_to_log(__file__)
  if resume_path is not None:
    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    runner.load(str(resume_path))

  runner.learn(
    num_learning_iterations=cfg.agent.max_iterations, init_at_random_ep_len=True
  )

  env.close()


# 【解读】准备日志目录、设备和训练进程。
def launch_training(task_id: str, args: TrainConfig | None = None):
  args = args or TrainConfig.from_task(task_id)

  # Create log directory once before launching workers.
  log_root_path = Path("logs") / "rsl_rl" / args.agent.experiment_name
  log_root_path.resolve()
  log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  if args.agent.run_name:
    log_dir_name += f"_{args.agent.run_name}"
  log_dir = log_root_path / log_dir_name

  # Select GPUs based on CUDA_VISIBLE_DEVICES and user specification.
  selected_gpus, num_gpus = select_gpus(args.gpu_ids)

  # Set environment variables for all modes.
  if selected_gpus is None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
  else:
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, selected_gpus))
  os.environ["MUJOCO_GL"] = "egl"

  if num_gpus <= 1:
    # CPU or single GPU: run directly without torchrunx.
    run_train(task_id, args, log_dir)
  else:
    # Multi-GPU: use torchrunx.
    import torchrunx

    # torchrunx redirects stdout to logging.
    logging.basicConfig(level=logging.INFO)

    # Configure torchrunx logging directory.
    # Priority: 1) existing env var, 2) user flag, 3) default to {log_dir}/torchrunx.
    if "TORCHRUNX_LOG_DIR" not in os.environ:
      if args.torchrunx_log_dir is not None:
        # User specified a value via flag (could be "" to disable).
        os.environ["TORCHRUNX_LOG_DIR"] = args.torchrunx_log_dir
      else:
        # Default: put logs in training directory.
        os.environ["TORCHRUNX_LOG_DIR"] = str(log_dir / "torchrunx")

    print(f"[INFO] Launching training with {num_gpus} GPUs", flush=True)
    torchrunx.Launcher(
      hostnames=["localhost"],
      workers_per_host=num_gpus,
      backend=None,  # Let rsl_rl handle process group initialization.
      copy_env_vars=torchrunx.DEFAULT_ENV_VARS_FOR_COPY + ("MUJOCO*",),
    ).run(run_train, task_id, args, log_dir)


# 【解读】解析命令行，检查参数，再执行配置查看、训练或回放。
def main():
  maybe_print_top_level_help("train")

  # Parse first argument to choose the task.
  # Import tasks to populate the registry.
  import mjlab.tasks  # noqa: F401

  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
````

mjlab/scripts/train.py｜原文件第 241–258 行（含新增中文注释）

````python
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )

  args = tyro.cli(
    TrainConfig,
    args=remaining_args,
    default=TrainConfig.from_task(chosen_task),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  del remaining_args

  launch_training(task_id=chosen_task, args=args)


if __name__ == "__main__":
  main()
````


#### 13.1.10 manager_based_rl_env.py：环境：执行动作并返回反馈

把动作交给物理仿真，再计算奖励、结束标记和下一份观测。

路径：mjlab/envs/manager_based_rl_env.py；原文件 582 行；原源码 SHA-256：a381027e336d6313cd338d541230b36864657edac89708a33e7e60c0c6fb74d2。

先看这里：

1. 重点读 step：动作处理 → 4 次物理积分 → 终止和奖励 → 重置结束的环境 → 刷新状态、命令和观测。

2. 默认自动重置：返回的观测可能已经是新一局，奖励和 done 仍属于刚结束的一步。

3. 本版本评分前没有额外 forward；位置、姿态等派生量可能比积分状态滞后 1 个物理步。

mjlab/envs/manager_based_rl_env.py｜原文件第 1–120 行（含新增中文注释）

````python
import math
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np
import torch
import warp as wp
from prettytable import PrettyTable

from mjlab.envs import types
from mjlab.envs.mdp.events import reset_scene_to_default
from mjlab.managers.action_manager import ActionManager, ActionTermCfg
from mjlab.managers.command_manager import (
  CommandManager,
  CommandTermCfg,
  NullCommandManager,
)
from mjlab.managers.curriculum_manager import (
  CurriculumManager,
  CurriculumTermCfg,
  NullCurriculumManager,
)
from mjlab.managers.event_manager import EventManager, EventTermCfg
from mjlab.managers.metrics_manager import (
  MetricsManager,
  MetricsTermCfg,
  NullMetricsManager,
)
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationManager
from mjlab.managers.recorder_manager import (
  NullRecorderManager,
  RecorderManager,
  RecorderTermCfg,
)
from mjlab.managers.reward_manager import RewardManager, RewardTermCfg
from mjlab.managers.termination_manager import TerminationManager, TerminationTermCfg
from mjlab.scene import Scene
from mjlab.scene.scene import SceneCfg
from mjlab.sim import SimulationCfg
from mjlab.sim.sim import Simulation
from mjlab.utils import random as random_utils
from mjlab.utils.logging import print_info
from mjlab.utils.spaces import Box
from mjlab.utils.spaces import Dict as DictSpace
from mjlab.viewer.debug_visualizer import DebugVisualizer
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viewer_config import ViewerConfig


@dataclass(kw_only=True)
# 【解读】环境配置清单：描述场景、物理、动作、观测、奖励和结束条件。
class ManagerBasedRlEnvCfg:
  """Configuration for a manager-based RL environment.

  This config defines all aspects of an RL environment: the physical scene,
  observations, actions, rewards, terminations, and optional features like
  commands and curriculum learning.

  The environment step size is ``sim.mujoco.timestep * decimation``. For example,
  with a 2ms physics timestep and decimation=10, the environment runs at 50Hz.
  """

  # Base environment configuration.

  decimation: int
  """Number of physics simulation steps per environment step. Higher values mean
  coarser control frequency. Environment step duration = physics_dt * decimation."""

  scene: SceneCfg
  """Scene configuration defining terrain, entities, and sensors. The scene
  specifies ``num_envs``, the number of parallel environments."""

  observations: dict[str, ObservationGroupCfg] = field(default_factory=dict)
  """Observation groups configuration. Each group (e.g., "actor", "critic") contains
  observation terms that are concatenated. Groups can have different settings for
  noise, history, and delay."""

  actions: dict[str, ActionTermCfg] = field(default_factory=dict)
  """Action terms configuration. Each term controls a specific entity/aspect
  (e.g., joint positions). Action dimensions are concatenated across terms."""

  events: dict[str, EventTermCfg] = field(
    default_factory=lambda: {
      "reset_scene_to_default": EventTermCfg(
        func=reset_scene_to_default,
        mode="reset",
      )
    }
  )
  """Event terms for domain randomization and state resets. Default includes
  ``reset_scene_to_default`` which resets entities to their initial state.
  Can be set to empty to disable all events including default reset."""

  seed: int | None = None
  """Random seed for reproducibility. If None, a random seed is used. The actual
  seed used is stored back into this field after initialization."""

  sim: SimulationCfg = field(default_factory=SimulationCfg)
  """Simulation configuration including physics timestep, solver iterations,
  contact parameters, and NaN guarding."""

  viewer: ViewerConfig = field(default_factory=ViewerConfig)
  """Viewer configuration for rendering (camera position, resolution, etc.)."""

  # RL-specific configuration.

  episode_length_s: float = 0.0
  """Duration of an episode (in seconds).

  Episode length in steps is computed as:
    ceil(episode_length_s / (sim.mujoco.timestep * decimation))
  """

  rewards: dict[str, RewardTermCfg] = field(default_factory=dict)
  """Reward terms configuration."""

  terminations: dict[str, TerminationTermCfg] = field(default_factory=dict)
  """Termination terms configuration. If empty, episodes never reset. Use
  ``mdp.time_out`` with ``time_out=True`` for episode time limits."""

````

mjlab/envs/manager_based_rl_env.py｜原文件第 121–240 行（含新增中文注释）

````python
  commands: dict[str, CommandTermCfg] = field(default_factory=dict)
  """Command generator terms (e.g., velocity targets)."""

  curriculum: dict[str, CurriculumTermCfg] = field(default_factory=dict)
  """Curriculum terms for adaptive difficulty."""

  metrics: dict[str, MetricsTermCfg] = field(default_factory=dict)
  """Custom metric terms for logging per-step values as episode averages."""

  recorders: dict[str, RecorderTermCfg] = field(default_factory=dict)
  """Recorder terms for logging observations, actions, or other data during rollouts.
  If empty, a no-op manager is used with zero overhead."""

  is_finite_horizon: bool = False
  """Whether the task has a finite or infinite horizon. Defaults to False (infinite).

  - **Finite horizon (True)**: The time limit defines the task boundary. When reached,
    no future value exists beyond it, so the agent receives a terminal done signal.
  - **Infinite horizon (False)**: The time limit is an artificial cutoff. The agent
    receives a truncated done signal to bootstrap the value of continuing beyond the
    limit.
  """

  auto_reset: bool = True
  """Whether to automatically reset environments that terminate or time out.

  When True (default), ``step()`` resets done environments and returns post-reset
  observations. When False, ``step()`` returns the true terminal observation and the
  caller must explicitly call ``reset(env_ids=...)`` for done environments before the
  next ``step()``.

  Note: mjlab's bundled ``train.py`` goes through rsl_rl's ``OnPolicyRunner``, which
  does not drive manual resets. ``auto_reset=False`` is intended for users running
  their own training loop (or a wrapper that handles the reset between steps).
  """

  scale_rewards_by_dt: bool = True
  """Whether to multiply rewards by the environment step duration (dt).

  When True (default), reward values are scaled by step_dt to normalize cumulative
  episodic rewards across different simulation frequencies. Set to False for
  algorithms that expect unscaled reward signals (e.g., HER, static reward scaling).
  """


# 【解读】仿真环境对象：接收动作，执行物理，返回观测和评分。
class ManagerBasedRlEnv:
  """Manager-based RL environment."""

  is_vector_env = True
  metadata = {
    "render_modes": [None, "rgb_array"],
    "mujoco_version": mujoco.__version__,
    "warp_version": wp.config.version,
  }
  cfg: ManagerBasedRlEnvCfg

  # 【解读】创建对象并准备配置、状态或缓存；self 表示这个对象本身。
  def __init__(
    self,
    cfg: ManagerBasedRlEnvCfg,
    device: str,
    render_mode: str | None = None,
    **kwargs,
  ) -> None:
    # Initialize base environment state.
    self.cfg = cfg
    if self.cfg.seed is not None:
      self.cfg.seed = self.seed(self.cfg.seed)
    self._sim_step_counter = 0
    self.extras = {}
    self.obs_buf = {}
    self._manual_reset_pending = torch.zeros(
      self.cfg.scene.num_envs, dtype=torch.bool, device=device
    )

    # Initialize scene and simulation.
    self.scene = Scene(self.cfg.scene, device=device)
    self.sim = Simulation(
      num_envs=self.scene.num_envs,
      cfg=self.cfg.sim,
      model=self.scene.compile(),
      device=device,
    )

    self.scene.initialize(
      mj_model=self.sim.mj_model,
      model=self.sim.model,
      data=self.sim.data,
    )

    # Wire sensor context to simulation for sense_graph.
    if self.scene.sensor_context is not None:
      self.sim.set_sensor_context(self.scene.sensor_context)

    # Print environment info.
    print_info("")
    table = PrettyTable()
    table.title = "Base Environment"
    table.field_names = ["Property", "Value"]
    table.align["Property"] = "l"
    table.align["Value"] = "l"
    table.add_row(["Number of environments", self.num_envs])
    table.add_row(["Environment device", self.device])
    table.add_row(["Environment seed", self.cfg.seed])
    table.add_row(["Physics step-size", self.physics_dt])
    table.add_row(["Environment step-size", self.step_dt])
    print_info(table.get_string())
    print_info("")

    # Initialize RL-specific state.
    self.common_step_counter = 0
    self.episode_length_buf = torch.zeros(
      cfg.scene.num_envs, device=device, dtype=torch.long
    )
    self.render_mode = render_mode
    self._offline_renderer: OffscreenRenderer | None = None
    if self.render_mode == "rgb_array":
      renderer = OffscreenRenderer(
        model=self.sim.mj_model, cfg=self.cfg.viewer, scene=self.scene
      )
      renderer.initialize()
````

mjlab/envs/manager_based_rl_env.py｜原文件第 241–360 行（含新增中文注释）

````python
      self._offline_renderer = renderer
    self.metadata["render_fps"] = 1.0 / self.step_dt

    # Load all managers.
    self.load_managers()
    self.setup_manager_visualizers()

  # Properties.

  @property
  def num_envs(self) -> int:
    """Number of parallel environments."""
    return self.scene.num_envs

  @property
  # 【解读】一次物理积分的秒数。
  def physics_dt(self) -> float:
    """Physics simulation step size."""
    return self.cfg.sim.mujoco.timestep

  @property
  # 【解读】一个控制步的秒数，等于物理 dt 乘 decimation。
  def step_dt(self) -> float:
    """Environment step size (physics_dt * decimation)."""
    return self.cfg.sim.mujoco.timestep * self.cfg.decimation

  @property
  def device(self) -> str:
    """Device for computation."""
    return self.sim.device

  @property
  def max_episode_length_s(self) -> float:
    """Maximum episode length in seconds."""
    return self.cfg.episode_length_s

  @property
  # 【解读】把回合时长换成控制步数。
  def max_episode_length(self) -> int:
    """Maximum episode length in steps."""
    return math.ceil(self.max_episode_length_s / self.step_dt)

  @property
  # 【解读】返回底层环境本身。
  def unwrapped(self) -> "ManagerBasedRlEnv":
    """Get the unwrapped environment (base case for wrapper chains)."""
    return self

  # Methods.

  def setup_manager_visualizers(self) -> None:
    self.manager_visualizers = {}
    if getattr(self.command_manager, "active_terms", None):
      self.manager_visualizers["command_manager"] = self.command_manager
    self.manager_visualizers["event_manager"] = self.event_manager
    self.manager_visualizers["reward_manager"] = self.reward_manager

  # 【解读】创建动作、观测、命令、奖励、终止等管理器，各自执行配置里的规则。
  def load_managers(self) -> None:
    """Load and initialize all managers.

    Order is important! Event and command managers must be loaded first,
    then action and observation managers, then other RL managers.
    """
    # Event manager (required before everything else for domain randomization).
    self.event_manager = EventManager(self.cfg.events, self)
    print_info(f"[INFO] {self.event_manager}")

    self.sim.expand_model_fields(self.event_manager.domain_randomization_fields)

    # Command manager (must be before observation manager since observations
    # may reference commands).
    if len(self.cfg.commands) > 0:
      self.command_manager = CommandManager(self.cfg.commands, self)
    else:
      self.command_manager = NullCommandManager()
    print_info(f"[INFO] {self.command_manager}")

    # Action and observation managers.
    self.action_manager = ActionManager(self.cfg.actions, self)
    print_info(f"[INFO] {self.action_manager}")
    self.observation_manager = ObservationManager(self.cfg.observations, self)
    print_info(f"[INFO] {self.observation_manager}")

    # Other RL-specific managers.

    self.termination_manager = TerminationManager(self.cfg.terminations, self)
    print_info(f"[INFO] {self.termination_manager}")
    self.reward_manager = RewardManager(
      self.cfg.rewards, self, scale_by_dt=self.cfg.scale_rewards_by_dt
    )
    print_info(f"[INFO] {self.reward_manager}")
    if len(self.cfg.curriculum) > 0:
      self.curriculum_manager = CurriculumManager(self.cfg.curriculum, self)
    else:
      self.curriculum_manager = NullCurriculumManager()
    print_info(f"[INFO] {self.curriculum_manager}")
    if len(self.cfg.metrics) > 0:
      self.metrics_manager = MetricsManager(self.cfg.metrics, self)
    else:
      self.metrics_manager = NullMetricsManager()
    print_info(f"[INFO] {self.metrics_manager}")
    if len(self.cfg.recorders) > 0:
      self.recorder_manager = RecorderManager(self.cfg.recorders, self)
    else:
      self.recorder_manager = NullRecorderManager()
    print_info(f"[INFO] {self.recorder_manager}")

    # Configure spaces for the environment.
    self._configure_gym_env_spaces()

    # Initialize startup events if defined.
    if "startup" in self.event_manager.available_modes:
      self.event_manager.apply(mode="startup")

  # 【解读】重置选中的环境或内部状态，开始新的回合。
  def reset(
    self,
    *,
    seed: int | None = None,
    env_ids: torch.Tensor | None = None,
    options: dict[str, Any] | None = None,
  ) -> tuple[types.VecEnvObs, dict]:
    del options  # Unused.
    if env_ids is None:
      env_ids = torch.arange(self.num_envs, dtype=torch.int64, device=self.device)
````

mjlab/envs/manager_based_rl_env.py｜原文件第 361–480 行（含新增中文注释）

````python
    if seed is not None:
      self.seed(seed)
    self._reset_idx(env_ids)
    self.scene.write_data_to_sim()
    # 【解读】刷新位置、姿态等派生量；它与执行一次物理积分不同。
    self.sim.forward()
    self.command_manager.compute(dt=0.0)
    self.sim.sense()
    self.obs_buf = self.observation_manager.compute(update_history=True)
    self.recorder_manager.record_post_reset(env_ids)
    return self.obs_buf, self.extras

  # 【解读】处理动作、推进物理、评分并返回反馈。
  def step(self, action: torch.Tensor) -> types.VecEnvStepReturn:
    """Run one environment step: apply actions, simulate, compute RL signals.

    When ``auto_reset=True`` (default), environments that terminate or time out are
    reset in place and the returned observation is the post-reset state. When
    ``auto_reset=False``, the reset is skipped and the returned observation is the
    terminal state; the caller must call ``reset(env_ids=...)`` for done envs before
    the next ``step()``.

    **Forward-call placement.** MuJoCo's ``mj_step`` runs forward kinematics *before*
    integration, so after stepping, derived quantities (``xpos``, ``xquat``,
    ``site_xpos``, ``cvel``, ``sensordata``) lag ``qpos``/``qvel`` by one physics
    substep. Rather than calling ``sim.forward()`` twice (once after the decimation
    loop and once after the reset block), this method calls it **once**, right
    before observation computation. This single call refreshes derived quantities
    for *all* envs: non-reset envs pick up post-decimation kinematics, reset envs
    pick up post-reset kinematics.

    The tradeoff is that termination and reward managers see derived quantities that
    are stale by one physics substep (the last ``mj_step`` ran ``mj_forward`` from
    *pre*-integration ``qpos``). In practice, the staleness is negligible for reward
    shaping and termination checks. Critically, the staleness is *consistent*: every
    env, every step, always sees the same lag, so the MDP is well-defined and the
    value function can learn the correct mapping.

    .. note::

      Event and command authors do not need to call ``sim.forward()`` themselves.
      This method handles it. The only constraint is: do not read derived quantities
      (``root_link_pose_w``, ``body_link_vel_w``, etc.) in the same function that
      writes state (``write_root_state_to_sim``, ``write_joint_state_to_sim``,
      etc.). See :ref:`faq` for details.
    """
    if not self.cfg.auto_reset and torch.any(self._manual_reset_pending):
      pending_ids = self._manual_reset_pending.nonzero(as_tuple=False).squeeze(-1)
      raise RuntimeError(
        f"Environments {pending_ids.cpu().tolist()} must be reset via "
        "reset(env_ids=...) before calling step() again when auto_reset=False."
      )

    # 【解读】先把网络动作保存并换成可执行的关节控制。
    self.action_manager.process_action(action.to(self.device))

    for _ in range(self.cfg.decimation):
      self._sim_step_counter += 1
      self.action_manager.apply_action()
      self.scene.write_data_to_sim()
      self.sim.step()
      self.scene.update(dt=self.physics_dt)
      self.metrics_manager.compute_substep()

    # Update env counters.
    self.episode_length_buf += 1
    self.common_step_counter += 1

    # Check terminations and compute rewards.
    # NOTE: Derived quantities (xpos, xquat, ...) are stale by one physics
    # substep here. See the docstring above for why this is acceptable.
    self.reset_buf = self.termination_manager.compute()
    self.reset_terminated = self.termination_manager.terminated
    self.reset_time_outs = self.termination_manager.time_outs

    # 【解读】按刚完成的状态评分；此时尚未自动重置。
    self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
    self.metrics_manager.compute()

    # Reset envs that terminated/timed-out and log the episode info.
    reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
    if self.cfg.auto_reset and len(reset_env_ids) > 0:
      self.recorder_manager.record_pre_reset(reset_env_ids)
      self._reset_idx(reset_env_ids)
      self.scene.write_data_to_sim()

    # Single forward() call: recompute derived quantities from current
    # qpos/qvel for every env. For non-reset envs this resolves the
    # one-substep staleness left by mj_step; for reset envs it picks up
    # the freshly written reset state.
    # 【解读】刷新位置、姿态等派生量；它与执行一次物理积分不同。
    self.sim.forward()

    self.command_manager.compute(dt=self.step_dt)

    if "step" in self.event_manager.available_modes:
      self.event_manager.apply(mode="step", dt=self.step_dt)
    if "interval" in self.event_manager.available_modes:
      self.event_manager.apply(mode="interval", dt=self.step_dt)

    self.sim.sense()
    self.obs_buf = self.observation_manager.compute(update_history=True)

    if self.cfg.auto_reset and len(reset_env_ids) > 0:
      self.recorder_manager.record_post_reset(reset_env_ids)
    elif len(reset_env_ids) > 0:
      self._manual_reset_pending[reset_env_ids] = True

    self.recorder_manager.record_post_step()

    return (
      self.obs_buf,
      self.reward_buf,
      self.reset_terminated,
      self.reset_time_outs,
      self.extras,
    )

  # 【解读】渲染当前仿真画面。
  def render(self) -> np.ndarray | None:
    if self.render_mode == "human" or self.render_mode is None:
      return None
    elif self.render_mode == "rgb_array":
      if self._offline_renderer is None:
        raise ValueError("Offline renderer not initialized")
      debug_callback = (
````

mjlab/envs/manager_based_rl_env.py｜原文件第 481–582 行（含新增中文注释）

````python
        self.update_visualizers if hasattr(self, "update_visualizers") else None
      )
      self._offline_renderer.update(self.sim.data, debug_vis_callback=debug_callback)
      return self._offline_renderer.render()
    else:
      raise NotImplementedError(
        f"Render mode {self.render_mode} is not supported. "
        f"Please use: {self.metadata['render_modes']}."
      )

  # 【解读】关闭环境或释放相关资源。
  def close(self) -> None:
    if self._offline_renderer is not None:
      self._offline_renderer.close()
    self.recorder_manager.close()

  @staticmethod
  # 【解读】设置随机种子，让随机采样尽量可复现。
  def seed(seed: int = -1) -> int:
    if seed == -1:
      seed = np.random.randint(0, 10_000)
    print_info(f"Setting seed: {seed}")
    random_utils.seed_rng(seed)
    return seed

  def update_visualizers(self, visualizer: DebugVisualizer) -> None:
    for mod in self.manager_visualizers.values():
      mod.debug_vis(visualizer)
    for sensor in self.scene.sensors.values():
      sensor.debug_vis(visualizer)

  # Private methods.

  # 【解读】登记观测和动作的形状，方便接口检查。
  def _configure_gym_env_spaces(self) -> None:
    from mjlab.utils.spaces import batch_space

    self.single_observation_space = DictSpace()
    for group_name, group_term_names in self.observation_manager.active_terms.items():
      has_concatenated_obs = self.observation_manager.group_obs_concatenate[group_name]
      group_dim = self.observation_manager.group_obs_dim[group_name]
      if has_concatenated_obs:
        assert isinstance(group_dim, tuple)
        self.single_observation_space.spaces[group_name] = Box(
          shape=group_dim, low=-math.inf, high=math.inf
        )
      else:
        assert not isinstance(group_dim, tuple)
        group_term_cfgs = self.observation_manager._group_obs_term_cfgs[group_name]
        # Create a nested dict for this group.
        group_space = DictSpace()
        for term_name, term_dim, _term_cfg in zip(
          group_term_names, group_dim, group_term_cfgs, strict=False
        ):
          group_space.spaces[term_name] = Box(
            shape=term_dim, low=-math.inf, high=math.inf
          )
        self.single_observation_space.spaces[group_name] = group_space

    action_dim = sum(self.action_manager.action_term_dim)
    self.single_action_space = Box(shape=(action_dim,), low=-math.inf, high=math.inf)

    self.observation_space = batch_space(self.single_observation_space, self.num_envs)
    self.action_space = batch_space(self.single_action_space, self.num_envs)

  # 【解读】只重置指定环境，其他环境继续当前回合。
  def _reset_idx(self, env_ids: torch.Tensor | None = None) -> None:
    self.curriculum_manager.compute(env_ids=env_ids)
    self.sim.reset(env_ids)
    self.scene.reset(env_ids)

    if "reset" in self.event_manager.available_modes:
      env_step_count = self._sim_step_counter // self.cfg.decimation
      self.event_manager.apply(
        mode="reset", env_ids=env_ids, global_env_step_count=env_step_count
      )

    # NOTE: This is order sensitive.
    self.extras["log"] = dict()
    # observation manager.
    info = self.observation_manager.reset(env_ids)
    self.extras["log"].update(info)
    # action manager.
    info = self.action_manager.reset(env_ids)
    self.extras["log"].update(info)
    # rewards manager.
    info = self.reward_manager.reset(env_ids)
    self.extras["log"].update(info)
    # metrics manager.
    info = self.metrics_manager.reset(env_ids)
    self.extras["log"].update(info)
    # curriculum manager.
    info = self.curriculum_manager.reset(env_ids)
    self.extras["log"].update(info)
    # command manager.
    info = self.command_manager.reset(env_ids)
    self.extras["log"].update(info)
    # event manager.
    info = self.event_manager.reset(env_ids)
    self.extras["log"].update(info)
    # termination manager.
    info = self.termination_manager.reset(env_ids)
    self.extras["log"].update(info)
    # reset the episode length buffer.
    self.episode_length_buf[env_ids] = 0
    self._manual_reset_pending[env_ids] = False
````


#### 13.1.11 on_policy_runner.py：训练调度：先收经历，再更新网络

反复让策略与环境交互，收齐一轮数据后交给 PPO 更新，并记录日志、保存模型。

路径：rsl_rl/runners/on_policy_runner.py；原文件 249 行；原源码 SHA-256：39358a0a60219fdb360df7acddf80f6a382837aa58e2ec0ccf875df4afee4825。

先看这里：

1. learn 每轮先在 inference_mode 下收集 24 步；采样时不反向传播。

2. compute_returns 倒推回报与优势；update 才计算损失、反向传播并改网络参数。

3. 多个环境共享一套 Actor 和一套 Critic；环境数扩大批量，不会复制成几百套独立模型。

rsl_rl/runners/on_policy_runner.py｜原文件第 1–120 行（含新增中文注释）

````python
# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import os
import time
import torch

from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.models import MLPModel
from rsl_rl.utils import check_nan, resolve_callable
from rsl_rl.utils.logger import Logger


# 【解读】训练调度对象：采样、算回报、更新、日志和存档。
class OnPolicyRunner:
    """On-policy runner for reinforcement learning algorithms."""

    alg: PPO
    """The actor-critic algorithm."""

    # 【解读】创建对象并准备配置、状态或缓存；self 表示这个对象本身。
    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
        """Construct the runner, algorithm, and logging stack."""
        self.env = env
        self.cfg = train_cfg
        self.device = device

        # Setup multi-GPU training if enabled
        self._configure_multi_gpu()

        # Query observations from the environment for algorithm construction
        obs = self.env.get_observations()

        # Create the algorithm
        alg_class: type[PPO] = resolve_callable(self.cfg["algorithm"]["class_name"])  # type: ignore
        self.alg = alg_class.construct_algorithm(obs, self.env, self.cfg, self.device)

        # Create the logger
        self.logger = Logger(
            log_dir=log_dir,
            cfg=self.cfg,
            env_cfg=self.env.cfg,
            num_envs=self.env.num_envs,
            is_distributed=self.is_distributed,
            gpu_world_size=self.gpu_world_size,
            gpu_global_rank=self.gpu_global_rank,
            device=self.device,
        )

        self.current_learning_iteration = 0

    # 【解读】运行采样和更新循环；提前停止扩展会在原循环外加验证。
    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        """Run the learning loop for the specified number of iterations."""
        # Randomize initial episode lengths (for exploration)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        # Start learning
        obs = self.env.get_observations().to(self.device)
        self.alg.train_mode()  # switch to train mode (for dropout for example)

        # Ensure all parameters are in-synced
        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()

        # Initialize the logging writer
        self.logger.init_logging_writer()

        # Start training
        start_it = self.current_learning_iteration
        total_it = start_it + num_learning_iterations
        for it in range(start_it, total_it):
            start = time.time()
            # Rollout
            with torch.inference_mode():
                for _ in range(self.cfg["num_steps_per_env"]):
                    # Sample actions
                    # 【解读】网络看当前观测，给所有环境批量产生动作。
                    actions = self.alg.act(obs)
                    # Step the environment
                    obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                    # Check for NaN values from the environment
                    if self.cfg.get("check_for_nan", True):
                        check_nan(obs, rewards, dones)
                    # Move to device
                    obs, rewards, dones = (obs.to(self.device), rewards.to(self.device), dones.to(self.device))
                    # Process the step
                    self.alg.process_env_step(obs, rewards, dones, extras)
                    # Extract intrinsic rewards if RND is used (only for logging)
                    intrinsic_rewards = self.alg.intrinsic_rewards if self.cfg["algorithm"]["rnd_cfg"] else None
                    # Book keeping
                    self.logger.process_env_step(rewards, dones, extras, intrinsic_rewards)

                stop = time.time()
                collect_time = stop - start
                start = stop

                # Compute returns
                # 【解读】收齐采样后倒推回报；当前观测用于最后一步价值估计。
                self.alg.compute_returns(obs)

            # Update policy
            # 【解读】调用 PPO 更新；这里才进入反向传播。
            loss_dict = self.alg.update()

            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it

            # Log information
            self.logger.log(
                it=it,
                start_it=start_it,
                total_it=total_it,
                collect_time=collect_time,
                learn_time=learn_time,
````

rsl_rl/runners/on_policy_runner.py｜原文件第 121–240 行（含新增中文注释）

````python
                loss_dict=loss_dict,
                learning_rate=self.alg.learning_rate,
                action_std=self.alg.get_policy().output_std,
                rnd_weight=self.alg.rnd.weight if self.cfg["algorithm"]["rnd_cfg"] else None,
            )

            # Save model
            if self.logger.writer is not None and it % self.cfg["save_interval"] == 0:
                self.save(os.path.join(self.logger.log_dir, f"model_{it}.pt"))  # type: ignore

        # Save the final model after training and stop the logging writer
        if self.logger.writer is not None:
            self.save(os.path.join(self.logger.log_dir, f"model_{self.current_learning_iteration}.pt"))  # type: ignore
            self.logger.stop_logging_writer()

    # 【解读】把网络参数或训练状态写入 checkpoint。
    def save(self, path: str, infos: dict | None = None) -> None:
        """Save the models and training state to a given path and upload them if external logging is used."""
        saved_dict = self.alg.save()
        saved_dict["iter"] = self.current_learning_iteration
        saved_dict["infos"] = infos
        torch.save(saved_dict, path)
        # Upload model to external logging services
        self.logger.save_model(path, self.current_learning_iteration)

    # 【解读】从 checkpoint 恢复网络参数或训练状态。
    def load(
        self, path: str, load_cfg: dict | None = None, strict: bool = True, map_location: str | None = None
    ) -> dict:
        """Load the models and training state from a given path.

        Args:
            path (str): Path to load the model from.
            load_cfg (dict | None): Optional dictionary that defines what models and states to load. If None, all
                models and states are loaded.
            strict (bool): Whether state_dict loading should be strict.
            map_location (str | None): Device mapping for loading the model.
        """
        loaded_dict = torch.load(path, weights_only=False, map_location=map_location)
        load_iteration = self.alg.load(loaded_dict, load_cfg, strict)
        if load_iteration:
            self.current_learning_iteration = loaded_dict["iter"]
        return loaded_dict["infos"]

    # 【解读】切换到推理模式，返回可直接产生动作的策略。
    def get_inference_policy(self, device: str | None = None) -> MLPModel:
        """Return the policy on the requested device for inference."""
        self.alg.eval_mode()  # Switch to evaluation mode (e.g. for dropout)
        return self.alg.get_policy().to(device)  # type: ignore

    # 【解读】把动作策略导出成 Torch JIT 文件。
    def export_policy_to_jit(self, path: str, filename: str = "policy.pt") -> None:
        """Export the model to a Torch JIT file."""
        jit_model = self.alg.get_policy().as_jit()
        jit_model.to("cpu")

        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)
        save_path = os.path.join(path, filename)

        # Trace and save the model
        traced_model = torch.jit.script(jit_model)
        traced_model.save(save_path)

    # 【解读】把动作策略导出成 ONNX 文件。
    def export_policy_to_onnx(self, path: str, filename: str = "policy.onnx", verbose: bool = False) -> None:
        """Export the model into an ONNX file."""
        onnx_model = self.alg.get_policy().as_onnx(verbose=verbose)
        onnx_model.to("cpu")
        onnx_model.eval()

        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)
        save_path = os.path.join(path, filename)

        # Trace and save the model
        torch.onnx.export(
            onnx_model,
            onnx_model.get_dummy_inputs(),  # type: ignore
            save_path,
            export_params=True,
            opset_version=18,
            verbose=verbose,
            input_names=onnx_model.input_names,  # type: ignore
            output_names=onnx_model.output_names,  # type: ignore
        )

    # 【解读】把源码仓库登记到训练日志中，方便追溯版本。
    def add_git_repo_to_log(self, repo_file_path: str) -> None:
        """Register a repository path whose git status should be logged."""
        self.logger.git_status_repos.append(repo_file_path)

    # 【解读】读取进程排名和 GPU 数量；单 GPU 时关闭分布式配置。
    def _configure_multi_gpu(self) -> None:
        """Configure multi-gpu training."""
        # Check if distributed training is enabled
        self.gpu_world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.is_distributed = self.gpu_world_size > 1

        # If not distributed training, set local and global rank to 0 and return
        if not self.is_distributed:
            self.gpu_local_rank = 0
            self.gpu_global_rank = 0
            self.cfg["multi_gpu"] = None
            return

        # Get rank and world size
        self.gpu_local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self.gpu_global_rank = int(os.getenv("RANK", "0"))

        # Make a configuration dictionary
        self.cfg["multi_gpu"] = {
            "global_rank": self.gpu_global_rank,  # Rank of the main process
            "local_rank": self.gpu_local_rank,  # Rank of the current process
            "world_size": self.gpu_world_size,  # Total number of processes
        }

        # Check if user has device specified for local rank
        if self.device != f"cuda:{self.gpu_local_rank}":
            raise ValueError(
                f"Device '{self.device}' does not match expected device for local rank '{self.gpu_local_rank}'."
            )
        # Validate multi-GPU configuration
        if self.gpu_local_rank >= self.gpu_world_size:
            raise ValueError(
                f"Local rank '{self.gpu_local_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
            )
````

rsl_rl/runners/on_policy_runner.py｜原文件第 241–249 行（含新增中文注释）

````python
        if self.gpu_global_rank >= self.gpu_world_size:
            raise ValueError(
                f"Global rank '{self.gpu_global_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
            )

        # Initialize torch distributed
        torch.distributed.init_process_group(backend="nccl", rank=self.gpu_global_rank, world_size=self.gpu_world_size)
        # Set device to the local rank
        torch.cuda.set_device(self.gpu_local_rank)
````


#### 13.1.12 ppo.py：PPO：判断哪些动作值得更常做

保存旧策略数据，算回报和优势，再用裁剪损失更新 Actor 与 Critic。

路径：rsl_rl/algorithms/ppo.py；原文件 545 行；原源码 SHA-256：a2d35e7ad7b884c80b7434e7d2ce785a6da1e18d93c96f1179fbd3a208669f8c。

先看这里：

1. act：抽取动作，同时保存旧价值、旧动作 log_prob 和分布参数；process_env_step 把奖励接到这个动作上。

2. compute_returns：从最后一步往前算 GAE；优势可理解为“这次动作比原先预期好多少”。

3. update 用同一个旧动作比较新旧密度，算策略、价值、熵损失；zero_grad → backward → 梯度裁剪 → optimizer.step。

4. RND、对称增强、循环网络和多 GPU 分支也保留；本课默认没有启用前三项。

rsl_rl/algorithms/ppo.py｜原文件第 1–120 行（含新增中文注释）

````python
# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim
from itertools import chain
from tensordict import TensorDict

from rsl_rl.env import VecEnv
from rsl_rl.extensions import RandomNetworkDistillation, resolve_rnd_config, resolve_symmetry_config
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_callable, resolve_obs_groups, resolve_optimizer


# 【解读】策略优化对象：Actor 决定动作，Critic 估计后续回报。
class PPO:
    """Proximal Policy Optimization algorithm.

    Reference:
        - Schulman et al. "Proximal policy optimization algorithms." arXiv preprint arXiv:1707.06347 (2017).
    """

    actor: MLPModel
    """The actor model."""

    critic: MLPModel
    """The critic model."""

    # 【解读】创建对象并准备配置、状态或缓存；self 表示这个对象本身。
    def __init__(
        self,
        actor: MLPModel,
        critic: MLPModel,
        storage: RolloutStorage,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.01,
        learning_rate: float = 0.001,
        max_grad_norm: float = 1.0,
        optimizer: str = "adam",
        use_clipped_value_loss: bool = True,
        schedule: str = "adaptive",
        desired_kl: float = 0.01,
        normalize_advantage_per_mini_batch: bool = False,
        device: str = "cpu",
        # RND parameters
        rnd_cfg: dict | None = None,
        # Symmetry parameters
        symmetry_cfg: dict | None = None,
        # Distributed training parameters
        multi_gpu_cfg: dict | None = None,
    ) -> None:
        """Initialize the algorithm with models, storage, and optimization settings."""
        # Device-related parameters
        self.device = device
        self.is_multi_gpu = multi_gpu_cfg is not None

        # Multi-GPU parameters
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        # RND components
        if rnd_cfg:
            # Extract parameters used in ppo
            rnd_lr = rnd_cfg.pop("learning_rate", 1e-3)
            # Create RND module
            self.rnd = RandomNetworkDistillation(device=self.device, **rnd_cfg)
            # Create RND optimizer
            params = self.rnd.predictor.parameters()
            self.rnd_optimizer = optim.Adam(params, lr=rnd_lr)
        else:
            self.rnd = None
            self.rnd_optimizer = None

        # Symmetry components
        if symmetry_cfg is not None:
            # Check if symmetry is enabled
            use_symmetry = symmetry_cfg["use_data_augmentation"] or symmetry_cfg["use_mirror_loss"]
            # Print that we are not using symmetry
            if not use_symmetry:
                print("Symmetry not used for learning. We will use it for logging instead.")
            # Resolve the data augmentation function (supports string names or direct callables)
            symmetry_cfg["data_augmentation_func"] = resolve_callable(symmetry_cfg["data_augmentation_func"])
            # Check valid configuration
            if not callable(symmetry_cfg["data_augmentation_func"]):
                raise ValueError(
                    f"Symmetry configuration exists but the function is not callable: "
                    f"{symmetry_cfg['data_augmentation_func']}"
                )
            # Check if the policy is compatible with symmetry
            if actor.is_recurrent or critic.is_recurrent:
                raise ValueError("Symmetry augmentation is not supported for recurrent policies.")
            # Store symmetry configuration
            self.symmetry = symmetry_cfg
        else:
            self.symmetry = None

        # PPO components
        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device)

        # Create the optimizer
        self.optimizer = resolve_optimizer(optimizer)(
            chain(self.actor.parameters(), self.critic.parameters()), lr=learning_rate
        )  # type: ignore

        # Add storage
````

rsl_rl/algorithms/ppo.py｜原文件第 121–240 行（含新增中文注释）

````python
        self.storage = storage
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch

    # 【解读】用 Actor 抽取动作，并保存当时观测、Critic 价值及旧策略数据。
    def act(self, obs: TensorDict) -> torch.Tensor:
        """Sample actions and store transition data."""
        # Record the hidden states for recurrent policies
        self.transition.hidden_states = (self.actor.get_hidden_state(), self.critic.get_hidden_state())
        # Compute the actions and values
        # 【解读】从动作分布抽样；detach 使采样记录不携带反向传播图。
        self.transition.actions = self.actor(obs, stochastic_output=True).detach()
        # 【解读】保存当时的旧价值估计，更新时作为固定参考。
        self.transition.values = self.critic(obs).detach()
        self.transition.actions_log_prob = self.actor.get_output_log_prob(self.transition.actions).detach()  # type: ignore
        self.transition.distribution_params = tuple(p.detach() for p in self.actor.output_distribution_params)
        # Record observations before env.step()
        # 【解读】保存动作发生前的观测；不要与 step 返回的新观测混淆。
        self.transition.observations = obs
        return self.transition.actions  # type: ignore

    # 【解读】把本步奖励和 done 与刚才动作配对；处理超时补偿后写入缓存。
    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> None:
        """Record one environment step and update the normalizers."""
        # Update the normalizers
        self.actor.update_normalization(obs)
        self.critic.update_normalization(obs)
        if self.rnd:
            self.rnd.update_normalization(obs)

        # Record the rewards and dones
        # Note: We clone here because later on we bootstrap the rewards based on timeouts
        # 【解读】复制奖励，因为下一段会加入超时价值补偿。
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones

        # Compute the intrinsic rewards and add to extrinsic rewards
        if self.rnd:
            # Compute the intrinsic rewards
            self.intrinsic_rewards = self.rnd.get_intrinsic_reward(obs)
            # Add intrinsic rewards to extrinsic rewards
            self.transition.rewards += self.intrinsic_rewards

        # Bootstrapping on time outs
        if "time_outs" in extras:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * extras["time_outs"].unsqueeze(1).to(self.device),  # type: ignore
                1,
            )

        # Record the transition
        self.storage.add_transition(self.transition)
        self.transition.clear()
        self.actor.reset(dones)
        self.critic.reset(dones)

    # 【解读】从后向前算 TD 误差和 GAE，得到固定回报目标与优势。
    def compute_returns(self, obs: TensorDict) -> None:
        """Compute return and advantage targets from stored transitions."""
        st = self.storage
        # Compute value for the last step
        last_values = self.critic(obs).detach()
        # Compute returns and advantages
        advantage = 0
        for step in reversed(range(st.num_transitions_per_env)):
            # If we are at the last step, bootstrap the return value
            next_values = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
            # 1 if we are not in a terminal state, 0 otherwise
            # 【解读】回合结束时为 0，阻止把下一局的价值接到本局。
            next_is_not_terminal = 1.0 - st.dones[step].float()
            # TD error: r_t + gamma * V(s_{t+1}) - V(s_t)
            delta = st.rewards[step] + next_is_not_terminal * self.gamma * next_values - st.values[step]
            # Advantage: A(s_t, a_t) = delta_t + gamma * lambda * A(s_{t+1}, a_{t+1})
            # 【解读】把当前误差和后续优势连起来，沿时间从后往前递推。
            advantage = delta + next_is_not_terminal * self.gamma * self.lam * advantage
            # Return: R_t = A(s_t, a_t) + V(s_t)
            # 【解读】回报目标 = 优势 + 旧价值；随后用它训练 Critic。
            st.returns[step] = advantage + st.values[step]
        # Compute the advantages
        st.advantages = st.returns - st.values
        # Normalize the advantages if per minibatch normalization is not used
        if not self.normalize_advantage_per_mini_batch:
            st.advantages = (st.advantages - st.advantages.mean()) / (st.advantages.std() + 1e-8)

    # 【解读】遍历缓存小批，重算新策略数据，计算损失并更新网络。
    def update(self) -> dict[str, float]:
        """Run optimization epochs over stored batches and return mean losses."""
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        # RND loss
        mean_rnd_loss = 0 if self.rnd else None
        # Symmetry loss
        mean_symmetry_loss = 0 if self.symmetry else None

        # Get mini batch generator
        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        # Iterate over batches
        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]

            # Check if we should normalize advantages per mini batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)  # type: ignore

            # Perform symmetric augmentation
            if self.symmetry and self.symmetry["use_data_augmentation"]:
                # Augmentation using symmetry
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                # Returned shape: [batch_size * num_aug, ...]
````

rsl_rl/algorithms/ppo.py｜原文件第 241–360 行（含新增中文注释）

````python
                batch.observations, batch.actions = data_augmentation_func(
                    env=self.symmetry["_env"],
                    obs=batch.observations,
                    actions=batch.actions,
                )
                # Compute number of augmentations per sample
                num_aug = int(batch.observations.batch_size[0] / original_batch_size)
                # Repeat the rest of the batch
                batch.old_actions_log_prob = batch.old_actions_log_prob.repeat(num_aug, 1)
                batch.values = batch.values.repeat(num_aug, 1)
                batch.advantages = batch.advantages.repeat(num_aug, 1)
                batch.returns = batch.returns.repeat(num_aug, 1)

            # Recompute actions log prob and entropy for current batch of transitions
            # Note: We need to do this because we updated the policy with the new parameters
            self.actor(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[0],
                stochastic_output=True,
            )
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)  # type: ignore
            values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
            # Note: We only keep the distribution parameters and entropy of the first augmentation (the original one)
            distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
            entropy = self.actor.output_entropy[:original_batch_size]

            # Compute KL divergence and adapt the learning rate
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)  # type: ignore
                    kl_mean = torch.mean(kl)

                    # Reduce the KL divergence across all GPUs
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    # Update the learning rate only on the main process
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    # Update the learning rate for all GPUs
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    # Update the learning rate for all parameter groups
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # Surrogate loss
            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))  # type: ignore
            surrogate = -torch.squeeze(batch.advantages) * ratio  # type: ignore
            surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(  # type: ignore
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            # 【解读】这里最小化带负号的损失，所以取 max；对应课前公式的奖励目标取 min。
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            # 【解读】合并策略损失、价值损失和熵项；熵项鼓励保留探索。
            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

            # Symmetry loss
            if self.symmetry:
                # Obtain the symmetric actions
                # Note: If we did augmentation before then we don't need to augment again
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    batch.observations, _ = data_augmentation_func(
                        obs=batch.observations, actions=None, env=self.symmetry["_env"]
                    )

                # Actions predicted by the actor for symmetrically-augmented observations
                mean_actions = self.actor(batch.observations.detach().clone())

                # Compute the symmetrically augmented actions
                # Note: We are assuming the first augmentation is the original one. We do not use the batch.actions from
                # earlier since that action was sampled from the distribution. However, the symmetry loss is computed
                # using the mean of the distribution.
                action_mean_orig = mean_actions[:original_batch_size]
                _, actions_mean_symm = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"]
                )

                # Compute the loss
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions[original_batch_size:], actions_mean_symm.detach()[original_batch_size:]
                )
                # Add the loss to the total loss
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            # RND loss
            if self.rnd:
                # Extract the rnd_state
                with torch.no_grad():
                    rnd_state = self.rnd.get_rnd_state(batch.observations[:original_batch_size])  # type: ignore
                    rnd_state = self.rnd.state_normalizer(rnd_state)
                # Predict the embedding and the target
                predicted_embedding = self.rnd.predictor(rnd_state)
                target_embedding = self.rnd.target(rnd_state).detach()
                # Compute the loss as the mean squared error
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)

````

rsl_rl/algorithms/ppo.py｜原文件第 361–480 行（含新增中文注释）

````python
            # Compute the gradients for PPO
            # 【解读】清掉上一小批留下的梯度。
            self.optimizer.zero_grad()
            # 【解读】算出每个可学习参数应该往哪个方向改变。
            loss.backward()
            # Compute the gradients for RND
            if self.rnd:
                self.rnd_optimizer.zero_grad()
                rnd_loss.backward()

            # Collect gradients from all GPUs
            if self.is_multi_gpu:
                self.reduce_parameters()

            # Apply the gradients for PPO
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            # 【解读】优化器真正修改 Actor 与 Critic 参数。
            self.optimizer.step()
            # Apply the gradients for RND
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            # Store the losses
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            # RND loss
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            # Symmetry loss
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        # Divide the losses by the number of updates
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates

        # Clear the storage
        # 【解读】本轮更新完成，把缓存游标归零，再收集新策略的经历。
        self.storage.clear()

        # Construct the loss dictionary
        loss_dict = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss

        return loss_dict

    # 【解读】将网络切换到训练模式。
    def train_mode(self) -> None:
        """Set train mode for learnable models."""
        self.actor.train()
        self.critic.train()
        if self.rnd:
            self.rnd.train()

    # 【解读】将网络切换到推理模式。
    def eval_mode(self) -> None:
        """Set evaluation mode for learnable models."""
        self.actor.eval()
        self.critic.eval()
        if self.rnd:
            self.rnd.eval()

    # 【解读】把网络参数或训练状态写入 checkpoint。
    def save(self) -> dict:
        """Return a dict of all models for saving."""
        saved_dict = {
            "actor_state_dict": self.actor.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }
        if self.rnd:
            saved_dict["rnd_state_dict"] = self.rnd.state_dict()
            saved_dict["rnd_optimizer_state_dict"] = self.rnd_optimizer.state_dict()
        return saved_dict

    # 【解读】从 checkpoint 恢复网络参数或训练状态。
    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        """Load specified models from a saved dict."""
        # If no load_cfg is provided, load all models and states
        if load_cfg is None:
            load_cfg = {
                "actor": True,
                "critic": True,
                "optimizer": True,
                "iteration": True,
                "rnd": True,
            }

        # Load the specified models
        if load_cfg.get("actor"):
            self.actor.load_state_dict(loaded_dict["actor_state_dict"], strict=strict)
        if load_cfg.get("critic"):
            self.critic.load_state_dict(loaded_dict["critic_state_dict"], strict=strict)
        if load_cfg.get("optimizer"):
            self.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
        if load_cfg.get("rnd") and self.rnd:
            self.rnd.load_state_dict(loaded_dict["rnd_state_dict"], strict=strict)
            self.rnd_optimizer.load_state_dict(loaded_dict["rnd_optimizer_state_dict"])
        return load_cfg.get("iteration", False)

    # 【解读】返回负责动作输出的 Actor。
    def get_policy(self) -> MLPModel:
        """Get the policy model."""
        return self.actor

    @staticmethod
    # 【解读】根据配置创建 Actor、Critic、轨迹缓存和 PPO 对象。
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> PPO:
        """Construct the PPO algorithm."""
        # Resolve class callables
        alg_class: type[PPO] = resolve_callable(cfg["algorithm"].pop("class_name"))  # type: ignore
        actor_class: type[MLPModel] = resolve_callable(cfg["actor"].pop("class_name"))  # type: ignore
        critic_class: type[MLPModel] = resolve_callable(cfg["critic"].pop("class_name"))  # type: ignore

        # Resolve observation groups
````

rsl_rl/algorithms/ppo.py｜原文件第 481–545 行（含新增中文注释）

````python
        default_sets = ["actor", "critic"]
        if "rnd_cfg" in cfg["algorithm"] and cfg["algorithm"]["rnd_cfg"] is not None:
            default_sets.append("rnd_state")
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], default_sets)

        # Resolve RND config if used
        cfg["algorithm"] = resolve_rnd_config(cfg["algorithm"], obs, cfg["obs_groups"], env)

        # Resolve symmetry config if used
        cfg["algorithm"] = resolve_symmetry_config(cfg["algorithm"], env)

        # Initialize the policy
        actor: MLPModel = actor_class(obs, cfg["obs_groups"], "actor", env.num_actions, **cfg["actor"]).to(device)
        print(f"Actor Model: {actor}")
        if cfg["algorithm"].pop("share_cnn_encoders", None):  # Share CNN encoders between actor and critic
            cfg["critic"]["cnns"] = actor.cnns  # type: ignore
        critic: MLPModel = critic_class(obs, cfg["obs_groups"], "critic", 1, **cfg["critic"]).to(device)
        print(f"Critic Model: {critic}")

        # Initialize the storage
        storage = RolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], device)

        # Initialize the algorithm
        alg: PPO = alg_class(actor, critic, storage, device=device, **cfg["algorithm"], multi_gpu_cfg=cfg["multi_gpu"])

        return alg

    # 【解读】多 GPU 时把同一份网络参数广播给所有训练进程。
    def broadcast_parameters(self) -> None:
        """Broadcast model parameters to all GPUs."""
        # Obtain the model parameters on current GPU
        model_params = [self.actor.state_dict(), self.critic.state_dict()]
        if self.rnd:
            model_params.append(self.rnd.predictor.state_dict())
        # Broadcast the model parameters
        torch.distributed.broadcast_object_list(model_params, src=0)
        # Load the model parameters on all GPUs from source GPU
        self.actor.load_state_dict(model_params[0])
        self.critic.load_state_dict(model_params[1])
        if self.rnd:
            self.rnd.predictor.load_state_dict(model_params[2])

    # 【解读】多 GPU 时汇总各进程的梯度。
    def reduce_parameters(self) -> None:
        """Collect gradients from all GPUs and average them.

        This function is called after the backward pass to synchronize the gradients across all GPUs.
        """
        # Create a tensor to store the gradients
        all_params = chain(self.actor.parameters(), self.critic.parameters())
        if self.rnd:
            all_params = chain(all_params, self.rnd.parameters())
        all_params = list(all_params)
        grads = [param.grad.view(-1) for param in all_params if param.grad is not None]
        all_grads = torch.cat(grads)
        # Average the gradients across all GPUs
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size
        # Update the gradients for all parameters with the reduced gradients
        offset = 0
        for param in all_params:
            if param.grad is not None:
                numel = param.numel()
                # Copy data back from shared buffer
                param.grad.data.copy_(all_grads[offset : offset + numel].view_as(param.grad.data))
                # Update the offset for the next parameter
                offset += numel
````


#### 13.1.13 rollout_storage.py：轨迹缓存：把这一轮经历放整齐

保存每步的观测、动作、奖励、done、旧价值和旧策略数据，再切成小批供 PPO 使用。

路径：rsl_rl/storage/rollout_storage.py；原文件 354 行；原源码 SHA-256：ececf28e7412d24867066829cc443acae811f034f8e63975b90343947779918d。

先看这里：

1. 缓存通常按 [时间, 环境, 字段] 排列；flatten(0, 1) 把时间和环境合成样本维。

2. 旧价值、旧 log_prob 和旧分布参数在本轮 update 中保持固定；新数值由更新中的网络重新算。

3. mini_batch_generator 先生成一次随机索引，再按同一索引分组遍历多个 epoch；clear 只把写入游标归零。

rsl_rl/storage/rollout_storage.py｜原文件第 1–120 行（含新增中文注释）

````python
# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import torch
from collections.abc import Generator
from tensordict import TensorDict

from rsl_rl.modules import HiddenState
from rsl_rl.utils import split_and_pad_trajectories


# 【解读】这一轮经历的批量缓存；通常按时间和环境存储。
class RolloutStorage:
    """Storage for the data collected during a rollout.

    The rollout storage is populated by adding transitions during the rollout phase. It then returns a generator for
    learning, depending on the algorithm and the policy architecture.
    """

    # 【解读】临时保存一个控制步的数据。
    class Transition:
        """Storage for a single state transition.

        This class is populated incrementally during the rollout phase and then passed to
        :meth:`RolloutStorage.add_transition` to record the data.
        """

        # 【解读】创建对象并准备配置、状态或缓存；self 表示这个对象本身。
        def __init__(self) -> None:
            """Initialize an empty transition container."""
            self.observations: TensorDict | None = None
            """Observations at the current step."""

            self.actions: torch.Tensor | None = None
            """Actions taken at the current step."""

            self.rewards: torch.Tensor | None = None
            """Rewards received after the action."""

            self.dones: torch.Tensor | None = None
            """Done flags indicating episode termination."""

            # For reinforcement learning
            self.values: torch.Tensor | None = None
            """Value estimates at the current step (RL only)."""

            self.actions_log_prob: torch.Tensor | None = None
            """Log probability of the taken actions (RL only)."""

            self.distribution_params: tuple[torch.Tensor, ...] | None = None
            """Parameters of the action distribution (RL only)."""

            # For distillation
            self.privileged_actions: torch.Tensor | None = None
            """Privileged (teacher) actions (distillation only)."""

            # For recurrent networks
            self.hidden_states: tuple[HiddenState, HiddenState] = (None, None)
            """Hidden states for recurrent networks, e.g., (actor, critic)."""

        # 【解读】清空临时记录，或把缓存游标归零，准备下一轮。
        def clear(self) -> None:
            """Reset all transition fields to None."""
            self.__init__()

    # 【解读】把缓存的一小批数据打包交给优化器。
    class Batch:
        """A batch of data yielded by the rollout storage generators.

        This class provides named access to mini-batch fields. Fields are optional to support different training modes
        (RL vs distillation) and architectures (feedforward vs recurrent).
        """

        # 【解读】创建对象并准备配置、状态或缓存；self 表示这个对象本身。
        def __init__(
            self,
            observations: TensorDict | None = None,
            actions: torch.Tensor | None = None,
            values: torch.Tensor | None = None,
            advantages: torch.Tensor | None = None,
            returns: torch.Tensor | None = None,
            old_actions_log_prob: torch.Tensor | None = None,
            old_distribution_params: tuple[torch.Tensor, ...] | None = None,
            hidden_states: tuple[HiddenState, HiddenState] = (None, None),
            masks: torch.Tensor | None = None,
            privileged_actions: torch.Tensor | None = None,
            dones: torch.Tensor | None = None,
        ) -> None:
            """Initialize a batch container over rollout data."""
            self.observations: TensorDict | None = observations
            """Batch of observations."""

            # For reinforcement learning
            self.actions: torch.Tensor | None = actions
            """Batch of actions."""

            self.values: torch.Tensor | None = values
            """Batch of value estimates (RL only)."""

            self.advantages: torch.Tensor | None = advantages
            """Batch of advantage estimates (RL only)."""

            self.returns: torch.Tensor | None = returns
            """Batch of return targets (RL only)."""

            self.old_actions_log_prob: torch.Tensor | None = old_actions_log_prob
            """Batch of log probabilities of the old actions (RL only)."""

            self.old_distribution_params: tuple[torch.Tensor, ...] | None = old_distribution_params
            """Batch of parameters of the old action distribution (RL only)."""

            # For distillation
            self.privileged_actions: torch.Tensor | None = privileged_actions
            """Batch of privileged (teacher) actions (distillation only)."""

            self.dones: torch.Tensor | None = dones
            """Batch of done flags (distillation only)."""

            # For recurrent networks
            self.hidden_states: tuple[HiddenState, HiddenState] = hidden_states
            """Batch of hidden states for recurrent networks (RL recurrent only)."""
````

rsl_rl/storage/rollout_storage.py｜原文件第 121–240 行（含新增中文注释）

````python

            self.masks: torch.Tensor | None = masks
            """Batch of trajectory masks for recurrent networks (RL recurrent only)."""

    # 【解读】创建对象并准备配置、状态或缓存；self 表示这个对象本身。
    def __init__(
        self,
        training_type: str,
        num_envs: int,
        num_transitions_per_env: int,
        obs: TensorDict,
        actions_shape: tuple[int, ...] | list[int],
        device: str = "cpu",
    ) -> None:
        """Allocate rollout buffers for a specific training mode and batch shape."""
        self.training_type = training_type
        self.device = device
        self.num_transitions_per_env = num_transitions_per_env
        self.num_envs = num_envs
        self.actions_shape = actions_shape

        # Core
        self.observations = TensorDict(
            {key: torch.zeros(num_transitions_per_env, *value.shape, device=device) for key, value in obs.items()},
            batch_size=[num_transitions_per_env, num_envs],
            device=self.device,
        )
        self.rewards = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.actions = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.dones = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device).byte()

        # For distillation
        if training_type == "distillation":
            self.privileged_actions = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)

        # For reinforcement learning
        if training_type == "rl":
            self.values = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
            self.actions_log_prob = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
            self.distribution_params: tuple[torch.Tensor, ...] | None = None  # Lazily initialized on first transition
            self.returns = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
            self.advantages = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)

        # For recurrent networks
        self.saved_hidden_state_a = None
        self.saved_hidden_state_c = None

        # Counter for the number of transitions stored
        # 【解读】只重置写入游标，不必重新分配整块缓存内存。
        self.step = 0

    # 【解读】把临时的一步数据复制到当前时间位置，再把写入游标加一。
    def add_transition(self, transition: Transition) -> None:
        """Add one transition to the storage at the current step index."""
        # Check if the transition is valid
        if self.step >= self.num_transitions_per_env:
            raise OverflowError("Rollout buffer overflow! You should call clear() before adding new transitions.")

        # Core
        self.observations[self.step].copy_(transition.observations)
        self.actions[self.step].copy_(transition.actions)  # type: ignore
        self.rewards[self.step].copy_(transition.rewards.view(-1, 1))
        self.dones[self.step].copy_(transition.dones.view(-1, 1))

        # For distillation
        if self.training_type == "distillation":
            self.privileged_actions[self.step].copy_(transition.privileged_actions)  # type: ignore

        # For reinforcement learning
        if self.training_type == "rl":
            self.values[self.step].copy_(transition.values)  # type: ignore
            self.actions_log_prob[self.step].copy_(transition.actions_log_prob.view(-1, 1))
            if self.distribution_params is None:  # Initialize the distribution parameters
                self.distribution_params = tuple(
                    torch.zeros(self.num_transitions_per_env, *p.shape, device=self.device)
                    for p in transition.distribution_params  # type: ignore
                )
            for i, p in enumerate(transition.distribution_params):  # type: ignore
                self.distribution_params[i][self.step].copy_(p)

        # For RNN networks
        self._save_hidden_states(transition.hidden_states)

        # Increment the counter
        # 【解读】缓存写入位置向后移动一格。
        self.step += 1

    # 【解读】清空临时记录，或把缓存游标归零，准备下一轮。
    def clear(self) -> None:
        """Reset the write cursor for the next rollout."""
        # 【解读】只重置写入游标，不必重新分配整块缓存内存。
        self.step = 0

    # For distillation
    # 【解读】蒸馏训练使用的批次生成器；本课 PPO 不走这个分支。
    def generator(self) -> Generator[Batch, None, None]:
        """Yield per-timestep batches for distillation training."""
        if self.training_type != "distillation":
            raise ValueError("This function is only available for distillation training.")

        for i in range(self.num_transitions_per_env):
            yield RolloutStorage.Batch(
                observations=self.observations[i],  # type: ignore
                privileged_actions=self.privileged_actions[i],
                dones=self.dones[i],
            )

    # For reinforcement learning with feedforward networks
    # 【解读】合并时间和环境维，按随机索引切成小批，重复多个 epoch。
    def mini_batch_generator(self, num_mini_batches: int, num_epochs: int = 8) -> Generator[Batch, None, None]:
        """Yield shuffled flat mini-batches for feedforward RL updates."""
        if self.training_type != "rl":
            raise ValueError("This function is only available for reinforcement learning training.")
        batch_size = self.num_envs * self.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches
        # 【解读】这里生成一次随机排列，后面的各遍 epoch 复用它。
        indices = torch.randperm(num_mini_batches * mini_batch_size, requires_grad=False, device=self.device)

        # Flatten the data
        observations = self.observations.flatten(0, 1)
        actions = self.actions.flatten(0, 1)
        values = self.values.flatten(0, 1)
        returns = self.returns.flatten(0, 1)
        old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
        advantages = self.advantages.flatten(0, 1)
        old_distribution_params = tuple(p.flatten(0, 1) for p in self.distribution_params)  # type: ignore

        for epoch in range(num_epochs):
            for i in range(num_mini_batches):
````

rsl_rl/storage/rollout_storage.py｜原文件第 241–354 行（含新增中文注释）

````python
                # Select the indices for the mini-batch
                start = i * mini_batch_size
                stop = (i + 1) * mini_batch_size
                batch_idx = indices[start:stop]

                # Yield the mini-batch
                yield RolloutStorage.Batch(
                    observations=observations[batch_idx],  # type: ignore
                    actions=actions[batch_idx],
                    values=values[batch_idx],
                    advantages=advantages[batch_idx],
                    returns=returns[batch_idx],
                    old_actions_log_prob=old_actions_log_prob[batch_idx],
                    old_distribution_params=tuple(p[batch_idx] for p in old_distribution_params),
                )

    # For reinforcement learning with recurrent networks
    # 【解读】循环网络按轨迹生成小批；本课普通 MLP 不走此分支。
    def recurrent_mini_batch_generator(
        self, num_mini_batches: int, num_epochs: int = 8
    ) -> Generator[Batch, None, None]:
        """Yield trajectory mini-batches with masks and recurrent hidden states."""
        if self.training_type != "rl":
            raise ValueError("This function is only available for reinforcement learning training.")
        padded_obs_trajectories, trajectory_masks = split_and_pad_trajectories(self.observations, self.dones)
        mini_batch_size = self.num_envs // num_mini_batches

        for ep in range(num_epochs):
            first_traj = 0
            for i in range(num_mini_batches):
                # Select the indices for the mini-batch
                start = i * mini_batch_size
                stop = (i + 1) * mini_batch_size

                dones = self.dones.squeeze(-1)
                last_was_done = torch.zeros_like(dones, dtype=torch.bool)
                last_was_done[1:] = dones[:-1]
                last_was_done[0] = True
                trajectories_batch_size = torch.sum(last_was_done[:, start:stop])
                last_traj = first_traj + trajectories_batch_size

                # Handle the hidden states
                # Reshape to [num_envs, time, num layers, hidden dim]
                # Original shape: [time, num_layers, num_envs, hidden_dim])
                last_was_done = last_was_done.permute(1, 0)
                # Take only time steps after dones (flattens num envs and time dimensions),
                # take a batch of trajectories and finally reshape back to [num_layers, batch, hidden_dim]
                if self.saved_hidden_state_a is not None:
                    hidden_state_a_batch = [
                        saved_hidden_state.permute(2, 0, 1, 3)[last_was_done][first_traj:last_traj]
                        .transpose(1, 0)
                        .contiguous()
                        for saved_hidden_state in self.saved_hidden_state_a
                    ]
                    # Remove the tuple for GRU
                    hidden_state_a_batch = (
                        hidden_state_a_batch[0] if len(hidden_state_a_batch) == 1 else hidden_state_a_batch
                    )
                else:
                    hidden_state_a_batch = None
                if self.saved_hidden_state_c is not None:
                    hidden_state_c_batch = [
                        saved_hidden_state.permute(2, 0, 1, 3)[last_was_done][first_traj:last_traj]
                        .transpose(1, 0)
                        .contiguous()
                        for saved_hidden_state in self.saved_hidden_state_c
                    ]
                    hidden_state_c_batch = (
                        hidden_state_c_batch[0] if len(hidden_state_c_batch) == 1 else hidden_state_c_batch
                    )
                else:
                    hidden_state_c_batch = None

                # Yield the mini-batch
                yield RolloutStorage.Batch(
                    observations=padded_obs_trajectories[:, first_traj:last_traj],  # type: ignore
                    actions=self.actions[:, start:stop],
                    values=self.values[:, start:stop],
                    advantages=self.advantages[:, start:stop],
                    returns=self.returns[:, start:stop],
                    old_actions_log_prob=self.actions_log_prob[:, start:stop],
                    old_distribution_params=tuple(p[:, start:stop] for p in self.distribution_params),  # type: ignore
                    hidden_states=(hidden_state_a_batch, hidden_state_c_batch),  # type: ignore
                    masks=trajectory_masks[:, first_traj:last_traj],
                )

                first_traj = last_traj

    # 【解读】保存循环网络的隐藏状态；本课 MLP 无需使用。
    def _save_hidden_states(self, hidden_states: tuple[HiddenState, HiddenState]) -> None:
        """Save recurrent hidden states to the rollout storage."""
        if hidden_states == (None, None):
            return
        # Make a tuple out of GRU hidden states to match the LSTM format
        if hidden_states[0] is not None:
            hidden_state_a = hidden_states[0] if isinstance(hidden_states[0], tuple) else (hidden_states[0],)
        if hidden_states[1] is not None:
            hidden_state_c = hidden_states[1] if isinstance(hidden_states[1], tuple) else (hidden_states[1],)
        # Initialize hidden states if needed
        if self.saved_hidden_state_a is None and hidden_states[0] is not None:
            self.saved_hidden_state_a = [
                torch.zeros(self.observations.shape[0], *hidden_state_a[i].shape, device=self.device)
                for i in range(len(hidden_state_a))
            ]
        if self.saved_hidden_state_c is None and hidden_states[1] is not None:
            self.saved_hidden_state_c = [
                torch.zeros(self.observations.shape[0], *hidden_state_c[i].shape, device=self.device)
                for i in range(len(hidden_state_c))
            ]
        # Copy the states
        if hidden_states[0] is not None:
            for i in range(len(hidden_state_a)):
                self.saved_hidden_state_a[i][self.step].copy_(hidden_state_a[i])  # type: ignore
        if hidden_states[1] is not None:
            for i in range(len(hidden_state_c)):
                self.saved_hidden_state_c[i][self.step].copy_(hidden_state_c[i])  # type: ignore
````


#### 13.1.14 early_stopping.py：选模与停止：用验证成绩挑模型

定期运行独立验收，记录最佳 checkpoint，并在合格后长期无明显提升时提前停止。

路径：src/mjlab_microduck/early_stopping.py；原文件 359 行；原源码 SHA-256：a2a001fc4dd4c5cf4bca076f5cecff188599e6cff4527921d50b5741b615fd86。

先看这里：

1. EarlyStoppingConfig 规定验证频率和耐心次数；默认每 500 轮验证，至少训练 1,500 轮。

2. 模型比较先看是否合格，再看最差 case 通过率，再看平均前进速度误差；不能只看训练奖励。

3. 必须已有合格模型才会因平台期停下；验证报错不消耗耐心，训练继续。

src/mjlab_microduck/early_stopping.py｜原文件第 1–120 行（含新增中文注释）

````python
"""Validation-driven early stopping for the project's single-GPU runner.

The third-party learning loop is left intact. An instance-level logger hook
runs validation after an update; a private exception ends that loop cleanly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


@dataclass(frozen=True)
# 【解读】验证和提前停止参数；启用后才参与训练。
class EarlyStoppingConfig:
    interval: int = 500
    min_iterations: int = 1500
    patience: int = 4
    min_pass_improvement: float = 0.03
    min_error_improvement: float = 0.005
    eval_envs: int = 16
    eval_seconds: float = 20.0
    seeds: tuple[int, ...] = (123, 456, 789)
    speeds: tuple[float, ...] = (0.0, 0.08, 0.12, 0.15)
    tracking_std: float = 0.06
    timeout: float = 900.0

    # 【解读】配置创建完成后检查参数是否合法。
    def __post_init__(self):
        if self.interval <= 0 or self.min_iterations < 0 or self.patience <= 0:
            raise ValueError("Early stop requires interval > 0, min-iterations >= 0, patience > 0.")
        if self.eval_envs <= 0 or not math.isfinite(self.eval_seconds) or self.eval_seconds <= 2:
            raise ValueError("Early stop requires eval-envs > 0 and eval-seconds > 2.")
        for value in (self.min_pass_improvement, self.min_error_improvement):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Early-stop improvement thresholds must be finite and nonnegative.")
        if self.min_pass_improvement > 1:
            raise ValueError("Early-stop pass improvement must be <= 1.")
        if not math.isfinite(self.tracking_std) or self.tracking_std <= 0:
            raise ValueError("Early stop requires tracking-std > 0.")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Early stop requires a finite timeout > 0.")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Early-stop validation seeds must be nonempty and unique.")
        if not self.speeds or len(set(self.speeds)) != len(self.speeds) or any(
                not math.isfinite(speed) or speed < 0 for speed in self.speeds):
            raise ValueError("Early-stop speeds must be unique, finite and nonnegative.")

    # 【解读】把对象整理成能写入 JSON 的字典。
    def to_dict(self) -> dict:
        result = asdict(self)
        result.update(seeds=list(self.seeds), speeds=list(self.speeds))
        return result

    # 【解读】提取验证环境数、时长、种子和速度等条件，供续训核对。
    def protocol(self) -> dict:
        return {key: self.to_dict()[key] for key in (
            "eval_envs", "eval_seconds", "seeds", "speeds", "tracking_std")}


@dataclass(frozen=True)
# 【解读】保存最差通过率、平均速度误差以及是否合格。
class ValidationScore:
    worst_pass_rate: float
    mean_walking_error: float | None
    qualified: bool

    # 【解读】配置创建完成后检查参数是否合法。
    def __post_init__(self):
        if not math.isfinite(self.worst_pass_rate) or not 0 <= self.worst_pass_rate <= 1:
            raise ValueError("Validation score requires a finite pass rate in [0, 1].")
        if self.mean_walking_error is not None and (
                not math.isfinite(self.mean_walking_error) or self.mean_walking_error < 0):
            raise ValueError("Validation score requires a nonnegative finite speed error.")
        if not isinstance(self.qualified, bool):
            raise ValueError("Validation qualification must be boolean.")

    # 【解读】先比合格状态，再比最差通过率，最后比速度误差。
    def better_than(self, other: ValidationScore) -> bool:
        if self.qualified != other.qualified:
            return self.qualified
        if abs(self.worst_pass_rate - other.worst_pass_rate) > 1e-10:
            return self.worst_pass_rate > other.worst_pass_rate
        return self.mean_walking_error is not None and (
            other.mean_walking_error is None or self.mean_walking_error < other.mean_walking_error)


# 【解读】核对 checkpoint 和验证条件，再把报告转换成可比较的分数。
def score_report(report: dict, cfg: EarlyStoppingConfig, checkpoint: Path) -> ValidationScore:
    if Path(report["checkpoint"]).resolve() != checkpoint.resolve():
        raise ValueError("Validation report names a different checkpoint.")
    if not math.isclose(report["tracking_std"], cfg.tracking_std):
        raise ValueError("Validation report has a different tracking std.")
    cases = report.get("cases") or []
    expected = {(seed, speed) for seed in cfg.seeds for speed in cfg.speeds}
    actual = {(case["seed"], case["target_speed_m_s"]) for case in cases}
    if actual != expected or len(cases) != len(expected):
        raise ValueError("Validation report does not cover the configured seeds and speeds.")
    rates = []
    for case in cases:
        rate = case["pass_rate"]
        if not isinstance(rate, (int, float)) or not math.isfinite(rate) or not 0 <= rate <= 1:
            raise ValueError("Validation pass rates must be finite values in [0, 1].")
        if case["num_trials"] != cfg.eval_envs or abs(case["trial_seconds"] - cfg.eval_seconds) > 0.021:
            raise ValueError("Validation report has different trial count or duration.")
        rates.append(float(rate))
    error_cases = [case for case in cases if case["target_speed_m_s"] > 0] or cases
    errors = [case.get("forward_speed_mae_m_s") for case in error_cases]
    error = None
    if all(value is not None and math.isfinite(value) and value >= 0 for value in errors):
        error = sum(errors) / len(errors)
    qualified = all(rate >= 0.9 for rate in rates)
    if report.get("passed") is not qualified:
        raise ValueError("Validation report's pass flag contradicts its case pass rates.")
    return ValidationScore(min(rates), error, qualified)


# 【解读】保存最佳模型、验证历史和连续无提升次数。
class EarlyStoppingState:
    """Pure metric comparison; errors do not consume patience."""

    # 【解读】创建对象并准备配置、状态或缓存；self 表示这个对象本身。
    def __init__(self, config: EarlyStoppingConfig):
        self.config = config
````

src/mjlab_microduck/early_stopping.py｜原文件第 121–240 行（含新增中文注释）

````python
        self.best: dict | None = None
        self.reference: ValidationScore | None = None
        self.no_improvement_count = 0
        self.last_validation_iteration = -1
        self.evaluation_failures = 0
        self.history: list[dict] = []
        self.stop_reason: str | None = None
        self.stop_iteration: int | None = None

    # 【解读】根据轮数和验证间隔判断是否需要验收。
    def should_validate(self, iteration: int) -> bool:
        return (iteration > self.last_validation_iteration and iteration % self.config.interval == 0
                and (iteration > 0 or self.config.min_iterations == 0))

    # 【解读】记录成绩；已有合格模型且长期没有明显提升时请求停止。
    def observe(self, iteration: int, score: ValidationScore, checkpoint: Path,
                report: Path, sha256: str, elapsed: float) -> bool:
        if iteration <= self.last_validation_iteration:
            return False
        if self.best is None or score.better_than(ValidationScore(**self.best["score"])):
            self.best = {"checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": sha256,
                         "validation_report": str(report.resolve()), "score": asdict(score)}
        best = ValidationScore(**self.best["score"])
        reference = self.reference
        meaningful = reference is None or (best.qualified and not reference.qualified)
        if reference is not None:
            gain = best.worst_pass_rate - reference.worst_pass_rate
            meaningful |= gain > 0 and gain + 1e-10 >= self.config.min_pass_improvement
            if best.worst_pass_rate + 1e-10 >= reference.worst_pass_rate and best.mean_walking_error is not None:
                error_gain = (reference.mean_walking_error - best.mean_walking_error
                              if reference.mean_walking_error is not None else math.inf)
                meaningful |= error_gain > 0 and error_gain + 1e-10 >= self.config.min_error_improvement
        if meaningful:
            self.reference = best
            self.no_improvement_count = 0
        elif iteration + 1 >= self.config.min_iterations and best.qualified:
            self.no_improvement_count += 1
        else:
            self.no_improvement_count = 0
        self.last_validation_iteration = iteration
        self.history.append({"iteration": iteration, "score": asdict(score),
                             "meaningful_improvement": meaningful,
                             "no_improvement_count": self.no_improvement_count,
                             "report": str(report.resolve()), "seconds": elapsed})
        return (iteration + 1 >= self.config.min_iterations and best.qualified
                and self.no_improvement_count >= self.config.patience)

    # 【解读】记录验证报错，不增加无提升的耐心计数。
    def record_error(self, iteration: int, error: str, elapsed: float) -> None:
        self.evaluation_failures += 1
        self.history.append({"iteration": iteration, "error": error, "seconds": elapsed})

    # 【解读】把对象整理成能写入 JSON 的字典。
    def to_dict(self) -> dict:
        return {"version": 1, "config": self.config.to_dict(),
                "validation_protocol": self.config.protocol(), "best": self.best,
                "reference": asdict(self.reference) if self.reference is not None else None,
                "no_improvement_count": self.no_improvement_count,
                "last_validation_iteration": self.last_validation_iteration,
                "evaluation_failures": self.evaluation_failures, "history": self.history,
                "stop_reason": self.stop_reason, "stop_iteration": self.stop_iteration}

    # 【解读】验证旧记录和当前条件一致后恢复选模历史。
    def restore(self, payload: dict, iteration: int) -> bool:
        if (payload.get("version") != 1 or payload.get("validation_protocol") != self.config.protocol()
                or payload["last_validation_iteration"] > iteration):
            return False
        best = payload.get("best")
        if best is not None:
            if not Path(best["checkpoint"]).is_file() or not Path(best["validation_report"]).is_file():
                return False
            ValidationScore(**best["score"])
        reference = ValidationScore(**payload["reference"]) if payload.get("reference") else None
        for name in ("no_improvement_count", "evaluation_failures"):
            if not isinstance(payload[name], int) or payload[name] < 0:
                raise ValueError("Invalid early-stopping resume counters.")
        if not isinstance(payload["history"], list):
            raise ValueError("Invalid early-stopping resume history.")
        self.best, self.reference = best, reference
        self.no_improvement_count = payload["no_improvement_count"]
        self.last_validation_iteration = payload["last_validation_iteration"]
        self.evaluation_failures = payload["evaluation_failures"]
        self.history = payload["history"]
        if payload["config"] != self.config.to_dict():
            self.no_improvement_count = 0
            self.reference = ValidationScore(**best["score"]) if best else None
        return True


# 【解读】先写临时 JSON，再替换目标文件，减少写一半的情况。
def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


# 【解读】内部停止信号，用来正常结束训练循环。
class _EarlyStopRequested(Exception):
    pass


# 【解读】在现有训练器外加验证挂钩，不重写第三方 PPO 循环。
def make_early_stopping_runner(base_class: type, config: EarlyStoppingConfig,
                               evaluator_script: Path) -> type:
    evaluator_script = evaluator_script.resolve()
    if not evaluator_script.is_file():
        raise FileNotFoundError(evaluator_script)

    # 【解读】训练器扩展：每次更新后按间隔验证，并持久化最佳模型。
    class EarlyStoppingRunner(base_class):
        # 【解读】创建对象并准备配置、状态或缓存；self 表示这个对象本身。
        def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
            super().__init__(env, train_cfg, log_dir, device, **kwargs)
            if self.is_distributed or not str(device).startswith("cuda"):
                raise ValueError("Automatic early stopping requires single-GPU CUDA training.")
            if log_dir is None:
                raise ValueError("Automatic early stopping requires a training log directory.")
            self._early_stop = EarlyStoppingState(config)
            self._early_stop_root = Path(log_dir).resolve()
            self._last_saved_key = None
            self._persist_early_stop()

        # 【解读】为每个 checkpoint 生成对应的选模状态文件路径。
        def _snapshot_path(self, checkpoint: Path) -> Path:
            return checkpoint.parent / "early_stop" / f"state_{checkpoint.stem}.json"

        # 【解读】保存选模历史、checkpoint 快照和最佳模型索引。
        def _persist_early_stop(self, checkpoint: Path | None = None) -> None:
            payload = self._early_stop.to_dict()
            _write_json(self._early_stop_root / "early_stop/state.json", payload)
            if checkpoint is not None:
````

src/mjlab_microduck/early_stopping.py｜原文件第 241–359 行（含新增中文注释）

````python
                _write_json(self._snapshot_path(checkpoint), payload)
            if self._early_stop.best is not None:
                _write_json(self._early_stop_root / "best_checkpoint.json", {
                    **self._early_stop.best,
                    "qualified": self._early_stop.best["score"]["qualified"],
                    "validation_protocol": config.protocol(),
                })

        # 【解读】把网络参数或训练状态写入 checkpoint。
        def save(self, path, infos=None):
            checkpoint = Path(path).resolve()
            key = (str(checkpoint), self.current_learning_iteration)
            if infos is None and key == self._last_saved_key:
                return
            super().save(path, infos)
            self._last_saved_key = key
            self._persist_early_stop(checkpoint)

        # 【解读】从 checkpoint 恢复网络参数或训练状态。
        def load(self, path, *args, **kwargs):
            result = super().load(path, *args, **kwargs)
            snapshot = self._snapshot_path(Path(path).resolve())
            if snapshot.is_file():
                try:
                    restored = self._early_stop.restore(json.loads(snapshot.read_text()),
                                                         self.current_learning_iteration)
                    print(f"[EARLY STOP] {'Restored history' if restored else 'Reset history'}: {snapshot}", flush=True)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    self._early_stop = EarlyStoppingState(config)
                    print(f"[EARLY STOP] Invalid resume metadata; using fresh history: {error}", flush=True)
            self._persist_early_stop()
            return result

        # 【解读】暂停更新，保存当前模型并运行独立验收；错误时记录后继续训练。
        def _validate_checkpoint(self, iteration: int) -> None:
            checkpoint = self._early_stop_root / f"model_{iteration}.pt"
            self.save(str(checkpoint))
            report_path = self._early_stop_root / "early_stop" / f"validation_{iteration}.json"
            log_path = report_path.with_suffix(".log")
            command = [sys.executable, str(evaluator_script), "--checkpoint-file", str(checkpoint),
                       "--tracking-std", str(config.tracking_std), "--num-envs", str(config.eval_envs),
                       "--seconds", str(config.eval_seconds), "--output", str(report_path),
                       "--seeds", *map(str, config.seeds), "--speeds", *map(str, config.speeds)]
            print(f"[EARLY STOP] Validating model_{iteration}.pt; training updates paused; log: {log_path}", flush=True)
            started = time.monotonic()
            try:
                report_path.unlink(missing_ok=True)
                with log_path.open("w") as output:
                    process = subprocess.run(command, cwd=evaluator_script.parent.parent,
                                             stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                             timeout=config.timeout, check=False,
                                             env={**os.environ, "PYTHONUNBUFFERED": "1"})
                if process.returncode not in (0, 2):
                    raise ValueError(f"Evaluator exited {process.returncode}; see {log_path}")
                report = json.loads(report_path.read_text())
                score = score_report(report, config, checkpoint)
                checksum = report["checkpoint_sha256"]
                if not isinstance(checksum, str) or len(checksum) != 64 or any(
                        character not in "0123456789abcdef" for character in checksum):
                    raise ValueError("Validation report has no valid checkpoint SHA256.")
                if (process.returncode == 0) != score.qualified:
                    raise ValueError("Evaluator exit code contradicts its report.")
                elapsed = time.monotonic() - started
            except (OSError, ValueError, TypeError, KeyError, subprocess.TimeoutExpired) as error:
                elapsed = time.monotonic() - started
                self._early_stop.record_error(iteration, str(error), elapsed)
                self._persist_early_stop(checkpoint)
                print(f"[EARLY STOP] Validation failed; patience unchanged; training continues: {error}", flush=True)
                if self.logger.writer is not None:
                    self.logger.writer.add_scalar("Validation/evaluation_error", 1, iteration)
                return
            stop = self._early_stop.observe(iteration, score, checkpoint, report_path,
                                            checksum, elapsed)
            self._persist_early_stop(checkpoint)
            if self.logger.writer is not None:
                values = {"Validation/worst_pass_rate": score.worst_pass_rate,
                          "Validation/qualified": int(score.qualified),
                          "Validation/seconds": elapsed, "Validation/evaluation_error": 0,
                          "EarlyStopping/no_improvement_count": self._early_stop.no_improvement_count}
                if score.mean_walking_error is not None:
                    values["Validation/mean_forward_speed_mae"] = score.mean_walking_error
                for name, value in values.items():
                    self.logger.writer.add_scalar(name, value, iteration)
            print(f"[EARLY STOP] iteration={iteration}, pass_min={score.worst_pass_rate:.4f}, "
                  f"speed_mae={score.mean_walking_error}, qualified={score.qualified}, "
                  f"patience={self._early_stop.no_improvement_count}/{config.patience}", flush=True)
            if stop:
                raise _EarlyStopRequested()

        # 【解读】运行采样和更新循环；提前停止扩展会在原循环外加验证。
        def learn(self, *args, **kwargs):
            original_log = self.logger.log

            # 【解读】先写训练日志，再决定是否运行一次验证。
            def log_and_validate(*log_args, **log_kwargs):
                original_log(*log_args, **log_kwargs)
                iteration = int(log_kwargs["it"])
                final_iteration = log_kwargs.get("total_it") == iteration + 1
                if self._early_stop.should_validate(iteration) or (
                        final_iteration and iteration > self._early_stop.last_validation_iteration):
                    self._validate_checkpoint(iteration)

            self.logger.log = log_and_validate
            try:
                result = super().learn(*args, **kwargs)
            except _EarlyStopRequested:
                self.save(str(self._early_stop_root / f"model_{self.current_learning_iteration}.pt"))
                self.logger.stop_logging_writer()
                self._early_stop.stop_reason = "validation_plateau"
                self._early_stop.stop_iteration = self.current_learning_iteration
                self._persist_early_stop()
                print(f"[EARLY STOP] Stopped normally at iteration {self.current_learning_iteration}; "
                      f"best: {self._early_stop.best['checkpoint']}", flush=True)
                return None
            finally:
                self.logger.log = original_log
            qualified = self._early_stop.best is not None and self._early_stop.best["score"]["qualified"]
            self._early_stop.stop_reason = ("max_iterations_reached" if qualified
                                           else "max_iterations_reached_not_qualified")
            self._early_stop.stop_iteration = self.current_learning_iteration
            self._persist_early_stop()
            return result

    return EarlyStoppingRunner
````


#### 13.1.15 evaluate_walk.py：量化验收：检查能否连续走完

加载 checkpoint，在指定速度和随机种子下测连续存活、速度误差和左右脚交替。

路径：scripts/evaluate_walk.py；原文件 190 行；原源码 SHA-256：18defffbcfb6b67d514921f983a018f5c664af28bdc4109daf0c5994882062db。

先看这里：

1. alive 一旦变成 False 就不再恢复；摔倒后的新一局不能拼接进原试验。

2. 先预热 2 秒；前进时速度误差和侧移误差不超过 0.03 m/s，角速度绝对均值不超过 0.2 rad/s。

3. 非零速度还要求每脚至少 3 次有效落地、至少 4 次交替；每个 case 至少 90% 试验通过才合格。

4. 退出码 0 是验收合格，2 是验收完成但不合格；其他报错与这两种结果分开处理。

scripts/evaluate_walk.py｜原文件第 1–120 行（含新增中文注释）

````python
"""Evaluate forward walking without stitching together episodes after falls.

Suggested lesson criteria are reported for each command and random seed.
Exit 0: every case reaches 90% passing trials; exit 2: evaluation completed
but the policy did not meet the criteria. Runtime errors propagate separately.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

from walk_lesson import BASE_TASK, make_lesson_env


# 【解读】测一个速度与种子组合；每个环境只统计第一次连续试验。
def evaluate_case(checkpoint: Path, *, speed: float, seed: int, num_envs: int,
                  seconds: float, tracking_std: float) -> dict:
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg
    from mjlab_microduck.tasks import MicroduckOnPolicyRunner

    cfg = make_lesson_env(play=True, speed_min=speed, speed_max=speed,
                          standing_fraction=0.0, tracking_std=tracking_std)
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    dt = cfg.sim.mujoco.timestep * cfg.decimation
    steps = round(seconds / dt)
    # The evaluation window ends before the environment's normal time limit.
    # Any reset within this window is a failed uninterrupted trial.
    cfg.episode_length_s = (steps + 1) * dt
    warmup = round(2.0 / dt)
    agent = load_rl_cfg(BASE_TASK)
    raw = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
    try:
        runner = MicroduckOnPolicyRunner(env, asdict(agent), device="cuda:0")
        runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True,
                    map_location="cuda:0")
        policy = runner.get_inference_policy(device="cuda:0")
        obs, _ = env.reset()
        feet = raw.scene["feet_ground_contact"]
        if feet.data.last_air_time is None or feet.data.last_air_time.shape != (num_envs, 2):
            raise RuntimeError("Expected air-time tracking for the two foot contact sensors.")

        alive = torch.ones(num_envs, dtype=torch.bool, device="cuda:0")
        durations = torch.zeros(num_envs, device="cuda:0")
        sums = torch.zeros((num_envs, 4), device="cuda:0")
        samples = torch.zeros(num_envs, device="cuda:0")
        foot_steps = torch.zeros((num_envs, 2), dtype=torch.long, device="cuda:0")
        alternations = torch.zeros(num_envs, dtype=torch.long, device="cuda:0")
        previous_foot = torch.full((num_envs,), -1, dtype=torch.long, device="cuda:0")
        with torch.inference_mode():
            for step in range(steps):
                # Read state before step(), which automatically resets done envs.
                robot = raw.scene["robot"]
                velocity = robot.data.root_link_lin_vel_b
                yaw_rate = robot.data.root_link_ang_vel_b[:, 2]
                if step >= warmup:
                    values = torch.stack((velocity[:, 0],
                                          (velocity[:, 0] - speed).abs(),
                                          velocity[:, 1].abs(), yaw_rate.abs()), dim=1)
                    sums += torch.where(alive[:, None], values, 0.0)
                    samples += alive
                durations += alive * dt
                obs, _, dones, _ = env.step(policy(obs))
                # 【解读】本次试验一旦结束就永久失败，自动重置后的新一局不能接着算。
                alive &= ~dones.bool()
                contact = feet.compute_first_contact(dt)
                landing = contact & (feet.data.last_air_time >= 0.08) & alive[:, None]
                foot_steps += landing
                single_landing = landing.sum(dim=1) == 1
                foot = landing.long().argmax(dim=1)
                alternations += single_landing & (previous_foot >= 0) & (foot != previous_foot)
                previous_foot = torch.where(single_landing, foot, previous_foot)
                if not alive.any().item():
                    break

        means = sums / samples.clamp_min(1)[:, None]
        speed_limit = 0.02 if speed == 0 else 0.03
        motion_ok = ((means[:, 1] <= speed_limit) &
                     (means[:, 2] <= speed_limit) & (means[:, 3] <= 0.2))
        gait_ok = torch.ones_like(alive) if speed == 0 else (
            (foot_steps >= 3).all(dim=1) & (alternations >= 4)
        )
        # 【解读】连续活到结束、确实采到数据、速度合格、步态合格，缺一不可。
        passed = alive & (samples > 0) & motion_ok & gait_ok
        total_samples = samples.sum().item()
        summary_means = (sums.sum(dim=0) / max(total_samples, 1)).tolist()
        if not total_samples:
            summary_means = [None] * 4
        rows = []
        for index, (duration, average, count, feet_count, switches, survived, ok) in enumerate(zip(
                durations.tolist(), means.tolist(), samples.tolist(), foot_steps.tolist(),
                alternations.tolist(), alive.tolist(), passed.tolist())):
            rows.append({
                "environment": index, "completed_without_reset": survived,
                "first_trial_seconds": duration,
                "mean_forward_speed_m_s": average[0] if count else None,
                "forward_speed_mae_m_s": average[1] if count else None,
                "lateral_speed_mae_m_s": average[2] if count else None,
                "mean_absolute_yaw_rate_rad_s": average[3] if count else None,
                "completed_swings_per_foot": feet_count,
                "alternations": switches, "passed": ok,
            })
        return {
            "seed": seed, "target_speed_m_s": speed, "num_trials": num_envs,
            "trial_seconds": steps * dt, "warmup_seconds": warmup * dt,
            "sampled_environments": int((samples > 0).sum().item()),
            "survival_rate": alive.float().mean().item(),
            "mean_forward_speed_m_s": summary_means[0],
            "forward_speed_mae_m_s": summary_means[1],
            "lateral_speed_mae_m_s": summary_means[2],
            "mean_absolute_yaw_rate_rad_s": summary_means[3],
            "mean_swings_per_foot": foot_steps.float().mean(dim=0).tolist(),
            "mean_alternations": alternations.float().mean().item(),
            "passing_trials": int(passed.sum().item()),
````

scripts/evaluate_walk.py｜原文件第 121–190 行（含新增中文注释）

````python
            "pass_rate": passed.float().mean().item(),
            "meets_suggested_criteria": bool(passed.float().mean().item() >= 0.9),
            "trials": rows,
        }
    finally:
        env.close()


# 【解读】读取验收条件，逐个速度与种子运行试验，写出 JSON 报告。
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-name", default="xgoduck_walk_full")
    parser.add_argument("--checkpoint-file", type=Path)
    parser.add_argument("--tracking-std", type=float, default=0.06)
    parser.add_argument("--seeds", type=int, nargs="+", default=[123])
    parser.add_argument("--speeds", type=float, nargs="+", default=[0.0, 0.08, 0.12, 0.15])
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.num_envs <= 0 or not math.isfinite(args.seconds) or args.seconds <= 2.0:
        parser.error("Require num-envs > 0 and seconds > 2 (the warmup is 2 seconds).")
    if not math.isfinite(args.tracking_std) or args.tracking_std <= 0:
        parser.error("Require a finite tracking-std > 0.")
    if any(not math.isfinite(speed) or speed < 0 for speed in args.speeds):
        parser.error("Require finite nonnegative speeds.")
    if args.experiment_name in ("", ".", "..") or Path(args.experiment_name).name != args.experiment_name:
        parser.error("experiment-name must be a single directory name.")

    import torch
    from mjlab_microduck.play_hook import find_latest_checkpoint

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Evaluation requires a GPU.")
    checkpoint = args.checkpoint_file or find_latest_checkpoint(
        Path("logs/rsl_rl") / args.experiment_name
    )
    checkpoint = checkpoint.resolve(strict=True)
    print(f"[EVAL] GPU: {torch.cuda.get_device_name(0)}; checkpoint: {checkpoint}", flush=True)
    cases = []
    # Resolve the checkpoint once, so multiple seeds test the same policy even
    # when training writes new checkpoints concurrently.
    for seed in args.seeds:
        for speed in args.speeds:
            case = evaluate_case(checkpoint, speed=speed, seed=seed,
                                 num_envs=args.num_envs, seconds=args.seconds,
                                 tracking_std=args.tracking_std)
            cases.append(case)
            print("EVAL_CASE " + json.dumps({k: v for k, v in case.items() if k != "trials"},
                                          allow_nan=False), flush=True)
    report = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "device": "cuda:0", "tracking_std": args.tracking_std,
        "criteria": {"minimum_pass_rate": 0.9, "walking_speed_mae_m_s": 0.03,
                     "standing_speed_mae_m_s": 0.02, "yaw_rate_mae_rad_s": 0.2,
                     "minimum_swings_per_foot": 3, "minimum_alternations": 4,
                     "minimum_swing_seconds": 0.08},
        "passed": all(case["meets_suggested_criteria"] for case in cases),
        "cases": cases,
    }
    seed_label = "_".join(str(seed) for seed in args.seeds)
    output = args.output or checkpoint.with_name(f"{checkpoint.stem}_eval_seeds_{seed_label}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"[EVAL] {'PASS' if report['passed'] else 'FAIL'}; report: {output}", flush=True)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
````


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
