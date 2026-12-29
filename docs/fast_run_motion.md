# 小鸭子快速跑步：实施与验收

**最新动作修改：**脚的水平摆动已恢复原来的五次smooth：`smooth = 10*u**3-15*u**4+6*u**5`、`x = stride*(2*smooth-1)`；主目录与交付副本均重新生成6档×60相位NPZ、21帧cycle和92帧full。NPZ采样点及JSON关键帧之间仍用线性插值。本次没有重训，现成模型及其原配参考保持原样。

**此前线性动作的 BAM 对照已完成，未通过，现已恢复smooth。**0.30/0.40/0.50 m/s、每档5个初态种子，两种参考各跑直接驱动和固定原ONNX两组，共60次。直接驱动全部在0.825–1.970秒因倾斜停止；固定原ONNX全部存活30秒，但线性参考的速度和偏航MAE更大，30次均未通过。

| 目标速度（m/s） | 原smooth速度MAE（m/s） | 线性速度MAE（m/s） | 原smooth偏航MAE（rad/s） | 线性偏航MAE（rad/s） |
| --- | --- | --- | --- | --- |
| 0.30 | 0.0127 | 0.0207 | 0.1909 | 0.2434 |
| 0.40 | 0.0161 | 0.0380 | 0.2200 | 0.2688 |
| 0.50 | 0.0437 | 0.0813 | 0.2694 | 0.4328 |

表中为固定原ONNX、每次取2–30秒完整50Hz控制步后，再对5次取平均。200Hz原始状态、初态配对、哈希与现有CPU runner基线核验见[回放报告](../artifacts/xgoduck_linear_bam_validation/report.html)。无托举、无外力，保留官方BAM摩擦、间隙和延迟；模型未重训，换参考组不能代表线性重训效果。现成ONNX继续配套原参考；密集关键帧预览仍可用linear连接。

**已授权的当前改造：**偏航成本权重4；航向奖励权重2、尺度0.25rad。环境重置后记录起步朝向，速度重采样保持该朝向；前向/侧向速度奖励和验证转到起步方向坐标系。Actor在65:67新增`sin(start_heading-current_heading)`和`cos(start_heading-current_heading)`，维度67；Critic维度79，ONNX观测协议v2。使用显式warm-start迁移旧2999策略，重置优化器和迭代；物理参数、动作参考和Viser库保持原状。下面旧参数与结果作为历史记录。

完整物料与最新逐步操作指南已集中在 [`artifacts/xgoduck_fast_run_delivery/README.md`](../artifacts/xgoduck_fast_run_delivery/README.md)，网页阅读版为同目录`guide.html`。该目录含独立项目副本、动作/训练/导出/验证数据和`manifest.json`文件清单。以下保留旧协议v1的最初方案与历史结果；当前改造、训练进度和验收状态以交付目录README及`manifest.json`中的`heading_revision`为准。

**最新结果：**2048环境的1000轮航向训练已完成，最终检查点`20261228_144717_heading/model_999.pt`。每档2048环境、30秒GPU评估中，0.30m/s通过2046/2048，0.40与0.50m/s均未通过；ONNX的15次CPU回放全部存活30秒但均因偏航超标未通过。最终六件套、原始报告和回放保存在交付目录`project/artifacts/xgoduck_fast_run/heading_final/`，目前不能作为已通过0.50m/s直行验收的模型。

**目标：**按用户最新要求，以2048个并行环境训练独立快速前进动作，目标速度提高到0.50 m/s；导出ONNX，并使用导出的模型验证连续运动。速度和实际脚部接触决定最终结论，不能用关键帧名称代替动态跑步证据。

**交付要求：**整理本次动作的全部物料，记录从动作设计、产物生成、物理检查、奖励/观测配置、每阶段训练、检查点选择，到ONNX导出和实测验收的完整细节与命令。原有动作和中间检查点保留，最终交付包只包含可复现本次动作所需文件。

**调整方案：**速度参考库覆盖0.50 m/s。0.60秒周期在高速下IK误差达5.8 mm；0.48秒周期出现4.9 mm脚底穿地，均舍弃。采用0.40秒周期，IK误差0.054 mm，最低脚底0.67 mm。训练采用2048环境，转向惩罚从0.1提高到1.5，避免用绕圈代替快速前进。参考最大关节速度45.8 rad/s较高，因此必须由BAM动态仿真核验实际动作。Viser使用原生多环境开关，不修改其显示逻辑。

**架构：**生成0.40秒周期的14关节参考动作与脚部轨迹；PPO读取IMU、编码器、上一动作、参考角度和阶段，输出受限关节残差。MuJoCo Warp使用仓库HLS1910 BAM执行器、摩擦和传动间隙。ONNX包含观测归一化和参考加残差转换，输出14个绝对关节目标，单独的CPU回放验证导出结果。

**环境：**Mac完成动作生成和CPU回放；已有SSH目标`gpu`提供NVIDIA L4 / 24 GB。远程独立目录为`~/xgoduck_runs/fast_run_20261224_6b2d2673`，不修改其它训练目录。训练模型和验收产物保存到`artifacts/xgoduck_fast_run/`。本任务不提交或推送Git。

## 文件

| 文件 | 职责 |
| --- | --- |
| `scripts/build_fast_run_reference.py` | 生成新关键帧、求解腿部IK、检查限位与穿地、保存速度参考库 |
| `src/mjlab_microduck/fast_run_reference.py` | NumPy参考库格式和周期插值；训练与CPU推理共用 |
| `src/mjlab_microduck/tasks/xgoduck_fast_run.py` | 参考指令、观测、残差控制、奖励、终止与独立任务配置；任务ID为`Mjlab-FastRun-XgoDuck` |
| `src/mjlab_microduck/tasks/__init__.py` | 注册新任务，不修改现有任务配置 |
| `scripts/fast_run.py` | 配置、短训、正式训练、固定检查点评估和ONNX导出 |
| `scripts/play_fast_run_onnx.py` | ONNX CPU物理回放、速度/倾角/接触验收和动图导出 |
| `scripts/view_fast_run.py` | mjlab原生Viser，查看真实PPO物理回放并切换检查点 |
| `docs/fast_run_motion.md` | 本方案、运行方法和最终实测证据 |

## 执行顺序

- [x] 生成0.40秒周期、覆盖0–0.50 m/s的参考角度及脚部目标；原有run动作JSON保持不变。
- [x] 插值采样检查有限数值、关节限位、周期边界、脚底高度与IK误差，输出检查报告。
- [x] 接入独立任务：50 Hz策略、200 Hz物理，参考角度加受限残差；训练不使用编辑器外部平衡控制。
- [x] 以32个环境执行100步物理检查，确认观测与控制维度、奖励有限、重置和周期连续。
- [x] 使用L4启动2048环境训练；从model_1000.pt接续，增加2000轮，目标0.20–0.50 m/s。
- [ ] 固定检查点，多初始种子与不同速度各连续30秒；摔倒立即计失败，不拼接自动重置后的轨迹。
- [ ] 导出ONNX，对照PyTorch输出并在CPU MuJoCo实际积分；记录外力、接触、速度和倾角。
- [ ] 交付ONNX、参考数据、推理脚本、动作JSON、验证报告和实际回放动图。

## 初始参数

| 项目 | 初始设计 |
| --- | --- |
| 周期 | 0.40秒，左右腿错开半周期，周期频率2.5 Hz |
| 前进速度 | 参考库覆盖0、0.12、0.20、0.30、0.40、0.50 m/s；指令连续插值 |
| 单脚支撑比例 | 0.45；短暂无支撑时不施加托举力 |
| 摆腿抬高 | 约25 mm，脚底碰撞网格检查决定实际高度 |
| 残差 | 每关节最多0.45 rad，同时遵守模型限位 |
| 奖励 | 速度、朝向、身体稳定、参考关节/脚轨迹、脚接触时序；惩罚力矩和动作突变 |
| 终止 | 非有限状态、身体过低或倾斜过大；正常超时单独记录 |

## 验收

最终测试指令0.30、0.40、0.50 m/s，每次连续30秒，前2秒为起步期。GPU每个速度至少32个扰动初始环境，至少90%通过；CPU用导出的ONNX、至少5个种子独立积分。通过要求：不摔倒，速度MAE≤0.05 m/s，侧向MAE≤0.05 m/s，偏航角速度MAE≤0.15 rad/s，每脚至少4次有效摆动，交替落地至少6次。摔倒后不拼接重置轨迹。记录净位移和双脚腾空时长；没有腾空时称为快速迈步。导出前后100组相同输入的目标角度差须小于1e-5 rad。最终以ONNX实际物理回放结果交付。

**MAE（平均绝对误差）：**每次实际值减目标值，取绝对值后再平均，单位与被测量相同。速度目标0.50 m/s、实际0.40和0.60 m/s时，平均速度虽为0.50，MAE仍为0.10 m/s。侧向速度和偏航角速度的目标均为0；偏航MAE单位为rad/s，表示转动速度误差，不是航向角误差。公式、例子与统计范围见[教程第9.1节](../artifacts/xgoduck_fast_run_delivery/README.md#mae-explanation)。

## 执行记录

- 已确认L4空闲，12 CPU，远程个人目录可用；Mac无CUDA。
- GPU依赖首次更换镜像触发跨平台wheel的403；改用原锁文件`uv sync --frozen`，保留完整安装日志，不修改本地锁文件。
- 参考库：31个循环关键帧、132个完整动作关键帧；IK最大误差0.054 mm，最低脚底0.67 mm；关节限位和周期插值均通过。此检查不代替动态仿真验收。
- 正式训练第一阶段：2048并行环境、2000轮PPO、每轮24步，速度从0.12逐步扩至0.30 m/s。训练检查点单独留存，评估失败时不覆盖合格模型。
- 用户先要求1024，随后改回2048；当前执行2048环境和0.50 m/s。已停止上一阶段，保留model_1000.pt作为接续起点。
- 600轮的0.20 m/s指令在GPU32试次和CPU ONNX3试次均完成30秒，无摔倒；CPU平均机身前向速度约0.178 m/s，但存在绕圈，因此仍未按直行标准交付。
- 本轮训练目录：`logs/rsl_rl/xgoduck_fast_run/20261224_234936_fast`；实际参数回读为2048环境、24步/轮、0.20–0.50 m/s、500轮速度课程、yaw_weight=1.5。参考文件SHA256：`7101bccd9c415aedfda71e194bc260a173692ec240ffac9bb8433fd09a7b2221`。
- model_1200.pt的32环境×30秒评估：0.20 m/s平均速度0.1753 m/s、全部存活，但偏航角速度MAE=0.5235 rad/s；0.50 m/s全部未存活，均未通过。结果保存在`artifacts/xgoduck_fast_run/training/eval_1200.json`，不作为最终模型。
- Viser预览已从32改为2048环境，页面原生Environment范围为0–2047，Hide others未选。检查点回调按数字升序提供列表，与原生Use Latest取最后一项的规则一致；浏览器实测从model_1400.pt切换到当时最新model_1600.pt，服务日志确认加载。只调整启动参数和回调，不修改Viser库。

## 运行命令

当前训练预览：`http://127.0.0.1:8098/`。使用原生Viser的Pause/Play、单步和重置；Checkpoints页签可同步并加载最新检查点。当前预览为训练中的检查点，不代表最终ONNX验收通过。训练和预览共享L4时可能低于实时播放速度。

启动操作已保存在`.trae/environments/run.json`；需要本机SSH别名`gpu`和上述独立训练目录。已运行时直接访问页面，避免重复绑定8098端口。

在仓库根目录生成动作：

```bash
.viewer-venv/bin/python scripts/build_fast_run_reference.py
```

在CUDA训练环境安装仓库依赖后运行：

```bash
uv sync --frozen
uv run python scripts/fast_run.py config --num-envs 32 --speed-min .2 --speed-max .5
uv run python scripts/fast_run.py train --num-envs 2048 --iterations 2000 \
  --speed-min .2 --speed-max .5 --curriculum-iterations 500 --yaw-weight 1.5 \
  --checkpoint logs/rsl_rl/xgoduck_fast_run/20261224_231647_fast/model_1000.pt
```

以上接续命令使用本次保留的model_1000.pt；从零训练时去掉`--checkpoint`，训练轮数和最终结果需要重新核验。输出目录含时间戳，不能预先假定最新检查点合格。新目录的model编号接续1000，每200轮保存一次；计划最后编号3000。

CPU回放只需Python 3.12、MuJoCo、ONNX Runtime、NumPy、SciPy、Pillow和colorama；脚本使用仓库官方BAM源码，不依赖PyTorch或CUDA：

```bash
python scripts/play_fast_run_onnx.py --speeds .3 .4 .5 --seconds 30 --seeds 0 1 2 3 4
python scripts/play_fast_run_onnx.py --speeds .5 --seconds 10 --seeds 0 --gif artifacts/xgoduck_fast_run/playback.gif
```

## ONNX接口

输入为`observations`，形状`[1,65]`、float32。推理50 Hz，输入按下表拼接并裁剪至[-10,10]；位置和速度均为舵机主轴加传动间隙轴，IMU和速度使用机身坐标系。

| 区间 | 内容 |
| --- | --- |
| 0:3 | IMU角速度 × 0.25 |
| 3:6 | 单位重力方向 |
| 6:20 | 14关节编码器角度减home |
| 20:34 | 14关节编码器速度 × 0.05 |
| 34:48 | 上一步ONNX返回的last_action |
| 48:62 | 当前参考角度减home |
| 62:64 | sin(2πphase)、cos(2πphase) |
| 64:65 | 当前前进速度指令，单位m/s |

输出`joint_targets`为`[1,14]`绝对编码器目标角度（rad），`last_action`为`[1,14]`受限残差，必须回填下一步输入。关节顺序保存在ONNX元数据。观测归一化、参考加残差、关节限位均已包含在ONNX中。

参考phase每0.40秒循环；起步前0.60秒将参考角度从home线性混合到周期目标，并对速度指令做同样混合。CPU脚本完整实现该输入协议；部署时须保留reference.npz，不能把本模型直接送入其它任务的观测接口。

## 动作怎样从设计变成训练数据

1. **载入机器人。**生成器读取`src/mjlab_microduck/robot/xgoduck/scene_walk.xml`及其网格，从STAND/home关键帧取得14关节home、限位、脚部位置和朝向。训练使用`XGODUCK_WALK_ROBOT_CFG`，含传动间隙轴；这与编辑器直接摆姿态的模型用途不同。
2. **设计足端轨迹。**每个速度生成60相位样本。左腿局部相位`phase`，右腿为`(phase+0.5)%1`。支撑段占45%，摆动段占55%。脚部前后半幅`stride = speed*PERIOD*duty/2`，0.50 m/s时为45 mm，总范围90 mm。支撑段用`x = stride*(1-2*local/duty)`从前向后移动；摆动段先算`u = (local-duty)/(1-duty)`，再算`smooth = 10*u**3-15*u**4+6*u**5`、`x = stride*(2*smooth-1)`前摆，`z = lift_height*math.sin(math.pi*u)**1.5`抬脚。水平轨迹已恢复五次smooth；密集采样后的回放仍用线性，起跑准备与收腿仍用五次到位过渡。逐项推导见[教程第2课](../artifacts/xgoduck_fast_run_delivery/README.md#run-design-principles)，与编辑器插值的区别见[第2.6节④](../artifacts/xgoduck_fast_run_delivery/README.md#smooth-selection)。
3. **求关节角。**根高度设0.130 m，颈部相对home前倾6°；每腿优化hip_yaw、hip_roll、hip_pitch、knee、ankle五个关节。`least_squares`最小化`[120×位置误差, 旋转误差]`，关节边界收紧0.002 rad，最多150次函数评估；后续相位使用前一帧解作为初值。
4. **保存参考。**`motions/xgoduck_fast_run_reference.npz`包含6个速度库，每库60帧。joint_pos为`[6,60,14]`，feet_pos_b为`[6,60,2,3]`，contacts为`[6,60,2]`，另有home、limits、joint_names、period、root_height和version。相位周期插值，速度在相邻库之间线性插值。
5. **保存编辑器动作。**`xgoduck_fast_run_cycle.json`为0.50 m/s的21帧完整周期，首尾一致。`xgoduck_fast_run_full.json`为92帧、2.8秒：0–0.4秒起跑准备，0.4–2.0秒四周期，2.0–2.6秒收腿，2.8秒站立保持。预览跑步段间隔20 ms，写出前通过编辑器解析校验。它们用于检查姿态和编辑，不直接作为训练标签。
6. **检查运动学。**采样11个速度、各121个相位，核对数值、限位和周期边界；逐脚网格检查最低脚底。报告见`reference_validation.json`，完整数值见`reference_samples.csv`，设计参数及关节顺序见`motion_design.json`。运动学通过不能证明舵机能准确跟随。

## PPO具体训练什么

每个环境独立积分机器人和地面接触。一次PPO采样是`2048×24=49152`个环境步，50 Hz策略对应每环境0.48秒；每个策略步执行4个200 Hz物理子步。2048表示并行世界数量，与Viser显示几个机器人无关。

Actor只读上表65维可部署观测；Critic增加机身线速度3维、根高度1维、双脚相对位置6维、脚接触2维，共77维。Actor/Critic隐藏层均为128→128→64。Actor输出14维高斯动作，推理取均值，裁剪到[-1,1]；绝对目标为`参考角度+0.45×动作`，再裁剪关节限位。

PPO参数：learning_rate=0.001，4轮更新，4个mini-batch，entropy_coef=0.005；初始动作std=0.5，接续训练会恢复已训练std和optimizer。完整参数以训练目录`params/agent.yaml`为准。速度每10秒或重置时采样，前500轮将速度上限从0.20线性升到0.50；每次起步的0.60秒内同时渐入参考和速度指令。

| 奖励项 | 实际计算 / 权重 |
| --- | --- |
| 前向与侧向速度 | exp(-((vx-指令)/0.12)²-(vy/0.08)²)；5 |
| 直立 | exp(-水平重力方向平方和/0.06)；2 |
| 高度 | exp(-((高度-0.130)/0.025)²)；1 |
| 参考关节 | exp(-角度误差平方均值/0.09)；1 |
| 足端参考 | exp(-双脚位置误差平方和均值/0.0012)；1 |
| 接触阶段 | 1-实际/参考接触误差均值；0.7 |
| 有效摆动 | 落地前腾空时长0.08–0.40秒；0.5 |
| 力矩 | 力矩平方和；-0.001 |
| 动作变化 | 当前/上一动作差平方和；-0.05 |
| 偏航速度 | 机身z角速度平方；-1.5 |
| 失败 | 非超时终止；-5 |

名义物理训练保留reset_base、reset_robot_joints、reset_passive_joints、reset_action_history；关闭随机推力和其它domain randomization。BAM电压7.7 V、固件kp=5、延迟1个物理步、实际摩擦与传动间隙保留。没有编辑器托举、PID平衡外力或轨迹强制位移。`--robust`启用原始机器人扰动参数，须另行验证，不默认算作已训练。

## 固定检查点、导出及CPU复核

1. 从训练目录选择具体`model_N.pt`，用`evaluate`在GPU验证；不同速度独立报告，不能用平均奖励代替验收。
2. 用`export`加载同一检查点和观测归一化器，将归一化、网络、参考加残差及限位合并入ONNX。保存`policy.onnx`、`policy.json`、`scene.mjb`、`initial_state.npz`、`reference.npz`、`bam.json`。导出对比100组输入，并记录检查点/参考/ONNX的SHA256。
3. CPU加载编译的同一个MuJoCo场景，按原始初值重置，使用官方BAM控制器；编码器读主轴加传动间隙，反电动势使用主轴速度。策略50 Hz，物理200 Hz，延迟1步，上一动作回填观测。
4. 每次CPU试验保存`trace_速度_种子.npy`、`cpu_states_速度_种子.npz`和`onnx_validation.json`。trace列依次为时间、根位置xyz、机身速度xyz、倾角、左右接触；states含qpos/qvel/力矩/观测/动作/参考及初始8个子步，可复核导出后的实际积分。
5. 导出真实回放GIF；Viser加载同一合格检查点。使用mjlab原生`ViserPlayViewer`、Pause/Play、Reset、Checkpoints、All envs；`--num-envs`控制预览批次数，默认2048，与训练数量保持一致。当前播放检查点的独立物理回放，并非训练进程实时状态。

CPU对齐过程曾发现并修正：BAM构造时`mj_setConst`恢复qpos0，需恢复初值；自由根模型的摩擦efc索引需使用DOF ID；IMU角速度应使用`mjOBJ_XBODY`机身坐标；每个控制步积分后刷新一次`mj_forward`；重置时BAM和delay history先写零目标。修正只用于匹配真实训练物理，没有施加额外平衡力。

## 物料清单与复现边界

| 物料 | 用途 |
| --- | --- |
| 本文及源脚本/任务代码 | 完整流程、实现、命令、观测协议 |
| 原始XML、STL、BAM源码、许可证、pyproject.toml、uv.lock | 重新生成动作和CUDA训练的依赖 |
| 两个动作JSON、参考NPZ、设计JSON、逐帧CSV、运动学报告 | 动作设计所有数值，可编辑和检查 |
| training_request.json、env.yaml、agent.yaml、训练日志、TensorBoard事件 | 实际启动参数和学习过程 |
| 接续起点与选定检查点.pt | 继续训练、重新导出 |
| ONNX及六项运行文件、GPU/CPU验证报告、状态数据、回放GIF | 导出模型和独立运行证据 |
| manifest.json | 逐文件大小与SHA256、验收状态、选定检查点 |

本次交付的“可用”指上述MuJoCo+BAM仿真验收通过；本次没有连接实体机器人，真机部署仍需核对IMU轴向、关节编码器零位、固件控制周期及电压。最终999候选及其ONNX保留在交付目录`heading_final/`，尚未通过0.50m/s直行验收。
