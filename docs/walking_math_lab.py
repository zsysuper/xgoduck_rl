"""XgoDuck 教学计算：仅用 Python 标准库，不运行仿真或训练。"""

import math
import statistics


def gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    """一条环境轨迹；dones=1 阻断下一段 episode 的信息。"""
    advantages = [0.0] * len(rewards)
    future_advantage = 0.0
    for t in reversed(range(len(rewards))):
        next_value = last_value if t == len(rewards) - 1 else values[t + 1]
        mask = 1.0 - dones[t]
        delta = rewards[t] + gamma * mask * next_value - values[t]
        future_advantage = delta + gamma * lam * mask * future_advantage
        advantages[t] = future_advantage
    returns = [a + v for a, v in zip(advantages, values)]
    return advantages, returns


def clipped_objective(ratio, advantage, epsilon=0.2):
    clipped_ratio = min(max(ratio, 1.0 - epsilon), 1.0 + epsilon)
    return min(ratio * advantage, clipped_ratio * advantage)


def gaussian_log_density(action, mean, std):
    return -0.5 * ((action - mean) / std) ** 2 - math.log(std) - 0.5 * math.log(2 * math.pi)


def main():
    print("1. 速度评分（目标 0.12 m/s，其他方向速度为零）")
    for vx in (0.0, 0.06, 0.09, 0.12, 0.15):
        scores = [math.exp(-((0.12 - vx) / s) ** 2) for s in (0.22, 0.06)]
        print(f"vx={vx:.2f}: std=.22 → {scores[0]:.4f}; std=.06 → {scores[1]:.4f}")

    print("\n2. 先沿各环境的时间线倒推 GAE")
    a0, r0 = gae([0.1, 0.1, 0.1], [1.0, 1.1, 1.2], [0, 0, 0], 1.3)
    a1, r1 = gae([0.2, -1.0, 0.05], [2.0, 2.1, 0.3], [0, 1, 0], 0.4)
    for env, (adv, ret) in enumerate(((a0, r0), (a1, r1))):
        print(f"env {env}: A={[round(x, 6) for x in adv]}; R={[round(x, 6) for x in ret]}")
    assert math.isclose(a1[1], -3.1)
    assert math.isclose(a1[0], -2.63655)
    assert math.isclose(a0[0], 0.53122302675)

    print("\n3. 展平顺序 (t0,e0),(t0,e1),(t1,e0),(t1,e1),(t2,e0),(t2,e1)")
    flattened = [x for pair in zip(a0, a1) for x in pair]
    mean, std = statistics.mean(flattened), statistics.stdev(flattened)
    normalized = [(x - mean) / (std + 1e-8) for x in flattened]
    print(f"优势均值={mean:.6f}, 样本标准差={std:.6f}")
    print("标准化优势:", [round(x, 6) for x in normalized])

    print("\n4. 对同一个旧动作计算新旧密度比")
    old_logp = gaussian_log_density(0.2, 0.0, 0.2)
    new_logp = gaussian_log_density(0.2, 0.1, 0.2)
    ratio = math.exp(new_logp - old_logp)
    print(f"old_logp={old_logp:.6f}; new_logp={new_logp:.6f}; ratio={ratio:.6f}")

    print("\n5. PPO 的正负优势（这里用 +1、-1 单独观察裁剪）")
    for advantage in (1.0, -1.0):
        for ratio in (0.7, 1.0, 1.3):
            objective = clipped_objective(ratio, advantage)
            print(f"A={advantage:+.1f}, ratio={ratio:.1f}, objective={objective:+.2f}, loss={-objective:+.2f}")
    assert math.isclose(clipped_objective(1.3, 1), 1.2)
    assert math.isclose(clipped_objective(0.7, -1), -0.8)
    assert math.isclose(clipped_objective(1.3, -1), -1.3)

    print("\n6. 串起来：用 env0,t0 的标准化优势和高斯密度比")
    ratio = math.exp(new_logp - old_logp)
    objective = clipped_objective(ratio, normalized[0])
    print(f"A_norm={normalized[0]:.6f}, ratio={ratio:.6f}, objective={objective:.6f}")
    print("\n计算与断言全部通过。以上数字是教学数据，不是模型评估结果。")


if __name__ == "__main__":
    main()
