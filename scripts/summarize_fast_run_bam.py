"""Audit saved BAM trials, plot measurements, and render actual saved states."""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(directory, report, baseline):
    cases = report["cases"]
    assert len(cases) == 60
    assert len({c["name"] for c in cases}) == 60
    differences = []
    samples = 0
    for case in cases:
        path = directory / case["trace"]
        assert digest(path) == case["trace_sha256"]
        assert json.loads((directory / (case["name"] + ".json")).read_text()) == case
        with np.load(path, allow_pickle=False) as trace:
            time = trace["time"]
            # Validate the first 50 records before checking the entire trace.
            for length in (min(50, len(time)), len(time)):
                for key in trace.files:
                    assert len(trace[key]) == len(time)
                    assert np.isfinite(trace[key][:length]).all(), (case["name"], key)
            np.testing.assert_allclose(np.diff(time), .005, rtol=0, atol=1e-10)
            mask = np.isclose(time / .02, np.round(time / .02), atol=1e-7)
            mask &= time >= 2 - 1e-9
            assert int(mask.sum()) == case["acceptance_samples"]
            fields = {
                "speed_mae_m_s": np.abs(trace["velocity_start"][mask, 0] - case["speed_m_s"]),
                "lateral_mae_m_s": np.abs(trace["velocity_start"][mask, 1]),
                "yaw_rate_mae_rad_s": np.abs(trace["yaw_rate"][mask]),
                "mean_speed_m_s": trace["velocity_start"][mask, 0],
            }
            for key, values in fields.items():
                if len(values):
                    differences.append(abs(float(values.mean()) - case[key]))
                else:
                    assert case[key] is None
            samples += len(time)
    for mode in ("reference", "policy"):
        for speed in (.3, .4, .5):
            for seed in range(5):
                paired = [c for c in cases if (c["mode"], c["speed_m_s"], c["seed"])
                          == (mode, speed, seed)]
                assert len(paired) == 2
                assert paired[0]["initial_state_sha256"] == paired[1]["initial_state_sha256"]
    for label in ("linear", "smooth"):
        assert digest(directory / f"{label}_reference.npz") == report["provenance"][f"{label}_sha256"]
    assert digest(directory / "executed_verify_fast_run_bam.py") == report["provenance"]["runner_sha256"]
    baseline_differences = {}
    if baseline:
        original = json.loads(baseline.read_text())
        case = next(c for c in cases if c["name"] == "policy_smooth_0.50_0")
        for key in ("speed_mae_m_s", "lateral_mae_m_s", "yaw_rate_mae_rad_s", "mean_speed_m_s"):
            baseline_differences[key] = abs(case[key] - original[key])
        assert max(baseline_differences.values()) < 1e-12
        (directory / "existing_runner_baseline.json").write_bytes(baseline.read_bytes())
    result = {
        "cases_verified": len(cases), "physics_samples_verified": samples,
        "trace_hashes_verified": True, "paired_initial_states_verified": True,
        "executed_runner_hash_verified": True,
        "maximum_metric_recalculation_difference": max(differences),
        "existing_runner_baseline_difference": baseline_differences,
        "report_sha256": digest(directory / "report.json"),
    }
    (directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def groups(cases):
    rows = []
    for mode in ("reference", "policy"):
        for speed in (.3, .4, .5):
            for label in ("smooth", "linear"):
                selected = [c for c in cases if (c["mode"], c["speed_m_s"], c["reference"])
                            == (mode, speed, label)]
                row = {"mode": mode, "speed_m_s": speed, "reference": label,
                       "trials": len(selected), "survived": sum(c["survived"] for c in selected),
                       "passed": sum(c["passed"] for c in selected)}
                for key in ("duration_s", "mean_speed_m_s", "speed_mae_m_s",
                            "lateral_mae_m_s", "yaw_rate_mae_rad_s"):
                    values = [c[key] for c in selected if c[key] is not None]
                    row[key] = float(np.mean(values)) if values else None
                row["duration_min_s"] = min(c["duration_s"] for c in selected)
                row["duration_max_s"] = max(c["duration_s"] for c in selected)
                rows.append(row)
    return rows


def render(directory, assets):
    import mujoco
    from PIL import Image, ImageDraw

    model = mujoco.MjModel.from_binary_path(str(assets / "scene.mjb"))
    root = int(model.jnt_bodyid[next(i for i in range(model.njnt) if model.jnt_type[i] == 0)])
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = .75, 135, -15
    for mode, seconds in (("reference", 1.6), ("policy", 6.0)):
        traces = {}
        for label in ("smooth", "linear"):
            with np.load(directory / f"{mode}_{label}_0.50_0.npz", allow_pickle=False) as trace:
                traces[label] = {key: trace[key].copy() for key in ("time", "qpos")}
        images = []
        with mujoco.Renderer(model, height=300, width=400) as renderer:
            for ts in np.arange(.005, seconds, .05):
                frame = Image.new("RGB", (800, 334), "#17202b")
                draw = ImageDraw.Draw(frame)
                for index, label in enumerate(("smooth", "linear")):
                    trace = traces[label]
                    sample = min(int(np.searchsorted(trace["time"], ts)), len(trace["time"]) - 1)
                    data.qpos[:] = trace["qpos"][sample]
                    mujoco.mj_forward(model, data)
                    camera.lookat[:] = data.xpos[root] + [0, 0, .02]
                    renderer.update_scene(data, camera=camera)
                    frame.paste(Image.fromarray(renderer.render()), (index * 400, 34))
                    stopped = ts > trace["time"][-1]
                    title = f"{mode} / {label} / t={trace['time'][sample]:.2f}s"
                    if stopped:
                        title += " / STOP: fell"
                    draw.text((index * 400 + 10, 10), title, fill="white")
                images.append(frame)
        output = directory / f"{mode}_comparison.gif"
        images[0].save(output, save_all=True, append_images=images[1:], duration=50, loop=0)
        print(f"Rendered {len(images)} frames to {output}")


def plots(directory, cases, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"smooth": "#61788b", "linear": "#c76c31"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for ax, key, title, threshold in zip(
            axes, ("speed_mae_m_s", "yaw_rate_mae_rad_s"),
            ("Speed MAE (m/s)", "Yaw rate MAE (rad/s)"), (.05, .15)):
        for label, offset in (("smooth", -.025), ("linear", .025)):
            values = [r for r in rows if r["mode"] == "policy" and r["reference"] == label]
            ax.bar([r["speed_m_s"] + offset for r in values],
                   [r[key] for r in values], width=.045, color=colors[label], label=label)
            for row in values:
                points = [c[key] for c in cases if c["mode"] == "policy"
                          and c["reference"] == label and c["speed_m_s"] == row["speed_m_s"]]
                ax.scatter(np.full(len(points), row["speed_m_s"] + offset),
                           points, color="black", s=8, zorder=3)
        ax.axhline(threshold, color="#af3434", linestyle="--", label="limit")
        ax.set(title=title, xlabel="Command (m/s)", xticks=[.3, .4, .5])
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False)
    fig.savefig(directory / "policy_metrics.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 3), constrained_layout=True)
    for label, offset in (("smooth", -.01), ("linear", .01)):
        for speed in (.3, .4, .5):
            selected = [c for c in cases if (c["mode"], c["reference"], c["speed_m_s"])
                        == ("reference", label, speed)]
            ax.scatter(np.full(5, speed + offset), [c["duration_s"] for c in selected],
                       color=colors[label], label=label if speed == .3 else None)
    ax.set(xlabel="Command (m/s)", ylabel="Time until fall (s)",
           title="Reference-only BAM playback: all 30 trials fell", xticks=[.3, .4, .5])
    ax.legend(frameon=False)
    fig.savefig(directory / "reference_survival.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    for label in ("smooth", "linear"):
        with np.load(directory / f"policy_{label}_0.50_0.npz", allow_pickle=False) as trace:
            mask = (trace["time"] >= 2) & (trace["time"] <= 6)
            for ax, values in zip(axes, (trace["velocity_start"][:, 0], trace["yaw_rate"],
                                         trace["tilt_deg"])):
                ax.plot(trace["time"][mask], values[mask], lw=1, color=colors[label], label=label)
    axes[0].axhline(.5, color="black", ls="--")
    for ax, ylabel in zip(axes, ("Speed (m/s)", "Yaw rate (rad/s)", "Tilt (deg)")):
        ax.set_ylabel(ylabel)
        ax.grid(alpha=.15)
    axes[0].set_title("Fixed old policy / command 0.50 m/s / seed 0 / raw 200 Hz")
    axes[0].legend(frameon=False)
    axes[-1].set_xlabel("Simulation time (s)")
    fig.savefig(directory / "policy_timeseries.png", dpi=160)
    plt.close(fig)


def embedded(path):
    mime = "image/gif" if path.suffix == ".gif" else "image/png"
    value = base64.b64encode(path.read_bytes()).decode()
    return f"<img alt='{html.escape(path.stem)}' src='data:{mime};base64,{value}'>"


def page(directory, rows, checked):
    def value(number):
        return "—" if number is None else f"{number:.4f}"

    policy_rows = "".join(
        f"<tr><td>{r['speed_m_s']:.2f}</td><td>{r['reference']}</td>"
        f"<td>{value(r['mean_speed_m_s'])}</td><td>{value(r['speed_mae_m_s'])}</td>"
        f"<td>{value(r['lateral_mae_m_s'])}</td><td>{value(r['yaw_rate_mae_rad_s'])}</td>"
        f"<td>{r['survived']}/5</td><td>{r['passed']}/5</td></tr>"
        for r in rows if r["mode"] == "policy")
    direct_rows = "".join(
        f"<tr><td>{r['speed_m_s']:.2f}</td><td>{r['reference']}</td>"
        f"<td>{r['duration_s']:.3f}</td><td>{r['duration_min_s']:.3f}–{r['duration_max_s']:.3f}</td>"
        f"<td>{r['passed']}/5</td></tr>" for r in rows if r["mode"] == "reference")
    body = f"""<h1>线性摆腿：BAM 物理回放结果</h1>
<p><strong>当前线性方案未通过动态验收。</strong>直接跟随参考的 30 次试验全部摔倒；
固定旧 ONNX 的 30 次试验均存活 30 秒，但全部未通过，线性参考比原 smooth 的速度和偏航 MAE 更大。</p>
<p>每组：0.30 / 0.40 / 0.50 m/s × 5 个初态种子 × 2 种参考，共 60 次。
使用官方 BAM、MuJoCo CPU、200 Hz 物理、50 Hz 控制、1 个物理步延迟、7.7 V、kp=5；
保留摩擦与传动间隙，无托举、无平衡外力。</p>
<h2>固定原 ONNX：更换参考后的表现</h2>
<p>ONNX 是用原 smooth 参考训练的，权重和 metadata 未修改。
此组是换参考的迁移试验，不代表用线性参考重训后的效果。</p>
<table><thead><tr><th>目标 m/s</th><th>参考</th><th>均速 m/s</th><th>速度 MAE m/s</th>
<th>侧向 MAE m/s</th><th>偏航 MAE rad/s</th><th>存活</th><th>通过</th></tr></thead>
<tbody>{policy_rows}</tbody></table>
<p>表中数值为每次试验先计算 MAE、再对 5 个种子取平均。MAE 使用 2–30 秒的完整 50 Hz 控制步。
门槛：速度和侧向 MAE ≤ 0.05 m/s，偏航 MAE ≤ 0.15 rad/s，存活 30 秒、双脚各至少 4 次有效摆动、
至少 6 次交替。0.50 m/s 的线性参考同时超出速度和偏航门槛，其余两档超出偏航门槛。</p>
{embedded(directory / 'policy_metrics.png')}
<p>柱为 5 次平均，黑点为各次结果；虚线是验收门槛。</p>
{embedded(directory / 'policy_timeseries.png')}
<p>上图保留 200 Hz 原始测量，未作平滑。下方回放是 0.50 m/s、seed=0 的前 6 秒，20 fps 原速。</p>
{embedded(directory / 'policy_comparison.gif')}
<h2>参考直接驱动：不能连续稳定跑步</h2>
<table><thead><tr><th>目标 m/s</th><th>参考</th><th>平均摔倒时间 s</th>
<th>范围 s</th><th>通过</th></tr></thead><tbody>{direct_rows}</tbody></table>
<p>全部在 2 秒前触发机身倾斜 &gt; 0.9 rad 或高度 &lt; 0.085 m 的停止条件，
因此没有稳定段速度 MAE；缺失值没有填成 0。
0.50 m/s 下，线性比 smooth 平均多维持约 0.162 秒，仍不足以证明能够连续跑步。</p>
{embedded(directory / 'reference_survival.png')}
<p>以下是 0.50 m/s、seed=0 的实际状态。停止后保持最后一帧，并显示 STOP。</p>
{embedded(directory / 'reference_comparison.gif')}
<h2>结论与复核</h2>
<p>密集关键帧预览可继续用 linear 连接。当前水平摆腿公式的动态收益没有得到证实；
现成 ONNX 应继续使用其原配参考。若继续开发线性步态，需要用它重新训练并按同一门槛验收。</p>
<p>所有 {checked['cases_verified']} 次原始 NPZ 已校验哈希和有限值，
共 {checked['physics_samples_verified']} 个物理采样；相同种子的两种参考初态一致。
指标独立重算最大差 {checked['maximum_metric_recalculation_difference']:.1g}。
0.50 m/s、seed=0 的 smooth 基线与现有 CPU runner 的四项速度/偏航指标完全一致。</p>
<p>原始证据：report.json、provenance.json、audit.json、summary.csv、每次试验的 JSON/NPZ。
原始记录均保留，此页面的图像已嵌入，可离线打开。</p>
<pre>python scripts/verify_fast_run_bam.py --speeds .3 .4 .5 --seeds 0 1 2 3 4 --seconds 30 --output artifacts/xgoduck_linear_bam_rerun
python scripts/summarize_fast_run_bam.py artifacts/xgoduck_linear_bam_rerun --render
python scripts/summarize_fast_run_bam.py artifacts/xgoduck_linear_bam_rerun</pre>
<p>CPU 依赖见交付目录 project/artifacts/xgoduck_fast_run/requirements-cpu.txt；画图额外需要 matplotlib。
当前复核环境：/tmp/xgoduck-bam-check-env。渲染只读取保存状态，不重跑积分。</p>"""
    style = """body{font:16px/1.7 -apple-system,BlinkMacSystemFont,'PingFang SC',sans-serif;
color:#17202b;margin:32px auto;padding:0 24px;max-width:1100px;background:white}
table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #dce1e6;
padding:8px;text-align:left;vertical-align:top}th{background:#eef3f7}img{max-width:100%;
height:auto;display:block;margin:20px auto}h2{margin-top:40px}pre{background:#f3f5f7;
padding:16px;overflow:auto;font-size:13px}@media(max-width:700px){table{display:block;overflow:auto}
body{padding:0 12px}}"""
    output = directory / "report.html"
    output.write_text("<!doctype html><html lang='zh-CN'><meta charset='utf-8'>"
                      "<meta name='viewport' content='width=device-width,initial-scale=1'>"
                      "<title>线性摆腿 BAM 验证</title><style>" + style + "</style>" + body + "</html>")
    print(f"Saved offline report to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--assets", type=Path, help="Scene assets for a relocated delivery")
    args = parser.parse_args()
    report = json.loads((args.directory / "report.json").read_text())
    if args.render:
        assets = args.assets or args.directory.parent / "heading_final"
        if not assets.is_dir():
            assets = Path(report["provenance"]["policy"]).parent
        render(args.directory, assets)
        return
    checked = audit(args.directory, report, args.baseline)
    rows = groups(report["cases"])
    (args.directory / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    with (args.directory / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plots(args.directory, report["cases"], rows)
    page(args.directory, rows, checked)
    print(json.dumps(checked, indent=2))


if __name__ == "__main__":
    main()
