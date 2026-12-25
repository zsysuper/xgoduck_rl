"""Preview a trained fast-run checkpoint using mjlab's native Viser viewer."""

from pathlib import Path
import argparse
import re

from fast_run import environment, runner_for


def main():
    import viser
    from mjlab.viewer import ViserPlayViewer
    from mjlab.viewer.viser.viewer import CheckpointManager
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=.2)
    parser.add_argument("--port", type=int, default=8098)
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--paused", action="store_true")
    args = parser.parse_args()
    if not args.checkpoint.is_file() or not 0 <= args.speed <= .5 or args.num_envs < 1:
        parser.error("Require an existing checkpoint and speed in [0, .5]")
    raw, env, agent = environment(num_envs=args.num_envs, speed_min=args.speed, speed_max=args.speed, play=True)
    raw.cfg.episode_length_s = 3600.
    origins = raw.scene.env_origins[:, :2]
    center = (origins.amin(dim=0) + origins.amax(dim=0)) / 2
    center_env = int((origins - center).square().sum(dim=1).argmin().item())
    raw.cfg.viewer.env_idx = center_env
    raw.cfg.viewer.distance = .65
    # mjviser uses positive elevation above the ground (unlike MuJoCo's camera).
    raw.cfg.viewer.elevation = 25.
    raw.cfg.viewer.azimuth = 135.
    raw.cfg.viewer.lookat = (0., 0., .025)
    raw.cfg.viewer.origin_type = raw.cfg.viewer.OriginType.ASSET_ROOT
    raw.cfg.viewer.entity_name = "robot"
    runner = runner_for(env, agent, checkpoint=args.checkpoint)
    policy = runner.get_inference_policy(device="cuda:0")
    def checkpoints():
        # Native "Use latest" loads the last entry; supply numeric ascending order.
        files = sorted(args.checkpoint.parent.glob("model_*.pt"),
                       key=lambda p: int(re.search(r"model_(\d+)", p.name)[1]))
        return [(p.name, str(p)) for p in files]
    def load(path):
        checkpoint = args.checkpoint.parent / Path(path).name
        runner.load(str(checkpoint), map_location="cuda:0")
        description.content = description.content.replace(manager.current_name, checkpoint.name)
        return runner.get_inference_policy(device="cuda:0")
    manager = CheckpointManager(current_name=args.checkpoint.name, fetch_available=checkpoints,
                  load_checkpoint=load, run_name="HuskyDuck 快速迈步训练", run_status="训练中")
    server = viser.ViserServer(host="127.0.0.1", port=args.port,
                              label="HuskyDuck · PPO 快速迈步")
    description = server.gui.add_markdown(f"### 快速迈步 · PPO\n当前检查点 **{args.checkpoint.name}**\n\n"
                           f"预览环境 **{raw.num_envs}**；默认中心环境 **#{center_env}**。\n\n"
                           f"目标速度 **{args.speed:.2f} m/s**；MuJoCo + BAM 真实物理。\n\n"
                           "训练中间预览，尚未完成最终 ONNX 验收。")
    print(f"[VISER] http://127.0.0.1:{args.port} checkpoint={args.checkpoint} speed={args.speed} "
          f"num_envs={raw.num_envs} center_env={center_env} camera_elevation={raw.cfg.viewer.elevation}", flush=True)
    try:
        viewer = ViserPlayViewer(env, policy, frame_rate=60., viser_server=server,
                                 checkpoint_manager=manager)
        if args.paused:
            viewer.request_toggle_pause()
        viewer.run()
    finally:
        env.close()
        server.stop()


if __name__ == "__main__":
    main()
