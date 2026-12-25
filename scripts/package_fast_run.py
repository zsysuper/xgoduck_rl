"""Collect the fast-run implementation, data, evidence and a verifiable ZIP."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect(source, destination):
    """Copy sources while keeping environment and repository caches out."""
    if not source.exists():
        raise FileNotFoundError(source)
    if source.is_dir():
        for path in sorted(source.rglob("*")):
            relative = path.relative_to(source)
            if any(part in {".git", "__pycache__", ".venv", ".pytest_cache",
                            ".ruff_cache", ".mypy_cache"} for part in relative.parts):
                continue
            if path.is_file() and path.suffix not in {".pyc", ".pyo"}:
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts/xgoduck_fast_run")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/xgoduck_fast_run_delivery")
    parser.add_argument("--checkpoint", required=True, help="Exported run-relative checkpoint path")
    parser.add_argument("--model-dir", default="checkpoint1600")
    parser.add_argument("--require-passed", action="store_true")
    args = parser.parse_args()
    artifact = args.artifacts.resolve()
    model = artifact / args.model_dir
    cpu = json.loads((model / "onnx_validation.json").read_text())
    export = json.loads((model / "policy.json").read_text())
    gpu_path = model / "gpu_validation.json"
    gpu = json.loads(gpu_path.read_text()) if gpu_path.is_file() else {"passed": False}
    checkpoint = artifact / "training/runs" / args.checkpoint
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if export["checkpoint_sha256"] != sha256(checkpoint):
        raise ValueError("Export and selected checkpoint do not match")
    if export["onnx_sha256"] != sha256(model / "policy.onnx"):
        raise ValueError("Export and ONNX checksum do not match")
    if cpu["policy_sha256"] != export["onnx_sha256"]:
        raise ValueError("CPU report does not describe this ONNX")
    speeds = {round(case["speed_command_m_s"], 2) for case in cpu["cases"]}
    seeds = {speed: {case["seed"] for case in cpu["cases"]
                     if round(case["speed_command_m_s"], 2) == speed} for speed in speeds}
    passed = (cpu["passed"] and gpu["passed"] and {0.3, 0.4, 0.5} <= speeds
              and all(len(seeds[speed]) >= 5 for speed in (.3, .4, .5))
              and all(case["duration_s"] >= 30 for case in cpu["cases"]))
    if args.require_passed and not passed:
        raise ValueError("Selected ONNX has not passed full simulation validation")
    # Keep a self-contained project so every original relative path still works.
    inputs = ["LICENSE", "README.md", "pyproject.toml", "uv.lock", "src", "vendor/bam",
              ".trae/environments/run.json",
              "scripts/build_fast_run_reference.py", "scripts/fast_run.py",
              "scripts/play_fast_run_onnx.py", "scripts/view_fast_run.py",
              "scripts/package_fast_run.py", "scripts/plot_fast_run.py",
              "scripts/render_fast_run.py", "scripts/verify_fast_run_materials.py",
              "scripts/render_fast_run_guide.py",
              "scripts/verify_fast_run_parity.py", "scripts/motion_editor_core.py",
              "scripts/motion_balance.py", "scripts/motion_editor.py",
              "scripts/motion_editor_client.py", "scripts/motion_editor_client.js",
              "scripts/motion_editor.css", "scripts/requirements-motion-editor.txt",
              "scripts/motion_editor_glass/editor-glass.js",
              "scripts/motion_editor_glass/editor-glass.js.LEGAL.txt",
              "scripts/motion_editor_glass/LICENSE"]
    staging = args.output_dir.resolve()
    if not (staging / "README.md").is_file():
        raise FileNotFoundError(f"Write the detailed guide first: {staging / 'README.md'}")
    staging.mkdir(parents=True, exist_ok=True)
    for relative in inputs:
        collect(ROOT / relative, staging / "project" / relative)
    for path in sorted((ROOT / "motions").glob("xgoduck*run*.json")):
        collect(path, staging / "project/motions" / path.name)
    collect(ROOT / "motions/xgoduck_fast_run_reference.npz",
            staging / "project/motions/xgoduck_fast_run_reference.npz")
    collect(artifact, staging / "project/artifacts/xgoduck_fast_run")
    run_checkpoints = {
        run.name: sorted((p.name for p in run.glob("model_*.pt")),
                         key=lambda name: int(name.removeprefix("model_").removesuffix(".pt")))
        for run in sorted((artifact / "training/runs").iterdir()) if run.is_dir()
    }
    status = {"status": "simulation_passed" if passed else "training_snapshot_not_accepted",
                "selected_checkpoint": args.checkpoint, "training_envs": 2048,
                "target_speed_m_s": .5, "onnx_sha256": export["onnx_sha256"],
                "checkpoint_sha256": export["checkpoint_sha256"],
                "reference_sha256": export["reference_sha256"],
                "cpu_passed": cpu["passed"], "gpu_passed": gpu["passed"],
                "gpu_report_available": gpu_path.is_file(), "hardware_tested": False,
                "available_checkpoints": run_checkpoints,
                "snapshot_at": datetime.now(timezone.utc).isoformat(),
                "model_directory": f"project/artifacts/xgoduck_fast_run/{args.model_dir}",
                "note": "A frozen materials snapshot; the GPU training process continues independently."}
    (staging / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    excluded = {"manifest.json", "materials.zip", "materials.zip.sha256", "file_index.csv"}
    files = [{"path": str(p.relative_to(staging)), "bytes": p.stat().st_size,
              "sha256": sha256(p)} for p in sorted(staging.rglob("*"))
             if p.is_file() and p.name not in excluded]
    with (staging / "file_index.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(files)
    index = staging / "file_index.csv"
    files.append({"path": "file_index.csv", "bytes": index.stat().st_size, "sha256": sha256(index)})
    manifest = {"format": 2, **status, "files": files}
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    output = staging / "materials.zip"
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(staging.rglob("*")):
            if path.is_file() and path.name not in {"materials.zip", "materials.zip.sha256"}:
                archive.write(path, str(path.relative_to(staging.parent)))
    with zipfile.ZipFile(output) as archive:
        invalid = archive.testzip()
        if invalid:
            raise ValueError(f"ZIP checksum failed: {invalid}")
    for item in files:
        if sha256(staging / item["path"]) != item["sha256"]:
            raise ValueError(f"Manifest checksum failed: {item['path']}")
    digest = sha256(output)
    (staging / "materials.zip.sha256").write_text(f"{digest}  materials.zip\n")
    print(json.dumps({"directory": str(staging), "archive": str(output), "sha256": digest,
                      "files": len(files), "bytes": output.stat().st_size,
                      "status": manifest["status"]}, indent=2))


if __name__ == "__main__":
    main()
