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

    def to_dict(self) -> dict:
        result = asdict(self)
        result.update(seeds=list(self.seeds), speeds=list(self.speeds))
        return result

    def protocol(self) -> dict:
        return {key: self.to_dict()[key] for key in (
            "eval_envs", "eval_seconds", "seeds", "speeds", "tracking_std")}


@dataclass(frozen=True)
class ValidationScore:
    worst_pass_rate: float
    mean_walking_error: float | None
    qualified: bool

    def __post_init__(self):
        if not math.isfinite(self.worst_pass_rate) or not 0 <= self.worst_pass_rate <= 1:
            raise ValueError("Validation score requires a finite pass rate in [0, 1].")
        if self.mean_walking_error is not None and (
                not math.isfinite(self.mean_walking_error) or self.mean_walking_error < 0):
            raise ValueError("Validation score requires a nonnegative finite speed error.")
        if not isinstance(self.qualified, bool):
            raise ValueError("Validation qualification must be boolean.")

    def better_than(self, other: ValidationScore) -> bool:
        if self.qualified != other.qualified:
            return self.qualified
        if abs(self.worst_pass_rate - other.worst_pass_rate) > 1e-10:
            return self.worst_pass_rate > other.worst_pass_rate
        return self.mean_walking_error is not None and (
            other.mean_walking_error is None or self.mean_walking_error < other.mean_walking_error)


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


class EarlyStoppingState:
    """Pure metric comparison; errors do not consume patience."""

    def __init__(self, config: EarlyStoppingConfig):
        self.config = config
        self.best: dict | None = None
        self.reference: ValidationScore | None = None
        self.no_improvement_count = 0
        self.last_validation_iteration = -1
        self.evaluation_failures = 0
        self.history: list[dict] = []
        self.stop_reason: str | None = None
        self.stop_iteration: int | None = None

    def should_validate(self, iteration: int) -> bool:
        return (iteration > self.last_validation_iteration and iteration % self.config.interval == 0
                and (iteration > 0 or self.config.min_iterations == 0))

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

    def record_error(self, iteration: int, error: str, elapsed: float) -> None:
        self.evaluation_failures += 1
        self.history.append({"iteration": iteration, "error": error, "seconds": elapsed})

    def to_dict(self) -> dict:
        return {"version": 1, "config": self.config.to_dict(),
                "validation_protocol": self.config.protocol(), "best": self.best,
                "reference": asdict(self.reference) if self.reference is not None else None,
                "no_improvement_count": self.no_improvement_count,
                "last_validation_iteration": self.last_validation_iteration,
                "evaluation_failures": self.evaluation_failures, "history": self.history,
                "stop_reason": self.stop_reason, "stop_iteration": self.stop_iteration}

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


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


class _EarlyStopRequested(Exception):
    pass


def make_early_stopping_runner(base_class: type, config: EarlyStoppingConfig,
                               evaluator_script: Path) -> type:
    evaluator_script = evaluator_script.resolve()
    if not evaluator_script.is_file():
        raise FileNotFoundError(evaluator_script)

    class EarlyStoppingRunner(base_class):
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

        def _snapshot_path(self, checkpoint: Path) -> Path:
            return checkpoint.parent / "early_stop" / f"state_{checkpoint.stem}.json"

        def _persist_early_stop(self, checkpoint: Path | None = None) -> None:
            payload = self._early_stop.to_dict()
            _write_json(self._early_stop_root / "early_stop/state.json", payload)
            if checkpoint is not None:
                _write_json(self._snapshot_path(checkpoint), payload)
            if self._early_stop.best is not None:
                _write_json(self._early_stop_root / "best_checkpoint.json", {
                    **self._early_stop.best,
                    "qualified": self._early_stop.best["score"]["qualified"],
                    "validation_protocol": config.protocol(),
                })

        def save(self, path, infos=None):
            checkpoint = Path(path).resolve()
            key = (str(checkpoint), self.current_learning_iteration)
            if infos is None and key == self._last_saved_key:
                return
            super().save(path, infos)
            self._last_saved_key = key
            self._persist_early_stop(checkpoint)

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

        def learn(self, *args, **kwargs):
            original_log = self.logger.log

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
