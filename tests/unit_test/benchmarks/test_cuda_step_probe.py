# SPDX-License-Identifier: Apache-2.0
"""Tests for the zero-diff CUDA event and conditional CUPTI kernel probe."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import pytest

import benchmarks.metrics.cuda_step_probe as cuda_probe
from benchmarks.metrics.cuda_step_probe import (
    CapturedStep,
    CudaStepRecorder,
    KernelEvent,
    format_cuda_report,
    load_and_merge_reports,
    parse_group_spec,
    summarize_captured_step,
    wrap_module_targets,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
TARGET_LABEL = "demo.runner:Runner.step"
ReturnT = TypeVar("ReturnT")


class FakeCudaEvent:
    def __init__(self, timestamp_ms: float) -> None:
        self.timestamp_ms = timestamp_ms
        self.completed = False
        self.synced = False


class FakeCudaBackend:
    """Deterministic CUDA event and CUPTI backend whose timings depend on calls."""

    def __init__(self, *, gpu_step_ms: float = 4.5) -> None:
        self.gpu_step_ms = gpu_step_ms
        self.clock_ms = 0.0
        self.capture_count = 0

    def is_available(self) -> bool:
        return True

    def record_event(self) -> object:
        self.clock_ms += self.gpu_step_ms / 2.0
        return FakeCudaEvent(self.clock_ms)

    def event_complete(self, event: object) -> bool:
        assert isinstance(event, FakeCudaEvent)
        return event.completed

    def synchronize_event(self, event: object) -> None:
        assert isinstance(event, FakeCudaEvent)
        event.synced = True
        event.completed = True

    def elapsed_ms(self, start_event: object, end_event: object) -> float:
        assert isinstance(start_event, FakeCudaEvent)
        assert isinstance(end_event, FakeCudaEvent)
        return end_event.timestamp_ms - start_event.timestamp_ms

    def capture_step(
        self, call: Callable[[], ReturnT]
    ) -> tuple[ReturnT, list[KernelEvent]]:
        self.capture_count += 1
        result = call()
        kernels = [
            KernelEvent(
                start_us=1000.0,
                duration_us=1200.0,
                device_index=0,
                stream=7,
                name="nvjet_sm90_gemm",
            ),
            KernelEvent(
                start_us=2700.0,
                duration_us=800.0,
                device_index=0,
                stream=7,
                name="rotate_query_key",
            ),
        ]
        return result, kernels


def test_cuda_step_probe_gates_capture_by_warmup_batch_size_and_records_gpu_events() -> (
    None
):
    backend = FakeCudaBackend(gpu_step_ms=6.0)
    recorder = CudaStepRecorder(
        cuda_events=True,
        after_calls=2,
        capture_calls=1,
        min_batch_size=8,
        capture_targets={TARGET_LABEL},
        backend=backend,
    )
    batch_sizes = [16, 16, 4, 12, 16]

    results = [
        recorder.invoke(TARGET_LABEL, lambda width=width: width * 2, batch_size=width)
        for width in batch_sizes
    ]
    payload = recorder.snapshot_payload()

    assert results == [32, 32, 8, 24, 32]
    assert backend.capture_count == 1
    assert len(payload["captures"]) == 1
    capture = payload["captures"][0]
    assert capture["call_index"] == 4
    assert capture["batch_size"] == 12
    assert len(capture["kernels"]) == 2
    bucket = payload["buckets"][TARGET_LABEL]
    assert bucket["count"] == 5
    assert bucket["gpu_count"] == 4
    assert bucket["gpu_sum_ms"] == pytest.approx(4 * 3.0)


def test_cuda_step_probe_summarizes_streams_gaps_kernel_groups_and_top_kernels(
    tmp_path: Path,
) -> None:
    step = CapturedStep(
        target=TARGET_LABEL,
        call_index=56,
        batch_size=16,
        host_ms=4.2,
        kernels=[
            KernelEvent(
                start_us=1000.0,
                duration_us=1200.0,
                device_index=0,
                stream=7,
                name="nvjet_sm90_gemm",
            ),
            KernelEvent(
                start_us=3200.0,
                duration_us=800.0,
                device_index=0,
                stream=7,
                name="rotate_query_key",
            ),
            KernelEvent(
                start_us=1500.0,
                duration_us=500.0,
                device_index=0,
                stream=29,
                name="cudnn_conv_fwd",
            ),
        ],
    )
    groups = [
        parse_group_spec("gemm=nvjet|gemm"),
        parse_group_spec("rope=rotate_query_key"),
    ]

    summary = summarize_captured_step(step, groups=groups, top_n=2)
    report = format_cuda_report([], [summary])
    probe_path = tmp_path / "cuda_probe_100.json"
    probe_path.write_text(
        json.dumps(
            {
                "pid": 100,
                "buckets": {
                    TARGET_LABEL: {
                        "count": 2,
                        "host_sum_ms": 8.0,
                        "host_max_ms": 5.0,
                        "host_samples_ms": [3.0, 5.0],
                        "gpu_count": 2,
                        "gpu_sum_ms": 20.0,
                        "gpu_max_ms": 12.0,
                        "gpu_samples_ms": [8.0, 12.0],
                    }
                },
                "captures": [
                    {
                        "target": step.target,
                        "call_index": step.call_index,
                        "batch_size": step.batch_size,
                        "host_ms": step.host_ms,
                        "kernels": [
                            {
                                "start_us": event.start_us,
                                "duration_us": event.duration_us,
                                "device_index": event.device_index,
                                "stream": event.stream,
                                "name": event.name,
                            }
                            for event in step.kernels
                        ],
                    }
                ],
            }
        )
    )
    merged_targets, merged_steps = load_and_merge_reports(
        tmp_path, groups=groups, top_n=2
    )

    assert summary.total_kernel_ms == pytest.approx(2.5)
    assert [stream.stream for stream in summary.streams] == [7, 29]
    assert summary.streams[0].wall_span_ms == pytest.approx(3.0)
    assert summary.streams[0].gap_ms == pytest.approx(1.0)
    assert summary.streams[0].busy_pct == pytest.approx(200.0 / 3.0)
    assert [group.name for group in summary.groups] == ["gemm", "rope", "other"]
    assert [kernel.name for kernel in summary.top_kernels] == [
        "nvjet_sm90_gemm",
        "rotate_query_key",
    ]
    assert (
        "| stream | kernels | kernel sum ms | wall span ms | gap ms | busy % |"
        in report
    )
    assert "rotate_query_key" in report
    assert merged_targets[0].gpu_mean_ms == pytest.approx(10.0)
    assert len(merged_steps) == 1


def test_cuda_step_probe_wraps_functions_methods_staticmethods_and_classmethods() -> (
    None
):
    module = types.ModuleType("sample_cuda_target")
    exec(
        (
            "def top_fn(items):\n"
            "    return len(items)\n\n"
            "class Runner:\n"
            "    def instance_fn(self, items):\n"
            "        return len(items) + 1\n\n"
            "    @staticmethod\n"
            "    def static_fn(items):\n"
            "        return len(items) + 2\n\n"
            "    @classmethod\n"
            "    def class_fn(cls, items):\n"
            "        return len(items) + 3\n"
        ),
        module.__dict__,
    )
    backend = FakeCudaBackend()
    recorder = CudaStepRecorder(
        cuda_events=False,
        after_calls=0,
        capture_calls=4,
        min_batch_size=3,
        capture_targets=set(),
        backend=backend,
    )
    previous_recorder = cuda_probe.ACTIVE_RECORDER
    cuda_probe.ACTIVE_RECORDER = recorder

    try:
        wrapped = wrap_module_targets(
            module,
            module_name="sample_cuda_target",
            target_qualnames={
                "top_fn",
                "Runner.instance_fn",
                "Runner.static_fn",
                "Runner.class_fn",
            },
        )
        runner = module.Runner()
        outputs = (
            module.top_fn([1, 2, 3]),
            runner.instance_fn([1, 2, 3, 4]),
            module.Runner.static_fn([1, 2, 3, 4, 5]),
            module.Runner.class_fn([1, 2, 3, 4, 5, 6]),
        )
    finally:
        cuda_probe.ACTIVE_RECORDER = previous_recorder

    payload = recorder.snapshot_payload()
    assert wrapped == 4
    assert outputs == (3, 5, 7, 9)
    assert [step["batch_size"] for step in payload["captures"]] == [3, 4, 5, 6]


def test_cuda_step_probe_cli_instruments_subprocesses_without_modifying_source_files(
    tmp_path: Path,
) -> None:
    package_dir = tmp_path / "cuda_probe_pkg"
    package_dir.mkdir()
    (package_dir / "__init__.py").write_text("")
    target_file = package_dir / "runner_mod.py"
    target_file.write_text(
        "from __future__ import annotations\n\n"
        "class StepEngine:\n"
        "    def step(self, items: list[int]) -> int:\n"
        "        return sum(items)\n"
    )
    before_bytes = target_file.read_bytes()
    before_mtime_ns = target_file.stat().st_mtime_ns
    driver = tmp_path / "run_cuda_driver.py"
    driver.write_text(
        "import subprocess\n"
        "import sys\n"
        "from cuda_probe_pkg.runner_mod import StepEngine\n\n"
        'if "--child" in sys.argv:\n'
        "    assert StepEngine().step([1, 2, 3]) == 6\n"
        "else:\n"
        "    assert StepEngine().step([4, 5]) == 9\n"
        '    child = subprocess.run([sys.executable, __file__, "--child"], check=True)\n'
        "    assert child.returncode == 0\n"
        "    sys.exit(5)\n"
    )
    out_dir = tmp_path / "cuda_probe_out"
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{tmp_path}{os.pathsep}{REPO_ROOT}"

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.metrics.cuda_step_probe",
            "--target",
            "cuda_probe_pkg.runner_mod:StepEngine.step",
            "--capture-calls",
            "0",
            "--output-dir",
            str(out_dir),
            "--",
            sys.executable,
            str(driver),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 5
    assert target_file.read_bytes() == before_bytes
    assert target_file.stat().st_mtime_ns == before_mtime_ns
    assert len(sorted(out_dir.glob("cuda_probe_*.json"))) == 2
    summary = json.loads((out_dir / "cuda_summary.json").read_text())
    assert (
        summary["targets"][0]["target"] == "cuda_probe_pkg.runner_mod:StepEngine.step"
    )
    assert summary["targets"][0]["count"] == 2
    report_run = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.metrics.cuda_step_probe",
            "--report",
            str(out_dir),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "cuda_probe_pkg.runner_mod:StepEngine.step" in report_run.stdout
    assert "host p95 ms" in report_run.stdout


@pytest.mark.parametrize(
    ("raw_spec", "error_pattern"),
    [
        ("no_equals", "Expected NAME=REGEX"),
        ("=nvjet", "must be non-empty"),
        ("gemm=", "must be non-empty"),
        ("bad=[unclosed", "Invalid regex"),
    ],
)
def test_cuda_step_probe_rejects_invalid_group_specs(
    raw_spec: str, error_pattern: str
) -> None:
    with pytest.raises(ValueError, match=error_pattern):
        parse_group_spec(raw_spec)
