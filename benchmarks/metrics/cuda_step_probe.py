# SPDX-License-Identifier: Apache-2.0
"""Zero-diff per-call CUDA event and conditional CUPTI kernel probe.

Wraps target functions or methods at import time across subprocesses without
modifying files on disk, records host and optional non-blocking CUDA event
timings per call, and triggers conditional steady-state torch.profiler CUDA
kernel captures with per-stream span and kernel-group summaries.
"""

from __future__ import annotations

import argparse
import atexit
import functools
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import types
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, TypeVar

from benchmarks.metrics.statement_probe import (
    RESERVOIR_LIMIT,
    compute_percentile,
    expect_mapping,
    parse_target_spec,
)

CONFIG_ENV_VAR = "CUDA_STEP_PROBE_CONFIG"
PROBE_FILE_PREFIX = "cuda_probe_"
PROBE_FILE_SUFFIX = ".json"
SUMMARY_FILE_NAME = "cuda_summary.json"
CONFIG_FILE_NAME = "cuda_config.json"
DEFAULT_AFTER_CALLS = 50
DEFAULT_CAPTURE_CALLS = 1
DEFAULT_TOP_KERNELS = 30
PENDING_EVENT_FLUSH_LIMIT = 512
MAX_KERNEL_NAME_CHARS = 120

ReturnT = TypeVar("ReturnT")


@dataclass(kw_only=True, frozen=True)
class KernelGroupSpec:
    """Named regular expression for clustering CUDA kernels."""

    name: str
    pattern: str


@dataclass(kw_only=True, frozen=True)
class KernelEvent:
    """Single CUDA kernel record captured by torch.profiler."""

    start_us: float
    duration_us: float
    device_index: int
    stream: int
    name: str


@dataclass(kw_only=True, frozen=True)
class CapturedStep:
    """One conditionally profiled target invocation."""

    target: str
    call_index: int
    batch_size: int | None
    host_ms: float
    kernels: list[KernelEvent]


@dataclass(kw_only=True)
class TargetTimingBucket:
    """Host and CUDA event timing accumulators for one target."""

    count: int = 0
    host_sum_ms: float = 0.0
    host_max_ms: float = 0.0
    host_samples_ms: list[float] = field(default_factory=list)
    gpu_count: int = 0
    gpu_sum_ms: float = 0.0
    gpu_max_ms: float = 0.0
    gpu_samples_ms: list[float] = field(default_factory=list)


@dataclass(kw_only=True, frozen=True)
class TargetTimingSummary:
    """Merged host and GPU event summary for one target."""

    target: str
    count: int
    host_mean_ms: float
    host_p50_ms: float
    host_p95_ms: float
    gpu_count: int
    gpu_mean_ms: float
    gpu_p50_ms: float
    gpu_p95_ms: float


@dataclass(kw_only=True, frozen=True)
class StreamSummary:
    """Per-stream kernel time versus wall span inside one captured step."""

    stream: int
    kernel_count: int
    kernel_sum_ms: float
    wall_span_ms: float
    gap_ms: float
    busy_pct: float


@dataclass(kw_only=True, frozen=True)
class KernelGroupSummary:
    """Aggregated CUDA kernel time for one regex family."""

    name: str
    kernel_count: int
    total_ms: float
    share_pct: float
    median_us: float


@dataclass(kw_only=True, frozen=True)
class TopKernelSummary:
    """Aggregated CUDA kernel timing for one kernel name and stream."""

    name: str
    stream: int
    count: int
    total_ms: float
    share_pct: float
    median_us: float
    mean_us: float


@dataclass(kw_only=True, frozen=True)
class CapturedStepSummary:
    """Summarized view of one captured CUDA step."""

    target: str
    call_index: int
    batch_size: int | None
    host_ms: float
    kernel_count: int
    total_kernel_ms: float
    streams: list[StreamSummary]
    groups: list[KernelGroupSummary]
    top_kernels: list[TopKernelSummary]


class CudaBackend(Protocol):
    """Minimal CUDA timing and profiler boundary for real and fake backends."""

    def is_available(self) -> bool: ...

    def record_event(self) -> object: ...

    def event_complete(self, event: object) -> bool: ...

    def synchronize_event(self, event: object) -> None: ...

    def elapsed_ms(self, start_event: object, end_event: object) -> float: ...

    def capture_step(
        self, call: Callable[[], ReturnT]
    ) -> tuple[ReturnT, list[KernelEvent]]: ...


class TorchCudaBackend:
    """PyTorch CUDA event and CUPTI profiler backend, imported lazily."""

    def is_available(self) -> bool:
        try:
            import torch
        except ImportError:
            return False
        return bool(torch.cuda.is_available())

    def record_event(self) -> object:
        import torch

        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def event_complete(self, event: object) -> bool:
        return bool(event.query())

    def synchronize_event(self, event: object) -> None:
        event.synchronize()

    def elapsed_ms(self, start_event: object, end_event: object) -> float:
        return float(start_event.elapsed_time(end_event))

    def capture_step(
        self, call: Callable[[], ReturnT]
    ) -> tuple[ReturnT, list[KernelEvent]]:
        import torch

        # note (0xtoward): Fence the current stream on entry and exit so CUPTI attributes only this call.
        torch.cuda.current_stream().synchronize()
        profiler = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        )
        profiler.start()
        try:
            result = call()
        finally:
            torch.cuda.current_stream().synchronize()
            profiler.stop()
        kernels: list[KernelEvent] = []
        for event in profiler.events():
            device_type = getattr(event, "device_type", None)
            if getattr(device_type, "name", "") != "CUDA":
                continue
            else:
                pass
            time_range = getattr(event, "time_range", None)
            start_us = (
                float(getattr(time_range, "start", 0.0))
                if time_range is not None
                else 0.0
            )
            duration_us = float(
                getattr(
                    event,
                    "device_time_total",
                    getattr(event, "cuda_time_total", 0.0),
                )
            )
            kernels.append(
                KernelEvent(
                    start_us=start_us,
                    duration_us=duration_us,
                    device_index=int(getattr(event, "device_index", 0)),
                    stream=int(getattr(event, "device_resource_id", 0)),
                    name=str(getattr(event, "name", "")),
                )
            )
        return result, kernels


def parse_group_spec(raw: str) -> KernelGroupSpec:
    """Parse a NAME=REGEX kernel grouping specification."""
    if "=" not in raw:
        raise ValueError(f"Expected NAME=REGEX group spec, got {raw!r}")
    else:
        pass
    name, pattern = raw.split("=", 1)
    if not name or not pattern:
        raise ValueError(f"Group name and regex must be non-empty, got {raw!r}")
    else:
        pass
    try:
        re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"Invalid regex in group spec {raw!r}: {exc}") from exc
    return KernelGroupSpec(name=name, pattern=pattern)


def infer_batch_size(args: tuple[object, ...], *, skip_first: bool) -> int | None:
    """Infer batch width from the first tensor-like or sequence argument."""
    candidates = args[1:] if skip_first else args
    for item in candidates:
        shape = getattr(item, "shape", None)
        if shape is not None and len(shape) > 0:
            return int(shape[0])
        elif isinstance(item, (list, tuple)):
            return len(item)
        else:
            pass
    return None


def append_reservoir(
    samples: list[float], count: int, value: float, sampler: random.Random
) -> None:
    if len(samples) < RESERVOIR_LIMIT:
        samples.append(value)
    else:
        slot = sampler.randrange(count)
        if slot < RESERVOIR_LIMIT:
            samples[slot] = value
        else:
            pass


class CudaStepRecorder:
    """Thread-safe and fork-safe host, CUDA event, and CUPTI step recorder."""

    def __init__(
        self,
        *,
        cuda_events: bool,
        after_calls: int,
        capture_calls: int,
        min_batch_size: int,
        capture_targets: set[str],
        backend: CudaBackend | None = None,
    ) -> None:
        self.cuda_events = cuda_events
        self.after_calls = after_calls
        self.capture_calls = capture_calls
        self.min_batch_size = min_batch_size
        self.capture_targets = set(capture_targets)
        self.backend: CudaBackend = (
            backend if backend is not None else TorchCudaBackend()
        )
        self.lock = threading.Lock()
        self.capture_lock = threading.Lock()
        self.sampler = random.Random(0)
        self.buckets: dict[str, TargetTimingBucket] = {}
        self.call_counts: dict[str, int] = defaultdict(int)
        self.pending_events: list[tuple[str, object, object]] = []
        self.captures: list[CapturedStep] = []
        self.remaining_captures = capture_calls

    def reset_after_fork(self) -> None:
        self.lock = threading.Lock()
        self.capture_lock = threading.Lock()
        self.sampler = random.Random(0)
        self.buckets = {}
        self.call_counts = defaultdict(int)
        self.pending_events = []
        self.captures = []
        self.remaining_captures = self.capture_calls

    def bucket_for(self, target: str) -> TargetTimingBucket:
        bucket = self.buckets.get(target)
        if bucket is None:
            bucket = TargetTimingBucket()
            self.buckets[target] = bucket
        else:
            pass
        return bucket

    def record_host(self, target: str, host_ms: float) -> None:
        bucket = self.bucket_for(target)
        bucket.count += 1
        bucket.host_sum_ms += host_ms
        if host_ms > bucket.host_max_ms:
            bucket.host_max_ms = host_ms
        else:
            pass
        append_reservoir(bucket.host_samples_ms, bucket.count, host_ms, self.sampler)

    def record_gpu(self, target: str, gpu_ms: float) -> None:
        bucket = self.bucket_for(target)
        bucket.gpu_count += 1
        bucket.gpu_sum_ms += gpu_ms
        if gpu_ms > bucket.gpu_max_ms:
            bucket.gpu_max_ms = gpu_ms
        else:
            pass
        append_reservoir(bucket.gpu_samples_ms, bucket.gpu_count, gpu_ms, self.sampler)

    def drain_events(self, *, force_sync: bool) -> None:
        with self.lock:
            pending = self.pending_events
            self.pending_events = []
        remaining: list[tuple[str, object, object]] = []
        completed: list[tuple[str, float]] = []
        for target, start_event, end_event in pending:
            if force_sync or self.backend.event_complete(end_event):
                if force_sync:
                    self.backend.synchronize_event(end_event)
                else:
                    pass
                completed.append(
                    (target, self.backend.elapsed_ms(start_event, end_event))
                )
            else:
                remaining.append((target, start_event, end_event))
        with self.lock:
            for target, gpu_ms in completed:
                self.record_gpu(target, gpu_ms)
            if remaining:
                self.pending_events = remaining + self.pending_events
            else:
                pass

    def should_capture(
        self, target: str, call_index: int, batch_size: int | None
    ) -> bool:
        if self.remaining_captures <= 0 or not self.backend.is_available():
            return False
        elif self.capture_targets and target not in self.capture_targets:
            return False
        elif call_index <= self.after_calls:
            return False
        elif self.min_batch_size > 0 and (
            batch_size is None or batch_size < self.min_batch_size
        ):
            return False
        else:
            return True

    def invoke(
        self,
        target: str,
        call: Callable[[], ReturnT],
        *,
        batch_size: int | None,
    ) -> ReturnT:
        with self.lock:
            self.call_counts[target] += 1
            call_index = self.call_counts[target]
            want_capture = self.should_capture(target, call_index, batch_size)
        if want_capture:
            with self.capture_lock:
                with self.lock:
                    claim = self.should_capture(target, call_index, batch_size)
                    if claim:
                        self.remaining_captures -= 1
                    else:
                        pass
                if claim:
                    start_time = time.perf_counter()
                    try:
                        result, kernels = self.backend.capture_step(call)
                    finally:
                        host_ms = (time.perf_counter() - start_time) * 1000.0
                    with self.lock:
                        self.record_host(target, host_ms)
                        self.captures.append(
                            CapturedStep(
                                target=target,
                                call_index=call_index,
                                batch_size=batch_size,
                                host_ms=host_ms,
                                kernels=kernels,
                            )
                        )
                    return result
                else:
                    pass
        else:
            pass

        use_events = self.cuda_events and self.backend.is_available()
        start_event = self.backend.record_event() if use_events else None
        start_time = time.perf_counter()
        try:
            return call()
        finally:
            host_ms = (time.perf_counter() - start_time) * 1000.0
            end_event = self.backend.record_event() if use_events else None
            need_drain = False
            with self.lock:
                self.record_host(target, host_ms)
                if start_event is not None and end_event is not None:
                    self.pending_events.append((target, start_event, end_event))
                    need_drain = len(self.pending_events) >= PENDING_EVENT_FLUSH_LIMIT
                else:
                    pass
            if need_drain:
                self.drain_events(force_sync=False)
            else:
                pass

    def snapshot_payload(self) -> dict[str, object]:
        self.drain_events(force_sync=True)
        with self.lock:
            buckets_json = {
                target: {
                    "count": bucket.count,
                    "host_sum_ms": bucket.host_sum_ms,
                    "host_max_ms": bucket.host_max_ms,
                    "host_samples_ms": list(bucket.host_samples_ms),
                    "gpu_count": bucket.gpu_count,
                    "gpu_sum_ms": bucket.gpu_sum_ms,
                    "gpu_max_ms": bucket.gpu_max_ms,
                    "gpu_samples_ms": list(bucket.gpu_samples_ms),
                }
                for target, bucket in self.buckets.items()
            }
            captures_json = [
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
                for step in self.captures
            ]
        return {
            "pid": os.getpid(),
            "buckets": buckets_json,
            "captures": captures_json,
        }

    def write_report(self, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        final_path = output_dir / f"{PROBE_FILE_PREFIX}{os.getpid()}{PROBE_FILE_SUFFIX}"
        temp_path = (
            output_dir / f"tmp_{PROBE_FILE_PREFIX}{os.getpid()}{PROBE_FILE_SUFFIX}"
        )
        temp_path.write_text(json.dumps(self.snapshot_payload()))
        temp_path.replace(final_path)
        return final_path


ACTIVE_RECORDER: CudaStepRecorder | None = None
ATEXIT_REGISTERED = False


def make_probed_callable(
    original: Callable[..., ReturnT],
    *,
    target_label: str,
    skip_first_arg: bool,
) -> Callable[..., ReturnT]:
    @functools.wraps(original)
    def wrapped(*args: object, **kwargs: object) -> ReturnT:
        recorder = ACTIVE_RECORDER
        if recorder is None:
            return original(*args, **kwargs)
        else:
            batch_size = infer_batch_size(args, skip_first=skip_first_arg)
            return recorder.invoke(
                target_label,
                lambda: original(*args, **kwargs),
                batch_size=batch_size,
            )

    return wrapped


def wrap_module_targets(
    module: types.ModuleType, *, module_name: str, target_qualnames: set[str]
) -> int:
    """Wrap configured functions or class methods on an imported module in place."""
    wrapped_count = 0
    for qualname in sorted(target_qualnames):
        parts = qualname.split(".")
        owner: object = module
        missing = False
        for part in parts[:-1]:
            if hasattr(owner, part):
                owner = getattr(owner, part)
            else:
                missing = True
                break
        if missing:
            continue
        else:
            pass
        attr_name = parts[-1]
        if isinstance(owner, type):
            if attr_name not in owner.__dict__:
                continue
            else:
                raw_attr = owner.__dict__[attr_name]
            label = f"{module_name}:{qualname}"
            if isinstance(raw_attr, staticmethod):
                setattr(
                    owner,
                    attr_name,
                    staticmethod(
                        make_probed_callable(
                            raw_attr.__func__,
                            target_label=label,
                            skip_first_arg=False,
                        )
                    ),
                )
                wrapped_count += 1
            elif isinstance(raw_attr, classmethod):
                setattr(
                    owner,
                    attr_name,
                    classmethod(
                        make_probed_callable(
                            raw_attr.__func__,
                            target_label=label,
                            skip_first_arg=True,
                        )
                    ),
                )
                wrapped_count += 1
            elif callable(raw_attr):
                setattr(
                    owner,
                    attr_name,
                    make_probed_callable(
                        raw_attr,
                        target_label=label,
                        skip_first_arg=True,
                    ),
                )
                wrapped_count += 1
            else:
                pass
        else:
            if not hasattr(owner, attr_name):
                continue
            else:
                raw_attr = getattr(owner, attr_name)
            if callable(raw_attr):
                setattr(
                    owner,
                    attr_name,
                    make_probed_callable(
                        raw_attr,
                        target_label=f"{module_name}:{qualname}",
                        skip_first_arg=False,
                    ),
                )
                wrapped_count += 1
            else:
                pass
    return wrapped_count


class CudaProbeLoader(importlib.abc.Loader):
    """Loader wrapper that installs call probes right after module execution."""

    def __init__(
        self,
        wrapped_loader: importlib.abc.Loader,
        *,
        module_name: str,
        target_qualnames: set[str],
    ) -> None:
        self.wrapped_loader = wrapped_loader
        self.module_name = module_name
        self.target_qualnames = target_qualnames

    def create_module(
        self, spec: importlib.machinery.ModuleSpec
    ) -> types.ModuleType | None:
        return self.wrapped_loader.create_module(spec)

    def exec_module(self, module: types.ModuleType) -> None:
        self.wrapped_loader.exec_module(module)
        wrap_module_targets(
            module,
            module_name=self.module_name,
            target_qualnames=self.target_qualnames,
        )


class CudaProbeFinder(importlib.abc.MetaPathFinder):
    """Meta-path import hook wrapping configured targets in memory."""

    def __init__(self, targets_by_module: dict[str, set[str]]) -> None:
        self.targets_by_module = targets_by_module
        self.in_progress: set[str] = set()

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname not in self.targets_by_module or fullname in self.in_progress:
            return None
        else:
            pass
        self.in_progress.add(fullname)
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        finally:
            self.in_progress.discard(fullname)
        if spec is None or spec.loader is None:
            return spec
        else:
            spec.loader = CudaProbeLoader(
                spec.loader,
                module_name=fullname,
                target_qualnames=self.targets_by_module[fullname],
            )
            return spec


def install_from_config(config_path: Path) -> CudaStepRecorder:
    """Install import-time CUDA probes and flush hooks from config JSON."""
    global ACTIVE_RECORDER, ATEXIT_REGISTERED
    raw = expect_mapping(json.loads(config_path.read_text()), str(config_path))
    output_dir_raw = raw.get("output_dir")
    if not isinstance(output_dir_raw, str) or not output_dir_raw:
        raise ValueError("output_dir must be a non-empty string")
    else:
        pass
    targets_raw = raw.get("targets")
    if not isinstance(targets_raw, list) or not targets_raw:
        raise ValueError("targets must be a non-empty list")
    else:
        pass
    targets_by_module: dict[str, set[str]] = defaultdict(set)
    for item in targets_raw:
        if not isinstance(item, str):
            raise ValueError(f"Target entry must be a string, got {item!r}")
        else:
            spec = parse_target_spec(item)
            targets_by_module[spec.module_name].add(spec.qualname)
    capture_targets_raw = raw.get("capture_targets", [])
    if not isinstance(capture_targets_raw, list):
        raise ValueError("capture_targets must be a list")
    else:
        capture_targets = {str(item) for item in capture_targets_raw}

    output_dir = Path(output_dir_raw)
    recorder = CudaStepRecorder(
        cuda_events=bool(raw.get("cuda_events", False)),
        after_calls=int(raw.get("after_calls", DEFAULT_AFTER_CALLS)),
        capture_calls=int(raw.get("capture_calls", DEFAULT_CAPTURE_CALLS)),
        min_batch_size=int(raw.get("min_batch_size", 0)),
        capture_targets=capture_targets,
    )
    ACTIVE_RECORDER = recorder

    if hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=recorder.reset_after_fork)
    else:
        pass

    def flush() -> None:
        if ACTIVE_RECORDER is not None:
            ACTIVE_RECORDER.write_report(output_dir)
        else:
            pass

    if not ATEXIT_REGISTERED:
        atexit.register(flush)
        ATEXIT_REGISTERED = True
    else:
        pass

    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def handle_sigterm(signum: int, frame: types.FrameType | None) -> None:
        flush()
        if callable(previous_sigterm):
            previous_sigterm(signum, frame)
        elif previous_sigterm == signal.SIG_DFL:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGTERM)
        else:
            pass

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, handle_sigterm)
    else:
        pass

    sys.meta_path = [
        finder for finder in sys.meta_path if not isinstance(finder, CudaProbeFinder)
    ]
    sys.meta_path.insert(0, CudaProbeFinder(dict(targets_by_module)))
    return recorder


def summarize_captured_step(
    step: CapturedStep,
    *,
    groups: Sequence[KernelGroupSpec],
    top_n: int,
) -> CapturedStepSummary:
    """Aggregate per-stream spans, kernel groups, and top kernels for one step."""
    by_stream: dict[int, list[KernelEvent]] = defaultdict(list)
    by_kernel: dict[tuple[int, str], list[float]] = defaultdict(list)
    total_us = 0.0
    for event in step.kernels:
        total_us += event.duration_us
        by_stream[event.stream].append(event)
        by_kernel[(event.stream, event.name)].append(event.duration_us)

    streams: list[StreamSummary] = []
    for stream, events in sorted(
        by_stream.items(),
        key=lambda item: sum(ev.duration_us for ev in item[1]),
        reverse=True,
    ):
        kernel_sum_us = sum(ev.duration_us for ev in events)
        min_start = min(ev.start_us for ev in events)
        max_end = max(ev.start_us + ev.duration_us for ev in events)
        wall_span_us = max(max_end - min_start, 0.0)
        gap_us = max(wall_span_us - kernel_sum_us, 0.0)
        busy_pct = (
            min(100.0, (kernel_sum_us / wall_span_us) * 100.0)
            if wall_span_us > 0.0
            else 0.0
        )
        streams.append(
            StreamSummary(
                stream=stream,
                kernel_count=len(events),
                kernel_sum_ms=kernel_sum_us / 1000.0,
                wall_span_ms=wall_span_us / 1000.0,
                gap_ms=gap_us / 1000.0,
                busy_pct=busy_pct,
            )
        )

    compiled = [(spec.name, re.compile(spec.pattern)) for spec in groups]
    group_durations: dict[str, list[float]] = {spec.name: [] for spec in groups}
    other_durations: list[float] = []
    if compiled:
        for event in step.kernels:
            matched_name: str | None = None
            for group_name, regex in compiled:
                if regex.search(event.name):
                    matched_name = group_name
                    break
                else:
                    pass
            if matched_name is not None:
                group_durations[matched_name].append(event.duration_us)
            else:
                other_durations.append(event.duration_us)
    else:
        pass

    group_summaries: list[KernelGroupSummary] = []
    if compiled:
        entries = [(spec.name, group_durations[spec.name]) for spec in groups]
        if other_durations:
            entries.append(("other", other_durations))
        else:
            pass
        for name, durations in sorted(
            entries, key=lambda item: sum(item[1]), reverse=True
        ):
            sum_us = sum(durations)
            group_summaries.append(
                KernelGroupSummary(
                    name=name,
                    kernel_count=len(durations),
                    total_ms=sum_us / 1000.0,
                    share_pct=(sum_us / total_us * 100.0) if total_us > 0.0 else 0.0,
                    median_us=statistics.median(durations) if durations else 0.0,
                )
            )
    else:
        pass

    top_kernels: list[TopKernelSummary] = []
    for (stream, name), durations in sorted(
        by_kernel.items(), key=lambda item: sum(item[1]), reverse=True
    )[:top_n]:
        sum_us = sum(durations)
        top_kernels.append(
            TopKernelSummary(
                name=name,
                stream=stream,
                count=len(durations),
                total_ms=sum_us / 1000.0,
                share_pct=(sum_us / total_us * 100.0) if total_us > 0.0 else 0.0,
                median_us=statistics.median(durations),
                mean_us=sum_us / len(durations),
            )
        )

    return CapturedStepSummary(
        target=step.target,
        call_index=step.call_index,
        batch_size=step.batch_size,
        host_ms=step.host_ms,
        kernel_count=len(step.kernels),
        total_kernel_ms=total_us / 1000.0,
        streams=streams,
        groups=group_summaries,
        top_kernels=top_kernels,
    )


def merge_target_bucket_json(
    merged: TargetTimingBucket, incoming: Mapping[str, object]
) -> None:
    merged.count += int(incoming.get("count", 0))
    merged.host_sum_ms += float(incoming.get("host_sum_ms", 0.0))
    merged.host_max_ms = max(
        merged.host_max_ms, float(incoming.get("host_max_ms", 0.0))
    )
    for sample in incoming.get("host_samples_ms", []):
        if isinstance(sample, (int, float)):
            merged.host_samples_ms.append(float(sample))
        else:
            pass
    merged.gpu_count += int(incoming.get("gpu_count", 0))
    merged.gpu_sum_ms += float(incoming.get("gpu_sum_ms", 0.0))
    merged.gpu_max_ms = max(merged.gpu_max_ms, float(incoming.get("gpu_max_ms", 0.0)))
    for sample in incoming.get("gpu_samples_ms", []):
        if isinstance(sample, (int, float)):
            merged.gpu_samples_ms.append(float(sample))
        else:
            pass


def load_and_merge_reports(
    output_dir: Path,
    *,
    groups: Sequence[KernelGroupSpec] = (),
    top_n: int = DEFAULT_TOP_KERNELS,
) -> tuple[list[TargetTimingSummary], list[CapturedStepSummary]]:
    """Merge per-process cuda_probe_*.json files into target and step summaries."""
    probe_paths = sorted(output_dir.glob(f"{PROBE_FILE_PREFIX}*{PROBE_FILE_SUFFIX}"))
    merged_by_target: dict[str, TargetTimingBucket] = {}
    raw_steps: list[CapturedStep] = []
    for probe_path in probe_paths:
        raw = expect_mapping(json.loads(probe_path.read_text()), str(probe_path))
        buckets_raw = expect_mapping(raw.get("buckets", {}), f"{probe_path}:buckets")
        for target, bucket_value in buckets_raw.items():
            bucket = merged_by_target.get(target)
            if bucket is None:
                bucket = TargetTimingBucket()
                merged_by_target[target] = bucket
            else:
                pass
            merge_target_bucket_json(
                bucket, expect_mapping(bucket_value, f"{probe_path}:{target}")
            )
        captures_raw = raw.get("captures", [])
        if isinstance(captures_raw, list):
            for step_raw in captures_raw:
                step_map = expect_mapping(step_raw, f"{probe_path}:capture")
                kernels_raw = step_map.get("kernels", [])
                kernels: list[KernelEvent] = []
                if isinstance(kernels_raw, list):
                    for kernel_raw in kernels_raw:
                        km = expect_mapping(kernel_raw, f"{probe_path}:kernel")
                        kernels.append(
                            KernelEvent(
                                start_us=float(km.get("start_us", 0.0)),
                                duration_us=float(km.get("duration_us", 0.0)),
                                device_index=int(km.get("device_index", 0)),
                                stream=int(km.get("stream", 0)),
                                name=str(km.get("name", "")),
                            )
                        )
                else:
                    pass
                batch_raw = step_map.get("batch_size")
                raw_steps.append(
                    CapturedStep(
                        target=str(step_map.get("target", "")),
                        call_index=int(step_map.get("call_index", 0)),
                        batch_size=int(batch_raw) if batch_raw is not None else None,
                        host_ms=float(step_map.get("host_ms", 0.0)),
                        kernels=kernels,
                    )
                )
        else:
            pass

    target_summaries: list[TargetTimingSummary] = []
    for target, bucket in merged_by_target.items():
        if bucket.count == 0:
            continue
        else:
            pass
        host_sorted = sorted(bucket.host_samples_ms)
        gpu_sorted = sorted(bucket.gpu_samples_ms)
        target_summaries.append(
            TargetTimingSummary(
                target=target,
                count=bucket.count,
                host_mean_ms=bucket.host_sum_ms / bucket.count,
                host_p50_ms=compute_percentile(host_sorted, 0.50),
                host_p95_ms=compute_percentile(host_sorted, 0.95),
                gpu_count=bucket.gpu_count,
                gpu_mean_ms=(
                    bucket.gpu_sum_ms / bucket.gpu_count
                    if bucket.gpu_count > 0
                    else 0.0
                ),
                gpu_p50_ms=compute_percentile(gpu_sorted, 0.50),
                gpu_p95_ms=compute_percentile(gpu_sorted, 0.95),
            )
        )
    target_summaries.sort(key=lambda item: item.host_mean_ms * item.count, reverse=True)
    step_summaries = [
        summarize_captured_step(step, groups=groups, top_n=top_n) for step in raw_steps
    ]
    return target_summaries, step_summaries


def write_summary_json(
    output_dir: Path,
    targets: Sequence[TargetTimingSummary],
    steps: Sequence[CapturedStepSummary],
) -> Path:
    summary_path = output_dir / SUMMARY_FILE_NAME
    payload = {
        "targets": [
            {
                "target": item.target,
                "count": item.count,
                "host_mean_ms": item.host_mean_ms,
                "host_p50_ms": item.host_p50_ms,
                "host_p95_ms": item.host_p95_ms,
                "gpu_count": item.gpu_count,
                "gpu_mean_ms": item.gpu_mean_ms,
                "gpu_p50_ms": item.gpu_p50_ms,
                "gpu_p95_ms": item.gpu_p95_ms,
            }
            for item in targets
        ],
        "captures": [
            {
                "target": step.target,
                "call_index": step.call_index,
                "batch_size": step.batch_size,
                "host_ms": step.host_ms,
                "kernel_count": step.kernel_count,
                "total_kernel_ms": step.total_kernel_ms,
                "streams": [
                    {
                        "stream": s.stream,
                        "kernel_count": s.kernel_count,
                        "kernel_sum_ms": s.kernel_sum_ms,
                        "wall_span_ms": s.wall_span_ms,
                        "gap_ms": s.gap_ms,
                        "busy_pct": s.busy_pct,
                    }
                    for s in step.streams
                ],
                "groups": [
                    {
                        "name": g.name,
                        "kernel_count": g.kernel_count,
                        "total_ms": g.total_ms,
                        "share_pct": g.share_pct,
                        "median_us": g.median_us,
                    }
                    for g in step.groups
                ],
                "top_kernels": [
                    {
                        "name": k.name,
                        "stream": k.stream,
                        "count": k.count,
                        "total_ms": k.total_ms,
                        "share_pct": k.share_pct,
                        "median_us": k.median_us,
                        "mean_us": k.mean_us,
                    }
                    for k in step.top_kernels
                ],
            }
            for step in steps
        ],
    }
    summary_path.write_text(json.dumps(payload, indent=2) + "\n")
    return summary_path


def format_cuda_report(
    targets: Sequence[TargetTimingSummary],
    steps: Sequence[CapturedStepSummary],
) -> str:
    """Render target host/GPU timings and captured CUPTI step tables as Markdown."""
    sections: list[str] = []
    target_lines = [
        "Target call timings:",
        "",
        "| target | count | host mean ms | host p50 ms | host p95 ms | gpu count | gpu mean ms | gpu p50 ms | gpu p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if not targets:
        target_lines.append(
            "| (none) | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 |"
        )
    else:
        for item in targets:
            target_lines.append(
                f"| {item.target.replace('|', '/')} | {item.count} | "
                f"{item.host_mean_ms:.3f} | {item.host_p50_ms:.3f} | {item.host_p95_ms:.3f} | "
                f"{item.gpu_count} | {item.gpu_mean_ms:.3f} | {item.gpu_p50_ms:.3f} | {item.gpu_p95_ms:.3f} |"
            )
    sections.append("\n".join(target_lines))

    for step in steps:
        batch_text = str(step.batch_size) if step.batch_size is not None else "-"
        lines = [
            f"Captured step: {step.target} (call={step.call_index}, batch={batch_text}, "
            f"host={step.host_ms:.3f} ms, kernels={step.kernel_count}, kernel_sum={step.total_kernel_ms:.3f} ms)",
            "",
            "| stream | kernels | kernel sum ms | wall span ms | gap ms | busy % |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for s in step.streams:
            lines.append(
                f"| {s.stream} | {s.kernel_count} | {s.kernel_sum_ms:.3f} | "
                f"{s.wall_span_ms:.3f} | {s.gap_ms:.3f} | {s.busy_pct:.1f} |"
            )
        if step.groups:
            lines.extend(
                [
                    "",
                    "| group | kernels | total ms | share % | median us |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for g in step.groups:
                lines.append(
                    f"| {g.name.replace('|', '/')} | {g.kernel_count} | "
                    f"{g.total_ms:.3f} | {g.share_pct:.1f} | {g.median_us:.2f} |"
                )
        else:
            pass
        if step.top_kernels:
            lines.extend(
                [
                    "",
                    "| total ms | share % | count | median us | mean us | stream | kernel |",
                    "|---:|---:|---:|---:|---:|---:|---|",
                ]
            )
            for k in step.top_kernels:
                label = k.name.replace("|", "/")
                if len(label) > MAX_KERNEL_NAME_CHARS:
                    label = label[: MAX_KERNEL_NAME_CHARS - 3] + "..."
                else:
                    pass
                lines.append(
                    f"| {k.total_ms:.3f} | {k.share_pct:.1f} | {k.count} | "
                    f"{k.median_us:.2f} | {k.mean_us:.2f} | {k.stream} | {label} |"
                )
        else:
            pass
        sections.append("\n".join(lines))
    return "\n\n".join(sections) + "\n"


def render_sitecustomize_source(repo_root: Path, config_path: Path) -> str:
    return (
        "from __future__ import annotations\n"
        "import importlib.util\n"
        "import os\n"
        "from pathlib import Path\n"
        "import sys\n\n"
        "HOOK_PARENT = Path(__file__).resolve().parent\n"
        f"REPO_ROOT = {str(repo_root)!r}\n"
        "if REPO_ROOT not in sys.path:\n"
        "    sys.path.append(REPO_ROOT)\n"
        "else:\n"
        "    pass\n"
        f"CONFIG_RAW = os.environ.get({CONFIG_ENV_VAR!r}, {str(config_path)!r})\n"
        "from benchmarks.metrics.cuda_step_probe import install_from_config\n"
        "install_from_config(Path(CONFIG_RAW))\n"
        "remaining_paths = [\n"
        "    entry for entry in sys.path if entry and Path(entry).resolve() != HOOK_PARENT\n"
        "]\n"
        "chained_spec = importlib.util.find_spec('sitecustomize', remaining_paths)\n"
        "if chained_spec is not None and chained_spec.loader is not None:\n"
        "    chained_module = importlib.util.module_from_spec(chained_spec)\n"
        "    chained_spec.loader.exec_module(chained_module)\n"
        "else:\n"
        "    pass\n"
    )


def build_child_environment(
    hook_dir: Path, repo_root: Path, config_path: Path
) -> dict[str, str]:
    env = dict(os.environ)
    env[CONFIG_ENV_VAR] = str(config_path)
    existing = env.get("PYTHONPATH", "")
    parts = [part for part in existing.split(os.pathsep) if part] if existing else []
    new_parts = [str(hook_dir), *parts]
    if str(repo_root) not in parts:
        new_parts.append(str(repo_root))
    else:
        pass
    env["PYTHONPATH"] = os.pathsep.join(new_parts)
    return env


def run_probed_command(
    *,
    targets: list[str],
    capture_targets: list[str],
    output_dir: Path,
    cuda_events: bool,
    after_calls: int,
    capture_calls: int,
    min_batch_size: int,
    groups: list[KernelGroupSpec],
    top_n: int,
    command: list[str],
) -> int:
    for target in targets:
        parse_target_spec(target)
    for target in capture_targets:
        parse_target_spec(target)
    resolved_capture_targets = (
        list(capture_targets)
        if capture_targets
        else ([targets[0]] if capture_calls > 0 else [])
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale in output_dir.glob(f"{PROBE_FILE_PREFIX}*{PROBE_FILE_SUFFIX}"):
        stale.unlink()
    config_path = (output_dir / CONFIG_FILE_NAME).resolve()
    config_path.write_text(
        json.dumps(
            {
                "targets": targets,
                "capture_targets": resolved_capture_targets,
                "output_dir": str(output_dir.resolve()),
                "cuda_events": cuda_events,
                "after_calls": after_calls,
                "capture_calls": capture_calls,
                "min_batch_size": min_batch_size,
            },
            indent=2,
        )
        + "\n"
    )
    repo_root = Path(__file__).resolve().parents[2]
    hook_dir = Path(tempfile.mkdtemp(prefix="cuda_step_probe_"))
    try:
        (hook_dir / "sitecustomize.py").write_text(
            render_sitecustomize_source(repo_root, config_path)
        )
        child_env = build_child_environment(hook_dir, repo_root, config_path)
        returncode = subprocess.run(command, env=child_env, check=False).returncode
    finally:
        shutil.rmtree(hook_dir, ignore_errors=True)
    target_summaries, step_summaries = load_and_merge_reports(
        output_dir, groups=groups, top_n=top_n
    )
    write_summary_json(output_dir, target_summaries, step_summaries)
    print(format_cuda_report(target_summaries, step_summaries), end="")
    return returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Wrap target Python callables across subprocesses with non-blocking CUDA event timings and conditional steady-state CUPTI kernel capture.",
        usage="%(prog)s --target MODULE:QUALNAME --output-dir DIR [--cuda-events] [--after-calls K] [--capture-calls N] [--min-batch-size W] [--group NAME=REGEX] [--top K] -- COMMAND ...",
    )
    parser.add_argument(
        "--target",
        action="append",
        default=[],
        help="Target function or method as MODULE:QUALNAME to time across subprocesses",
    )
    parser.add_argument(
        "--capture-target",
        action="append",
        default=[],
        help="Subset of --target specs eligible for CUPTI kernel capture (default: first --target)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory to write cuda_config.json, cuda_probe_<pid>.json, and cuda_summary.json",
    )
    parser.add_argument(
        "--cuda-events",
        action="store_true",
        help="Record non-blocking CUDA event pairs per call and report GPU mean/p50/p95 ms",
    )
    parser.add_argument(
        "--after-calls",
        type=int,
        default=DEFAULT_AFTER_CALLS,
        help="Warm-up calls to skip before triggering a CUPTI capture (default: 50)",
    )
    parser.add_argument(
        "--capture-calls",
        type=int,
        default=DEFAULT_CAPTURE_CALLS,
        help="Number of steady-state calls to capture with torch.profiler CUDA (default: 1; 0 disables)",
    )
    parser.add_argument(
        "--min-batch-size",
        type=int,
        default=0,
        help="Require inferred batch size >= W before triggering CUPTI capture (default: 0)",
    )
    parser.add_argument(
        "--group",
        action="append",
        default=[],
        help="Cluster captured kernels by regex as NAME=REGEX (repeatable)",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=DEFAULT_TOP_KERNELS,
        help="Maximum top CUDA kernels printed per captured step (default: 30)",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Merge and print existing cuda_probe_<pid>.json files without running a command",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Command to execute under the probe, after --",
    )
    args = parser.parse_args(argv)
    groups = [parse_group_spec(item) for item in args.group]
    if args.report is not None:
        target_summaries, step_summaries = load_and_merge_reports(
            args.report, groups=groups, top_n=args.top
        )
        write_summary_json(args.report, target_summaries, step_summaries)
        print(format_cuda_report(target_summaries, step_summaries), end="")
        return 0
    else:
        pass
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not args.target:
        parser.error("pass at least one --target MODULE:QUALNAME or use --report DIR")
    elif args.output_dir is None:
        parser.error("pass --output-dir DIR when running a command")
    elif args.after_calls < 0 or args.capture_calls < 0 or args.min_batch_size < 0:
        parser.error(
            "--after-calls, --capture-calls, and --min-batch-size must be >= 0"
        )
    elif args.top < 1:
        parser.error("--top must be >= 1")
    elif not command:
        parser.error("give the command to run after --")
    else:
        return run_probed_command(
            targets=args.target,
            capture_targets=args.capture_target,
            output_dir=args.output_dir,
            cuda_events=args.cuda_events,
            after_calls=args.after_calls,
            capture_calls=args.capture_calls,
            min_batch_size=args.min_batch_size,
            groups=groups,
            top_n=args.top,
            command=command,
        )


if __name__ == "__main__":
    raise SystemExit(main())
else:
    pass
