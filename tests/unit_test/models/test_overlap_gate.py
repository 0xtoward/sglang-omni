# SPDX-License-Identifier: Apache-2.0
"""Unit tests for OverlapGateSession three-signal acoustic, speaker, and semantic gating."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import AsyncIterator
from dataclasses import replace

import httpx
import numpy as np
import pytest

from sglang_omni.models.streaming_cascade.base import (
    control_chunk,
    text_chunk,
    transcript_chunk,
)
from sglang_omni.models.streaming_cascade.config import ComponentGraphConfig
from sglang_omni.models.streaming_cascade.dialog import Dialog, DialogConfig
from sglang_omni.models.streaming_cascade.overlap_gate import (
    SAMPLE_RATE_HZ,
    OverlapGateConfig,
    OverlapGateSession,
    three_way_class_probabilities,
)
from sglang_omni.models.streaming_cascade.recognizers import (
    OpenAITranscriptionRecognizer,
    OpenAITranscriptionRecognizerConfig,
)
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import (
    AUDIO,
    EARLY_TRANSCRIPT,
    EARLY_TRANSCRIPT_WITHDRAWN,
    INTERRUPT,
    PCM16,
    PCM_F32,
    SESSION_CONTROL,
    SPEECH_PAUSED,
    SPEECH_STARTED,
    SPEECH_STOPPED,
    TEXT_DELTA,
    TRANSCRIPT_FORMAT,
    TURN_DONE,
    TURN_EMPTY,
    TURN_INTERRUPTED,
    control_type,
)

PRIMARY_EMBEDDING = np.array([1.0, 0.0, 0.0], dtype=np.float32)
GREY_ZONE_EMBEDDING = np.array([0.18, 0.9836666, 0.0], dtype=np.float32)
BYSTANDER_EMBEDDING = np.array([0.0, 1.0, 0.0], dtype=np.float32)


class StubSpeakerModel:
    def __init__(self, embedding_by_amplitude: dict[int, np.ndarray]) -> None:
        self.embedding_by_amplitude = embedding_by_amplitude

    def embed(self, waveform: np.ndarray) -> np.ndarray:
        mean_value = float(np.mean(waveform))
        if mean_value > 0.15:
            return self.embedding_by_amplitude[1]
        elif mean_value > 0.0:
            return self.embedding_by_amplitude[2]
        else:
            return self.embedding_by_amplitude[-1]


def make_voiced_pcm(duration_seconds: float, amplitude: int = 8000) -> bytes:
    sample_count = round(duration_seconds * SAMPLE_RATE_HZ)
    samples = np.full(sample_count, amplitude, dtype="<i2")
    return samples.tobytes()


def make_gate_session(
    handler: object,
    *,
    no_speech_threshold: float | None = 0.985,
    early_llm_cut_confidence: float = 0.80,
    idle_semantic_gate: bool = True,
    extra_body: dict[str, object] | None = None,
    early_base_url: str | None = None,
    early_model: str | None = None,
    early_extra_body: dict[str, object] | None = None,
    early_handler: object | None = None,
) -> OverlapGateSession:
    config = OverlapGateConfig(
        base_url="http://gate.test/v1",
        model="final-model",
        extra_body=extra_body or {},
        early_base_url=early_base_url,
        early_model=early_model,
        early_extra_body=early_extra_body,
        enable_speaker_anchor=False,
        no_speech_threshold=no_speech_threshold,
        early_llm_cut_confidence=early_llm_cut_confidence,
        idle_semantic_gate=idle_semantic_gate,
    )
    session = OverlapGateSession(config)
    session.speaker_model = StubSpeakerModel(
        {
            1: PRIMARY_EMBEDDING,
            2: GREY_ZONE_EMBEDDING,
            -1: BYSTANDER_EMBEDDING,
        }
    )
    session.client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),  # type: ignore[arg-type]
    )
    if early_handler is not None:
        session.early_client = httpx.AsyncClient(
            transport=httpx.MockTransport(early_handler),  # type: ignore[arg-type]
        )
    else:
        pass
    return session


def make_chat_response(
    content: str, top_logprobs: list[dict[str, object]] | None = None
) -> httpx.Response:
    choice: dict[str, object] = {"message": {"content": content}}
    if top_logprobs is not None:
        choice["logprobs"] = {
            "content": [{"token": content, "top_logprobs": top_logprobs}]
        }
    else:
        pass
    return httpx.Response(200, json={"choices": [choice]})


async def iter_chunks(chunks: list[TimedChunk]) -> AsyncIterator[TimedChunk]:
    for chunk in chunks:
        yield chunk


@pytest.mark.parametrize(
    ("chosen_token", "logprobs", "expected_a", "expected_h"),
    [
        (
            "A",
            [
                {"token": "A", "logprob": -0.05},
                {"token": "U", "logprob": -3.0},
                {"token": "H", "logprob": -4.0},
            ],
            math.exp(-0.05)
            / (math.exp(-0.05) + math.exp(-3.0) + math.exp(-4.0)),
            math.exp(-4.0)
            / (math.exp(-0.05) + math.exp(-3.0) + math.exp(-4.0)),
        ),
        (
            "A",
            [{"token": "A", "logprob": -1.5}],
            math.exp(-1.5),
            0.0,
        ),
        (
            "H",
            [
                {"token": "H", "logprob": -0.02},
                {"token": "U", "logprob": -4.0},
            ],
            0.0,
            math.exp(-0.02),
        ),
    ],
)
def test_three_way_class_probabilities_calibrates_softmax_and_bounds_missing_classes(
    chosen_token: str,
    logprobs: list[dict[str, object]],
    expected_a: float,
    expected_h: float,
) -> None:
    response = {
        "choices": [
            {
                "message": {"content": chosen_token},
                "logprobs": {
                    "content": [{"token": chosen_token, "top_logprobs": logprobs}]
                },
            }
        ]
    }

    answer, probs = three_way_class_probabilities(response)

    assert answer == chosen_token, "top predicted token must be preserved"
    assert probs["A"] == pytest.approx(
        expected_a
    ), "P(A) must use 3-way softmax when complete and absolute exp bound when partial"
    assert probs["H"] == pytest.approx(
        expected_h
    ), "P(H) must match calibrated class probability"


@pytest.mark.parametrize(
    ("overrides", "match_text"),
    [
        (
            {"speaker_hard_reject_threshold": 0.30, "speaker_reject_threshold": 0.20},
            "speaker_hard_reject_threshold",
        ),
        (
            {"early_base_url": "http://early.test/v1"},
            "early_base_url and early_model",
        ),
        (
            {"early_extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
            "early_api_key_env and early_extra_body",
        ),
        (
            {"early_probe_voiced_ms": (650, 650)},
            "strictly increasing positive",
        ),
        (
            {"early_probe_voiced_ms": (0, 350)},
            "strictly increasing positive",
        ),
    ],
)
def test_overlap_gate_config_rejects_invalid_thresholds_schedule_and_partial_early_endpoint(
    overrides: dict[str, object], match_text: str
) -> None:
    base_kwargs: dict[str, object] = {
        "base_url": "http://gate.test/v1",
        "model": "qwen3-4b",
        "enable_speaker_anchor": False,
    }
    base_kwargs.update(overrides)

    with pytest.raises(ValueError, match=match_text):
        OverlapGateConfig(**base_kwargs)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_overlap_gate_rejects_non_speech_on_turn_one_and_idle_without_calling_llm() -> (
    None
):
    async def fail_if_llm_called(request: httpx.Request) -> httpx.Response:
        raise AssertionError("acoustic non-speech must reject before calling the LLM")

    session = make_gate_session(fail_if_llm_called, no_speech_threshold=0.985)
    cough_pcm = make_voiced_pcm(0.9, amplitude=8000)
    speech_pcm = make_voiced_pcm(0.9, amplitude=8000)

    try:
        turn1_cough_accept, turn1_cough_reason, _ = await session.should_accept(
            cough_pcm, "cough", no_speech_prob=0.999
        )
        turn1_speech_accept, turn1_speech_reason, _ = await session.should_accept(
            speech_pcm, "Explain gravity.", no_speech_prob=0.001
        )
        idle_cough_accept, idle_cough_reason, _ = await session.should_accept(
            cough_pcm, "", no_speech_prob=0.995
        )
        early_action, early_reason = await session.evaluate_early_probe(
            cough_pcm, "cough", no_speech_prob=0.995
        )
    finally:
        await session.close()

    assert (
        turn1_cough_accept is False
        and turn1_cough_reason.startswith("no_speech(")
        and session.turn_count == 1
    ), "Turn-1 non-speech must be rejected without consuming Turn 1 or enrolling voiceprint"
    assert (
        turn1_speech_accept is True and turn1_speech_reason == "turn1_enroll_async"
    ), "first real speech after rejected non-speech must enroll primary speaker"
    assert (
        idle_cough_accept is False and idle_cough_reason.startswith("no_speech(")
    ), "idle non-speech must be rejected even with empty Pre-LM text"
    assert (
        early_action == "stop_ns" and early_reason.startswith("early_no_speech(")
    ), "early probe must report stop_ns on high no_speech_prob"


@pytest.mark.asyncio
async def test_overlap_gate_hard_rejects_long_bystander_and_routes_grey_zone_to_classifier() -> (
    None
):
    seen_prompts: list[str] = []

    async def handle_final_llm(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_prompts.append(body["messages"][1]["content"])
        return make_chat_response("A")

    session = make_gate_session(handle_final_llm)
    primary_pcm = make_voiced_pcm(0.9, amplitude=8000)
    long_bystander_pcm = make_voiced_pcm(0.9, amplitude=-8000)
    short_low_pcm = make_voiced_pcm(0.45, amplitude=-8000)
    grey_zone_pcm = make_voiced_pcm(0.9, amplitude=2500)
    session.note_reply_delta(1, "Solar panels convert sunlight into electricity.")

    try:
        await session.should_accept(primary_pcm, "Explain solar panels.")
        early_bystander_action, _ = await session.evaluate_early_probe(
            long_bystander_pcm, "Stop right now."
        )
        final_bystander_accept, final_bystander_reason, _ = await session.should_accept(
            long_bystander_pcm, "Stop right now."
        )
        early_grey_action, early_grey_reason = await session.evaluate_early_probe(
            grey_zone_pcm, "Set an alarm for seven."
        )
        final_grey_accept, _, _ = await session.should_accept(
            grey_zone_pcm, "Set an alarm for seven."
        )
        short_accept, _, _ = await session.should_accept(short_low_pcm, "Okay.")
    finally:
        await session.close()

    assert (
        early_bystander_action == "stop_sv"
    ), "long bystander below hard reject threshold must stop early probing"
    assert final_bystander_accept is False and final_bystander_reason.startswith(
        "bg_speaker_sv("
    ), "long bystander below hard reject threshold must be rejected without calling LLM"
    assert early_grey_action == "hold" and early_grey_reason.startswith(
        "early_sv_grey_hold("
    ), "acoustic grey-zone speaker must hold early cut"
    assert (
        final_grey_accept is True
        and len(seen_prompts) == 2
        and "low match" in seen_prompts[0]
    ), "grey-zone far-field command must reach final classifier with low match context"
    assert (
        short_accept is True
    ), "short utterance below speaker_hard_reject_min_voiced_seconds must not be hard-rejected by SV"


@pytest.mark.asyncio
async def test_overlap_gate_early_probe_routes_dedicated_endpoint_and_enforces_probability_bounds() -> (
    None
):
    recorded_payloads: list[dict[str, object]] = []
    call_index = 0

    async def handle_early_llm(request: httpx.Request) -> httpx.Response:
        nonlocal call_index
        call_index += 1
        recorded_payloads.append(json.loads(request.content.decode("utf-8")))
        if call_index == 1:
            return make_chat_response(
                "A",
                [
                    {"token": "A", "logprob": -0.05},
                    {"token": "U", "logprob": -3.5},
                    {"token": "H", "logprob": -4.0},
                ],
            )
        elif call_index == 2:
            return make_chat_response(
                "A",
                [
                    {"token": "A", "logprob": -0.20},
                    {"token": "H", "logprob": -1.70},
                    {"token": "U", "logprob": -4.0},
                ],
            )
        else:
            return make_chat_response(
                "H",
                [
                    {"token": "H", "logprob": -0.02},
                    {"token": "U", "logprob": -4.0},
                    {"token": "A", "logprob": -5.0},
                ],
            )

    async def fail_if_final_called(request: httpx.Request) -> httpx.Response:
        raise AssertionError("early probe must use dedicated early_client when configured")

    early_extra = {"chat_template_kwargs": {"enable_thinking": False}}
    session = make_gate_session(
        fail_if_final_called,
        early_base_url="http://early.test/v1",
        early_model="local-4b",
        early_extra_body=early_extra,
        early_handler=handle_early_llm,
    )
    primary_pcm = make_voiced_pcm(0.9, amplitude=8000)
    session.note_reply_delta(1, "Here is the detailed answer.")

    try:
        await session.should_accept(primary_pcm, "Explain planets.")
        cut_action, _ = await session.evaluate_early_probe(
            primary_pcm, "What is the weather tomorrow?"
        )
        risky_action, _ = await session.evaluate_early_probe(
            primary_pcm, "Wait can we check?"
        )
        human_action, _ = await session.evaluate_early_probe(
            primary_pcm, "Hey Mom, pass the salt."
        )
    finally:
        await session.close()

    assert cut_action == "cut", "high P(A) with low P(H) must cut early"
    assert (
        risky_action == "hold"
    ), "P(H) above early_max_human_prob must hold even when P(A) >= 0.80"
    assert human_action == "stop_h", "high-confidence H must return stop_h"
    assert (
        recorded_payloads[0]["model"] == "local-4b"
        and recorded_payloads[0]["chat_template_kwargs"] == {"enable_thinking": False}
    ), "early probe must route to early_model and forward early_extra_body"


@pytest.mark.asyncio
async def test_overlap_gate_final_selects_idle_prompt_and_respects_idle_semantic_gate_flag() -> (
    None
):
    seen_systems: list[str] = []

    async def handle_final_llm(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_systems.append(body["messages"][0]["content"])
        if "IDLE" in body["messages"][0]["content"] and "Dad" in body["messages"][1]["content"]:
            return make_chat_response("H")
        else:
            return make_chat_response("A")

    session_enabled = make_gate_session(handle_final_llm, idle_semantic_gate=True)
    session_disabled = make_gate_session(handle_final_llm, idle_semantic_gate=False)
    pcm = make_voiced_pcm(0.9, amplitude=8000)

    try:
        await session_enabled.should_accept(pcm, "Hi.")
        idle_reject, _, _ = await session_enabled.should_accept(
            pcm, "Dad, close the door."
        )
        await session_disabled.should_accept(pcm, "Hi.")
        idle_bypass, bypass_reason, _ = await session_disabled.should_accept(
            pcm, "Dad, close the door."
        )
    finally:
        await session_enabled.close()
        await session_disabled.close()

    assert (
        idle_reject is False
        and len(seen_systems) == 1
        and "IDLE" in seen_systems[0]
    ), "idle_semantic_gate=True must run the idle prompt and reject human side-talk"
    assert (
        idle_bypass is True and bypass_reason.startswith("idle_accept(")
    ), "idle_semantic_gate=False must bypass final LLM when assistant is idle"


def test_overlap_gate_ignores_late_reply_deltas_after_reply_end() -> None:
    session = OverlapGateSession(
        OverlapGateConfig(
            base_url="http://gate.test/v1",
            model="qwen3-4b",
            enable_speaker_anchor=False,
        )
    )

    session.note_reply_delta(1, "Hello ")
    session.note_reply_end(1)
    session.note_reply_delta(1, "late tail")

    assert (
        session.active_reply_turn is None
        and session.last_reply_text == "Hello "
        and 1 not in session.reply_texts
    ), "late TEXT_DELTA for an ended turn must not resurrect active_reply_turn"


@pytest.mark.asyncio
async def test_overlap_gate_shields_shared_enrollment_task_when_early_probe_is_cancelled() -> (
    None
):
    gate_started = asyncio.Event()
    release_enroll = asyncio.Event()

    async def slow_enroll(
        waveform: np.ndarray, rms: float
    ) -> tuple[np.ndarray, float] | None:
        gate_started.set()
        await release_enroll.wait()
        session.primary_embedding = PRIMARY_EMBEDDING
        session.primary_rms = rms
        return PRIMARY_EMBEDDING, rms

    async def unused_llm(request: httpx.Request) -> httpx.Response:
        return make_chat_response("U")

    session = make_gate_session(unused_llm)
    primary_pcm = make_voiced_pcm(0.9, amplitude=8000)
    session.enroll_primary_speaker = slow_enroll  # type: ignore[method-assign]

    try:
        await session.should_accept(primary_pcm, "First turn.")
        await asyncio.wait_for(gate_started.wait(), timeout=2.0)
        probe_task = asyncio.create_task(
            session.evaluate_early_probe(primary_pcm, "Wait a second")
        )
        await asyncio.sleep(0)
        probe_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await probe_task
        release_enroll.set()
        assert session.enroll_task is not None
        await asyncio.wait_for(session.enroll_task, timeout=2.0)
    finally:
        await session.close()

    assert (
        session.primary_embedding is not None
    ), "cancelling an early probe must not cancel the shielded speaker enrollment task"


def test_overlap_gate_adopt_preserves_speaker_enrollment_and_reply_state() -> None:
    config = OverlapGateConfig(
        base_url="http://gate.test/v1",
        model="qwen3-4b",
        enable_speaker_anchor=False,
    )
    previous = OverlapGateSession(config)
    previous.turn_count = 3
    previous.primary_embedding = PRIMARY_EMBEDDING
    previous.note_reply_delta(2, "Active reply")
    previous.note_reply_end(1)
    replacement = OverlapGateSession(config)

    replacement.adopt(previous)

    assert (
        replacement.turn_count == 3
        and replacement.primary_embedding is PRIMARY_EMBEDDING
        and replacement.active_reply_turn == 2
        and 1 in replacement.ended_reply_turns
    ), "adopt must carry speaker enrollment, active reply, and ended reply turns across reload"


@pytest.mark.asyncio
async def test_recognizer_with_overlap_gate_auto_enables_no_speech_and_withdraws_rejected_early_transcript() -> (
    None
):
    asr_forms: list[str] = []

    async def handle_asr(request: httpx.Request) -> httpx.Response:
        asr_forms.append(request.content.decode("utf-8", errors="ignore"))
        return httpx.Response(
            200,
            json={
                "text": "uh huh",
                "language": "English",
                "sglext": {"no_speech_prob": 0.995},
            },
        )

    async def fail_if_llm_called(request: httpx.Request) -> httpx.Response:
        raise AssertionError("high no_speech_prob must reject before calling gate LLM")

    config = OpenAITranscriptionRecognizerConfig(
        base_url="http://asr.test/v1",
        model="qwen3-asr",
        overlap_gate=OverlapGateConfig(
            base_url="http://gate.test/v1",
            model="qwen3-4b",
            enable_speaker_anchor=False,
            no_speech_threshold=0.985,
            early_probe_voiced_ms=(),
        ),
    )
    recognizer = OpenAITranscriptionRecognizer(config)
    recognizer.client = httpx.AsyncClient(transport=httpx.MockTransport(handle_asr))
    assert recognizer.overlap_gate is not None
    recognizer.overlap_gate.client = httpx.AsyncClient(
        transport=httpx.MockTransport(fail_if_llm_called)
    )
    emitted: list[TimedChunk] = []
    recognizer.emit = emitted.append

    pcm = make_voiced_pcm(0.5, amplitude=8000)
    stream = iter_chunks(
        [
            TimedChunk(AUDIO, 0.0, 500.0, 0, pcm, format=PCM16),
            control_chunk(SPEECH_PAUSED, t_ms=500.0, silence_duration_ms=250.0),
            control_chunk(SPEECH_STOPPED, t_ms=500.0),
        ]
    )

    try:
        outputs = [chunk async for chunk in recognizer.utterance(stream)]
    finally:
        await recognizer.client.aclose()
        await recognizer.overlap_gate.close()

    assert (
        config.return_no_speech_prob is True
        and any("return_no_speech_prob" in form for form in asr_forms)
    ), "configuring no_speech_threshold must automatically request return_no_speech_prob from ASR"
    assert any(
        control_type(chunk) == EARLY_TRANSCRIPT for chunk in emitted
    ), "SPEECH_PAUSED must emit speculative early transcript"
    assert any(
        control_type(chunk) == EARLY_TRANSCRIPT_WITHDRAWN for chunk in emitted
    ), "rejecting a reused early transcript must emit EARLY_TRANSCRIPT_WITHDRAWN"
    assert (
        len(outputs) == 1
        and outputs[0].payload["text"] == ""
        and outputs[0].payload.get("overlap_gate_rejected") is True
    ), "rejected utterance must yield empty final transcript marked overlap_gate_rejected"


@pytest.mark.asyncio
async def test_recognizer_with_overlap_gate_fires_voiced_early_probe_and_caps_human_streak() -> (
    None
):
    asr_calls = 0
    gate_calls = 0

    async def handle_asr(request: httpx.Request) -> httpx.Response:
        nonlocal asr_calls
        asr_calls += 1
        if asr_calls == 1:
            return httpx.Response(200, json={"text": "Hey Mom"})
        elif asr_calls == 2:
            return httpx.Response(200, json={"text": "Hey Mom pass"})
        else:
            return httpx.Response(200, json={"text": "Hey Mom pass the salt"})

    async def handle_gate(request: httpx.Request) -> httpx.Response:
        nonlocal gate_calls
        gate_calls += 1
        return make_chat_response(
            "H",
            [
                {"token": "H", "logprob": -0.01},
                {"token": "U", "logprob": -5.0},
                {"token": "A", "logprob": -6.0},
            ],
        )

    config = OpenAITranscriptionRecognizerConfig(
        base_url="http://asr.test/v1",
        model="qwen3-asr",
        overlap_gate=OverlapGateConfig(
            base_url="http://gate.test/v1",
            model="qwen3-4b",
            enable_speaker_anchor=False,
            early_probe_voiced_ms=(350, 650, 1000, 1450),
            early_stop_streak=2,
        ),
    )
    recognizer = OpenAITranscriptionRecognizer(config)
    recognizer.client = httpx.AsyncClient(transport=httpx.MockTransport(handle_asr))
    assert recognizer.overlap_gate is not None
    recognizer.overlap_gate.client = httpx.AsyncClient(
        transport=httpx.MockTransport(handle_gate)
    )
    recognizer.overlap_gate.turn_count = 1
    recognizer.overlap_gate.note_reply_delta(1, "Currently explaining solar energy.")
    emitted: list[TimedChunk] = []
    recognizer.emit = emitted.append

    async def chunk_stream() -> AsyncIterator[TimedChunk]:
        frame = make_voiced_pcm(0.36, amplitude=8000)
        for index in range(5):
            yield TimedChunk(
                AUDIO, float(index * 360), 360.0, index, frame, format=PCM16
            )
            for _ in range(10):
                await asyncio.sleep(0)
        yield control_chunk(SPEECH_STOPPED, t_ms=1800.0)

    try:
        outputs = [chunk async for chunk in recognizer.utterance(chunk_stream())]
    finally:
        await recognizer.client.aclose()
        await recognizer.overlap_gate.close()

    assert (
        not any(control_type(chunk) == INTERRUPT for chunk in emitted)
    ), "side-talk classified as H must never emit early INTERRUPT"
    assert (
        asr_calls == 3 and gate_calls == 3
    ), "two consecutive high-confidence H probes must stop further early probes before final"
    assert (
        len(outputs) == 1 and outputs[0].payload.get("overlap_gate_rejected") is True
    ), "side-talk final utterance must be rejected"


@pytest.mark.asyncio
async def test_recognizer_with_overlap_gate_emits_early_interrupt_on_assistant_cut() -> (
    None
):
    async def handle_asr(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"text": "Wait, what is the weather?"})

    async def handle_gate(request: httpx.Request) -> httpx.Response:
        return make_chat_response(
            "A",
            [
                {"token": "A", "logprob": -0.01},
                {"token": "U", "logprob": -5.0},
                {"token": "H", "logprob": -6.0},
            ],
        )

    config = OpenAITranscriptionRecognizerConfig(
        base_url="http://asr.test/v1",
        model="qwen3-asr",
        overlap_gate=OverlapGateConfig(
            base_url="http://gate.test/v1",
            model="qwen3-4b",
            enable_speaker_anchor=False,
            early_probe_voiced_ms=(350, 650),
        ),
    )
    recognizer = OpenAITranscriptionRecognizer(config)
    recognizer.client = httpx.AsyncClient(transport=httpx.MockTransport(handle_asr))
    assert recognizer.overlap_gate is not None
    recognizer.overlap_gate.client = httpx.AsyncClient(
        transport=httpx.MockTransport(handle_gate)
    )
    recognizer.overlap_gate.turn_count = 1
    recognizer.overlap_gate.note_reply_delta(1, "Currently explaining solar energy.")
    emitted: list[TimedChunk] = []
    recognizer.emit = emitted.append

    async def chunk_stream() -> AsyncIterator[TimedChunk]:
        yield TimedChunk(
            AUDIO, 0.0, 400.0, 0, make_voiced_pcm(0.4, amplitude=8000), format=PCM16
        )
        for _ in range(15):
            await asyncio.sleep(0)
        yield control_chunk(SPEECH_STOPPED, t_ms=400.0)

    try:
        outputs = [chunk async for chunk in recognizer.utterance(chunk_stream())]
    finally:
        await recognizer.client.aclose()
        await recognizer.overlap_gate.close()

    early_interrupts = [
        chunk
        for chunk in emitted
        if control_type(chunk) == INTERRUPT
        and chunk.payload.get("early_overlap_interrupt") is True
    ]
    assert (
        len(early_interrupts) == 1 and early_interrupts[0].turn == 1
    ), "high-confidence A probe must emit early_overlap_interrupt for active reply turn 1"
    assert (
        len(outputs) == 1 and outputs[0].payload["text"] == "Wait, what is the weather?"
    ), "accepted interruption must yield the final transcript"


def build_overlap_gate_graph_dict() -> dict[str, object]:
    return {
        "nodes": [
            {
                "name": "asr",
                "inputs": [
                    "input",
                    f"llm:{TEXT_DELTA}",
                    f"tts:{SESSION_CONTROL}",
                    f"dialog:{SESSION_CONTROL}",
                ],
                "kind": "openai_transcription",
                "base_url": "http://asr.test/v1",
                "model": "qwen3-asr",
                "overlap_gate": {
                    "base_url": "http://gate.test/v1",
                    "model": "qwen3-4b",
                    "enable_speaker_anchor": False,
                },
            },
            {
                "name": "dialog",
                "inputs": ["asr", "llm", "tts"],
                "kind": "dialog",
            },
            {
                "name": "llm",
                "inputs": [
                    "dialog",
                    {"kind": "control", "source": "dialog", "event": "interrupt"},
                ],
                "kind": "openai_chat",
                "base_url": "http://llm.test/v1",
                "model": "qwen3-4b",
            },
            {
                "name": "tts",
                "inputs": [
                    "llm",
                    {"kind": "control", "source": "dialog", "event": "interrupt"},
                ],
                "kind": "openai_speech",
                "base_url": "http://tts.test/v1",
                "model": "qwen3-tts",
            },
        ],
        "publish": {"dialog": [SESSION_CONTROL], "tts": [PCM_F32, SESSION_CONTROL]},
    }


@pytest.mark.asyncio
async def test_dialog_with_overlap_gate_defers_speech_started_and_interrupts_on_early_signal() -> (
    None
):
    graph = ComponentGraphConfig.model_validate(build_overlap_gate_graph_dict())
    dialog = Dialog(DialogConfig())
    dialog.place(graph, "dialog")
    outputs: list[TimedChunk] = []

    async def dialog_inputs() -> AsyncIterator[TimedChunk]:
        yield transcript_chunk("Explain gravity.", True)
        yield text_chunk("Gravity pulls mass.", 1)
        yield control_chunk(SPEECH_STARTED, t_ms=100.0)
        rejected = replace(
            transcript_chunk("", True),
            payload={"text": "", "is_final": True, "overlap_gate_rejected": True},
        )
        yield rejected
        yield control_chunk(INTERRUPT, turn=1, early_overlap_interrupt=True)

    await asyncio.wait_for(dialog.process(dialog_inputs(), outputs.append), timeout=2.0)

    interrupt_turns = [
        chunk.turn for chunk in outputs if control_type(chunk) == INTERRUPT
    ]
    assert (
        dialog.defers_speech_started_interrupt is True
    ), "dialog behind overlap_gate recognizer must defer SPEECH_STARTED interrupt"
    assert (
        interrupt_turns == [1]
    ), "rejected empty final must not interrupt while early_overlap_interrupt must interrupt reply turn 1"


@pytest.mark.asyncio
async def test_dialog_with_overlap_gate_preserves_turn_empty_on_plain_empty_commit() -> (
    None
):
    graph = ComponentGraphConfig.model_validate(build_overlap_gate_graph_dict())
    dialog = Dialog(DialogConfig())
    dialog.place(graph, "dialog")
    outputs: list[TimedChunk] = []

    async def dialog_inputs() -> AsyncIterator[TimedChunk]:
        yield transcript_chunk("", True)

    await asyncio.wait_for(dialog.process(dialog_inputs(), outputs.append), timeout=2.0)

    assert any(
        control_type(chunk) == TURN_EMPTY for chunk in outputs
    ), "plain empty final without overlap_gate_rejected must still emit TURN_EMPTY"


def test_component_graph_validates_overlap_gate_reply_end_and_early_interrupt_wiring() -> (
    None
):
    base_dict = build_overlap_gate_graph_dict()
    valid = ComponentGraphConfig.model_validate(base_dict)
    assert valid is not None, "properly wired overlap_gate graph must validate"

    missing_interrupt = json.loads(json.dumps(base_dict))
    missing_interrupt["nodes"][1]["inputs"] = [f"asr:{TRANSCRIPT_FORMAT}", "llm", "tts"]
    with pytest.raises(ValueError, match="early interrupts"):
        ComponentGraphConfig.model_validate(missing_interrupt)

    unpublished_ender = json.loads(json.dumps(base_dict))
    unpublished_ender["nodes"][0]["inputs"] = [
        "input",
        f"llm:{TEXT_DELTA}",
        f"llm:{SESSION_CONTROL}",
        f"tts:{SESSION_CONTROL}",
        f"dialog:{SESSION_CONTROL}",
    ]
    with pytest.raises(ValueError, match="unpublished turn ender"):
        ComponentGraphConfig.model_validate(unpublished_ender)
