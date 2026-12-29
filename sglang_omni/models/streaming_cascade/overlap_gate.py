# SPDX-License-Identifier: Apache-2.0
"""First-principles acoustic, speaker, and calibrated semantic overlap gate."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from typing import Literal

import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from sglang_omni.audio.speaker_embedding import (
    SPEAKER_EMBEDDING_REPOSITORY,
    load_speaker_embedding_model,
)
from sglang_omni.models.streaming_cascade.base import bearer_headers

logger = logging.getLogger(__name__)

SAMPLE_RATE_HZ = 16000
MAX_ENDED_REPLY_TURNS = 64

EarlyProbeAction = Literal["cut", "hold", "stop_ns", "stop_sv", "stop_h"]

EARLY_PROBE_SYSTEM_PROMPT = (
    "Classify a mid-reply speech prefix in a voice assistant session into ONE letter: H, U, or A.\n"
    "H = Addressing another human nearby (starts with a person's name, family role, or title, or a side remark not for an assistant), "
    "OR encouraging the assistant to keep going / telling it NOT to stop or pause.\n"
    "U = Brief passive backchannel/acknowledgment OR an incomplete opener where no question, command, or stop request has started yet.\n"
    "A = A clear direct question, command, stop/pause request, correction, or new-topic switch aimed at the voice assistant — "
    "including right after an opener once the question/request starts, even on a completely different topic.\n"
    "Output ONLY one letter: H, U, or A. When in doubt between A and H or U, output U."
)

FINAL_ACTIVE_SYSTEM_PROMPT = (
    "Classify a completed utterance during an assistant reply into ONE letter: H or A.\n"
    "H (IGNORE — do not interrupt or respond) if:\n"
    "- It addresses another human nearby (by name, title, or social role), makes a side remark not for an assistant, "
    "or is unrelated overheard background speech from another speaker.\n"
    "- It is a brief passive backchannel or acknowledgment while the assistant speaks.\n"
    "- It tells the assistant to keep going or NOT to stop or pause.\n"
    "A (ASSISTANT — respond/interrupt) if:\n"
    "- The user is stopping, pausing, correcting, redirecting, or asking a direct question or command for the assistant "
    "(including switching to a completely new topic).\n"
    "Output ONLY one letter: H or A."
)

FINAL_IDLE_SYSTEM_PROMPT = (
    "The voice assistant is IDLE and waiting for the user. Classify the completed utterance into ONE letter: H or A.\n"
    "H (IGNORE) ONLY if the speaker is addressing another human nearby (by name, title, or social role), "
    "making a side remark to someone else in the room, or it is unrelated background speech from another speaker.\n"
    "A (ASSISTANT) for any question, command, reply, or brief confirmation directed at the assistant.\n"
    "Output ONLY one letter: H or A."
)


class OverlapGateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str = Field(pattern=r"^https?://[^/]+")
    model: str
    api_key_env: str = "OPENAI_API_KEY"
    extra_body: dict[str, object] = Field(default_factory=dict)
    early_base_url: str | None = Field(default=None, pattern=r"^https?://[^/]+")
    early_model: str | None = None
    early_api_key_env: str | None = None
    early_extra_body: dict[str, object] | None = None
    no_speech_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    enable_speaker_anchor: bool = True
    speaker_model_path: str = SPEAKER_EMBEDDING_REPOSITORY
    speaker_hard_reject_threshold: float = Field(default=0.12, ge=-1.0, le=1.0)
    speaker_reject_threshold: float = Field(default=0.25, ge=-1.0, le=1.0)
    speaker_min_voiced_seconds: float = Field(default=0.35, gt=0.0)
    speaker_hard_reject_min_voiced_seconds: float = Field(default=0.75, gt=0.0)
    early_probe_voiced_ms: tuple[int, ...] = Field(
        default=(350, 650, 1000, 1450, 2000, 2700)
    )
    early_llm_cut_confidence: float = Field(default=0.80, ge=0.5, le=1.0)
    early_max_human_prob: float = Field(default=0.15, ge=0.0, le=1.0)
    early_stop_human_prob: float = Field(default=0.92, ge=0.5, le=1.0)
    early_stop_streak: int = Field(default=2, ge=1)
    idle_semantic_gate: bool = True
    timeout_s: float = Field(default=0.8, gt=0.0)

    @model_validator(mode="after")
    def validate_thresholds_and_schedule(self) -> OverlapGateConfig:
        if self.speaker_hard_reject_threshold > self.speaker_reject_threshold:
            raise ValueError(
                "speaker_hard_reject_threshold must be less than or equal to speaker_reject_threshold"
            )
        else:
            pass
        if (self.early_base_url is None) != (self.early_model is None):
            raise ValueError(
                "early_base_url and early_model must either both be set or both be omitted"
            )
        else:
            pass
        if (
            self.early_base_url is None
            and (
                self.early_api_key_env is not None
                or self.early_extra_body is not None
            )
        ):
            raise ValueError(
                "early_api_key_env and early_extra_body require early_base_url and early_model"
            )
        else:
            pass
        previous_ms = 0
        for checkpoint_ms in self.early_probe_voiced_ms:
            if checkpoint_ms <= previous_ms:
                raise ValueError(
                    "early_probe_voiced_ms must contain strictly increasing positive millisecond values"
                )
            else:
                previous_ms = checkpoint_ms
        return self


def has_lexical_content(text: str) -> bool:
    return any(ch.isalnum() or ("\u4e00" <= ch <= "\u9fff") for ch in text)


def extract_voiced_pcm(pcm_bytes: bytes) -> tuple[np.ndarray, float, float]:
    """Return trimmed voiced waveform, voiced span in seconds, and RMS amplitude."""
    usable_bytes = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable_bytes < 320:
        return np.zeros(0, dtype=np.float32), 0.0, 0.0
    else:
        waveform = (
            np.frombuffer(pcm_bytes[:usable_bytes], dtype="<i2").astype(np.float32)
            / 32768.0
        )
    frame_len = 320
    frame_count = len(waveform) // frame_len
    if frame_count == 0:
        rms = float(np.sqrt(np.mean(waveform * waveform) + 1e-12))
        return waveform, 0.0, rms
    else:
        frames = waveform[: frame_count * frame_len].reshape(frame_count, frame_len)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        loud_frames = np.flatnonzero(frame_rms > 0.012)
    if loud_frames.size == 0:
        loud_indices = np.flatnonzero(np.abs(waveform) > 0.01)
        if loud_indices.size == 0:
            rms = float(np.sqrt(np.mean(waveform * waveform) + 1e-12))
            return waveform, 0.0, rms
        else:
            start_sample = int(loud_indices[0])
            end_sample = int(loud_indices[-1])
    else:
        start_sample = int(loud_frames[0]) * frame_len
        end_sample = min(len(waveform), (int(loud_frames[-1]) + 1) * frame_len)
    pad_start = max(0, start_sample - 800)
    pad_end = min(len(waveform), end_sample + 800)
    trimmed = waveform[pad_start:pad_end]
    span_seconds = max(0.0, float(end_sample - start_sample) / SAMPLE_RATE_HZ)
    rms = float(np.sqrt(np.mean(trimmed * trimmed) + 1e-12))
    return trimmed, span_seconds, rms


def three_way_class_probabilities(
    response_json: dict[str, object],
) -> tuple[str, dict[str, float]]:
    """Extract calibrated H, U, and A probabilities from OpenAI top_logprobs."""
    default_probs = {"H": 0.0, "U": 1.0, "A": 0.0}
    choices = response_json.get("choices")
    if not isinstance(choices, list) or not choices:
        return "", default_probs
    else:
        first_choice = choices[0]
    if not isinstance(first_choice, dict):
        return "", default_probs
    else:
        message = first_choice.get("message")
        answer = (
            str(message.get("content") or "").strip().upper()
            if isinstance(message, dict)
            else ""
        )
    logprobs = first_choice.get("logprobs")
    if not isinstance(logprobs, dict):
        return answer, default_probs
    else:
        content_entries = logprobs.get("content")
    if not isinstance(content_entries, list) or not content_entries:
        return answer, default_probs
    else:
        first_entry = content_entries[0]
    top_entries = (
        first_entry.get("top_logprobs") if isinstance(first_entry, dict) else None
    )
    if not isinstance(top_entries, list):
        return answer, default_probs
    else:
        class_logprobs: dict[str, float] = {}
    for entry in top_entries:
        if not isinstance(entry, dict):
            continue
        else:
            token = str(entry.get("token", "")).strip().upper()
            value = entry.get("logprob")
        if token in ("H", "U", "A") and isinstance(value, (int, float)):
            existing = class_logprobs.get(token)
            if existing is None or float(value) > existing:
                class_logprobs[token] = float(value)
            else:
                pass
        else:
            pass
    if len(class_logprobs) == 3:
        shift = max(class_logprobs.values())
        weights = {
            label: math.exp(logprob - shift)
            for label, logprob in class_logprobs.items()
        }
        total = sum(weights.values())
        if total > 0.0:
            return answer, {
                label: weights[label] / total for label in ("H", "U", "A")
            }
        else:
            return answer, default_probs
    else:
        # note (0xtoward): when any class is absent from top_logprobs, bound present classes by absolute exp(logprob) instead of renormalizing a low-probability token to 1.0.
        return answer, {
            label: (
                min(1.0, math.exp(class_logprobs[label]))
                if label in class_logprobs and class_logprobs[label] <= 0.0
                else 0.0
            )
            for label in ("H", "U", "A")
        }


class OverlapGateSession:
    """Per-session three-signal overlap gate (AuT-NS, 3-zone speaker verification, calibrated semantic classifier)."""

    def __init__(self, config: OverlapGateConfig) -> None:
        self.config = config
        self.client = httpx.AsyncClient(
            timeout=config.timeout_s,
            headers=bearer_headers(config.api_key_env),
        )
        if config.early_base_url is not None:
            early_key_env = config.early_api_key_env or config.api_key_env
            self.early_client = httpx.AsyncClient(
                timeout=config.timeout_s,
                headers=bearer_headers(early_key_env),
            )
        else:
            self.early_client = None
        self.speaker_model = (
            load_speaker_embedding_model(config.speaker_model_path)
            if config.enable_speaker_anchor
            else None
        )
        self.turn_count = 0
        self.primary_embedding: np.ndarray | None = None
        self.primary_rms: float | None = None
        self.enroll_task: asyncio.Task[tuple[np.ndarray, float] | None] | None = None
        self.last_user_text = ""
        self.active_reply_turn: int | None = None
        self.ended_reply_turns: set[int] = set()
        self.reply_texts: dict[int, str] = {}
        self.last_reply_text = ""

    def note_reply_delta(self, turn: int | None, delta: str) -> None:
        if turn is None or turn in self.ended_reply_turns:
            return
        else:
            self.active_reply_turn = turn
            self.reply_texts[turn] = self.reply_texts.get(turn, "") + delta

    def note_reply_end(self, turn: int | None) -> None:
        if turn is None:
            return
        else:
            self.ended_reply_turns.add(turn)
        if len(self.ended_reply_turns) > MAX_ENDED_REPLY_TURNS:
            cutoff = min(self.ended_reply_turns)
            self.ended_reply_turns.discard(cutoff)
        else:
            pass
        ended_text = self.reply_texts.pop(turn, None)
        if ended_text is not None:
            self.last_reply_text = ended_text
        else:
            pass
        stale_turns = [key for key in self.reply_texts if key < turn]
        for key in stale_turns:
            del self.reply_texts[key]
        if self.active_reply_turn == turn:
            self.active_reply_turn = None
        else:
            pass

    def adopt(self, previous: OverlapGateSession) -> None:
        """Preserve speaker enrollment and reply context across recognizer reloads."""
        self.turn_count = previous.turn_count
        self.primary_embedding = previous.primary_embedding
        self.primary_rms = previous.primary_rms
        self.enroll_task = previous.enroll_task
        previous.enroll_task = None
        self.last_user_text = previous.last_user_text
        self.active_reply_turn = previous.active_reply_turn
        self.ended_reply_turns = set(previous.ended_reply_turns)
        self.reply_texts = dict(previous.reply_texts)
        self.last_reply_text = previous.last_reply_text

    def state_bytes(self) -> int:
        chars = (
            len(self.last_user_text)
            + len(self.last_reply_text)
            + sum(len(text) for text in self.reply_texts.values())
        )
        embedding_bytes = (
            int(self.primary_embedding.nbytes)
            if self.primary_embedding is not None
            else 0
        )
        return chars * 4 + embedding_bytes + len(self.ended_reply_turns) * 8

    def current_reply_context(self) -> tuple[bool, str]:
        if self.active_reply_turn is not None:
            return True, self.reply_texts.get(self.active_reply_turn, "")
        else:
            return False, self.last_reply_text

    def speaker_match_label(self, similarity: float | None) -> str:
        if similarity is None:
            return "unknown (short or unenrolled)"
        elif similarity >= self.config.speaker_reject_threshold:
            return "same primary speaker"
        else:
            return "low match (possible different speaker or far-field room mic)"

    def compute_embedding(self, waveform: np.ndarray) -> np.ndarray | None:
        if self.speaker_model is None or len(waveform) < 4800:
            return None
        else:
            return self.speaker_model.embed(waveform)

    async def enroll_primary_speaker(
        self, waveform: np.ndarray, rms: float
    ) -> tuple[np.ndarray, float] | None:
        try:
            embedding = await asyncio.to_thread(self.compute_embedding, waveform)
        except Exception as exc:
            logger.warning(f"background speaker enrollment failed: {exc!r}")
            return None
        if embedding is not None:
            self.primary_embedding = embedding
            self.primary_rms = rms
            return embedding, rms
        else:
            return None

    def sync_enrollment(self) -> None:
        if (
            self.primary_embedding is None
            and self.enroll_task is not None
            and self.enroll_task.done()
            and not self.enroll_task.cancelled()
            and self.enroll_task.exception() is None
        ):
            enrolled = self.enroll_task.result()
            if enrolled is not None:
                self.primary_embedding, self.primary_rms = enrolled
            else:
                pass
        else:
            pass

    def maybe_start_enrollment(
        self, waveform: np.ndarray, speech_seconds: float, rms: float
    ) -> None:
        if (
            self.speaker_model is not None
            and self.primary_embedding is None
            and (self.enroll_task is None or self.enroll_task.done())
            and speech_seconds >= max(0.45, self.config.speaker_min_voiced_seconds)
            and len(waveform) >= 4800
        ):
            self.enroll_task = asyncio.create_task(
                self.enroll_primary_speaker(waveform, rms)
            )
        else:
            pass

    async def await_enrollment(self) -> None:
        if self.enroll_task is not None and not self.enroll_task.done():
            await asyncio.shield(self.enroll_task)
        else:
            pass
        self.sync_enrollment()

    async def evaluate_early_probe(
        self,
        pcm_bytes: bytes,
        early_text: str,
        no_speech_prob: float | None = None,
    ) -> tuple[EarlyProbeAction, str]:
        """Classify an in-flight mid-reply prefix using acoustic non-speech, 3-zone speaker verification, and 3-way calibrated logprobs."""
        if (
            self.config.no_speech_threshold is not None
            and no_speech_prob is not None
            and no_speech_prob >= self.config.no_speech_threshold
        ):
            return "stop_ns", f"early_no_speech({no_speech_prob:.3f})"
        else:
            pass

        stripped = early_text.strip()
        if not stripped or not has_lexical_content(stripped):
            return "hold", "early_empty"
        else:
            pass

        await self.await_enrollment()

        waveform, speech_seconds, _ = extract_voiced_pcm(pcm_bytes)
        speaker_similarity: float | None = None
        if self.primary_embedding is not None:
            if (
                speech_seconds >= self.config.speaker_min_voiced_seconds
                and len(waveform) >= 4800
            ):
                embedding = await asyncio.to_thread(self.compute_embedding, waveform)
                if embedding is not None:
                    speaker_similarity = float(
                        np.dot(self.primary_embedding, embedding)
                    )
                else:
                    pass
            else:
                pass
            if speaker_similarity is None:
                return "hold", "early_sv_pending"
            elif (
                speaker_similarity < self.config.speaker_hard_reject_threshold
                and speech_seconds >= self.config.speaker_hard_reject_min_voiced_seconds
            ):
                return "stop_sv", f"early_sv_hard_reject({speaker_similarity:.2f})"
            elif speaker_similarity < self.config.speaker_reject_threshold:
                return "hold", f"early_sv_grey_hold({speaker_similarity:.2f})"
            else:
                pass
        else:
            pass

        _, reply_text = self.current_reply_context()
        user_message = (
            f'Assistant currently speaking: "{reply_text[:160]}"\n'
            f'Incoming speech prefix: "{stripped}"\n'
            "Class (H, U, or A):"
        )
        client = self.early_client if self.early_client is not None else self.client
        base_url = self.config.early_base_url or self.config.base_url
        model = self.config.early_model or self.config.model
        extra_body = (
            self.config.early_extra_body
            if self.config.early_base_url is not None
            else self.config.extra_body
        )
        payload: dict[str, object] = {
            "model": model,
            "messages": [
                {"role": "system", "content": EARLY_PROBE_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            "temperature": 0.0,
            "max_tokens": 1,
            "logprobs": True,
            "top_logprobs": 5,
        }
        if extra_body:
            payload.update(extra_body)
        else:
            pass

        try:
            response = await client.post(
                f"{base_url.rstrip('/')}/chat/completions",
                json=payload,
            )
            response.raise_for_status()
            answer, probs = three_way_class_probabilities(response.json())
        except Exception:
            return "hold", "early_llm_err"

        prob_assistant = probs["A"]
        prob_human = probs["H"]
        if (
            answer.startswith("A")
            and prob_assistant >= self.config.early_llm_cut_confidence
            and prob_human <= self.config.early_max_human_prob
        ):
            return (
                "cut",
                f"early_llm_cut(cls={answer},pA={prob_assistant:.2f},pH={prob_human:.2f},sim={speaker_similarity})",
            )
        elif (
            answer.startswith("H")
            and prob_human >= self.config.early_stop_human_prob
        ):
            return (
                "stop_h",
                f"early_llm_stop_h(cls={answer},pH={prob_human:.2f},pA={prob_assistant:.2f},sim={speaker_similarity})",
            )
        else:
            return (
                "hold",
                f"early_llm_hold(cls={answer},pA={prob_assistant:.2f},pH={prob_human:.2f},sim={speaker_similarity})",
            )

    async def should_accept(
        self,
        pcm_bytes: bytes,
        text: str,
        *,
        no_speech_prob: float | None = None,
    ) -> tuple[bool, str, float]:
        """Decide whether a completed utterance should enter the dialog."""
        start_time = time.perf_counter()
        if (
            self.config.no_speech_threshold is not None
            and no_speech_prob is not None
            and no_speech_prob >= self.config.no_speech_threshold
        ):
            return (
                False,
                f"no_speech({no_speech_prob:.3f})",
                (time.perf_counter() - start_time) * 1000.0,
            )
        else:
            pass

        stripped = text.strip()
        if not stripped or not has_lexical_content(stripped):
            return False, "empty", (time.perf_counter() - start_time) * 1000.0
        else:
            pass

        waveform, speech_seconds, rms = extract_voiced_pcm(pcm_bytes)

        if self.turn_count == 0:
            self.maybe_start_enrollment(waveform, speech_seconds, rms)
            self.turn_count += 1
            self.last_user_text = stripped
            return (
                True,
                "turn1_enroll_async",
                (time.perf_counter() - start_time) * 1000.0,
            )
        else:
            pass

        await self.await_enrollment()

        speaker_similarity: float | None = None
        if (
            self.primary_embedding is not None
            and speech_seconds >= self.config.speaker_min_voiced_seconds
            and len(waveform) >= 4800
        ):
            try:
                embedding = await asyncio.to_thread(self.compute_embedding, waveform)
                if embedding is not None:
                    speaker_similarity = float(
                        np.dot(self.primary_embedding, embedding)
                    )
                else:
                    pass
            except Exception as exc:
                logger.warning(f"speaker verification failed: {exc!r}")
        else:
            pass

        if (
            speaker_similarity is not None
            and speaker_similarity < self.config.speaker_hard_reject_threshold
            and speech_seconds >= self.config.speaker_hard_reject_min_voiced_seconds
        ):
            return (
                False,
                f"bg_speaker_sv({speaker_similarity:.2f})",
                (time.perf_counter() - start_time) * 1000.0,
            )
        else:
            pass

        is_active, reply_text = self.current_reply_context()
        if not is_active and not self.config.idle_semantic_gate:
            self.maybe_start_enrollment(waveform, speech_seconds, rms)
            self.turn_count += 1
            self.last_user_text = stripped
            return (
                True,
                f"idle_accept(sim={speaker_similarity})",
                (time.perf_counter() - start_time) * 1000.0,
            )
        else:
            pass

        system_prompt = (
            FINAL_ACTIVE_SYSTEM_PROMPT if is_active else FINAL_IDLE_SYSTEM_PROMPT
        )
        reply_state = "currently speaking" if is_active else "idle"
        user_message = (
            f'Assistant reply ({reply_state}): "{reply_text[:200]}"\n'
            f"Speaker match with primary user: {self.speaker_match_label(speaker_similarity)}\n"
            f'Incoming utterance ({speech_seconds:.1f}s): "{stripped}"\n'
            "Class (H or A):"
        )
        payload: dict[str, object] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "temperature": 0.0,
            "max_tokens": 1,
        }
        if self.config.extra_body:
            payload.update(self.config.extra_body)
        else:
            pass

        try:
            response = await self.client.post(
                f"{self.config.base_url.rstrip('/')}/chat/completions",
                json=payload,
            )
            response.raise_for_status()
            answer = (
                response.json()["choices"][0]["message"].get("content") or ""
            ).strip().upper()
            latency_ms = (time.perf_counter() - start_time) * 1000.0
        except Exception as exc:
            logger.warning(f"overlap gate LLM call failed (fail-open): {exc!r}")
            self.maybe_start_enrollment(waveform, speech_seconds, rms)
            self.turn_count += 1
            self.last_user_text = stripped
            return (
                True,
                "llm_gate_error_failopen",
                (time.perf_counter() - start_time) * 1000.0,
            )

        if answer.startswith("H"):
            return False, f"llm_gate_ignore(cls=H,sim={speaker_similarity})", latency_ms
        else:
            self.maybe_start_enrollment(waveform, speech_seconds, rms)
            self.turn_count += 1
            self.last_user_text = stripped
            return (
                True,
                f"llm_gate_respond(cls={answer!r},sim={speaker_similarity})",
                latency_ms,
            )

    async def close(self) -> None:
        if self.enroll_task is not None and not self.enroll_task.done():
            self.enroll_task.cancel()
        else:
            pass
        await self.client.aclose()
        if self.early_client is not None:
            await self.early_client.aclose()
        else:
            pass
