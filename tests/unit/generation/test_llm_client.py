from __future__ import annotations

import pytest

from graphRAG.generation.llm_client import (
    LLMClient,
    LLMClientConfig,
    LLMTimeout,
    LLMUnavailable,
    PermanentLLMError,
    TransientLLMError,
)
from graphRAG.generation.models import Message
from graphRAG.generation.providers.fake import FakeProvider, Step


def _messages() -> list[Message]:
    return [
        Message(role="system", content="Answer with citations only."),
        Message(role="user", content="What was COP capex in 2025?"),
    ]


def _fake_clock():
    now = 100.0

    def clock() -> float:
        nonlocal now
        now += 0.05
        return now

    return clock


def test_complete_retries_transient_then_succeeds():
    sleeps: list[float] = []
    primary = FakeProvider(
        name="groq-primary",
        steps=[
            TransientLLMError("429 rate limit"),
            Step(text="Capex was $12B [E1].", input_tokens=200, output_tokens=15),
        ],
    )
    client = LLMClient(
        providers=[primary],
        config=LLMClientConfig(max_retries=2, backoff_base_s=0.5, backoff_max_s=4.0),
        sleep=sleeps.append,
        clock=_fake_clock(),
        jitter=lambda d: d,
    )

    result = client.complete(_messages())

    assert result.text == "Capex was $12B [E1]."
    assert result.model == "groq-primary"
    assert sleeps == [0.5]
    assert [a.outcome for a in result.usage.attempts] == ["error", "ok"]
    assert result.usage.attempts[-1].input_tokens == 200
    assert result.usage.attempts[-1].output_tokens == 15


def test_complete_skips_retries_on_permanent_error_and_falls_back():
    sleeps: list[float] = []
    primary = FakeProvider(name="groq-primary", steps=[PermanentLLMError("401 invalid key")])
    fallback = FakeProvider(name="gemini-fallback", steps=["Fallback answer [E2]."])

    client = LLMClient(
        providers=[primary, fallback],
        config=LLMClientConfig(max_retries=3),
        sleep=sleeps.append,
        clock=_fake_clock(),
        jitter=lambda d: d,
    )

    result = client.complete(_messages())

    assert primary.calls == 1
    assert fallback.calls == 1
    assert sleeps == []
    assert result.model == "gemini-fallback"
    assert [a.outcome for a in result.usage.attempts] == ["error", "ok"]


def test_complete_treats_blank_output_as_transient_and_raises_unavailable():
    primary = FakeProvider(name="groq-primary", steps=["   ", TransientLLMError("503")])
    fallback = FakeProvider(
        name="gemini-fallback",
        steps=[LLMTimeout("deadline"), LLMTimeout("deadline again")],
    )

    client = LLMClient(
        providers=[primary, fallback],
        config=LLMClientConfig(max_retries=1, backoff_base_s=0.0),
        sleep=lambda _: None,
        clock=_fake_clock(),
        jitter=lambda d: d,
    )

    with pytest.raises(LLMUnavailable) as exc_info:
        client.complete(_messages())

    attempts = exc_info.value.usage.attempts
    assert len(attempts) == 4
    assert attempts[-1].outcome == "timeout"


def test_stream_pre_commit_failure_falls_back_silently():
    primary = FakeProvider(
        name="groq-primary",
        steps=[Step(text="abc", error=TransientLLMError("reset"), fail_after_chars=3)],
        chunk_size=3,
    )
    fallback = FakeProvider(
        name="gemini-fallback",
        steps=[Step(text="Hello from fallback", input_tokens=50, output_tokens=10)],
        chunk_size=5,
    )

    client = LLMClient(
        providers=[primary, fallback],
        config=LLMClientConfig(max_retries=0, commit_after_chars=10),
        sleep=lambda _: None,
        clock=_fake_clock(),
        jitter=lambda d: d,
    )

    events = list(client.stream(_messages()))

    deltas = [e.text for e in events if e.type == "delta"]
    assert len(deltas) >= 1
    assert "".join(deltas) == "Hello from fallback"
    assert events[-1].type == "done"
    assert events[-1].model == "gemini-fallback"
    assert events[-1].full_text == "Hello from fallback"
    assert [a.outcome for a in events[-1].usage.attempts] == ["error", "ok"]


def test_stream_post_commit_failure_never_falls_back():
    primary = FakeProvider(
        name="groq-primary",
        steps=[
            Step(
                text="0123456789abcdef",
                error=TransientLLMError("mid-stream drop"),
                fail_after_chars=12,
            )
        ],
        chunk_size=6,
    )
    fallback = FakeProvider(name="gemini-fallback", steps=["Should never be called"])

    client = LLMClient(
        providers=[primary, fallback],
        config=LLMClientConfig(max_retries=2, commit_after_chars=5),
        sleep=lambda _: None,
        clock=_fake_clock(),
        jitter=lambda d: d,
    )

    events = list(client.stream(_messages()))
    error_event = events[-1]

    assert fallback.calls == 0
    assert error_event.type == "error"
    assert error_event.committed is True
    assert error_event.model == "groq-primary"
    assert error_event.full_text == "0123456789ab"
    assert error_event.usage is not None
    assert error_event.usage.attempts[-1].outcome == "interrupted"

def test_stream_pre_commit_failure_falls_back_silently():
    primary = FakeProvider(
        name="groq-primary",
        steps=[Step(text="abcdef", error=TransientLLMError("reset"), fail_after_chars=3)],
        chunk_size=3,
    )
    fallback = FakeProvider(
        name="gemini-fallback",
        steps=[Step(text="Hello from fallback", input_tokens=50, output_tokens=10)],
        chunk_size=5,
    )

    client = LLMClient(
        providers=[primary, fallback],
        config=LLMClientConfig(max_retries=0, commit_after_chars=10),
        sleep=lambda _: None,
        clock=_fake_clock(),
        jitter=lambda d: d,
    )

    events = list(client.stream(_messages()))

    deltas = [e.text for e in events if e.type == "delta"]
    assert "".join(deltas) == "Hello from fallback"
    assert events[-1].type == "done"
    assert events[-1].model == "gemini-fallback"
    assert events[-1].full_text == "Hello from fallback"
    assert [a.outcome for a in events[-1].usage.attempts] == ["error", "ok"]