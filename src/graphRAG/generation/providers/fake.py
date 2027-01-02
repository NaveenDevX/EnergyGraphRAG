"""Scripted provider for tests and offline demos (`ask.py --fake`). No network, no keys."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from graphRAG.generation.llm_client import ProviderResult, StreamPiece, TransientLLMError
from graphRAG.generation.models import Message


@dataclass
class Step:
    """One scripted call. `error` is raised before any output, unless `fail_after_chars` is set
    (streaming only), in which case that many characters are emitted first."""

    text: str = "OK"
    error: Exception | None = None
    fail_after_chars: int | None = None
    input_tokens: int = 100
    output_tokens: int = 20


    def __post_init__(self) -> None:
        if self.fail_after_chars is not None:
            if self.error is None:
                raise ValueError("fail_after_chars requires error to be set")
            if not (0 <= self.fail_after_chars < len(self.text)):
                raise ValueError(
                    f"fail_after_chars ({self.fail_after_chars}) must be in [0, {len(self.text)}) "
                    "so the failure can trigger during streaming"
                )


def _as_step(item: "Step | str | Exception") -> Step:
    if isinstance(item, Step):
        return item
    if isinstance(item, Exception):
        return Step(error=item)
    return Step(text=item)


class FakeProvider:
    def __init__(
        self,
        name: str = "fake-model",
        steps: Sequence["Step | str | Exception"] = (),
        *,
        chunk_size: int = 8,
    ) -> None:
        self.name = name
        self.steps = [_as_step(s) for s in steps]
        self.chunk_size = chunk_size
        self.calls = 0
        self.requests: list[tuple[list[Message], dict]] = []

    def _next(self, messages: Sequence[Message], kwargs: dict) -> Step:
        self.requests.append((list(messages), kwargs))
        step = self.steps[self.calls] if self.calls < len(self.steps) else Step()
        self.calls += 1
        return step

    def complete(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        temperature: float,
        timeout_s: float,
    ) -> ProviderResult:
        step = self._next(
            messages,
            dict(max_tokens=max_tokens, temperature=temperature, timeout_s=timeout_s),
        )
        if step.error is not None:
            raise step.error
        return ProviderResult(
            text=step.text,
            input_tokens=step.input_tokens,
            output_tokens=step.output_tokens,
        )

    def stream(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        temperature: float,
        timeout_s: float,
    ) -> Iterator[StreamPiece]:
        step = self._next(
            messages,
            dict(max_tokens=max_tokens, temperature=temperature, timeout_s=timeout_s),
        )
        if step.error is not None and step.fail_after_chars is None:
            raise step.error
        sent = 0
        for i in range(0, len(step.text), self.chunk_size):
            piece = step.text[i : i + self.chunk_size]
            if step.fail_after_chars is not None and sent + len(piece) > step.fail_after_chars:
                head = piece[: step.fail_after_chars - sent]
                if head:
                    yield StreamPiece(text=head)
                raise step.error or TransientLLMError("stream dropped")
            sent += len(piece)
            yield StreamPiece(text=piece)
        yield StreamPiece(input_tokens=step.input_tokens, output_tokens=step.output_tokens)
