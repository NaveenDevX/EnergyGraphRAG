"""Provider-independent LLM client: retries, backoff, model fallback, streaming commit point.

Real providers are thin adapters (generation/providers/) that translate their SDK's errors into
the exceptions below. Everything about *resilience* lives here, once, and is tested with a fake.

Streaming contract (commit point = the first text delta forwarded to the caller):
  before it: retry with backoff, then fall back to the next model; the caller never sees a failure
  after it:  no retry, no fallback (that would duplicate or mix answers); emit a terminal error event
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from graphRAG.generation.models import Attempt, Message, Usage

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- errors (adapters raise these)
class LLMError(Exception):
    """Base class. Adapters must translate SDK exceptions into a subclass of this."""


class TransientLLMError(LLMError):
    """Worth retrying: rate limit, 5xx, connection reset, empty output."""


class LLMTimeout(TransientLLMError):
    """Connection, time-to-first-token or total timeout."""


class PermanentLLMError(LLMError):
    """Retrying the same model cannot help: bad request, auth, context too long, policy block."""


class LLMUnavailable(LLMError):
    """Every model failed. Carries the attempts so the caller can still account for them."""

    def __init__(self, message: str, usage: Usage) -> None:
        super().__init__(message)
        self.usage = usage


# --------------------------------------------------------------------------- adapter interface
class ProviderResult(BaseModel):
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class StreamPiece(BaseModel):
    """A text delta, or (with empty text) the usage report that closes the stream."""

    text: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None


class LLMProvider(Protocol):
    name: str  # model identifier, stamped on every Attempt and Answer

    def complete(
        self, messages: Sequence[Message], *, max_tokens: int, temperature: float, timeout_s: float
    ) -> ProviderResult: ...

    def stream(
        self, messages: Sequence[Message], *, max_tokens: int, temperature: float, timeout_s: float
    ) -> Iterator[StreamPiece]: ...


# --------------------------------------------------------------------------- client
class LLMClientConfig(BaseModel):
    max_retries: int = Field(default=2, ge=0)      # per model: up to max_retries + 1 calls
    backoff_base_s: float = Field(default=0.5, ge=0)
    backoff_max_s: float = Field(default=8.0, ge=0)
    max_tokens: int = Field(default=1024, ge=1)
    temperature: float = Field(default=0.0, ge=0)
    timeout_s: float = Field(default=60.0, gt=0)
    # Hold output back until this many characters have arrived before committing. 0 = commit on
    # the first delta (lowest latency). Larger values widen the window in which fallback is invisible.
    commit_after_chars: int = Field(default=0, ge=0)

    @classmethod
    def from_settings(cls, settings: Mapping) -> LLMClientConfig:
        return cls(**dict(settings.get("generation", {}).get("llm", {})))


class CompletionResult(BaseModel):
    text: str
    model: str
    usage: Usage


class ClientEvent(BaseModel):
    type: Literal["delta", "done", "error"]
    text: str = ""                     # delta: the new text
    full_text: str = ""                # done: whole answer; error: whatever had been sent
    model: str | None = None
    usage: Usage | None = None         # done / error
    error: str | None = None
    committed: bool = False            # error only: True = partial output already reached the caller


class LLMClient:
    def __init__(
        self,
        providers: Sequence[LLMProvider],
        config: LLMClientConfig | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.perf_counter,
        jitter: Callable[[float], float] | None = None,
    ) -> None:
        if not providers:
            raise ValueError("LLMClient needs at least one provider (primary first, then fallbacks)")
        self.providers = list(providers)
        self.config = config or LLMClientConfig()
        self._sleep, self._clock = sleep, clock
        self._jitter = jitter or (lambda d: d * random.uniform(0.8, 1.2))

    # ----------------------------------------------------------------- helpers
    def _delay(self, retry_index: int) -> float:
        cfg = self.config
        return self._jitter(min(cfg.backoff_base_s * (2 ** retry_index), cfg.backoff_max_s))

    def _ms(self, t0: float) -> float:
        return (self._clock() - t0) * 1000.0

    def _failed(self, provider: LLMProvider, exc: LLMError, t0: float, *,
                streamed: bool, interrupted: bool = False) -> Attempt:
        outcome = "interrupted" if interrupted else ("timeout" if isinstance(exc, LLMTimeout) else "error")
        return Attempt(model=provider.name, outcome=outcome, latency_ms=self._ms(t0),
                       streamed=streamed, error=f"{type(exc).__name__}: {exc}"[:300])

    # ----------------------------------------------------------------- non-streaming
    def complete(self, messages: Sequence[Message]) -> CompletionResult:
        cfg, usage, last = self.config, Usage(), None
        for provider in self.providers:
            for n in range(cfg.max_retries + 1):
                t0 = self._clock()
                try:
                    res = provider.complete(messages, max_tokens=cfg.max_tokens,
                                            temperature=cfg.temperature, timeout_s=cfg.timeout_s)
                    if not res.text.strip():
                        raise TransientLLMError("empty completion")
                except LLMError as exc:
                    usage.attempts.append(self._failed(provider, exc, t0, streamed=False))
                    last = exc
                    log.warning("LLM attempt failed model=%s try=%d: %s", provider.name, n + 1, exc)
                    if isinstance(exc, PermanentLLMError):
                        break                                   # retrying this model cannot help
                    if n < cfg.max_retries:
                        self._sleep(self._delay(n))
                    continue
                usage.attempts.append(Attempt(
                    model=provider.name, outcome="ok", input_tokens=res.input_tokens,
                    output_tokens=res.output_tokens, latency_ms=self._ms(t0)))
                return CompletionResult(text=res.text, model=provider.name, usage=usage)
        raise LLMUnavailable(f"all models failed; last error: {last}", usage)

    # ----------------------------------------------------------------- streaming
    def stream(self, messages: Sequence[Message]) -> Iterator[ClientEvent]:
        cfg, usage, last = self.config, Usage(), None
        for provider in self.providers:
            for n in range(cfg.max_retries + 1):
                t0 = self._clock()
                parts: list[str] = []          # everything this attempt received
                pending: list[str] = []        # received but not yet forwarded (buffered mode)
                pending_len, committed = 0, False
                in_tok = out_tok = 0
                try:
                    for piece in provider.stream(messages, max_tokens=cfg.max_tokens,
                                                 temperature=cfg.temperature, timeout_s=cfg.timeout_s):
                        if piece.input_tokens is not None:
                            in_tok = piece.input_tokens
                        if piece.output_tokens is not None:
                            out_tok = piece.output_tokens
                        if not piece.text:
                            continue
                        parts.append(piece.text)
                        if committed:
                            yield ClientEvent(type="delta", text=piece.text)
                            continue
                        pending.append(piece.text)
                        pending_len += len(piece.text)
                        if pending_len >= cfg.commit_after_chars:      # COMMIT POINT
                            committed = True
                            yield ClientEvent(type="delta", text="".join(pending))
                            pending.clear()
                    if not parts:
                        raise TransientLLMError("empty stream")
                    if pending:                                         # ended below the threshold
                        committed = True
                        yield ClientEvent(type="delta", text="".join(pending))
                except LLMError as exc:
                    usage.attempts.append(
                        self._failed(provider, exc, t0, streamed=True, interrupted=committed))
                    last = exc
                    log.warning("LLM stream failed model=%s try=%d committed=%s: %s",
                                provider.name, n + 1, committed, exc)
                    if committed:
                        # Output already reached the caller: never retry or fall back.
                        yield ClientEvent(type="error", full_text="".join(parts), model=provider.name,
                                          usage=usage, error=str(exc), committed=True)
                        return
                    if isinstance(exc, PermanentLLMError):
                        break
                    if n < cfg.max_retries:
                        self._sleep(self._delay(n))
                    continue
                usage.attempts.append(Attempt(
                    model=provider.name, outcome="ok", input_tokens=in_tok, output_tokens=out_tok,
                    latency_ms=self._ms(t0), streamed=True))
                yield ClientEvent(type="done", full_text="".join(parts), model=provider.name, usage=usage)
                return
        yield ClientEvent(type="error", usage=usage, committed=False,
                          error=f"all models failed; last error: {last}")