from __future__ import annotations

from collections.abc import Iterator, Sequence

from groq import APIConnectionError, APIStatusError, APITimeoutError, Groq

from graphRAG.generation.llm_client import (
    LLMTimeout,
    PermanentLLMError,
    ProviderResult,
    StreamPiece,
    TransientLLMError,
)
from graphRAG.generation.models import Message


class GroqProvider:
    def __init__(self, model: str, api_key: str) -> None:
        if not api_key:
            raise ValueError("GROQ_API_KEY is required for GroqProvider")
        self.name = model
        self._client = Groq(api_key=api_key, max_retries=0)

    def complete(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        temperature: float,
        timeout_s: float,
    ) -> ProviderResult:
        payload = [{"role": m.role, "content": m.content} for m in messages]
        try:
            resp = self._client.with_options(timeout=timeout_s).chat.completions.create(
                model=self.name,
                messages=payload,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except APITimeoutError as exc:
            raise LLMTimeout(str(exc)) from exc
        except APIConnectionError as exc:
            raise TransientLLMError(str(exc)) from exc
        except APIStatusError as exc:
            raise self._map_status(exc) from exc

        text = (resp.choices[0].message.content or "") if resp.choices else ""
        usage = resp.usage
        return ProviderResult(
            text=text,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )

    def stream(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        temperature: float,
        timeout_s: float,
    ) -> Iterator[StreamPiece]:
        payload = [{"role": m.role, "content": m.content} for m in messages]
        try:
            stream = self._client.with_options(timeout=timeout_s).chat.completions.create(
                model=self.name,
                messages=payload,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=True,
            )
            in_tok: int | None = None
            out_tok: int | None = None
            for chunk in stream:
                x_groq = getattr(chunk, "x_groq", None)
                usage = getattr(x_groq, "usage", None) if x_groq is not None else None
                if usage is not None:
                    in_tok = getattr(usage, "prompt_tokens", in_tok)
                    out_tok = getattr(usage, "completion_tokens", out_tok)
                if chunk.choices:
                    delta = chunk.choices[0].delta.content or ""
                    if delta:
                        yield StreamPiece(text=delta)
            yield StreamPiece(input_tokens=in_tok, output_tokens=out_tok)
        except APITimeoutError as exc:
            raise LLMTimeout(str(exc)) from exc
        except APIConnectionError as exc:
            raise TransientLLMError(str(exc)) from exc
        except APIStatusError as exc:
            raise self._map_status(exc) from exc

    @staticmethod
    def _map_status(exc: APIStatusError) -> Exception:
        status = getattr(exc, "status_code", 0) or 0
        if status == 408 or status == 429 or status >= 500:
            return TransientLLMError(str(exc))
        return PermanentLLMError(str(exc))