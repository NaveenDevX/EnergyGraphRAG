from __future__ import annotations

from collections.abc import Iterator, Sequence

from google import genai
from google.genai import types

from graphRAG.generation.llm_client import (
    LLMTimeout,
    PermanentLLMError,
    ProviderResult,
    StreamPiece,
    TransientLLMError,
)
from graphRAG.generation.models import Message


class GeminiProvider:
    def __init__(self, model: str, api_key: str) -> None:
        if not api_key:
            raise ValueError("GEMINI_FALLBACK_API_KEY is required for GeminiProvider")
        self.name = model
        self._client = genai.Client(api_key=api_key)

    @staticmethod
    def _split_messages(messages: Sequence[Message]) -> tuple[str | None, list[types.Content]]:
        system_parts: list[str] = []
        contents: list[types.Content] = []
        for msg in messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            else:
                role = "model" if msg.role == "assistant" else "user"
                contents.append(
                    types.Content(role=role, parts=[types.Part.from_text(text=msg.content)])
                )
        system_instruction = "\n\n".join(system_parts) if system_parts else None
        return system_instruction, contents

    def complete(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        temperature: float,
        timeout_s: float,
    ) -> ProviderResult:
        system_instruction, contents = self._split_messages(messages)
        cfg = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_tokens,
            http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),
        )
        try:
            resp = self._client.models.generate_content(
                model=self.name,
                contents=contents,
                config=cfg,
            )
        except Exception as exc:
            raise self._map_error(exc) from exc

        meta = getattr(resp, "usage_metadata", None)
        return ProviderResult(
            text=resp.text or "",
            input_tokens=getattr(meta, "prompt_token_count", 0) or 0,
            output_tokens=getattr(meta, "candidates_token_count", 0) or 0,
        )

    def stream(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        temperature: float,
        timeout_s: float,
    ) -> Iterator[StreamPiece]:
        system_instruction, contents = self._split_messages(messages)
        cfg = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_tokens,
            http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),
        )
        in_tok: int | None = None
        out_tok: int | None = None
        try:
            for chunk in self._client.models.generate_content_stream(
                model=self.name,
                contents=contents,
                config=cfg,
            ):
                meta = getattr(chunk, "usage_metadata", None)
                if meta is not None:
                    in_tok = getattr(meta, "prompt_token_count", in_tok)
                    out_tok = getattr(meta, "candidates_token_count", out_tok)
                if chunk.text:
                    yield StreamPiece(text=chunk.text)
            yield StreamPiece(input_tokens=in_tok, output_tokens=out_tok)
        except Exception as exc:
            raise self._map_error(exc) from exc

    @staticmethod
    def _map_error(exc: Exception) -> Exception:
        msg = str(exc).lower()
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if "timeout" in msg or "deadline" in msg or "timed out" in msg:
            return LLMTimeout(str(exc))
        if code in (408, 429, 500, 502, 503, 504) or any(
            k in msg for k in ("429", "resource_exhausted", "rate limit", "unavailable", "503", "500")
        ):
            return TransientLLMError(str(exc))
        return PermanentLLMError(str(exc))