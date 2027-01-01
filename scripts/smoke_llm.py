from __future__ import annotations

import argparse
import sys

from graphRAG.config import env, settings_yaml
from graphRAG.generation.llm_client import LLMClient, LLMClientConfig, LLMUnavailable
from graphRAG.generation.models import Message
from graphRAG.generation.providers.fake import FakeProvider, Step
from graphRAG.generation.providers.factory import build_llm_client


def _messages() -> list[Message]:
    return [
        Message(role="system", content="Respond in one short sentence."),
        Message(role="user", content="Reply with: Smoke test OK."),
    ]


def _build_fake_client(settings: dict) -> LLMClient:
    primary = FakeProvider(
        name="fake-primary",
        steps=[Step(text="Smoke test OK.", input_tokens=12, output_tokens=5)],
        chunk_size=6,
    )
    fallback = FakeProvider(
        name="fake-fallback",
        steps=[Step(text="Smoke test OK (fallback).", input_tokens=12, output_tokens=7)],
        chunk_size=8,
    )
    client_cfg = LLMClientConfig.from_settings(settings)
    return LLMClient(providers=[primary, fallback], config=client_cfg)


def _run_complete(client: LLMClient) -> None:
    print("=== complete() ===")
    res = client.complete(_messages())
    print(f"model: {res.model}")
    print(f"text:  {res.text.strip()}")
    for a in res.usage.attempts:
        print(
            f"  attempt model={a.model} outcome={a.outcome} "
            f"in={a.input_tokens} out={a.output_tokens} latency_ms={a.latency_ms:.1f}"
        )


def _run_stream(client: LLMClient) -> None:
    print("\n=== stream() ===")
    for event in client.stream(_messages()):
        if event.type == "delta":
            print(event.text, end="", flush=True)
        elif event.type == "done":
            print(f"\n[done] model={event.model} full_len={len(event.full_text)}")
            if event.usage:
                for a in event.usage.attempts:
                    print(
                        f"  attempt model={a.model} outcome={a.outcome} "
                        f"in={a.input_tokens} out={a.output_tokens} latency_ms={a.latency_ms:.1f}"
                    )
        elif event.type == "error":
            print(f"\n[error] committed={event.committed} error={event.error}")
            sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fake", action="store_true", help="Use FakeProvider instead of live APIs")
    args = parser.parse_args()

    cfg_env = env()
    settings = settings_yaml()

    if args.fake:
        client = _build_fake_client(settings)
    else:
        missing = [
            name
            for name, val in (
                ("GROQ_API_KEY", cfg_env.groq_api_key),
                ("GEMINI_FALLBACK_API_KEY", cfg_env.gemini_fallback_api_key),
            )
            if not val
        ]
        if missing:
            print(f"Warning: missing env vars: {', '.join(missing)}")

        built = build_llm_client()
        if isinstance(built, LLMClient):
            client = built
        else:
            client = LLMClient(providers=built, config=LLMClientConfig.from_settings(settings))

    try:
        _run_complete(client)
        _run_stream(client)
    except LLMUnavailable as exc:
        print(f"FAILED: {exc}")
        for a in exc.usage.attempts:
            print(f"  attempt model={a.model} outcome={a.outcome} error={a.error}")
        sys.exit(1)


if __name__ == "__main__":
    main()