from __future__ import annotations

from graphRAG.config import Env, env as load_env, settings_yaml
from graphRAG.generation.llm_client import LLMClient, LLMClientConfig, LLMProvider
from graphRAG.generation.providers.gemini import GeminiProvider
from graphRAG.generation.providers.groq import GroqProvider


def build_llm_client(
    *,
    settings: dict | None = None,
    runtime_env: Env | None = None,
    config: LLMClientConfig | None = None,
) -> LLMClient:
    cfg_yaml = settings if settings is not None else settings_yaml()
    cfg_env = runtime_env if runtime_env is not None else load_env()

    if not cfg_env.groq_api_key:
        raise RuntimeError("Missing GROQ_API_KEY in .env / environment for primary LLM provider")

    models_cfg = cfg_yaml.get("models", {})
    primary_model = models_cfg.get("synthesis") or cfg_env.groq_model

    providers: list[LLMProvider] = [
        GroqProvider(model=primary_model, api_key=cfg_env.groq_api_key)
    ]

    fallback_cfg = models_cfg.get("fallback", {})
    if fallback_cfg.get("enabled", False):
        fallback_model = fallback_cfg.get("model") or cfg_env.gemini_model
        if cfg_env.gemini_fallback_api_key:
            providers.append(
                GeminiProvider(model=fallback_model, api_key=cfg_env.gemini_fallback_api_key)
            )

    client_config = config or LLMClientConfig.from_settings(cfg_yaml)
    return LLMClient(providers=providers, config=client_config)