from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
DATA_DIR = ROOT / "data"

load_dotenv(ROOT / ".env")


def _yaml(name: str) -> dict:
    with open(CONFIG_DIR / name, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=1)
def settings_yaml() -> dict:
    return _yaml("settings.yaml")


@lru_cache(maxsize=1)
def schema_yaml() -> dict:
    return _yaml("schema.yaml")


@dataclass(frozen=True)
class Env:
    # SEC
    sec_user_agent: str

    # Neo4j
    neo4j_uri: str
    neo4j_user: str
    neo4j_password: str
    neo4j_database: str

    # Groq
    groq_api_key: str
    groq_model: str

    # Gemini fallback
    gemini_fallback_api_key: str
    gemini_model: str

    # Qdrant
    qdrant_api_key: str
    qdrant_cluster_endpoint: str


def env() -> Env:
    return Env(
        # SEC
        sec_user_agent=os.getenv("SEC_USER_AGENT", ""),

        # Neo4j
        neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        neo4j_user=os.getenv("NEO4J_USER", "neo4j"),
        neo4j_password=os.getenv("NEO4J_PASSWORD", ""),
        neo4j_database=os.getenv("NEO4J_DATABASE", "neo4j"),

        # Groq
        groq_api_key=os.getenv("GROQ_API_KEY", ""),
        groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),

        # Gemini fallback
        gemini_fallback_api_key=os.getenv(
            "GEMINI_FALLBACK_API_KEY", ""
        ),
        gemini_model=os.getenv(
            "GEMINI_MODEL", "gemini-3.5-flash-lite"
        ),

        # Qdrant
        qdrant_api_key=os.getenv("QDRANT_API_KEY", ""),
        qdrant_cluster_endpoint=os.getenv(
            "QDRANT_CLUSTER_ENDPOINT", ""
        ),
    )
