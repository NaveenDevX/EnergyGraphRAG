"""Pydantic models and ontology validation driven by config/schema.yaml."""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from pydantic import BaseModel, Field, model_validator

from graphRAG.config import schema_yaml

_SAFE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_SCHEMA = schema_yaml()


# ------------------------------------------------------------
# ONTOLOGY VALIDATION
# ------------------------------------------------------------

def _check_identifiers(names) -> None:
    """Validate Cypher labels and relationship identifiers."""
    bad = [
        name for name in names
        if not isinstance(name, str) or not _SAFE.fullmatch(name)
    ]

    if bad:
        raise ValueError(f"Unsafe identifiers in schema.yaml: {bad}")


_entity_types_raw = _SCHEMA.get("entity_types") or {}
_rel_types_raw = _SCHEMA.get("relationship_types") or {}

_check_identifiers(_entity_types_raw.keys())
_check_identifiers(_rel_types_raw.keys())

ENTITY_TYPES: set[str] = set(_entity_types_raw)
REL_TYPES: set[str] = set(_rel_types_raw)

ALLOWED: dict[str, tuple[set[str], set[str]]] = {
    rel: (
        set(spec.get("source") or []),
        set(spec.get("target") or []),
    )
    for rel, spec in _rel_types_raw.items()
}

ENTITY_PROPERTIES: dict[str, set[str]] = {
    entity: set(spec.get("properties") or [])
    for entity, spec in _entity_types_raw.items()
}

CLOSED_VOCAB: dict[str, dict[str, list[str]]] = (
    _SCHEMA.get("closed_vocabularies") or {}
)

CLOSED_TYPES: set[str] = set(_entity_types_raw) & set(CLOSED_VOCAB)


def _normalize_basin_seeds(raw_seeds: Any) -> dict[str, dict[str, Any]]:
    if isinstance(raw_seeds, dict):
        normalized: dict[str, dict[str, Any]] = {}
        for basin, spec in raw_seeds.items():
            if isinstance(spec, dict):
                normalized[str(basin)] = spec
            elif isinstance(spec, list):
                normalized[str(basin)] = {"aliases": spec}
            else:
                normalized[str(basin)] = {}
        return normalized
    if isinstance(raw_seeds, list):
        normalized = {}
        for item in raw_seeds:
            if isinstance(item, dict) and item.get("name"):
                name = str(item["name"])
                normalized[name] = {
                    k: v for k, v in item.items() if k != "name"
                }
        return normalized
    return {}


BASIN_SEEDS: dict[str, dict[str, Any]] = _normalize_basin_seeds(
    (_SCHEMA.get("seeds") or {}).get("Basin")
)

EDGE_PROPERTIES: set[str] = set(
    _SCHEMA.get("edge_properties") or []
)


# ------------------------------------------------------------
# CLOSED VOCABULARY NORMALIZATION
# ------------------------------------------------------------

def _key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


_CLOSED_INDEX: dict[tuple[str, str], str] = {}
for _entity_type, _vocabulary in CLOSED_VOCAB.items():
    for _canonical, _aliases in (_vocabulary or {}).items():
        for _alias in (_canonical, *(_aliases or [])):
            _keyed = (_entity_type, _key(str(_alias)))
            _CLOSED_INDEX.setdefault(_keyed, str(_canonical))


def canonical_closed(entity_type: str, name: str) -> str | None:
    """Resolve a closed-vocabulary name to its canonical form."""
    return _CLOSED_INDEX.get((entity_type, _key(name)))


# ------------------------------------------------------------
# PROMPT GENERATION
# ------------------------------------------------------------

def render_ontology_for_prompt() -> str:
    """Generate ontology instructions directly from schema.yaml."""

    lines = ["ENTITY TYPES:"]

    for name, spec in _entity_types_raw.items():
        lines.append(f"- {name}: {spec['description']}")

    lines.extend(["", "RELATIONSHIP TYPES:"])

    for name, spec in _rel_types_raw.items():
        source = "/".join(spec.get("source") or [])
        target = "/".join(spec.get("target") or [])

        lines.append(
            f"- {name} ({source} -> {target}): {spec['description']}"
        )

    relationship_rules = _SCHEMA.get("relationship_rules") or {}

    if relationship_rules:
        lines.extend(["", "RELATIONSHIP RULES:"])

        for name, rules in relationship_rules.items():
            lines.append(f"- {name}: {rules}")

    for entity_type, vocabulary in CLOSED_VOCAB.items():
        lines.extend([
            "",
            f"{entity_type} CLOSED VOCABULARY:"
        ])

        for canonical, aliases in (vocabulary or {}).items():
            alias_list = [str(a) for a in (aliases or [])]
            lines.append(
                f"- {canonical}: {', '.join(alias_list)}"
            )

    return "\n".join(lines)


# ------------------------------------------------------------
# EXTRACTION MODELS
# ------------------------------------------------------------

class EntityRef(BaseModel):
    type: str = Field(min_length=1, max_length=80)
    name: str = Field(min_length=2, max_length=120)

    @model_validator(mode="after")
    def validate_entity(self):
        self.name = self.name.strip()

        if not self.name:
            raise ValueError("Entity name cannot be empty")

        if self.type not in ENTITY_TYPES:
            raise ValueError(
                f"Unknown entity type {self.type!r}; "
                f"allowed: {sorted(ENTITY_TYPES)}"
            )

        if self.type in CLOSED_TYPES:
            canonical = canonical_closed(self.type, self.name)

            if canonical is None:
                raise ValueError(
                    f"{self.name!r} is not in the allowed "
                    f"{self.type} vocabulary"
                )

            self.name = canonical

        return self


class Relationship(BaseModel):
    type: str = Field(min_length=1, max_length=80)

    source: EntityRef
    target: EntityRef

    confidence: float = Field(ge=0.0, le=1.0)

    evidence: str = Field(
        min_length=10,
        max_length=500,
    )

    detail: str | None = Field(
        default=None,
        max_length=120,
    )

    @model_validator(mode="after")
    def validate_relationship(self):
        if self.type not in REL_TYPES:
            raise ValueError(
                f"Unknown relationship {self.type!r}; "
                f"allowed: {sorted(REL_TYPES)}"
            )

        source_types, target_types = ALLOWED[self.type]

        if (
            self.source.type not in source_types
            or self.target.type not in target_types
        ):
            raise ValueError(
                f"{self.type} must go "
                f"{sorted(source_types)} -> {sorted(target_types)}, "
                f"got {self.source.type} -> {self.target.type}"
            )

        return self


class Extraction(BaseModel):
    relationships: list[Relationship] = Field(default_factory=list)


# ------------------------------------------------------------
# DOCUMENT CHUNK
# ------------------------------------------------------------

class Chunk(BaseModel):
    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)

    ticker: str = Field(min_length=1)
    fiscal_year: int = Field(ge=1900, le=2100)

    item: str = Field(min_length=1)
    section_path: str = Field(min_length=1)

    idx: int = Field(ge=0)

    text: str = Field(min_length=1)
    chunk_hash: str = Field(min_length=1)
    source_url: str | None = None
    document_hash: str | None = None


# ------------------------------------------------------------
# GRAPH NODE
# ------------------------------------------------------------

class Node(BaseModel):
    id: str = Field(min_length=1)

    type: str = Field(min_length=1, max_length=80)
    name: str = Field(min_length=1, max_length=200)

    aliases: list[str] = Field(default_factory=list)

    properties: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_node(self):
        self.name = self.name.strip()

        if self.type not in ENTITY_TYPES:
            raise ValueError(
                f"Unknown node type {self.type!r}; "
                f"allowed: {sorted(ENTITY_TYPES)}"
            )

        allowed_properties = ENTITY_PROPERTIES[self.type]

        invalid_properties = (
            set(self.properties) - allowed_properties
        )

        if invalid_properties:
            raise ValueError(
                f"Invalid properties for {self.type}: "
                f"{sorted(invalid_properties)}; "
                f"allowed: {sorted(allowed_properties)}"
            )

        self.aliases = list({
            alias.strip()
            for alias in self.aliases
            if alias.strip()
        })

        if not self.name:
            raise ValueError("Node name cannot be empty")

        return self


# ------------------------------------------------------------
# GRAPH EDGE
# ------------------------------------------------------------

class Edge(BaseModel):
    src: str = Field(min_length=1)
    tgt: str = Field(min_length=1)

    rel: str = Field(min_length=1, max_length=80)

    chunk_ids: list[str] = Field(min_length=1)
    doc_ids: list[str] = Field(default_factory=list)

    confidence: float = Field(ge=0.0, le=1.0)

    evidence: list[str] = Field(min_length=1)
    detail: str | None = None

    valid_from: date | None = None
    valid_to: date | None = None
    reported_at: date | None = None

    @model_validator(mode="after")
    def validate_edge(self):
        if self.rel not in REL_TYPES:
            raise ValueError(
                f"Unknown edge relationship {self.rel!r}; "
                f"allowed: {sorted(REL_TYPES)}"
            )

        if self.src == self.tgt:
            raise ValueError("Self-referencing edges are not allowed")

        if any(not chunk_id.strip() for chunk_id in self.chunk_ids):
            raise ValueError("chunk_ids cannot contain empty values")

        if any(not item.strip() for item in self.evidence):
            raise ValueError("evidence cannot contain empty values")

        if self.valid_from and self.valid_to:
            if self.valid_to < self.valid_from:
                raise ValueError(
                    "valid_to cannot be earlier than valid_from"
                )

        return self


__all__ = [
    "ENTITY_TYPES",
    "REL_TYPES",
    "ALLOWED",
    "ENTITY_PROPERTIES",
    "CLOSED_TYPES",
    "BASIN_SEEDS",
    "EDGE_PROPERTIES",
    "canonical_closed",
    "render_ontology_for_prompt",
    "EntityRef",
    "Relationship",
    "Extraction",
    "Chunk",
    "Node",
    "Edge",
]