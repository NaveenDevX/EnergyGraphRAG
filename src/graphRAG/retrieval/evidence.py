"""Per-request evidence map: the single source of truth for [E#] / [P#] labels."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

class ChunkEvidence(BaseModel):
    model_config = ConfigDict(frozen = True)

    label:str
    chunk_id:str
    doc_id:str | None = None
    ticker: str | None = None
    fiscal_year: int | None = None
    item: str | None = None
    section_path: str | None = None
    source_url: str | None = None
    sources: tuple[str,...] = ()
    truncated: bool = False

class PathEvidence(BaseModel):
    model_config = ConfigDict(frozen = True)

    label: str
    relation_text: str
    node_names:tuple[str, ...]
    quotes:tuple[str,...] =()
    confidence:float = 1.0
    chunk_ids:tuple[str, ...] =()

class EvidenceMap(BaseModel):
    model_config = ConfigDict(frozen = True)
    chunks: dict[str, ChunkEvidence] = Field(default_factory = dict)
    paths: dict[str, PathEvidence] = Field(default_factory = dict)

    def labels(self) -> set[str]:
        return set(self.chunks) | set(self.paths)
    def get(self, label: str) -> ChunkEvidence | PathEvidence | None:
        return self.chunks.get(label) or self.paths.get(label)

    def is_empty(self) -> bool:
        return not self.chunks and not self.paths

class LabeledContext(BaseModel):
    model_config = ConfigDict(frozen = True)
    text:str
    evidence : EvidenceMap
    omitted_chunks: int = 0
    omitted_paths: int = 0
