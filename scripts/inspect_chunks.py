import json
from pathlib import Path

import numpy as np
import pandas as pd

CACHE_PATH = Path("data/processed/extraction_cache")  # Update to your path


def extract_texts_from_obj(obj) -> list[str]:
    """Recursively pull likely chunk text strings from JSON/dict/list structures."""
    texts: list[str] = []
    text_keys = {"text", "chunk_text", "content", "chunk", "body"}

    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in text_keys and isinstance(v, str) and v.strip():
                texts.append(v)
            elif isinstance(v, (dict, list)):
                texts.extend(extract_texts_from_obj(v))
    elif isinstance(obj, list):
        for item in obj:
            texts.extend(extract_texts_from_obj(item))
    return texts


def load_chunks(path: Path) -> list[str]:
    chunks: list[str] = []

    if path.is_file():
        if path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        chunks.extend(extract_texts_from_obj(json.loads(line)))
        elif path.suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            chunks.extend(extract_texts_from_obj(data))
        elif path.suffix == ".parquet":
            df = pd.read_parquet(path)
            for col in ["text", "chunk_text", "content", "chunk"]:
                if col in df.columns:
                    chunks.extend(df[col].dropna().astype(str).tolist())
                    break
    elif path.is_dir():
        for file in path.rglob("*"):
            if file.suffix == ".json":
                chunks.extend(
                    extract_texts_from_obj(json.loads(file.read_text(encoding="utf-8")))
                )
            elif file.suffix == ".jsonl":
                with file.open("r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            chunks.extend(extract_texts_from_obj(json.loads(line)))
            elif file.suffix in {".txt", ".md"}:
                chunks.append(file.read_text(encoding="utf-8"))

    return [c.strip() for c in chunks if c and c.strip()]


def main() -> None:
    chunks = load_chunks(CACHE_PATH)
    if not chunks:
        print(f"No chunks found at {CACHE_PATH}. Check the path or text field key.")
        return

    word_counts = [len(c.split()) for c in chunks]
    max_words = max(word_counts)
    max_idx = int(np.argmax(word_counts))

    # Rough rule of thumb for English/financial prose: ~1.3–1.4 tokens per whitespace word
    est_max_tokens = round(max_words * 1.35)
    est_p95_tokens = round(np.percentile(word_counts, 95) * 1.35)

    print(f"Total processed chunks : {len(chunks):,}")
    print(f"Max word count         : {max_words:,} words (chunk index #{max_idx})")
    print(
        f"Median / P95 words     : {np.median(word_counts):.0f} / {np.percentile(word_counts, 95):.0f} words"
    )
    print(f"Est. max tokens (~1.35x): ~{est_max_tokens:,} tokens")
    print(f"Est. P95 tokens (~1.35x): ~{est_p95_tokens:,} tokens")
    print(f"Preview of max chunk   : {chunks[max_idx][:250]!r}")


if __name__ == "__main__":
    main()
