"""Local evidence retrieval. Answers use passages from a curated index."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.services import ROOT

BUILTIN = ROOT / "backend/knowledge_sources.json"


@lru_cache(maxsize=2)
def build_index(paths: tuple[Path, ...], versions: tuple[int, ...]):
    passages = [item for path in paths for item in json.loads(path.read_text(encoding="utf-8"))]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    vectors = vectorizer.fit_transform([p["title"] + " " + p["text"] for p in passages])
    size = min(48, vectors.shape[0] - 1, vectors.shape[1] - 1)
    semantic = TruncatedSVD(n_components=size, random_state=42) if size >= 2 else None
    latent = semantic.fit_transform(vectors) if semantic else None
    return passages, vectorizer, vectors, semantic, latent


def retrieve(question: str, limit: int = 3) -> list[dict]:
    extra = os.getenv("CROPCAST_KNOWLEDGE_INDEX")
    paths = (BUILTIN, Path(extra)) if extra else (BUILTIN,)
    available = tuple(path for path in paths if path.is_file())
    documents, vectorizer, vectors, semantic, latent = build_index(
        available, tuple(path.stat().st_mtime_ns for path in available))
    query = vectorizer.transform([question])
    if query.nnz == 0:
        return []
    lexical = cosine_similarity(query, vectors).ravel()
    semantic_scores = cosine_similarity(semantic.transform(query), latent).ravel() if semantic else lexical
    terms = set(re.findall(r"\b\w+\b", question.lower())) - vectorizer.get_stop_words()
    overlap = [len(terms.intersection(re.findall(r"\b\w+\b", item["title"].lower())))
               / max(1, len(terms)) for item in documents]
    score = .55 * lexical + .25 * np.maximum(semantic_scores, 0) + .2 * np.asarray(overlap)
    return [documents[index] for index in np.argsort(-score)[:limit] if lexical[index] >= .12]


def ingest(pdf: Path, title: str, url: str, ocr: bool) -> list[dict]:
    from pypdf import PdfReader

    if urlsplit(url).scheme != "https" or not urlsplit(url).hostname:
        raise ValueError("A public HTTPS source URL is required")
    with (tempfile.TemporaryDirectory() if ocr else nullcontext()) as directory:
        source = pdf
        if ocr:
            source = Path(directory) / "searchable.pdf"
            subprocess.run(["ocrmypdf", "--skip-text", str(pdf.resolve()), str(source)],
                           check=True, timeout=600)
        results = []
        for number, page in enumerate(PdfReader(source).pages, start=1):
            words = " ".join((page.extract_text() or "").split()).split()
            for start in range(0, len(words), 170):
                chunk = words[start:start + 220]
                if chunk:
                    results.append({"title": title, "url": url, "page": number, "text": " ".join(chunk)})
                if start + 220 >= len(words):
                    break
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--title", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ocr", action="store_true")
    args = parser.parse_args()
    passages = ingest(args.pdf, args.title, args.url, args.ocr)
    if not passages:
        parser.error("No searchable text found. Use --ocr for scanned PDFs.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
    prior = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else []
    retained = [item for item in prior if item["url"] != args.url]
    temp.write_text(json.dumps(retained + passages, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(args.output)


if __name__ == "__main__":
    main()
