"""Local IR module over project evidence and incident memory."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from .config import PROJECT_ROOT, REPORT_DIR
from .memory import MemoryStore


TOKEN = re.compile(r"[A-Za-z0-9_]+")


class KnowledgeRetriever:
    """A deterministic lexical retriever: inspectable, offline and citation-aware."""

    def __init__(self, memory: MemoryStore):
        self.memory = memory
        self.documents = self._load_documents()

    def _load_documents(self) -> list[Document]:
        paths = [
            PROJECT_ROOT / "README.md",
            REPORT_DIR / "dataset_metadata.json",
            REPORT_DIR / "forecast_evaluation.json",
            REPORT_DIR / "anomaly_evaluation.json",
            PROJECT_ROOT / "data" / "processed" / "preprocess_metadata.json",
        ]
        paths.extend(sorted((PROJECT_ROOT / "knowledge").glob("*.md")))
        documents = []
        for path in paths:
            if not path.exists():
                continue
            text = path.read_text(encoding="utf-8")
            if path.suffix == ".json":
                text = json.dumps(json.loads(text), indent=2)
            # Chunk long evidence so a matching result stays concise.
            for index in range(0, len(text), 3_000):
                documents.append(Document(
                    page_content=text[index:index + 3_000],
                    metadata={"source": str(path.relative_to(PROJECT_ROOT)),
                              "chunk": index // 3_000},
                ))
        return documents

    @staticmethod
    def _terms(text: str) -> set[str]:
        return {term.casefold() for term in TOKEN.findall(text) if len(term) > 2}

    def search(self, query: str, *, limit: int = 3) -> list[dict[str, Any]]:
        query_terms = self._terms(query)
        scored = []
        for document in self.documents:
            terms = self._terms(document.page_content)
            overlap = query_terms & terms
            score = sum(2 if term in {"forecast", "anomaly", "fairness", "leak", "model"}
                        else 1 for term in overlap)
            if score:
                scored.append((score, document))
        scored.sort(key=lambda item: item[0], reverse=True)
        results = [{"score": score, "source": doc.metadata["source"],
                    "excerpt": " ".join(doc.page_content.split())[:500]}
                   for score, doc in scored[:max(1, min(limit, 10))]]
        if any(term in query_terms for term in ("incident", "alert", "leak", "complaint")):
            for incident in self.memory.list_incidents(limit=limit):
                results.append({"score": 1, "source": f"incident:{incident['incident_id']}",
                                "excerpt": incident["summary"]})
        return results[:limit]
