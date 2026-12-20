"""Knowledge base -> embeddings -> FAISS vector store -> semantic retrieval.

    python -m src.rag            # build the index and run a retrieval self-test

Documents
---------
Each of the 12 classes in knowledge_base/defect_knowledge_base.json is split
into 3 chunks (overview, causes & risk, recommended action), plus 5 general
guideline documents = 41 chunks. Smaller, focused chunks retrieve more
precisely than one long document per class.

Embeddings
----------
Default: sentence-transformers "all-MiniLM-L6-v2" (384-dim, runs on CPU,
downloaded from Hugging Face on first use). If it cannot be loaded (e.g. no
internet), a TF-IDF embedding is used instead so the pipeline still works.

Vector database
---------------
FAISS IndexFlatIP over L2-normalised vectors = exact cosine-similarity search.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass

import faiss
import numpy as np

from src import config

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ---------------------------------------------------------------- documents
def load_kb() -> dict:
    return json.loads(config.KB_JSON.read_text(encoding="utf-8"))


def kb_by_class() -> dict[str, dict]:
    return {c["name"]: c for c in load_kb()["classes"]}


def build_documents() -> list[dict]:
    kb = load_kb()
    docs = []
    for c in kb["classes"]:
        head = f"{c['display_name']} ({c['name']}) - category: {c['category']}, severity: {c['severity']}."
        docs += [
            {"id": f"{c['name']}:overview", "class": c["name"], "section": "overview",
             "text": f"{head} {c['description']} Visual cues: {c['visual_cues']}"},
            {"id": f"{c['name']}:causes_risk", "class": c["name"], "section": "causes_risk",
             "text": f"{head} Possible causes: {c['possible_causes']} Risk: {c['risk']}"},
            {"id": f"{c['name']}:action", "class": c["name"], "section": "action",
             "text": f"{head} Recommended action: {c['recommended_action']}"},
        ]
    for g in kb["guidelines"]:
        docs.append({"id": f"guideline:{g['id']}", "class": None, "section": "guideline",
                     "text": f"{g['title']}. {g['text']}"})
    return docs


# --------------------------------------------------------------- embeddings
class Embedder:
    """sentence-transformers if available, otherwise TF-IDF."""

    def __init__(self, backend: str | None = None, tfidf=None):
        self.backend = backend
        self.model = None
        self.tfidf = tfidf
        if backend in (None, "sentence-transformers"):
            try:
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer(EMBED_MODEL)
                self.backend = "sentence-transformers"
            except Exception as exc:  # no internet / package missing
                if backend == "sentence-transformers":
                    raise
                print(f"[rag] sentence-transformers unavailable ({type(exc).__name__}); using TF-IDF")
                self.backend = "tfidf"
        if self.backend == "tfidf" and self.tfidf is None:
            from sklearn.feature_extraction.text import TfidfVectorizer

            self.tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")

    def fit(self, texts: list[str]) -> None:
        if self.backend == "tfidf":
            self.tfidf.fit(texts)

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.backend == "sentence-transformers":
            v = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        else:
            v = self.tfidf.transform(texts).toarray()
            v = v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None)
        return np.asarray(v, dtype="float32")


# ------------------------------------------------------------- vector store
@dataclass
class Hit:
    doc: dict
    score: float


class VectorStore:
    def __init__(self, embedder: Embedder, index, docs: list[dict]):
        self.embedder, self.index, self.docs = embedder, index, docs

    @classmethod
    def build(cls, backend: str | None = None) -> "VectorStore":
        docs = build_documents()
        emb = Embedder(backend)
        emb.fit([d["text"] for d in docs])
        vecs = emb.encode([d["text"] for d in docs])
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        store = cls(emb, index, docs)
        store.save()
        return store

    def save(self) -> None:
        config.VECTOR_DIR.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(config.VECTOR_DIR / "index.faiss"))
        meta = {"backend": self.embedder.backend, "model": EMBED_MODEL, "docs": self.docs,
                "kb_mtime": config.KB_JSON.stat().st_mtime}
        (config.VECTOR_DIR / "docs.json").write_text(json.dumps(meta, indent=2))
        if self.embedder.backend == "tfidf":
            with open(config.VECTOR_DIR / "tfidf.pkl", "wb") as f:
                pickle.dump(self.embedder.tfidf, f)

    @classmethod
    def load_or_build(cls) -> "VectorStore":
        meta_p = config.VECTOR_DIR / "docs.json"
        if meta_p.exists():
            meta = json.loads(meta_p.read_text())
            if meta.get("kb_mtime") == config.KB_JSON.stat().st_mtime:
                try:
                    tfidf = None
                    if meta["backend"] == "tfidf":
                        # upgrade to real embeddings when they become available
                        try:
                            import sentence_transformers  # noqa: F401
                            return cls.build()
                        except ImportError:
                            pass
                        with open(config.VECTOR_DIR / "tfidf.pkl", "rb") as f:
                            tfidf = pickle.load(f)
                    emb = Embedder(meta["backend"], tfidf=tfidf)
                    return cls(emb, faiss.read_index(str(config.VECTOR_DIR / "index.faiss")), meta["docs"])
                except Exception:
                    pass
        return cls.build()

    def search(self, query: str, k: int = 5, cls_filter: str | None = None,
               section: str | None = None) -> list[Hit]:
        q = self.embedder.encode([query])
        scores, idx = self.index.search(q, len(self.docs))  # tiny index: score all, then filter
        hits = []
        for s, i in zip(scores[0], idx[0]):
            d = self.docs[i]
            if cls_filter is not None and d["class"] != cls_filter:
                continue
            if section is not None and d["section"] != section:
                continue
            hits.append(Hit(d, float(s)))
            if len(hits) == k:
                break
        return hits


# ---------------------------------------------------------------- retrieval
def build_query(det_class: str, detections: list[dict]) -> str:
    """Retrieval query built from the predicted class + detection info."""
    kb = kb_by_class()[det_class]
    ds = [d for d in detections if d["class"] == det_class]
    locs = sorted({d["location"] for d in ds})
    conf = max(d["confidence"] for d in ds)
    return (f"{kb['display_name']} detected in yoghurt cup ({len(ds)} instance(s), "
            f"location: {', '.join(locs)}, confidence {conf:.2f}). "
            f"What is a {kb['display_name'].lower()} defect, what causes it, what is the risk "
            f"and what action should quality control take?")


def retrieve_context(store: VectorStore, detections: list[dict], per_class: int = 3) -> list[dict]:
    """Semantic search for every detected defect class + relevant guidelines."""
    defect_classes = sorted({d["class"] for d in detections if d["class"] != "cup"},
                            key=lambda c: -max(d["confidence"] for d in detections if d["class"] == c))
    out, seen = [], set()

    def add(hit: Hit, query: str):
        if hit.doc["id"] not in seen:
            seen.add(hit.doc["id"])
            out.append({**hit.doc, "score": round(hit.score, 3), "query": query})

    for c in defect_classes:
        q = build_query(c, detections)
        for h in store.search(q, k=per_class, cls_filter=c):
            add(h, q)
    gq = ("severity level disposition policy for " + ", ".join(defect_classes)
          if defect_classes else "cup with no defects passes inspection")
    for h in store.search(gq, k=2, section="guideline"):
        add(h, gq)
    if any(d["confidence"] < 0.7 for d in detections if d["class"] != "cup"):
        add(Hit(next(d for d in store.docs if d["id"] == "guideline:confidence_guidance"), 1.0), "low confidence")
    return out


def retrieval_self_test(store: VectorStore) -> dict:
    """Unfiltered semantic search: does a natural-language query about each
    defect retrieve that defect's documents first? (precision@1 / hit@3)"""
    queries = {
        "dustparticle": "tiny dark specks of dust scattered on the yoghurt surface",
        "eyelash": "a short thin curved eyelash in the product",
        "foam": "froth and clusters of small bubbles on top of the yoghurt",
        "hair": "a long strand of human hair lying across the yoghurt",
        "insect": "a fly or bug found in the yoghurt cup",
        "overfill": "yoghurt filled too high up to the rim of the cup",
        "plasticparticle": "a sharp coloured fragment of plastic in the yoghurt",
        "residue": "lumps and clots of residue on the surface",
        "underfill": "cup filled below the target level, not enough yoghurt",
        "waterbubble": "large glossy pockets of water on the surface",
        "waterlayer": "whey separated as a liquid layer on top, syneresis",
        "cup": "the plastic yoghurt container itself",
    }
    rows, p1, h3 = [], 0, 0
    for cls, q in queries.items():
        hits = store.search(q, k=3)
        top = [h.doc["class"] for h in hits]
        p1 += top[0] == cls
        h3 += cls in top
        rows.append({"class": cls, "query": q, "top1": top[0], "top3": top, "score": round(hits[0].score, 3)})
    return {"backend": store.embedder.backend, "precision_at_1": round(p1 / len(queries), 3),
            "hit_at_3": round(h3 / len(queries), 3), "results": rows}


if __name__ == "__main__":
    store = VectorStore.build()
    print(f"Built FAISS index: {store.index.ntotal} chunks, backend={store.embedder.backend}")
    t = retrieval_self_test(store)
    print(f"Retrieval self-test: precision@1={t['precision_at_1']}, hit@3={t['hit_at_3']}")
    for r in t["results"]:
        mark = "OK " if r["top1"] == r["class"] else "-- "
        print(f"  {mark}{r['class']:<16} top1={r['top1']:<16} score={r['score']}")
    (config.REPORTS_DIR / "retrieval_eval.json").write_text(json.dumps(t, indent=2))
