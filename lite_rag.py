"""FAISS + BM25 hybrid RAG indexing, retrieval, and on-demand evidence ranking."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from config import Settings

ROOT = Path(__file__).resolve().parent
BUILTIN_DATA_FILES = {
    "phones.json",
    "phones_extra.json",
    "phone_manufacturer_facts.json",
    "laptops.json",
    "README.md",
}
VARIANT_TOKENS = {
    "pro", "max", "plus", "ultra", "mini", "lite", "fe", "air",
    "se", "neo", "gt", "edge", "fold", "flip", "note", "gaming",
}


def _index_dirs():
    s = Settings.try_from_env()
    folder = s.index_folder if s else os.getenv("INDEX_FOLDER", "faiss_index").strip() or "faiss_index"
    base = Path(folder) if Path(folder).is_absolute() else ROOT / folder
    return base, base / "devices", base / "extra", base / "manifest.json"


def _rag_imports():
    """Import optional RAG packages safely so offline fallback keeps working."""
    missing, mods = [], {"FAISS": LocalFAISS}
    checks = [
        ("faiss", "faiss-cpu", lambda: __import__("faiss")),
        ("numpy", "numpy", lambda: __import__("numpy")),
        ("OpenAIEmbeddings", "langchain-openai", lambda: __import__("langchain_openai", fromlist=["OpenAIEmbeddings"]).OpenAIEmbeddings),
        ("Document", "langchain-core", lambda: __import__("langchain_core.documents", fromlist=["Document"]).Document),
        ("BM25Okapi", "rank-bm25", lambda: __import__("rank_bm25", fromlist=["BM25Okapi"]).BM25Okapi),
    ]
    for key_name, pkg_name, loader in checks:
        try:
            mods[key_name] = loader()
        except Exception:
            missing.append(pkg_name)
    return not missing, list(dict.fromkeys(missing)), mods


class LocalFAISS:
    """Native pickle-free FAISS index storing index.faiss + docs.json."""

    def __init__(self, index, docs, embedder):
        self.index = index
        self.docs = docs
        self.embedder = embedder

    def save_local(self, folder):
        import faiss
        path = Path(folder)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path / "index.faiss"))
        payload = [{"page_content": d.page_content, "metadata": d.metadata} for d in self.docs]
        (path / "docs.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load_local(cls, folder, embedder):
        import faiss
        from langchain_core.documents import Document
        path = Path(folder)
        index = faiss.read_index(str(path / "index.faiss"))
        raw = json.loads((path / "docs.json").read_text(encoding="utf-8"))
        docs = [Document(page_content=item["page_content"], metadata=item.get("metadata", {})) for item in raw]
        return cls(index, docs, embedder)

    def similarity_search(self, query, k=4, fetch_k=None, filter=None):
        import faiss
        import numpy as np
        if self.index.ntotal == 0:
            return []
        q_vec = np.asarray([self.embedder.embed_query(query)], dtype="float32")
        faiss.normalize_L2(q_vec)
        is_l2 = self.index.metric_type == faiss.METRIC_L2
        if filter:
            candidate_ids = [
                i for i, doc in enumerate(self.docs)
                if all(doc.metadata.get(fk) == fv for fk, fv in filter.items())
            ]
            if not candidate_ids:
                return []
            if len(candidate_ids) <= max(k * 5, 50):
                vecs = np.asarray([self.index.reconstruct(i) for i in candidate_ids], dtype="float32")
                scores = np.sum((vecs - q_vec[0]) ** 2, axis=1) if is_l2 else -(vecs @ q_vec[0])
                order = np.argsort(scores)[:k]
                return [self.docs[candidate_ids[idx]] for idx in order]
        n = min(max(fetch_k or k * 10, k), self.index.ntotal)
        _, indices = self.index.search(q_vec, n)
        results = []
        for idx in indices[0]:
            if 0 <= idx < len(self.docs):
                doc = self.docs[idx]
                if filter and not all(doc.metadata.get(fk) == fv for fk, fv in filter.items()):
                    continue
                results.append(doc)
                if len(results) >= k:
                    break
        return results


def _read_manifest():
    _, _, _, manifest_path = _index_dirs()
    if manifest_path.exists():
        try:
            return json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def rag_available():
    """Return True when RAG packages, gateway settings, and compatible FAISS index exist."""
    deps_ok, _, _ = _rag_imports()
    s = Settings.try_from_env()
    _, devices_dir, _, _ = _index_dirs()
    if not (deps_ok and s and s.capgemini_api_key and s.capgemini_api_base):
        return False
    if not ((devices_dir / "index.faiss").exists() and (devices_dir / "docs.json").exists()):
        return False
    manifest = _read_manifest()
    if manifest and (manifest.get("embedding_model") != s.embedding_model or manifest.get("embedding_dimension") != s.embedding_dimension):
        return False
    return True


@lru_cache(maxsize=2)
def embeddings(model_name=None, dimension=None):
    """Create OpenAIEmbeddings pointed at the Capgemini Generative Engine gateway."""
    ok, missing, mods = _rag_imports()
    if not ok:
        raise RuntimeError("Missing RAG dependencies: " + ", ".join(missing))
    s = Settings.from_env()
    url = urlsplit(s.capgemini_api_base)
    if url.scheme != "https" or not url.hostname:
        raise RuntimeError("CAPGEMINI_API_BASE must be a valid https URL.")
    model = (model_name or s.embedding_model).strip()
    dim = dimension if dimension is not None else s.embedding_dimension
    kwargs = {
        "model": model,
        "api_key": s.capgemini_api_key,
        "base_url": s.capgemini_api_base.removesuffix("/embeddings"),
        "check_embedding_ctx_length": False,
        "chunk_size": 100,
        "max_retries": 1,
        "timeout": 30,
    }
    if dim and dim > 0:
        kwargs["dimensions"] = dim
    return mods["OpenAIEmbeddings"](**kwargs)


@lru_cache(maxsize=2)
def load_vectorstore(kind="devices"):
    """Load a persisted local FAISS index ('devices' or 'extra')."""
    if not rag_available():
        return None
    _, devices_dir, extra_dir, _ = _index_dirs()
    folder = {"devices": devices_dir, "extra": extra_dir}.get(kind)
    if not folder or not (folder / "index.faiss").exists() or not (folder / "docs.json").exists():
        return None
    manifest = _read_manifest()
    return LocalFAISS.load_local(str(folder), embeddings(manifest.get("embedding_model"), manifest.get("embedding_dimension")))


def clear_rag_caches():
    """Reset cached vectorstores, BM25 indexes, and embedding models after rebuild."""
    load_vectorstore.cache_clear()
    _bm25_index.cache_clear()
    embeddings.cache_clear()


def _tokens(text):
    return re.findall(r"[a-z]+|\d+", text.lower().replace("+", " plus "))


def _engine():
    import lite_engine
    return lite_engine


def _device_tags(category, specs):
    """Derive search-friendly semantic descriptors from validated hardware values."""
    tags = []
    val = lambda field: specs.get(field, {}).get("value")
    if category == "phones":
        if isinstance(w := val("weight"), (int, float)) and w <= 175:
            tags.append("compact lightweight pocket-friendly one-handed")
        if isinstance(b := val("battery"), (int, float)) and b >= 6000:
            tags.append("large battery long endurance heavy usage")
        if isinstance(c := val("charging"), (int, float)) and c >= 65:
            tags.append("fast charging quick charge")
        if val("wireless_charging"):
            tags.append("wireless charging")
        if isinstance(r := val("refresh_rate"), (int, float)) and r >= 120:
            tags.append("smooth high refresh rate gaming display")
        if str(val("ip_rating") or "").upper() in {"IP67", "IP68", "IP69", "IP69K"}:
            tags.append("waterproof dustproof water resistant rugged")
        if str(val("telephoto_lens") or "").lower() == "yes" or val("optical_zoom"):
            tags.append("dedicated telephoto optical zoom portrait camera")
        if str(val("ois") or "").lower() == "yes":
            tags.append("optical image stabilization OIS steady camera photography")
        if (isinstance(fps := val("video_4k_fps"), (int, float)) and fps >= 60) or str(val("pro_video") or "").lower() == "yes":
            tags.append("4K video content creation vlogging filmmaking")
        if "5g" in str(val("connectivity") or "").lower():
            tags.append("5G smartphone")
    elif category == "laptops":
        if isinstance(w := val("weight"), (int, float)) and w <= 1.35:
            tags.append("ultraportable lightweight thin travel")
        gpu_text = str(val("gpu") or "").lower()
        if (isinstance(v := val("vram"), (int, float)) and v >= 4) or any(t in gpu_text for t in ("rtx", "radeon rx", "arc b", "quadro")):
            tags.append("dedicated GPU gaming 3D rendering video editing AI machine learning")
        if isinstance(ram := val("ram"), (int, float)) and ram >= 16:
            tags.append("multitasking coding software engineering")
        if isinstance(r := val("refresh_rate"), (int, float)) and r >= 120:
            tags.append("high refresh rate gaming display")
        if isinstance(br := val("brightness"), (int, float)) and br >= 400:
            tags.append("bright display outdoor visibility")
        if isinstance(b := val("battery"), (int, float)) and b >= 65:
            tags.append("large battery endurance")
        if "mac" in str(val("os") or "").lower():
            tags.append("macOS Apple Silicon creative")
    return tags


def build_device_documents():
    """Create one rich canonical Document per product across all categories."""
    _, _, mods = _rag_imports()
    Document = mods["Document"]
    eng = _engine()
    docs = []
    for category, label in eng.CATEGORIES.items():
        cfg = eng.config(category)
        _, records, _, seeds, _ = eng.catalog(category)
        rules = cfg["specifications"]
        for record in records:
            product = eng.product_record(category, record)
            if not product:
                continue
            specs = product["specs"]
            name = record["name"]
            brand = str(record.get("brand") or name.split()[0]).strip()
            aliases = eng.record_aliases(record, seeds)
            lines = [f"{name} ({label}) | Brand: {brand}"]
            if len(aliases) > 1:
                lines.append("Aliases: " + ", ".join(aliases[1:]))
            for field, rule in rules.items():
                val = specs.get(field, {}).get("value")
                if val is not None:
                    lines.append(f"{rule['label']}: {val} {rule.get('unit', '')}".strip())
            variants = record.get("variants") or []
            if variants:
                lines.append("Configurations: " + ", ".join(f"{r} GB RAM / {s} GB storage" for r, s in variants))
            if tags := _device_tags(category, specs):
                lines.append("Use cases & highlights: " + "; ".join(tags))
            ram_vals = [v[0] for v in variants if len(v) >= 2]
            storage_vals = [v[1] for v in variants if len(v) >= 2]
            num = lambda k: specs.get(k, {}).get("value") if isinstance(specs.get(k, {}).get("value"), (int, float)) else None
            gpu_str = str(specs.get("gpu", {}).get("value") or "").lower()
            meta = {
                "doc_type": "device",
                "category": category,
                "name": name,
                "brand": brand.lower(),
                "os": str(specs.get("os", {}).get("value") or "").lower(),
                "ram": num("ram"),
                "ram_max": max(ram_vals) if ram_vals else num("ram"),
                "storage": num("storage"),
                "storage_max": max(storage_vals) if storage_vals else num("storage"),
                "battery": num("battery"),
                "weight": num("weight"),
                "refresh_rate": num("refresh_rate"),
                "vram": num("vram"),
                "ip_rating": str(specs.get("ip_rating", {}).get("value") or "").upper(),
                "has_5g": "5g" in str(specs.get("connectivity", {}).get("value") or "").lower(),
                "has_dedicated_gpu": bool(num("vram")) or any(t in gpu_str for t in ("rtx", "radeon rx", "quadro")),
                "snapshot": product.get("snapshot", ""),
                "url": product.get("url", ""),
            }
            docs.append(Document(page_content="\n".join(lines), metadata=meta))
    return docs


def _chunk_text(text, chunk_size=700, overlap=100):
    if len(text) <= chunk_size:
        return [text]
    chunks, start = [], 0
    step = max(chunk_size - overlap, 1)
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += step
    return chunks


def build_extra_documents():
    """Chunk any user-added Kaggle CSV, Markdown, text, or extra JSON files in data/knowledge."""
    _, _, mods = _rag_imports()
    Document = mods["Document"]
    knowledge_dir = ROOT / "data" / "knowledge"
    docs = []
    for path in sorted(knowledge_dir.rglob("*")):
        if not path.is_file() or path.name in BUILTIN_DATA_FILES:
            continue
        suffix = path.suffix.lower()
        rel = str(path.relative_to(knowledge_dir))
        if suffix == ".csv":
            with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
                for row_idx, row in enumerate(csv.DictReader(handle)):
                    items = [f"{k.strip()}: {v.strip()}" for k, v in row.items() if k and v and str(v).strip() and str(v).strip().lower() != "nan"]
                    if items:
                        for chunk in _chunk_text(f"Source: {path.name}\n" + " | ".join(items)):
                            docs.append(Document(page_content=chunk, metadata={"doc_type": "extra", "source_file": rel, "row": row_idx}))
        elif suffix in {".txt", ".md"}:
            if text := path.read_text(encoding="utf-8", errors="replace").strip():
                for chunk in _chunk_text(text):
                    docs.append(Document(page_content=chunk, metadata={"doc_type": "extra", "source_file": rel}))
        elif suffix == ".json":
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                items = data if isinstance(data, list) else data.get("records", [data])
                for idx, item in enumerate(items):
                    for chunk in _chunk_text(json.dumps(item, ensure_ascii=False)):
                        docs.append(Document(page_content=chunk, metadata={"doc_type": "extra", "source_file": rel, "row": idx}))
            except Exception:
                continue
    return docs


def _embed_batch_with_retry(embedder, batch, batch_idx, label=""):
    texts = [d.page_content for d in batch]
    for attempt in range(3):
        try:
            return embedder.embed_documents(texts)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if attempt < 2 and (status in (429, 500, 502, 503, 504) or status is None):
                wait = 2 * (attempt + 1)
                print(f"[{label}] Transient {type(exc).__name__} on batch {batch_idx}; retrying in {wait}s...", flush=True)
                time.sleep(wait)
            else:
                raise


def _build_faiss_batched(docs, embedder, batch_size=100, label="", progress_cb=None, max_workers=4):
    import faiss
    import numpy as np
    batches = [docs[start:start + batch_size] for start in range(0, len(docs), batch_size)]
    vectors_by_batch = [None] * len(batches)
    done, total = 0, len(docs)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_embed_batch_with_retry, embedder, b, idx, label): idx for idx, b in enumerate(batches)}
        for fut in as_completed(futures):
            idx = futures[fut]
            vectors_by_batch[idx] = fut.result()
            done += len(batches[idx])
            if progress_cb:
                progress_cb(done, total, label)
    matrix = np.asarray([vec for batch_vecs in vectors_by_batch for vec in batch_vecs], dtype="float32")
    faiss.normalize_L2(matrix)
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    return LocalFAISS(index, list(docs), embedder)


def test_gateway():
    """Verify Capgemini embedding and chat models respond."""
    s = Settings.from_env()
    print(f"Testing embedding model {s.embedding_model} ({s.embedding_dimension}d)...", flush=True)
    vec = embeddings(s.embedding_model, s.embedding_dimension).embed_query("ProductIQ gateway healthcheck")
    print(f"Embedding OK (vector dim = {len(vec)}).", flush=True)
    from lite_workflow import llm
    for label, model_name in [("primary", s.chat_model), ("fallback", s.chat_fallback_model)]:
        if model_name:
            print(f"Testing {label} chat model {model_name}...", flush=True)
            resp = llm(model_name).invoke("Reply with OK")
            print(f"{label} chat OK: {str(resp.content).strip()[:40]}", flush=True)


def build_indexes(model_name=None, dimension=None, extra_only=False, batch_size=100, progress_cb=None):
    """Build and persist local FAISS indexes under Settings.index_folder."""
    ok, missing, _ = _rag_imports()
    if not ok:
        raise RuntimeError("Missing RAG dependencies: " + ", ".join(missing))
    s = Settings.from_env()
    embed_model = (model_name or s.embedding_model).strip()
    embed_dim = dimension if dimension is not None else s.embedding_dimension
    embedder = embeddings(embed_model, embed_dim)
    embedder.embed_query("ProductIQ healthcheck")

    base_dir, devices_dir, extra_dir, manifest_path = _index_dirs()
    base_dir.mkdir(parents=True, exist_ok=True)
    manifest = _read_manifest()

    if not extra_only:
        device_docs = build_device_documents()
        _build_faiss_batched(device_docs, embedder, batch_size=batch_size, label="devices", progress_cb=progress_cb).save_local(str(devices_dir))
        manifest["device_count"] = len(device_docs)

    extra_docs = build_extra_documents()
    if extra_docs:
        _build_faiss_batched(extra_docs, embedder, batch_size=batch_size, label="extra", progress_cb=progress_cb).save_local(str(extra_dir))
    elif extra_dir.exists():
        shutil.rmtree(extra_dir)

    manifest.update({
        "embedding_model": embed_model,
        "embedding_dimension": embed_dim,
        "index_folder": str(base_dir),
        "extra_count": len(extra_docs),
        "built_at": datetime.now(timezone.utc).isoformat(),
    })
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    clear_rag_caches()
    return manifest


@lru_cache(maxsize=2)
def _bm25_index(category):
    ok, _, mods = _rag_imports()
    if not ok:
        return None
    eng = _engine()
    _, records, _, seeds, _ = eng.catalog(category)
    corpus = [_tokens(" ".join(eng.record_aliases(r, seeds))) for r in records]
    return mods["BM25Okapi"](corpus), records, seeds


def _safe_autofix_match(raw_name, candidate_name, aliases, brand=""):
    """Allow safe alias/missing-brand resolution while never substituting variants or suffixes."""
    raw_t = _tokens(raw_name)
    if not raw_t:
        return False
    raw_digits = [t for t in raw_t if t.isdigit()]
    raw_variants = {t for t in raw_t if t in VARIANT_TOKENS}
    brand_tokens = set(_tokens(brand)) if brand else set(_tokens(candidate_name)[:1])
    for text in [candidate_name, *aliases]:
        cand_t = _tokens(text)
        if raw_digits != [t for t in cand_t if t.isdigit()] or raw_variants != {t for t in cand_t if t in VARIANT_TOKENS}:
            continue
        raw_set, cand_set = set(raw_t), set(cand_t)
        if raw_set.issubset(cand_set) and (cand_set - raw_set).issubset(brand_tokens):
            return True
    return False


def hybrid_model_search(category, query, k=5):
    """Combine FAISS semantic similarity and BM25 lexical matching via Reciprocal Rank Fusion."""
    store = load_vectorstore("devices")
    bm25_data = _bm25_index(category)
    if not store or not bm25_data:
        return []
    bm25, records, _ = bm25_data
    scores = {}
    for rank, doc in enumerate(store.similarity_search(query, k=20, fetch_k=400, filter={"category": category})):
        if name := doc.metadata.get("name"):
            scores[name] = scores.get(name, 0.0) + 1.0 / (60 + rank + 1)
    bm25_scores = bm25.get_scores(_tokens(query))
    for rank, idx in enumerate(sorted(range(len(records)), key=lambda i: -bm25_scores[i])[:20]):
        if bm25_scores[idx] > 0:
            name = records[idx]["name"]
            scores[name] = scores.get(name, 0.0) + 1.0 / (60 + rank + 1)
    return [{"name": name, "rrf": score} for name, score in sorted(scores.items(), key=lambda x: -x[1])[:k]]


def resolve_model_with_rag(category, raw_name):
    """Resolve unambiguous model names via hybrid RAG, or return top-3 candidates."""
    hits = hybrid_model_search(category, raw_name, k=5)
    if not hits:
        return None, []
    bm25_data = _bm25_index(category)
    records = bm25_data[1] if bm25_data else []
    seeds = bm25_data[2] if bm25_data else {}
    by_name = {r["name"]: r for r in records}
    top_name = hits[0]["name"]
    record = by_name.get(top_name)
    if record and _safe_autofix_match(raw_name, top_name, _engine().record_aliases(record, seeds), record.get("brand", "")):
        return top_name, [h["name"] for h in hits[:3]]
    return None, [h["name"] for h in hits[:3]]


def parse_constraints(query, category):
    """Extract hard spec bounds and brand/OS preferences from natural-language queries."""
    lower = query.lower()
    constraints = {}
    if m := re.search(r"(?:at least|min(?:imum)?|>=?)\s*(\d+)\s*gb\s*(?:of\s+)?ram|\b(\d+)\s*gb\s*ram\b", lower):
        constraints["min_ram"] = int(m[1] or m[2])
    if m := re.search(r"(?:at least|min(?:imum)?|>=?)\s*(\d+)\s*(gb|tb)\s*(?:storage|ssd)\b", lower):
        constraints["min_storage"] = int(m[1]) * (1024 if m[2] == "tb" else 1)
    if m := re.search(r"(?:at least|min(?:imum)?|over|above|>=?)\s*(\d{4})\s*mah", lower):
        constraints["min_battery"] = int(m[1])
    if m := re.search(r"(?:under|below|less than|max(?:imum)?|<=?)\s*(\d+(?:\.\d+)?)\s*(g|grams?|kg)\b", lower):
        val = float(m[1])
        constraints["max_weight"] = val / 1000 if category == "laptops" and m[2].startswith("g") else (val * 1000 if category == "phones" and m[2] == "kg" else val)
    elif re.search(r"\b(?:compact|lightweight|ultraportable|light weight)\b", lower):
        constraints["max_weight"] = 185 if category == "phones" else 1.45
    if m := re.search(r"(?:at least|min(?:imum)?|>=?)\s*(\d{2,3})\s*hz", lower):
        constraints["min_refresh"] = int(m[1])
    if re.search(r"\b5g\b", lower) and category == "phones":
        constraints["require_5g"] = True
    if re.search(r"\b(?:dedicated gpu|rtx|3d rendering|machine learning|ml training)\b", lower) and category == "laptops":
        constraints["require_dedicated_gpu"] = True
    if re.search(r"\b(?:windows|non-apple|not apple)\b", lower):
        constraints["exclude_brand"] = "apple"
    elif re.search(r"\bandroid\b", lower) and category == "phones":
        constraints["exclude_brand"] = "apple"
    elif re.search(r"\b(?:macos|macbook|iphone|ios)\b", lower):
        constraints["require_brand"] = "apple"
    if m := re.search(r"\b(?:not|exclude|no)\s+(samsung|apple|oneplus|xiaomi|vivo|oppo|dell|hp|lenovo|asus|acer)\b", lower):
        constraints["exclude_brand"] = m[1]
    return constraints


def _matches_constraints(meta, constraints):
    if (v := constraints.get("min_ram")) and (meta.get("ram_max") or 0) < v:
        return False
    if (v := constraints.get("min_storage")) and (meta.get("storage_max") or 0) < v:
        return False
    if (v := constraints.get("min_battery")) and (meta.get("battery") or 0) < v:
        return False
    if (v := constraints.get("max_weight")) and (meta.get("weight") is None or meta["weight"] > v):
        return False
    if (v := constraints.get("min_refresh")) and (meta.get("refresh_rate") or 0) < v:
        return False
    if constraints.get("require_5g") and not meta.get("has_5g"):
        return False
    if constraints.get("require_dedicated_gpu") and not meta.get("has_dedicated_gpu"):
        return False
    if (b := constraints.get("exclude_brand")) and meta.get("brand") == b:
        return False
    if (b := constraints.get("require_brand")) and meta.get("brand") != b:
        return False
    return True


def semantic_discovery(category, priorities, message, limit=3):
    """Two-stage RAG discovery: FAISS candidate retrieval + deterministic priority re-ranking."""
    store = load_vectorstore("devices")
    if not store:
        return None
    eng = _engine()
    cfg = eng.config(category)
    weights = eng.weights_for(category, priorities)
    priority_labels = ", ".join(cfg["groups"][g]["label"] for g in priorities if g in cfg["groups"])
    search_query = f"{message} | priorities: {priority_labels}" if priority_labels else message

    docs = store.similarity_search(search_query, k=60, fetch_k=600, filter={"category": category})
    if not docs:
        return None
    constraints = parse_constraints(message, category)
    filtered = [d for d in docs if _matches_constraints(d.metadata, constraints)]
    candidates_docs = filtered if len(filtered) >= limit else docs

    _, records, _, _, _ = eng.catalog(category)
    by_name = {r["name"]: r for r in records}
    scored = []
    for rank, doc in enumerate(candidates_docs):
        name = doc.metadata.get("name")
        record = by_name.get(name)
        if not record:
            continue
        group_scores = {}
        for k, rule in cfg["specifications"].items():
            if rule.get("group"):
                s = eng.field_score(record["fields"].get(k, {}).get("value"), rule)
                if s is not None:
                    group_scores.setdefault(rule["group"], []).append(s)
        if len(group_scores) < 2:
            continue
        capability = sum(weights[g] * sum(v) / len(v) for g, v in group_scores.items())
        semantic_bonus = max(0.0, 12.0 * (1.0 - rank / max(len(candidates_docs), 1)))
        scored.append((capability + semantic_bonus, name))
    return list(dict.fromkeys(name for _, name in sorted(scored, reverse=True)))[:limit] if scored else None


def find_similar_products(category, anchor_query, message="", limit=2):
    """Find nearest-neighbor alternatives to an anchor model in FAISS with optional constraints."""
    store = load_vectorstore("devices")
    if not store:
        return None, None
    eng = _engine()
    model_part = eng.variant_request(anchor_query)[0]
    _, records, _, _, _ = eng.catalog(category)
    hit = eng.lookup_exact_index(category, model_part)
    anchor_name = records[hit]["name"] if hit is not None else resolve_model_with_rag(category, model_part)[0]
    if not anchor_name:
        return None, None

    anchor_hits = store.similarity_search(anchor_name, k=5, filter={"name": anchor_name, "category": category})
    if not anchor_hits:
        return anchor_name, []
    anchor_doc = anchor_hits[0]
    search_text = anchor_doc.page_content + (f"\nUser preference: {message}" if message else "")
    neighbors = store.similarity_search(search_text, k=40, fetch_k=600, filter={"category": category})
    constraints = parse_constraints(message, category)
    if "lighter" in message.lower() and isinstance(aw := anchor_doc.metadata.get("weight"), (int, float)):
        constraints.setdefault("max_weight", aw * 0.98)

    alts = []
    for pass_filtered in (True, False):
        for doc in neighbors:
            cand = doc.metadata.get("name")
            if not cand or cand == anchor_name or cand in alts:
                continue
            if not pass_filtered or _matches_constraints(doc.metadata, constraints):
                alts.append(cand)
            if len(alts) >= limit:
                return anchor_name, alts
    return anchor_name, alts


def _canonical_name(name):
    return re.sub(r"\s*\([^()]*\([^()]*\)\)$|\s*\([^)]*dataset\)$", "", name).strip()


def _product_evidence_chunks(category, product):
    """Build thematic raw-evidence chunks on-the-fly for a selected product."""
    eng = _engine()
    cfg = eng.config(category)
    label, rules, specs = eng.CATEGORIES[category], cfg["specifications"], product.get("specs", {})
    cname = product.get("canonical_name") or _canonical_name(product["name"])
    populated = []
    for section_title, fields in cfg["comparison_sections"].items():
        parts = []
        for field in fields:
            if field not in specs or not (rule := rules.get(field)):
                continue
            entry = specs[field]
            line = f"{rule['label']}: {entry['value']} {rule.get('unit', '')}".strip()
            raw_ev = str(entry.get("evidence") or "").strip()
            if raw_ev and raw_ev.lower() != str(entry["value"]).lower():
                line += f" (Evidence: {raw_ev})"
            parts.append(line)
        if parts:
            populated.append((section_title, parts))
    return [
        {
            "source": f"{cname} · {', '.join(t for t, _ in populated[i:i + 3])}",
            "text": f"{cname} | {label} | {', '.join(t for t, _ in populated[i:i + 3])}\n"
                    + "\n".join(f"[{t}]\n" + "\n".join(p) for t, p in populated[i:i + 3]),
        }
        for i in range(0, len(populated), 3)
    ]


def retrieve_evidence(category, products, query, k_per_product=2):
    """Rank on-the-fly evidence chunks for selected products plus extra Kaggle chunks if present."""
    candidates = [c for p in products for c in _product_evidence_chunks(category, p)]
    limit = max(k_per_product * len(products), 4)
    if len(candidates) > limit:
        try:
            import numpy as np
            manifest = _read_manifest()
            embedder = embeddings(manifest.get("embedding_model"), manifest.get("embedding_dimension"))
            vecs = np.asarray(embedder.embed_documents([query, *(c["text"] for c in candidates)]), dtype="float32")
            vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
            order = np.argsort(-(vecs[1:] @ vecs[0]))[:limit]
            candidates = [candidates[int(i)] for i in order]
        except Exception:
            q_tokens = set(_tokens(query))
            candidates = sorted(candidates, key=lambda c: -len(q_tokens & set(_tokens(c["text"]))))[:limit]

    if extra_store := load_vectorstore("extra"):
        names_hint = " ".join(p.get("canonical_name") or _canonical_name(p["name"]) for p in products)
        for doc in extra_store.similarity_search(f"{query} {names_hint}".strip(), k=3):
            candidates.append({"source": f"Kaggle dataset ({doc.metadata.get('source_file', 'extra')})", "text": doc.page_content})
    return candidates


def download_kaggle_dataset(handle):
    """Download a Kaggle dataset into data/knowledge/kaggle/<slug> via kagglehub."""
    try:
        import kagglehub
    except Exception as exc:
        raise RuntimeError("kagglehub is not installed. Run: uv pip install kagglehub") from exc
    downloaded_path = Path(kagglehub.dataset_download(handle))
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", handle.strip("/"))
    dest = ROOT / "data" / "knowledge" / "kaggle" / slug
    dest.mkdir(parents=True, exist_ok=True)
    copied = []
    for item in downloaded_path.rglob("*"):
        if item.is_file() and item.suffix.lower() in {".csv", ".json", ".txt", ".md"}:
            target = dest / item.name
            shutil.copy2(item, target)
            copied.append(str(target))
    return dest, copied


def main():
    s = Settings.try_from_env()
    parser = argparse.ArgumentParser(description="Build local FAISS RAG indexes for ProductIQ using Capgemini embeddings.")
    parser.add_argument("--model", default=None, help=f"Embedding model (default: {s.embedding_model if s else 'text-embedding-3-small'})")
    parser.add_argument("--dim", type=int, default=None, help=f"Embedding dimension (default: {s.embedding_dimension if s else 1536})")
    parser.add_argument("--batch-size", type=int, default=100, help="Documents per gateway embedding batch")
    parser.add_argument("--extra-only", action="store_true", help="Only index extra Kaggle files without rebuilding devices")
    parser.add_argument("--test-gateway", action="store_true", help="Test Capgemini embedding and chat models and exit")
    parser.add_argument("--kaggle", default=None, help="Optional Kaggle dataset handle (owner/dataset) to download before indexing")
    args = parser.parse_args()

    if args.test_gateway:
        test_gateway()
        return
    if args.kaggle:
        dest, files = download_kaggle_dataset(args.kaggle)
        print(f"Downloaded {len(files)} file(s) to {dest}")
    print("Connecting to Capgemini embedding gateway and preparing documents...", flush=True)
    manifest = build_indexes(
        model_name=args.model,
        dimension=args.dim,
        extra_only=args.extra_only,
        batch_size=args.batch_size,
        progress_cb=lambda done, total, stage: print(f"[{stage}] Embedded {done}/{total} documents", flush=True),
    )
    print("FAISS indexes built successfully:")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
