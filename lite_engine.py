"""Dataset retrieval, normalization and deterministic scoring."""
import json
import math
import re
from copy import deepcopy
from difflib import get_close_matches
from functools import lru_cache
from pathlib import Path

import yaml
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

ROOT = Path(__file__).resolve().parent
CATEGORIES = {"phones": "Smartphones", "laptops": "Laptops"}
PRIMARY_WEIGHT = 0.65
MIN_COVERAGE = 0.35


def money(value):
    return f"₹{value:,.0f}" if value is not None else "Not supplied"


# 1. DATA + RAG ---------------------------------------------------------------
def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=2)
def config(category):
    return yaml.safe_load((ROOT / "configs" / f"{category}.yaml").read_text(encoding="utf-8"))


def key(name):
    """Ignore spaces and punctuation, never remove generation or Pro/Ultra suffix."""
    return re.sub(r"[^a-z0-9]", "", name.lower().replace("+", " plus "))


def variant_request(name):
    ram = re.search(r"(?:ram\s*(\d+)\s*gb|(\d+)\s*gb\s*ram)", name, re.I)
    ram = int(ram[1] or ram[2]) if ram else None
    clean = re.sub(r"(?:ram\s*\d+\s*gb|\d+\s*gb\s*ram)", "", name, flags=re.I)
    sizes = [int(n) * (1024 if unit.lower() == "tb" else 1)
             for n, unit in re.findall(r"\b(\d+)\s*(gb|tb)\b", clean, re.I)]
    model = re.sub(r"\b\d+\s*(?:gb|tb)(?:\s*(?:storage|ssd))?\b", "", clean, flags=re.I)
    return model.strip(" ,-()"), ram, sizes[0] if len(sizes) == 1 else None


def record_aliases(record, seeds):
    name = record["name"]
    aliases = [name, *record.get("aliases", []), *seeds.get(name, {}).get("aliases", [])]
    if name.startswith("Apple "):
        aliases.append(name[6:])
    if name.startswith("Samsung Galaxy "):
        suffix = name[15:]
        aliases += [suffix, "Samsung " + suffix, "Galaxy " + suffix]
    if name.lower().endswith((" gaming", " laptop")):
        aliases.append(name.rsplit(" ", 1)[0])
    return list(dict.fromkeys(aliases))


@lru_cache(maxsize=2)
def catalog(category):
    path = ROOT / "data" / "knowledge"
    data = read_json(path / f"{category}.json")
    records = data["records"]
    extra = path / f"{category}_extra.json"
    if extra.exists():
        existing = {key(r["name"]) for r in records}
        records += [r for r in read_json(extra)["records"] if key(r["name"]) not in existing]
    seeds = yaml.safe_load((ROOT / "configs" / "products.yaml").read_text(encoding="utf-8"))
    facts = read_json(path / "phone_manufacturer_facts.json") if category == "phones" else {}
    existing = {key(r["name"]): r for r in records}
    for name, seed in seeds.items():
        if seed.get("category") == category and seed.get("specs") and key(name) not in existing:
            records.append({"name": name, "fields": {}, "variants": [], "url": seed["manufacturer"]})
    index = {}
    for i, record in enumerate(records):
        for alias in record_aliases(record, seeds):
            if len(key(alias)) > 3:
                index.setdefault(key(alias), set()).add(i)
    return data, records, index, seeds, facts


def lookup_exact_index(category, model_name):
    """Return matching record index if model_name maps unambiguously in catalog."""
    _, records, index, _, _ = catalog(category)
    hits = list(index.get(key(model_name), []))
    exact = [i for i in hits if key(records[i]["name"]) == key(model_name)]
    hits = exact or hits
    return hits[0] if len(hits) == 1 else None


def validate(value, rule):
    if rule["kind"] == "number":
        return value if type(value) in (int, float) and math.isfinite(value) and value > 0 else None
    if isinstance(value, str) and value.strip().lower() not in {"", "-", "—", "none", "unknown", "n/a", "not specified", "not available"}:
        if not rule.get("pattern") or re.fullmatch(rule["pattern"], value.strip(), re.I):
            return value.strip()[:500]
    return None


def product_record(category, record, wanted_ram=None, wanted_storage=None):
    data, _, _, seeds, facts = catalog(category)
    name = record["name"]
    seed, manufacturer = seeds.get(name, {}), facts.get(name, {})
    entries = deepcopy(record["fields"])
    for field, value in seed.get("specs", {}).items():
        entries[field] = {"value": value, "evidence": f"Manufacturer snapshot: {value}", "source_url": seed["manufacturer"]}
    entries.update({k: {**v, "source_url": v.get("source_url", manufacturer.get("url", ""))}
                    for k, v in manufacturer.get("fields", {}).items() if k not in {"ram", "storage"}})
    pairs = record.get("variants", [])
    capacities = manufacturer.get("storage_capacities", [])
    if capacities:
        pairs = [p for p in pairs if p[1] in capacities]
    if wanted_ram or wanted_storage:
        pairs = [p for p in pairs if (not wanted_ram or p[0] == wanted_ram)
                 and (not wanted_storage or p[1] == wanted_storage)]
        if not pairs:
            return None  # Never substitute an unavailable memory variant.
    selected = pairs[0] if pairs else None
    variant = "Model-level data; memory configuration may vary"
    if selected:
        for field, value in zip(("ram", "storage"), selected):
            entries[field] = {"value": value, "evidence": "Documented dataset memory pair"}
        variant = f"{selected[0]} GB RAM / {selected[1]} GB storage (dataset)"
    specs = {}
    for field, rule in config(category)["specifications"].items():
        entry = entries.get(field, {})
        value = validate(entry.get("value"), rule)
        if value is not None:
            specs[field] = {"value": value, "source": "dataset", "evidence": entry.get("evidence", ""),
                            "url": entry.get("source_url") or record.get("url") or data.get("source", "")}
    # Recover explicit rear 4K frame rates and dedicated lenses from recorded text.
    camera = str(specs.get("cameras", {}).get("value", ""))
    video = str(specs.get("video", {}).get("value", ""))
    if category == "phones":
        derived = {}
        fps = re.findall(r"\b4K\s*@\s*([\d/ ]+)\s*fps", video, re.I)
        if fps:
            derived["video_4k_fps"] = (max(int(n) for x in fps for n in re.findall(r"\d+", x)), "video")
        if re.search(r"\((?:periscope\s+)?telephoto\)", camera, re.I):
            derived["telephoto_lens"] = ("Yes", "cameras")
        if re.search(r"\bOIS", camera, re.I) and not re.search(r"\b(?:no|without)\s+OIS", camera, re.I):
            derived["ois"] = ("Yes", "cameras")
        for field, (value, source_field) in derived.items():
            if field not in specs:
                specs[field] = {**specs[source_field], "value": value}
    return {"name": name + (f" ({variant})" if wanted_ram or wanted_storage else ""),
            "canonical_name": name,
            "specs": specs, "variant": variant, "price": None, "price_source": "missing",
            "snapshot": record.get("record_snapshot", data.get("snapshot", "")),
            "url": record.get("url") or data.get("source", "")}


class ProductRetriever(BaseRetriever):
    """LangChain retriever: exact catalog lookup with hybrid FAISS+BM25 fallback."""
    category: str

    def _get_relevant_documents(self, query, *, run_manager):
        model, ram, storage = variant_request(query)
        _, records, _, _, _ = catalog(self.category)
        hit = lookup_exact_index(self.category, model)
        matched_via_rag = False
        if hit is None:
            try:
                from lite_rag import resolve_model_with_rag
                resolved, _ = resolve_model_with_rag(self.category, model)
            except Exception:
                resolved = None
            if resolved:
                matches = [i for i, r in enumerate(records) if r["name"] == resolved]
                if len(matches) == 1:
                    hit = matches[0]
                    matched_via_rag = True
        if hit is None:
            return []
        product = product_record(self.category, records[hit], ram, storage)
        if not product:
            return []
        if matched_via_rag:
            product["matched_from"] = model
        return [Document(page_content=json.dumps(product["specs"], ensure_ascii=False), metadata=product)]


def suggestions(category, name):
    _, records, index, _, _ = catalog(category)
    model_query = variant_request(name)[0]
    rag_hits = []
    try:
        from lite_rag import resolve_model_with_rag
        _, rag_hits = resolve_model_with_rag(category, model_query)
    except Exception:
        rag_hits = []
    matches = get_close_matches(key(model_query), index, n=5, cutoff=.64)
    fuzzy_hits = [records[i]["name"] for match in matches for i in index[match]]
    return list(dict.fromkeys([*rag_hits, *fuzzy_hits]))[:3]


# 2. DETERMINISTIC SCORING ----------------------------------------------------
def field_score(value, rule):
    value = validate(value, rule)
    if value is None:
        return None
    if "target" in rule and isinstance(value, (int, float)):
        ratio = rule["target"] / value if rule.get("normalization") == "inverse_ratio" else value / rule["target"]
        return min(ratio, 1) * 100
    if "pixel_target" in rule:
        match = re.search(r"(\d{3,4})\s*[x×-]\s*(\d{3,4})", str(value))
        return min(int(match[1]) * int(match[2]) / rule["pixel_target"], 1) * 100 if match else None
    text = str(value).lower().strip()
    wifi = re.search(r"wi[ -]?fi\s*([567]e?)\b", text)
    return rule.get("values", {}).get("wifi " + wifi[1] if wifi else text)


def weights_for(category, priorities):
    groups = config(category)["groups"]
    weights = {g: v["weight"] for g, v in groups.items()}
    priorities = [g for g in priorities if g in groups]
    rest = [g for g in groups if g not in priorities]
    if priorities and rest:
        for subset, fraction in [(priorities, PRIMARY_WEIGHT), (rest, 1 - PRIMARY_WEIGHT)]:
            total = sum(weights[g] for g in subset)
            for g in subset:
                weights[g] = weights[g] / total * fraction
    return {g: v / sum(weights.values()) for g, v in weights.items()}


def calculate(products, category, priorities, budget):
    cfg = config(category)
    rules, groups = cfg["specifications"], cfg["groups"]
    weights, balanced = weights_for(category, priorities), weights_for(category, [])
    fields = {k: r for k, r in rules.items() if r.get("group")}
    scores = [{k: field_score(p["specs"].get(k, {}).get("value"), r) for k, r in fields.items()}
              for p in products]
    shared = [k for k in fields if scores and all(s[k] is not None for s in scores)]
    by_group = {g: [k for k in shared if fields[k]["group"] == g] for g in groups}
    covered = [g for g, keys in by_group.items() if keys]
    coverage = sum(weights[g] for g in covered)
    missing = [g for g in priorities if g in groups and len(by_group[g]) < groups[g].get("minimum_shared", 1)]
    enough = len(products) >= 2 and len(shared) >= 3 and len(covered) >= 2 and coverage >= MIN_COVERAGE and not missing
    for p, score in zip(products, scores):
        p["groups"] = {g: sum(score[k] for k in by_group[g]) / len(by_group[g]) for g in covered}
        p["score"] = sum(p["groups"][g] * weights[g] for g in covered) / coverage if enough else None
        default_coverage = sum(balanced[g] for g in covered)
        p["balanced"] = (sum(p["groups"][g] * balanced[g] for g in covered) / default_coverage
                         if len(products) >= 2 and len(shared) >= 3 and default_coverage >= MIN_COVERAGE else None)
        p["strengths"] = [rules[k]["label"] for k in shared if score[k] > min(s[k] for s in scores)
                          and score[k] == max(s[k] for s in scores)]
        p["weaknesses"] = [rules[k]["label"] for k in shared if score[k] < max(s[k] for s in scores)
                           and score[k] == min(s[k] for s in scores)]
    ranked = sorted([p for p in products if p["score"] is not None], key=lambda p: -p["score"])
    affordable = [p for p in ranked if p["price"] is not None and (budget is None or p["price"] <= budget)]
    value = sorted(affordable, key=lambda p: -p["score"] / p["price"]) if len(affordable) >= 2 else []
    leaders = lambda rows, metric: [p["name"] for p in rows if abs(metric(p) - metric(rows[0])) < 1e-6] if rows else []
    sensitivity = [{"Priority": groups[g]["label"], "Winner": ", ".join(leaders(
        sorted(ranked, key=lambda p: -(p["score"] * coverage + .1 * p["groups"][g])),
        lambda p: p["score"] * coverage + .1 * p["groups"][g]))} for g in covered] if ranked else []
    return {"products": products, "weights": weights, "coverage": coverage, "shared": shared,
            "missing": missing, "winner": leaders(ranked, lambda p: p["score"]),
            "affordable": leaders(affordable, lambda p: p["score"]) if budget is not None else [],
            "value": leaders(value, lambda p: p["score"] / p["price"]), "sensitivity": sensitivity}


def discovery(category, priorities, message):
    """Shortlist with FAISS semantic RAG + deterministic capability ranking; fallback to full scan."""
    try:
        from lite_rag import semantic_discovery
        if rag_names := semantic_discovery(category, priorities, message, limit=3):
            return rag_names
    except Exception:
        pass
    _, records, _, _, _ = catalog(category)
    cfg, weights = config(category), weights_for(category, priorities)
    words = set(re.findall(r"[a-z0-9]+", message.lower()))
    candidates = []
    for record in records:
        fields = record["fields"]
        scores = {}
        for k, rule in cfg["specifications"].items():
            if rule.get("group"):
                value = fields.get(k, {}).get("value")
                s = field_score(value, rule)
                if s is not None:
                    scores.setdefault(rule["group"], []).append(s)
        if len(scores) < 2:
            continue
        capability = sum(weights[g] * sum(v) / len(v) for g, v in scores.items())
        description = record["name"] + " " + " ".join(str(v["value"]) for v in fields.values())
        overlap = len(words & set(re.findall(r"[a-z0-9]+", description.lower())))
        candidates.append((capability + min(overlap, 5), record["name"]))
    return list(dict.fromkeys(name for _, name in sorted(candidates, reverse=True)))[:3]


def similar_products(category, anchor_name, message="", limit=2):
    """Return (anchor_name, [alternative_names]) using FAISS nearest-neighbor search."""
    try:
        from lite_rag import find_similar_products
        return find_similar_products(category, anchor_name, message=message, limit=limit)
    except Exception:
        return None, None


def retrieve_evidence(category, products, query, k_per_product=2):
    """Retrieve FAISS evidence chunks for selected products and extra Kaggle datasets."""
    try:
        from lite_rag import retrieve_evidence as _rag_evidence
        return _rag_evidence(category, products, query, k_per_product=k_per_product)
    except Exception:
        return []


def rag_available():
    """Return True if the FAISS device index and gateway settings are ready."""
    try:
        from lite_rag import rag_available as _avail
        return _avail()
    except Exception:
        return False


