"""LangChain, Pydantic, conversation state and four-node LangGraph."""
import json
import math
import os
import re
from copy import deepcopy
from functools import lru_cache
from typing import Literal, TypedDict
from urllib.parse import urlsplit

import yaml
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from config import Settings
from lite_engine import ROOT, CATEGORIES, config, key, catalog, variant_request, validate
from lite_engine import ProductRetriever, suggestions, calculate, discovery, money
from lite_engine import similar_products, retrieve_evidence, rag_available


# 3. LANGCHAIN: INTENT + GROUNDED EXPLANATION ----------------------------------
class Intent(BaseModel):
    action: Literal["compare", "discover", "similar", "refine", "explain", "clarify"] = "clarify"
    category: Literal["phones", "laptops"] | None = None
    models: list[str] = Field(default_factory=list, max_length=3)
    priorities: list[str] = Field(default_factory=list, max_length=8)
    budget: float | None = Field(default=None, gt=0)


class Advice(BaseModel):
    evidence_ids: list[int] = Field(max_length=5)
    rag_summary: str = ""


def _gateway_settings():
    """Load Capgemini gateway settings from config.py/.env."""
    if s := Settings.try_from_env():
        return s.capgemini_api_base, s.capgemini_api_key, s.chat_model, s.chat_fallback_model
    return (
        os.getenv("CAPGEMINI_API_BASE", "").strip().rstrip("/"),
        os.getenv("CAPGEMINI_API_KEY", "").strip(),
        os.getenv("CHAT_MODEL", "").strip(),
        os.getenv("CHAT_FALLBACK_MODEL", "").strip(),
    )


@lru_cache(maxsize=4)
def llm(model_name=None):
    base, api_key, primary, _ = _gateway_settings()
    model = (model_name or primary).strip()
    url = urlsplit(base)
    if not api_key or not model or url.scheme != "https" or not url.hostname or url.username or url.query or url.fragment:
        raise ValueError("Gateway settings missing")
    return ChatOpenAI(model=model, api_key=api_key, base_url=base.removesuffix("/chat/completions"),
                      temperature=0, timeout=30, max_retries=0, max_tokens=700, use_responses_api=False)


def _extract_json(content):
    if isinstance(content, list):
        content = "".join(block.get("text", "") if isinstance(block, dict) else str(block) for block in content)
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", str(content), flags=re.I).strip()
    if not text.startswith("{") and "{" in text and "}" in text:
        text = text[text.find("{"):text.rfind("}") + 1]
    return text


def structured(system, schema, payload):
    # Enterprise gateways may accept ordinary chat completions but reject tools.
    # Request JSON as text, try CHAT_MODEL first, then CHAT_FALLBACK_MODEL, and validate with Pydantic.
    _, _, primary, fallback = _gateway_settings()
    models_to_try = [m for m in dict.fromkeys([primary, fallback]) if m]
    if not models_to_try:
        raise ValueError("Gateway settings missing")
    prompt = ChatPromptTemplate.from_messages([
        ("system", system + "\nReturn only a valid JSON object conforming to this schema: {schema_json}"),
        ("human", "{payload}")])
    inputs = {"payload": json.dumps(payload, ensure_ascii=False),
              "schema_json": json.dumps(schema.model_json_schema())}
    last_exc = None
    for model_name in models_to_try:
        try:
            response = (prompt | llm(model_name)).invoke(inputs)
            return schema.model_validate_json(_extract_json(response.content)), model_name
        except Exception as exc:
            last_exc = exc
    raise last_exc


def gateway_error(exc):
    """Display useful diagnostics without revealing API keys, URLs or server bodies."""
    status = getattr(exc, "status_code", None)
    if str(exc) == "Gateway settings missing":
        return "Check CAPGEMINI_API_KEY, CAPGEMINI_API_BASE, CHAT_MODEL and APP_API_KEY in .env."
    if status in (401, 403):
        return f"HTTP {status}: Capgemini gateway authentication or model permission was denied. Check .env."
    if status == 404:
        return "HTTP 404: check CAPGEMINI_API_BASE and CHAT_MODEL / CHAT_FALLBACK_MODEL names."
    if status == 429:
        return "HTTP 429: gateway quota or rate limit reached."
    if isinstance(status, int):
        return f"HTTP {status}: gateway rejected the request."
    return f"{type(exc).__name__}: gateway connection (check VPN/network) or JSON response failed."


def explicitly_mentioned(model, message):
    tokens = lambda text: " ".join(re.findall(r"[a-z]+|\d+", text.lower().replace("+", " plus ")))
    suffix = r"(?!\s+(?:pro|max|plus|ultra|mini|lite|fe|5 g|4 g|air)\b)"
    return bool(re.search(r"\b" + re.escape(tokens(model)) + r"\b" + suffix, tokens(message)))


def fresh_profile():
    return {"category": None, "models": [], "priorities": [], "budget": None, "overrides": {}}


def parse_budget(message):
    match = re.search(r"(?:budget(?:\s+is)?|under|below|within|up to|₹|\brs\.?)\s*[:₹ ]*([\d,.]+)\s*(k|lakh|lacs?)?", message, re.I)
    if not match:
        return None
    try:
        number = float(match[1].replace(",", ""))
        unit = (match[2] or "").lower()
        return number * (1000 if unit == "k" else 100000 if unit else 1) if number > 0 and math.isfinite(number) else None
    except ValueError:
        return None


def _extract_similar_anchor(message):
    match = re.search(
        r"\b(?:similar\s+to|alternatives?\s+(?:to|for)|competitors?\s+(?:to|for)|comparable\s+to|like)\s+(.+)$",
        message,
        re.I,
    )
    if not match:
        return None
    tail = re.split(
        r"[.!?;]|\b(?:but|with|under|below|within|for|that|having|lighter|cheaper|better)\b",
        match[1],
        maxsplit=1,
        flags=re.I,
    )[0]
    anchor = tail.strip(" ,?")
    return anchor or None


def local_intent(message, profile):
    lower = message.lower()
    models = []
    if re.search(r"\b(?:vs\.?|versus|compare|between)\b", lower):
        text = re.sub(r"^.*?\b(?:compare|between)\s+", "", message, flags=re.I)
        text = re.sub(r"\bvs\.", "vs", text, flags=re.I)
        text = re.split(r"[.!?;]|\b(?:my priority|my budget|i am|i'm|for a|for gaming|for vlogging|under|within|because)\b", text, maxsplit=1, flags=re.I)[0]
        parts = re.split(r"\s+(?:vs\.?|versus|and|with)\s+|,\s*", text, flags=re.I)
        if len(parts) >= 2:
            models = [p.strip(" ,?") for p in parts[:3] if p.strip(" ,?")]
    similar_anchor = None if models else _extract_similar_anchor(message)
    if similar_anchor:
        models = [similar_anchor]
    category = None
    if re.search(r"\b(?:laptops?|macbook|notebook|thinkpad|vivobook|ideapad|legion|pavilion|inspiron)\b", lower):
        category = "laptops"
    elif re.search(r"\b(?:phones?|smartphones?|iphone|oneplus|galaxy|redmi|pixel|realme|oppo|vivo)\b", lower) or re.search(r"\bs\d{2}\b", lower):
        category = "phones"
    for name in models:
        hits = [c for c in CATEGORIES if key(variant_request(name)[0]) in catalog(c)[2]]
        if len(hits) == 1:
            category = hits[0]
    if not category and models and rag_available():
        try:
            from lite_rag import resolve_model_with_rag
            for name in models:
                hits = [c for c in CATEGORIES if resolve_model_with_rag(c, variant_request(name)[0])[0]]
                if len(hits) == 1:
                    category = hits[0]
                    break
        except Exception:
            pass
    category = category or profile["category"]
    priorities = [g for g, v in config(category)["groups"].items()
                  if any(term in lower for term in v["keywords"])] if category else []
    budget = parse_budget(message)
    similar_request = bool(re.search(r"\b(?:similar\s+to|alternatives?\s+(?:to|for)|competitors?\s+(?:to|for)|comparable\s+to|find\s+similar)\b", lower))
    discovery_request = bool(re.search(r"\b(?:best|recommend|suggest|find|looking for|need|want)\b.*\b(?:phones?|smartphones?|laptops?)\b", lower))
    refinement = bool(re.search(r"\b(?:priority|prefer|what if|mainly|most important|focus|care|budget|under|instead)\b", lower))
    action = ("similar" if similar_request and (models or profile["models"]) else
              "compare" if len(models) >= 2 else
              "discover" if discovery_request and category else
              "refine" if profile["models"] and (refinement or budget) else
              "explain" if profile["models"] else "discover" if category else "clarify")
    return Intent(action=action, category=category, models=models, priorities=priorities, budget=budget)


class State(TypedDict, total=False):
    message: str
    profile: dict
    enable_llm: bool
    online: bool
    intent: dict
    documents: list
    rag_evidence: list
    products: list
    comparison: dict
    notes: list
    reply: str
    ai_used: list
    route: str
    overrides_only: bool


# 4. LANGGRAPH: four nodes ----------------------------------------------------
def interpret_intent(state):
    profile = deepcopy(state["profile"])
    message = state["message"]
    intent = local_intent(message, profile)
    notes, used = [], []
    if state.get("overrides_only"):
        intent = Intent(action="compare", category=profile["category"], models=profile["models"])
    elif state.get("enable_llm", True):
        try:
            parsed, used_model = structured(
                "You are a shopping intent parser. Use only phones/laptops. Extract exact product names "
                "from the user's own message; never invent or substitute a model. For follow-ups reuse "
                "the prior context. Priorities must be group keys from the payload. Budget is INR. "
                "Use similar when the user wants alternatives or devices similar to an anchor product. "
                "For a follow-up asking about one feature, use explain, not compare or refine. "
                "Only use refine when the user explicitly wants to change buying priorities or budget. Do not calculate scores.", Intent,
                {"message": message, "context": {k: v for k, v in profile.items() if k != "overrides"},
                 "groups": {c: config(c)["groups"] for c in CATEGORIES}})
            used.append(f"intent ({used_model})")
            # New model names must appear in the user message, or be explicit previous selections.
            if not intent.models:
                allowed = [m for m in parsed.models if explicitly_mentioned(m, message) or m in profile["models"]]
                if len(allowed) >= 2 and len({key(m) for m in allowed}) == len(allowed) and any(explicitly_mentioned(m, message) for m in allowed):
                    intent.models = allowed
                    intent.action = "compare"
                elif parsed.action == "similar" and allowed:
                    intent.models = allowed[:1]
                    intent.action = "similar"
            intent.category = intent.category or parsed.category
            intent.priorities = intent.priorities or parsed.priorities
            if not intent.models and intent.action == "clarify":
                intent.action = parsed.action if parsed.action in {"discover", "similar", "refine", "explain"} else intent.action
            # Budget changes require a locally parsed explicit amount (no invented LLM budget).
        except Exception as exc:
            notes.append("AI gateway: " + gateway_error(exc))
    category = intent.category
    if category and category != profile["category"]:
        profile = fresh_profile()
        profile["category"] = category
    if intent.models and intent.action != "similar":
        profile["models"] = list(dict.fromkeys(intent.models))
    if intent.priorities and category and intent.action != "explain":
        profile["priorities"] = [g for g in intent.priorities if g in config(category)["groups"]]
    if intent.budget:
        profile["budget"] = intent.budget
    if re.search(r"\b(?:no budget|ignore budget|any budget)\b", message, re.I):
        profile["budget"] = None
    similar_error = None
    if intent.action == "similar" and category:
        anchor = intent.models[0] if intent.models else (profile["models"][0] if profile["models"] else None)
        if anchor:
            resolved_anchor, alts = similar_products(category, anchor, message=message, limit=2)
            if resolved_anchor and alts:
                profile["models"] = [resolved_anchor, *alts]
                notes.append(f"Comparing {resolved_anchor} with closest alternatives: {', '.join(alts)}.")
            elif not rag_available():
                similar_error = "Similarity search is initializing or not indexed yet; please name two models to compare directly."
            else:
                similar_error = f"Could not find '{anchor}' in the {CATEGORIES[category].lower()} catalog to search for similar alternatives."
    elif intent.action == "discover" and category:
        profile["models"] = discovery(category, profile["priorities"], message)
        notes.append("Shortlist ranked by hardware specs; current Indian prices are not in the dataset. Budget eligibility is unconfirmed. CPU/GPU names are shown, not benchmarked.")
    if similar_error:
        route, reply = "stop", similar_error
    elif re.search(r"\b(?:tvs?|televisions?|refrigerators?|washing machines?|cars?)\b", message, re.I) and not intent.models and not re.search(r"\b(?:phones?|smartphones?|laptops?)\b", message, re.I):
        route, reply = "stop", "ProductIQ supports smartphones and laptops only."
    elif not category or intent.action == "clarify":
        route, reply = "stop", "Please tell me whether you want smartphones or laptops, and what matters to you."
    elif not profile["models"] or len(profile["models"]) < 2:
        route, reply = "stop", "Enter two exact model names (for example, iPhone 17 vs iPhone 17 Pro), or ask for recommendations."
    else:
        route, reply = "continue", ""
    return {"profile": profile, "intent": intent.model_dump(), "route": route, "notes": notes,
            "reply": reply, "ai_used": used}


def online_links(name):
    """Optional public search only. Snippets are not verified specs or prices."""
    from ddgs import DDGS
    domains = yaml.safe_load((ROOT / "configs" / "sources.yaml").read_text(encoding="utf-8"))["domains"]
    results = DDGS(timeout=6).text(f'"{name}" specifications India', max_results=5)
    links = []
    for r in results:
        url = r.get("href", "")
        host = urlsplit(url).hostname or ""
        if url.startswith("https://") and any(host == d or host.endswith("." + d) for d in domains):
            links.append(url)
    return links[:3]


def retrieve_data(state):
    profile = state["profile"]
    category = profile["category"]
    products, docs, notes = [], [], list(state["notes"])
    for name in profile["models"]:
        found = ProductRetriever(category=category).invoke(name)
        if found:
            product = deepcopy(found[0].metadata)
            if product.get("matched_from"):
                notes.append(f"{name}: matched to {product.get('canonical_name', product['name'])}.")
        else:
            product = {"name": name, "specs": {}, "price": None, "price_source": "missing",
                       "variant": "Exact model/configuration not found", "snapshot": "", "url": ""}
            alternatives = suggestions(category, name)
            notes.append(f"{name}: no exact catalog match." + (" Possible matches (not substituted): " + ", ".join(alternatives) if alternatives else ""))
        # User-provided facts are kept separate from dataset claims.
        overrides = profile["overrides"].get(name, {})
        for field, value in overrides.get("specs", {}).items():
            rule = config(category)["specifications"].get(field)
            if rule and validate(value, rule) is not None:
                product["specs"][field] = {"value": validate(value, rule), "source": "user_pasted", "url": "", "evidence": "User supplied"}
        price = overrides.get("price")
        if type(price) in (int, float) and math.isfinite(price) and price > 0:
            product.update(price=price, price_source="user_entered")
        if state.get("online"):
            try:
                product["links"] = online_links(product["name"])
            except Exception:
                notes.append(f"Online search unavailable for {name}; local data retained.")
        # Only the selected product's facts, not the whole database, enter the LLM context.
        docs.append(Document(page_content=json.dumps(product["specs"], ensure_ascii=False), metadata={"name": product["name"]}))
        if any(p["name"] == product["name"] for p in products):
            notes.append(f"{name} refers to a product already selected. Please choose a different model or configuration.")
            docs.pop()
        else:
            products.append(product)
    rag_evidence = retrieve_evidence(category, products, state["message"], k_per_product=2) if products else []
    for chunk in rag_evidence:
        docs.append(Document(page_content=chunk["text"], metadata={"name": chunk["source"], "doc_type": "rag_evidence"}))
    return {"products": products, "documents": docs, "rag_evidence": rag_evidence, "notes": notes}


def score_products(state):
    p = state["profile"]
    return {"comparison": calculate(state["products"], p["category"], p["priorities"], p["budget"])}


def generate_response(state):
    """LLM chooses grounded reason IDs. Python remains owner of facts and ranking."""
    result, profile = state["comparison"], state["profile"]
    groups, rules = config(profile["category"])["groups"], config(profile["category"])["specifications"]
    lines = []
    # A feature question does not change the existing comparison priorities.
    explaining = state["intent"]["action"] == "explain"
    focus = state["intent"]["priorities"] if explaining else profile["priorities"]
    focused = explaining and bool(focus)
    question = state["message"].lower()
    price_question = "price" in question or "cost" in question
    battery_question = focused and "endurance" in focus and "battery" in question and "charging" not in question
    if battery_question:
        values = [(p["specs"].get("battery", {}).get("value"), p["name"]) for p in result["products"]]
        if values and all(isinstance(v, (int, float)) for v, _ in values):
            highest = max(v for v, _ in values)
            lines.append("Largest documented battery capacity: **" + ", ".join(n for v, n in values if v == highest) + "**.")
            lines.append("Battery capacity alone does not establish actual battery backup; a comparable runtime test is needed.")
        else:
            lines.append("There is insufficient comparable battery capacity data to name a battery winner.")
    if not focused and not (explaining and price_question) and result["winner"]:
        lines.append("Best personalized hardware fit: " + ", ".join(result["winner"]) + ".")
    elif not focused and not (explaining and price_question):
        lines.append("Not enough comparable evidence for an overall winner. Missing data is not scored as zero.")
    for g in focus:
        values = [(p["groups"][g], p["name"]) for p in result["products"] if g in p["groups"]]
        if values and len(values) == len(result["products"]) and g not in result["missing"] and not (battery_question and g == "endurance"):
            best = max(v for v, _ in values)
            lines.append(f"Best documented {groups[g]['label'].lower()}: " + ", ".join(n for v, n in values if abs(v - best) < 1e-6) + ".")
    if not explaining and result["affordable"]:
        lines.append("Best within supplied budget: " + ", ".join(result["affordable"]) + ".")
    elif not explaining and profile["budget"]:
        lines.append("No option with a supplied price within budget; unknown prices cannot be treated as affordable.")
    if not explaining and result["value"]:
        lines.append("Best value using supplied prices: " + ", ".join(result["value"]) + ".")
    if price_question:
        prices = [p for p in result["products"] if p["price"] is not None]
        if len(prices) == len(result["products"]) and len(prices) >= 2:
            lines.append("Difference between highest and lowest supplied price: " + money(max(p["price"] for p in prices) - min(p["price"] for p in prices)) + ".")
        else:
            lines.append("Current price difference is unknown. Add the documented Indian prices in comparison settings.")
    reasons = []
    for field, rule in rules.items():
        if (explaining and price_question) or (battery_question and field != "battery"):
            continue
        vals = [(p["name"], p["specs"].get(field, {}).get("value")) for p in result["products"]]
        if len(vals) >= 2 and all(v is not None for _, v in vals) and (not focused or rule.get("group") in focus or any(a in question for a in rule.get("aliases", []))):
            text = rule["label"] + ": " + "; ".join(f"{n} — {v} {rule.get('unit', '')}".strip() for n, v in vals)
            relevance = 2 if rule.get("group") in focus else 0
            relevance += 3 if any(word in state["message"].lower() for word in rule.get("aliases", [])) else 0
            reasons.append((relevance, text))
    reasons = [text for _, text in sorted(reasons, key=lambda item: -item[0])]
    chosen = list(range(min(2 if explaining else 4, len(reasons))))
    used, notes = list(state["ai_used"]), list(state["notes"])
    rag_evidence = state.get("rag_evidence") or []
    rag_summary = ""
    if state.get("enable_llm", True) and (reasons or rag_evidence) and not state.get("overrides_only") and not any(n.startswith("AI gateway:") for n in notes):
        try:
            advice, used_model = structured(
                "You are ProductIQ, a helpful shopping assistant. "
                "1) Pick up to 5 relevant evidence_ids from the supplied 'evidence' dict (or [] if empty). "
                "2) Write a clear, concise, ChatGPT-style Markdown answer in 'rag_summary' (short verdict + 3-5 crisp bullet points) "
                "grounded strictly in 'ranking', 'retrieved_documents', and 'rag_chunks'. "
                "Highlight meaningful spec differences and trade-offs directly answering the user's question. "
                "Never invent specs, prices, benchmarks, or change the deterministic ranking.",
                Advice, {"question": state["message"], "ranking": lines,
                         "retrieved_documents": [{"name": d.metadata["name"], "facts": {k: v["value"] for k, v in json.loads(d.page_content).items()}}
                                                 for d in state["documents"] if d.metadata.get("doc_type") != "rag_evidence"],
                         "rag_chunks": rag_evidence,
                         "evidence": dict(enumerate(reasons))})
            if reasons and (not advice.evidence_ids or any(i < 0 or i >= len(reasons) for i in advice.evidence_ids)):
                chosen = list(range(min(4, len(reasons))))
            elif advice.evidence_ids:
                chosen = list(dict.fromkeys(advice.evidence_ids))
            rag_summary = advice.rag_summary.strip()
            used.append(f"grounded advice ({used_model})")
        except Exception as exc:
            notes.append("AI gateway: " + gateway_error(exc))
    if rag_summary:
        reply_parts = list(lines[:2]) + [rag_summary]
        for product in result["products"]:
            if not explaining and product["weaknesses"] and "trade-off" not in rag_summary.lower():
                reply_parts.append(f"**Trade-offs for {product['name']}:** " + ", ".join(product["weaknesses"]) + ".")
        return {"reply": "\n\n".join(reply_parts), "notes": notes, "ai_used": used}

    lines += [f"- {reasons[i]}" for i in chosen]
    if explaining and rag_evidence:
        top_chunk = rag_evidence[0]["text"].replace("\n", " · ")
        lines.append(f"**Retrieved evidence ({rag_evidence[0]['source']}):** {top_chunk}")
    for product in result["products"]:
        if not explaining and product["weaknesses"]:
            lines.append(f"**Trade-offs for {product['name']}:** " + ", ".join(product["weaknesses"]) + ".")
    return {"reply": "\n\n".join(lines) or "Insufficient documented data to answer that feature question.", "notes": notes, "ai_used": used}


def build_workflow():
    graph = StateGraph(State)
    graph.add_node("interpret_intent", interpret_intent)
    graph.add_node("retrieve_data", retrieve_data)
    graph.add_node("score_products", score_products)
    graph.add_node("generate_response", generate_response)
    graph.add_edge(START, "interpret_intent")
    graph.add_conditional_edges("interpret_intent", lambda state: state["route"], {"continue": "retrieve_data", "stop": END})
    graph.add_edge("retrieve_data", "score_products")
    graph.add_edge("score_products", "generate_response")
    graph.add_edge("generate_response", END)
    return graph.compile()


