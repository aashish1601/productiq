"""Streamlit entry point: ChatGPT-style conversational UI with tabbed comparison details."""
from copy import deepcopy

import altair as alt
import pandas as pd
import streamlit as st
import yaml

from lite_engine import CATEGORIES, config, key, money
from lite_workflow import build_workflow, fresh_profile

STARTER_PROMPTS = [
    ("Compare two flagships", "Compare iPhone 17 vs iPhone 17 Pro"),
    ("Discover laptops", "Recommend lightweight laptops under 1.4 kg with 16GB RAM for coding"),
    ("Find alternatives", "Find phones similar to OnePlus 15R"),
    ("Battery & gaming", "Best smartphones for gaming and battery endurance"),
]


def safe_csv(frame):
    return frame.map(lambda v: "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "-", "+", "@")) else v).to_csv(index=False)


def apply_chat_styles():
    st.markdown(
        """
        <style>
        #MainMenu, footer { visibility: hidden; }
        .block-container {
            max-width: 900px;
            padding-top: 2rem;
            padding-bottom: 5rem;
        }
        [data-testid="stChatMessage"] {
            padding: 0.85rem 1rem;
            border-radius: 14px;
            margin-bottom: 0.5rem;
        }
        div.stButton > button {
            border-radius: 12px;
            text-align: left;
        }
        .hero-box {
            text-align: center;
            padding: 2.5rem 1rem 1.5rem 1rem;
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .hero-sub {
            color: #5b6b7c;
            font-size: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _spec_rows(products, cfg, differences):
    all_rows, grouped = [], []
    for title, keys in cfg["comparison_sections"].items():
        rows = []
        for k in keys:
            rule = cfg["specifications"].get(k)
            if k == "price":
                vals = [p["price"] for p in products]
                label, unit = "Price (INR, supplied)", ""
            elif rule:
                vals = [p["specs"].get(k, {}).get("value") for p in products]
                label, unit = rule["label"], rule.get("unit", "")
            else:
                continue
            if all(v is None for v in vals):
                continue
            row = {"Specification": label}
            for p, v in zip(products, vals):
                source = p["specs"].get(k, {}).get("source", "") if k != "price" else ""
                row[p["name"]] = "—" if v is None else f"{money(v) if k == 'price' else v} {unit}".strip() + (f" ({source})" if source else "")
            all_rows.append(row)
            if not differences or len({str(v) for v in vals}) > 1:
                rows.append(row)
        if rows:
            grouped.append((title, rows))
    return all_rows, grouped


def _render_overrides_form(profile):
    st.caption("Add documented INR prices or missing spec keys (for example: `battery: 5000`). User inputs are labelled.")
    with st.form("overrides"):
        edits = deepcopy(profile["overrides"])
        for i, name in enumerate(profile["models"]):
            st.markdown(f"**{name}**")
            previous = edits.get(name, {})
            price = st.number_input("Price (INR, 0 = unknown)", min_value=0.0, value=float(previous.get("price") or 0), key=f"price_{i}_{key(name)}")
            specs = st.text_area("Optional specifications (YAML, one key: value per line)", value=yaml.safe_dump(previous.get("specs", {})), key=f"spec_{i}_{key(name)}")
            edits[name] = {"price": price or None, "text": specs}
        if st.form_submit_button("Update comparison", type="primary"):
            try:
                for edit in edits.values():
                    if "text" in edit:
                        edit["specs"] = yaml.safe_load(edit.pop("text")) or {}
                    if not isinstance(edit.get("specs"), dict):
                        raise ValueError("Expected key: value pairs")
                profile["overrides"] = edits
                st.session_state.result = build_workflow().invoke({
                    "message": "Update supplied evidence",
                    "profile": profile,
                    "enable_llm": True,
                    "online": False,
                    "overrides_only": True,
                })
                st.session_state.profile = st.session_state.result["profile"]
                st.session_state.history.append(("assistant", "Updated comparison using your supplied prices/specs.\n\n" + st.session_state.result["reply"]))
                st.session_state.report_turn = len(st.session_state.history) - 1
                st.rerun()
            except (ValueError, yaml.YAMLError):
                st.error("Please enter valid YAML key: value pairs.")


def show_report(state):
    result = state["comparison"]
    products, profile = result["products"], state["profile"]
    cfg = config(profile["category"])

    with st.container(border=True):
        for note in state.get("notes", []):
            if not note.startswith("AI gateway:"):
                st.caption(note)
        for col, p in zip(st.columns(len(products)), products):
            with col:
                with st.container(border=True):
                    st.markdown(f"**{p['name']}**")
                    st.caption(p["variant"])
                    if p["price"] is not None:
                        st.write(money(p["price"]) + " · supplied")
                    if p["score"] is not None:
                        st.metric("Personalized fit", f"{p['score']:.0f}/100")
                    if p["balanced"] is not None:
                        st.caption(f"Balanced: {p['balanced']:.0f}/100")

        winners = [f"**{label}:** {', '.join(result[field])}"
                   for label, field in [("Best overall", "winner"), ("Best within budget", "affordable"), ("Best value", "value")]
                   if result[field]]
        if winners:
            st.success(" · ".join(winners))
        if result["missing"]:
            st.warning("Insufficient evidence for priority: " + ", ".join(cfg["groups"][g]["label"] for g in result["missing"]))

        tab_specs, tab_charts, tab_sources, tab_prices = st.tabs(["Specifications", "Score Charts", "Evidence & Sources", "Supply Prices"])

        with tab_specs:
            differences = st.toggle("Show only differences", key="differences")
            all_rows, grouped = _spec_rows(products, cfg, differences)
            for title, rows in grouped:
                st.markdown(f"**{title}**")
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption(f"{len(result['shared'])} common scoring fields · {result['coverage']:.0%} priority coverage. Hardware feature scores, not real-world benchmarks.")
            report = "# ProductIQ comparison\n\n" + state["reply"] + "\n\n" + safe_csv(pd.DataFrame(all_rows))
            st.download_button("Download comparison report (.md)", report, "ProductIQ-comparison.md", "text/markdown")

        with tab_charts:
            rows = [{"Product": p["name"], "Category": cfg["groups"][g]["label"],
                     "Contribution": v * result["weights"][g] / result["coverage"]}
                    for p in products if p["score"] is not None for g, v in p["groups"].items()]
            if rows:
                chart = alt.Chart(pd.DataFrame(rows)).mark_bar().encode(
                    x=alt.X("Contribution:Q", stack="zero", scale=alt.Scale(domain=[0, 100])),
                    y=alt.Y("Product:N", title=None),
                    color="Category:N",
                    tooltip=["Product:N", "Category:N", "Contribution:Q"],
                )
                st.altair_chart(chart, width="stretch")
            prices = [{"Product": p["name"], "Price (INR)": p["price"], "Fit": p["score"]}
                      for p in products if p["price"] is not None and p["score"] is not None]
            if len(prices) >= 2:
                scatter = alt.Chart(pd.DataFrame(prices)).mark_point(size=150).encode(
                    x=alt.X("Price (INR):Q", scale=alt.Scale(zero=False)),
                    y=alt.Y("Fit:Q", scale=alt.Scale(domain=[0, 100])),
                    color="Product:N",
                    tooltip=["Product:N", "Price (INR):Q", "Fit:Q"],
                )
                st.altair_chart(scatter, width="stretch")
            else:
                st.caption("Supply current INR prices in the Supply Prices tab to unlock the price-vs-fit scatter chart.")

        with tab_sources:
            if evidence := state.get("rag_evidence"):
                st.markdown("**Retrieved spec & dataset evidence**")
                for chunk in evidence:
                    with st.expander(chunk["source"]):
                        st.text(chunk["text"])
            st.markdown("**Priority weights & sensitivity**")
            st.write({cfg["groups"][g]["label"]: f"{w:.0%}" for g, w in result["weights"].items()})
            if result["sensitivity"]:
                st.dataframe(pd.DataFrame(result["sensitivity"]), hide_index=True, width="stretch")
            st.markdown("**Catalog snapshots & source URLs**")
            for p in products:
                st.caption(f"{p['name']} · Snapshot: {p['snapshot'] or 'Not available'}")
                for url in sorted({s["url"] for s in p["specs"].values() if s.get("url")} | set(p.get("links", []))):
                    st.text(url)

        with tab_prices:
            _render_overrides_form(profile)


def _run_turn(message, online):
    st.session_state.history.append(("user", message))
    with st.spinner("Thinking…"):
        state = build_workflow().invoke({
            "message": message,
            "profile": st.session_state.profile,
            "enable_llm": True,
            "online": online,
        })
    st.session_state.profile = state["profile"]
    st.session_state.history.append(("assistant", state["reply"]))
    turn = len(st.session_state.history) - 1
    if state.get("comparison") and (state["intent"]["action"] != "explain" or not st.session_state.result):
        st.session_state.result, st.session_state.report_turn = state, turn
    elif st.session_state.result and state.get("rag_evidence"):
        st.session_state.result["rag_evidence"] = state["rag_evidence"]
    st.rerun()


def main():
    st.set_page_config(page_title="ProductIQ", page_icon="💬", layout="wide")
    apply_chat_styles()
    if "profile" not in st.session_state:
        st.session_state.profile = fresh_profile()
        st.session_state.history = []
        st.session_state.result = None
        st.session_state.report_turn = -1

    with st.sidebar:
        st.markdown("## ProductIQ")
        st.caption("Smartphones & Laptops Assistant")
        if st.button("+ New chat", type="primary", width="stretch"):
            st.session_state.profile = fresh_profile()
            st.session_state.history = []
            st.session_state.result = None
            st.session_state.report_turn = -1
            st.rerun()
        st.divider()
        online = st.toggle("Include web source links", value=False)
        profile = st.session_state.profile
        if profile["category"] or profile["models"]:
            st.divider()
            st.markdown("**Active context**")
            if profile["category"]:
                st.caption(f"Category: {CATEGORIES[profile['category']]}")
            if profile["budget"]:
                st.caption(f"Budget: {money(profile['budget'])}")
            if profile["models"]:
                st.caption("Comparing:")
                for m in profile["models"]:
                    st.caption(f"• {m}")

    if not st.session_state.history:
        st.markdown(
            """
            <div class="hero-box">
                <div class="hero-title">What would you like to compare?</div>
                <div class="hero-sub">Ask about smartphones or laptops, compare models side-by-side, or find similar alternatives.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        cols = st.columns(2)
        for idx, (label, prompt) in enumerate(STARTER_PROMPTS):
            with cols[idx % 2]:
                if st.button(f"**{label}**\n\n{prompt}", key=f"starter_{idx}", width="stretch"):
                    st.session_state.pending_prompt = prompt
                    st.rerun()
    else:
        for i, (role, message) in enumerate(st.session_state.history):
            with st.chat_message(role):
                st.markdown(message)
            if i == st.session_state.report_turn and st.session_state.result:
                show_report(st.session_state.result)

    pending = st.session_state.pop("pending_prompt", None)
    user_input = st.chat_input("Message ProductIQ — compare models, ask for recommendations, or ask a follow-up…")
    if prompt := (user_input or pending):
        _run_turn(prompt, online)


if __name__ == "__main__":
    main()
