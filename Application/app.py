import time
from html import escape

import streamlit as st
import streamlit.components.v1 as components

from predictor import BioBERTPredictor
from retriever import FactRetriever


st.set_page_config(
    page_title="MedCheck - Medical Claim Verifier",
    page_icon="✚",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def load_system():
    retriever = FactRetriever()
    try:
        predictor = BioBERTPredictor()
        model_error = None
    except Exception as exc:
        predictor = None
        model_error = str(exc)
    return retriever, predictor, model_error


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: "DM Sans", sans-serif;
        color: #18324a;
    }
    .stApp {
        background:
            radial-gradient(circle at 88% 8%, rgba(74, 188, 180, .09), transparent 20rem),
            radial-gradient(circle at 5% 85%, rgba(44, 123, 229, .06), transparent 22rem),
            #f8fafc;
    }
    #MainMenu, footer, header { visibility: hidden; }
    .block-container {
        max-width: 1180px;
        padding: 1.4rem 2rem 3rem;
    }
    [data-testid="stSidebar"] { display: none; }

    .topbar {
        height: 68px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        border-bottom: 1px solid #e7edf3;
        margin-bottom: 42px;
    }
    .brand {
        display: flex;
        align-items: center;
        gap: 11px;
        font-family: "Manrope", sans-serif;
        font-size: 21px;
        font-weight: 800;
        letter-spacing: -0.5px;
        color: #15324a;
    }
    .brand-mark {
        width: 36px;
        height: 36px;
        display: grid;
        place-items: center;
        border-radius: 10px;
        background: #147d78;
        color: white;
        font-size: 21px;
        box-shadow: 0 7px 18px rgba(20, 125, 120, .16);
    }
    .status-pill {
        display: flex;
        align-items: center;
        gap: 8px;
        border: 1px solid #dfe8e7;
        background: rgba(255,255,255,.78);
        border-radius: 999px;
        padding: 8px 13px;
        color: #557064;
        font-size: 13px;
        font-weight: 600;
    }
    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #37a879;
        box-shadow: 0 0 0 4px #e7f5ef;
    }

    .hero { text-align: center; margin-bottom: 28px; }
    .eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        color: #247a75;
        background: #eaf6f4;
        border-radius: 999px;
        padding: 7px 12px;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: .7px;
        text-transform: uppercase;
        margin-bottom: 16px;
    }
    .hero h1 {
        font-family: "Manrope", sans-serif;
        font-size: clamp(38px, 5vw, 58px);
        line-height: 1.05;
        letter-spacing: -2.7px;
        color: #18394f;
        margin: 0 0 14px;
    }
    .hero h1 span { color: #228a84; }
    .hero p {
        max-width: 650px;
        margin: 0 auto;
        color: #708091;
        font-size: 17px;
        line-height: 1.65;
    }

    .search-shell {
        background: white;
        border: 1px solid #e1e8ee;
        border-radius: 18px;
        padding: 14px;
        box-shadow: 0 18px 45px rgba(31, 62, 82, .08);
        margin-bottom: 14px;
    }
    .search-shell [data-testid="stTextArea"] textarea {
        border: 0;
        background: transparent;
        min-height: 88px;
        resize: none;
        font-size: 16px;
        color: #1d3b50;
        padding: 12px 10px 6px;
        box-shadow: none;
    }
    .search-shell [data-testid="stTextArea"] textarea:focus {
        border: 0;
        box-shadow: none;
    }
    .search-shell [data-testid="stTextArea"] label { display: none; }

    .examples { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .examples-label { color: #8a98a7; font-size: 13px; margin-right: 3px; }

    div.stButton > button {
        border-radius: 11px;
        min-height: 50px;
        font-weight: 700;
        border: 1px solid #dfe7ed;
        background: white;
        color: #536776;
        transition: all .18s ease;
    }
    div.stButton > button:hover {
        border-color: #247f79;
        color: #247f79;
        background: #f7fcfb;
        transform: translateY(-1px);
    }
    .verify-button div.stButton > button {
        height: 58px;
        border: 0;
        background: #176f6b;
        color: white;
        box-shadow: 0 10px 24px rgba(23, 111, 107, .22);
        font-size: 15px;
    }
    .verify-button div.stButton > button:hover {
        background: #125d5a;
        color: white;
    }

    .stats-row {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 12px;
        margin: 26px 0 12px;
    }
    .stat-card {
        background: rgba(255,255,255,.74);
        border: 1px solid #e7edf2;
        border-radius: 14px;
        padding: 15px 18px;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .stat-icon {
        width: 38px; height: 38px;
        border-radius: 10px;
        display: grid; place-items: center;
        background: #edf7f6;
        color: #247f79;
        font-size: 18px;
    }
    .stat-card strong { display: block; color: #203d50; font-size: 14px; }
    .stat-card span { color: #8896a4; font-size: 12px; }

    .result-card, .evidence-card {
        background: white;
        border: 1px solid #e3eaf0;
        border-radius: 16px;
        box-shadow: 0 12px 35px rgba(42, 70, 90, .06);
        margin-top: 12px;
    }
    .result-card { padding: 24px; }
    .evidence-card { padding: 22px; }
    .card-kicker {
        color: #83929f;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 1.2px;
        text-transform: uppercase;
        margin-bottom: 12px;
    }
    .verdict {
        display: flex;
        align-items: flex-start;
        gap: 14px;
        margin-bottom: 20px;
    }
    .verdict-icon {
        width: 48px; height: 48px;
        border-radius: 14px;
        display: grid; place-items: center;
        font-size: 21px;
        flex: 0 0 auto;
    }
    .verdict h2 {
        font-family: "Manrope", sans-serif;
        font-size: 24px;
        margin: 1px 0 3px;
        letter-spacing: -.5px;
    }
    .verdict p { color: #7d8b98; margin: 0; font-size: 13px; }

    .confidence-row { margin: 12px 0; }
    .confidence-label {
        display: flex; justify-content: space-between;
        font-size: 13px; color: #617586; margin-bottom: 7px;
    }
    .confidence-label strong { color: #2e4a5d; }
    .bar-track { height: 7px; background: #edf2f5; border-radius: 99px; overflow: hidden; }
    .bar-fill { height: 100%; border-radius: 99px; }

    .evidence-item {
        border-top: 1px solid #edf1f4;
        padding: 16px 0 4px;
    }
    .evidence-item:first-of-type { border-top: 0; padding-top: 4px; }
    .evidence-meta {
        display: flex; justify-content: space-between;
        color: #697d8d; font-size: 12px; font-weight: 700;
        margin-bottom: 7px;
    }
    .evidence-text {
        color: #405766;
        font-size: 14px;
        line-height: 1.55;
        margin: 0;
    }
    .quality-note {
        margin-top: 14px;
        border-radius: 10px;
        padding: 12px 14px;
        font-size: 13px;
        line-height: 1.5;
    }
    .xai-card {
        background: white;
        border: 1px solid #e3eaf0;
        border-radius: 16px;
        margin-top: 12px;
        overflow: hidden;
        min-height: 300px;
    }

    [data-testid="stProgress"] > div > div > div > div { background-color: #247f79; }
    .streamlit-expanderHeader { border-radius: 10px; }
    </style>
    """,
    unsafe_allow_html=True,
)


st.markdown(
    """
    <div class="topbar">
      <div class="brand"><div class="brand-mark">✚</div> MedCheck</div>
      <div class="status-pill"><span class="status-dot"></span> Research preview</div>
    </div>
    <div class="hero">
      <div class="eyebrow"><span>◆</span> Evidence-based verification</div>
      <h1>Check the facts behind<br><span>your health claims.</span></h1>
      <p>Explore passages from the included evidence database. A trained classifier is required before the app can provide a claim assessment.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


try:
    retriever, predictor, model_error = load_system()
    system_error = None
except Exception as exc:
    retriever = predictor = None
    model_error = None
    system_error = str(exc)

st.info(
    "Research prototype only. This tool is not medical advice and must not be used "
    "to make diagnosis or treatment decisions."
)


st.markdown('<div class="search-shell">', unsafe_allow_html=True)
claim = st.text_area(
    "Medical claim",
    key="claim_input",
    value=st.session_state.get("claim_input", ""),
    placeholder="Enter a medical claim to verify…",
    height=100,
    max_chars=500,
)

examples = [
    "Turmeric cures cancer",
    "Vitamin C prevents COVID-19",
    "Radiation therapy treats cancer",
]


def set_example_claim(example):
    st.session_state.claim_input = example

st.markdown('<div class="examples"><span class="examples-label">Try an example:</span></div>', unsafe_allow_html=True)
example_cols = st.columns([1, 1.15, 1.35])
for index, (example_col, example) in enumerate(zip(example_cols, examples)):
    with example_col:
        st.button(
            example,
            key=f"example_{index}",
            use_container_width=True,
            on_click=set_example_claim,
            args=(example,),
        )

verify_col, _ = st.columns([1, 2.25])
with verify_col:
    st.markdown('<div class="verify-button">', unsafe_allow_html=True)
    verify = st.button("Verify claim  →", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)


st.markdown(
    """
    <div class="stats-row">
      <div class="stat-card"><div class="stat-icon">◉</div><div><strong>BioBERT model</strong><span>Biomedical classification</span></div></div>
      <div class="stat-card"><div class="stat-icon">⌕</div><div><strong>RAG retrieval</strong><span>Evidence-grounded analysis</span></div></div>
      <div class="stat-card"><div class="stat-icon">◫</div><div><strong>Explainable AI</strong><span>Transparent influences</span></div></div>
    </div>
    """,
    unsafe_allow_html=True,
)


if system_error:
    st.error(
        "The evidence database could not be opened. Check that the Chroma database "
        f"is present in the application directory. Details: {system_error}"
    )
elif model_error:
    st.warning(
        "Evidence search is available, but claim classification is disabled because "
        "the fine-tuned BioBERT checkpoint is missing. No claim verdict will be shown "
        "until the model files are added to the project."
    )


if verify and claim.strip():
    if system_error:
        st.stop()

    start = time.time()
    progress = st.progress(0, text="Retrieving relevant medical evidence…")
    try:
        evidence, evidence_scores = retriever.retrieve_evidence(claim.strip())
        if predictor is None:
            progress.empty()
            st.warning(
                "No claim verdict was generated because the fine-tuned BioBERT model "
                "is unavailable. The passages below are search results only."
            )
            if evidence:
                for index, (fact, score) in enumerate(zip(evidence, evidence_scores), start=1):
                    st.markdown(f"**Evidence {index} · {score * 100:.1f}% relevance**")
                    st.write(fact)
            else:
                st.write("No passages met the configured relevance threshold.")
            st.stop()
        progress.progress(45, text="Running biomedical claim classification…")
        results = predictor.analyze_claim(claim.strip(), evidence, evidence_scores)
        progress.progress(100, text="Analysis complete")
        time.sleep(0.15)
        progress.empty()
    except Exception as exc:
        progress.empty()
        st.error(f"Analysis could not be completed: {exc}")
        st.stop()

    elapsed = time.time() - start
    label = results["label"]
    confidence = results["confidence"]

    if label == "supported":
        icon, icon_bg, icon_fg, title, subtitle = "✓", "#e6f5ef", "#2f946b", "Supported", "Evidence in the database agrees with this claim"
    elif label == "contradicted":
        icon, icon_bg, icon_fg, title, subtitle = "×", "#fdecea", "#c95b55", "Contradicted", "Evidence in the database conflicts with this claim"
    else:
        icon, icon_bg, icon_fg, title, subtitle = "?", "#fff5df", "#b78731", "Insufficient evidence", "There is not enough relevant evidence to verify this claim"

    left, right = st.columns([0.92, 1.08], gap="medium")

    with left:
        st.markdown(
            f"""
            <div class="result-card">
              <div class="card-kicker">Verification result</div>
              <div class="verdict">
                <div class="verdict-icon" style="background:{icon_bg};color:{icon_fg};">{icon}</div>
                <div><h2>{title}</h2><p>{subtitle}</p></div>
              </div>
            """,
            unsafe_allow_html=True,
        )

        for class_name, score in confidence.items():
            display_name = class_name.replace("_", " ").title()
            fill = "#2b9188" if class_name == label else "#cbd6dc"
            st.markdown(
                f"""
                <div class="confidence-row">
                  <div class="confidence-label"><strong>{display_name}</strong><span>{score * 100:.1f}%</span></div>
                  <div class="bar-track"><div class="bar-fill" style="width:{score * 100:.1f}%;background:{fill};"></div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        quality = results["evidence_quality"]
        if quality == "HIGH":
            note = ("#eaf6f1", "#2d8462", "Strong evidence match")
        elif quality == "MEDIUM":
            note = ("#edf5f7", "#397888", "Moderately relevant evidence")
        elif quality == "LOW":
            note = ("#fff6df", "#987128", "Low relevance — interpret with caution")
        else:
            note = ("#fdeeed", "#a84f49", "No relevant evidence found")

        st.markdown(
            f"""
            <div class="evidence-card">
              <div class="card-kicker">Retrieved evidence · {len(evidence)} source{"s" if len(evidence) != 1 else ""}</div>
            """,
            unsafe_allow_html=True,
        )
        if evidence:
            for index, (fact, score) in enumerate(zip(evidence, evidence_scores), start=1):
                st.markdown(
                    f"""
                    <div class="evidence-item">
                      <div class="evidence-meta"><span>Evidence {index}</span><span>{score * 100:.1f}% relevance</span></div>
                      <p class="evidence-text">{escape(str(fact))}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.markdown('<p class="evidence-text">No documents matched the claim above the similarity threshold.</p>', unsafe_allow_html=True)

        st.markdown(
            f'<div class="quality-note" style="background:{note[0]};color:{note[1]};"><strong>{note[2]}</strong></div>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="xai-card">', unsafe_allow_html=True)
    components.html(results["xai_html"], height=650, scrolling=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.caption(f"Analysis completed in {elapsed:.1f} seconds")

elif verify:
    st.warning("Enter a medical claim before running the verification.")
