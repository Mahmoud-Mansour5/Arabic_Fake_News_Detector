import streamlit as st
import joblib
import os
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.isri import ISRIStemmer
import time

st.set_page_config(
    page_title="TruthLens | Arabic Fake News Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600;700&family=Space+Mono:wght@400;700&family=IBM+Plex+Sans+Arabic:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Sora', sans-serif !important;
}

.stApp { background-color: #05080f !important; }

section[data-testid="stSidebar"] {
    background-color: #080d18 !important;
    border-right: 1px solid #0f1e35 !important;
}
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown h3,
section[data-testid="stSidebar"] label { color: #4a6a8a !important; }

.sb-header {
    padding: 1.4rem 0 1rem;
    border-bottom: 1px solid #0f1e35;
    margin-bottom: 1.2rem;
}
.sb-logo-row { display: flex; align-items: center; gap: 10px; margin-bottom: 4px; }
.sb-logo-icon {
    width: 34px; height: 34px; border-radius: 8px;
    background: #0a1628; border: 1px solid #1a3a5c;
    display: flex; align-items: center; justify-content: center;
    font-size: 1rem; flex-shrink: 0;
}
.sb-logo-name { font-size: 1rem; font-weight: 600; color: #d0e4f7 !important; letter-spacing: -0.3px; }
.sb-version {
    font-family: 'Space Mono', monospace;
    font-size: 0.6rem; letter-spacing: 1.5px;
    color: #1e6ab0 !important;
    background: rgba(14,90,160,0.08); border: 1px solid rgba(14,90,160,0.18);
    padding: 2px 7px; border-radius: 4px; display: inline-block; margin-top: 2px;
}
.sb-section-title {
    font-family: 'Space Mono', monospace;
    font-size: 0.6rem; letter-spacing: 2.5px; text-transform: uppercase;
    color: #1e3a5a !important; margin: 1.2rem 0 0.6rem;
}
.sb-model-item {
    display: flex; align-items: center; justify-content: space-between;
    padding: 9px 12px; border-radius: 8px; margin-bottom: 5px;
    background: #090e1a; border: 1px solid #0f1e35;
}
.sb-model-name {
    font-size: 0.78rem; font-weight: 500; color: #7a9cbd !important;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 120px;
}
.sb-model-acc {
    font-family: 'Space Mono', monospace; font-size: 0.7rem; font-weight: 700;
    padding: 2px 8px; border-radius: 5px; flex-shrink: 0;
}
.sb-acc-high { color: #3db87a; background: rgba(61,184,122,0.08);  border: 1px solid rgba(61,184,122,0.2); }
.sb-acc-mid  { color: #e8a733; background: rgba(232,167,51,0.08);   border: 1px solid rgba(232,167,51,0.2);  }
.sb-acc-low  { color: #e05555; background: rgba(224,85,85,0.08);    border: 1px solid rgba(224,85,85,0.2);   }

.team-wrap { background: #090e1a; border: 1px solid #0f1e35; border-radius: 10px; padding: 10px 12px; }
.team-row { display: flex; align-items: center; gap: 9px; padding: 7px 0; border-bottom: 1px solid #0d1828; }
.team-row:last-child { border-bottom: none; }
.team-dot { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }
.team-name-text { font-size: 0.78rem; color: #4a6a8a !important; }

.hero {
    position: relative; overflow: hidden;
    background: #080d18; border: 1px solid #0f1e35; border-radius: 18px;
    padding: 3rem 2.8rem 2.2rem; margin-bottom: 2rem;
}
.hero-scan-line {
    position: absolute; top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent, #0e5aa0, transparent);
    animation: scanline 3s ease-in-out infinite;
}
@keyframes scanline {
    0%   { transform: translateY(0);    opacity: 0; }
    10%  { opacity: 1; }
    90%  { opacity: 1; }
    100% { transform: translateY(220px); opacity: 0; }
}
.hero-grid {
    position: absolute; inset: 0;
    background-image:
        linear-gradient(rgba(14,90,160,0.025) 1px, transparent 1px),
        linear-gradient(90deg, rgba(14,90,160,0.025) 1px, transparent 1px);
    background-size: 36px 36px;
}
.hero-corner { position: absolute; width: 18px; height: 18px; border-color: #1a3a5c; border-style: solid; }
.hero-corner.tl { top:14px;    left:14px;  border-width: 1px 0 0 1px; }
.hero-corner.tr { top:14px;    right:14px; border-width: 1px 1px 0 0; }
.hero-corner.bl { bottom:14px; left:14px;  border-width: 0 0 1px 1px; }
.hero-corner.br { bottom:14px; right:14px; border-width: 0 1px 1px 0; }

.hero-eyebrow {
    display: inline-flex; align-items: center; gap: 7px;
    font-family: 'Space Mono', monospace; font-size: 0.62rem;
    letter-spacing: 2.5px; text-transform: uppercase; color: #2a7acc;
    border: 1px solid #0e3a60; background: rgba(14,58,96,0.25);
    padding: 4px 12px; border-radius: 100px; margin-bottom: 1.1rem;
}
.hero-eyebrow::before {
    content: ''; width: 5px; height: 5px; border-radius: 50%;
    background: #2a7acc; animation: blink 2s infinite;
}
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.2} }

.hero-h1 {
    font-size: 2.8rem; font-weight: 700; letter-spacing: -1px;
    color: #c8dff5; line-height: 1.1; margin-bottom: 6px;
}
.hero-h1 em { font-style: normal; color: #2a8aff; }
.hero-sub { font-size: 0.92rem; font-weight: 300; color: #2a4a6a; margin-bottom: 2rem; }

.hero-stats { display: flex; gap: 2rem; padding-top: 1.4rem; border-top: 1px solid #0f1e35; }
.hs-num { font-family: 'Space Mono', monospace; font-size: 1.2rem; font-weight: 700; color: #2a7acc; }
.hs-lbl { font-size: 0.68rem; color: #1a3050; margin-top: 3px; letter-spacing: 0.5px; }

.sec-label {
    font-family: 'Space Mono', monospace; font-size: 0.62rem;
    letter-spacing: 2.5px; text-transform: uppercase; color: #1e5a8a;
    margin-bottom: 7px; display: flex; align-items: center; gap: 5px;
}
.sec-label::before { content: '//'; opacity: 0.45; }

.stTextArea textarea {
    direction: rtl !important; text-align: right !important;
    font-family: 'IBM Plex Sans Arabic', sans-serif !important;
    font-size: 1.02rem !important; line-height: 1.85 !important;
    background: #080d18 !important; color: #b8d0e8 !important;
    border: 1px solid #0f1e35 !important; border-radius: 12px !important;
    padding: 18px 20px !important; caret-color: #2a7acc !important;
    transition: border-color 0.25s !important;
}
.stTextArea textarea:focus {
    border-color: #0e4a80 !important;
    box-shadow: 0 0 0 3px rgba(14,74,128,0.15) !important;
}
.stTextArea textarea::placeholder { color: #1a2f48 !important; }

.stSelectbox > div > div {
    background: #080d18 !important; border: 1px solid #0f1e35 !important;
    border-radius: 9px !important; color: #7a9cbd !important;
}
.stSelectbox label { display: none !important; }

.stButton > button {
    background: linear-gradient(135deg, #0e4a90 0%, #072a5c 100%) !important;
    color: #c8dff5 !important; border: none !important; border-radius: 9px !important;
    font-family: 'Sora', sans-serif !important; font-size: 0.92rem !important;
    font-weight: 600 !important; padding: 13px 20px !important;
    box-shadow: 0 4px 20px rgba(14,74,144,0.35) !important;
    transition: all 0.2s !important; width: 100% !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 28px rgba(14,74,144,0.5) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

.stProgress > div > div > div {
    background: linear-gradient(90deg, #0e4a90, #2a8aff) !important;
}

.res-card {
    border-radius: 15px; padding: 2rem; margin-top: 1.4rem;
    animation: riseUp 0.6s cubic-bezier(0.16,1,0.3,1) forwards;
    opacity: 0; transform: translateY(20px);
}
@keyframes riseUp { to { opacity:1; transform:translateY(0); } }
.res-card.credible { background: #071410; border: 1px solid #0f3020; }
.res-card.fake     { background: #140707; border: 1px solid #301010; }

.res-top {
    display: flex; align-items: flex-start;
    justify-content: space-between; margin-bottom: 1.3rem;
}
.res-verdict { font-size: 1.7rem; font-weight: 700; line-height: 1.1; }
.credible .res-verdict { color: #3db87a; }
.fake     .res-verdict { color: #e05555; }
.res-model-tag {
    font-family: 'Space Mono', monospace; font-size: 0.6rem;
    letter-spacing: 1px; margin-top: 5px;
}
.credible .res-model-tag { color: #1a3a2a; }
.fake     .res-model-tag { color: #3a1a1a; }
.res-acc-badge {
    font-family: 'Space Mono', monospace; font-size: 0.82rem; font-weight: 700;
    padding: 6px 14px; border-radius: 8px; flex-shrink: 0;
}
.credible .res-acc-badge { color: #3db87a; background: rgba(61,184,122,0.08);  border: 1px solid rgba(61,184,122,0.2); }
.fake     .res-acc-badge { color: #e05555; background: rgba(224,85,85,0.08);   border: 1px solid rgba(224,85,85,0.2);  }
.res-desc {
    padding: 14px 18px; border-radius: 9px;
    font-size: 0.9rem; line-height: 1.75; font-weight: 300;
    direction: rtl; text-align: right;
    font-family: 'IBM Plex Sans Arabic', sans-serif;
}
.credible .res-desc { background: #0a1f18; color: #4da87a; border: 1px solid #0f3020; }
.fake     .res-desc { background: #1f0a0a; color: #d07070; border: 1px solid #301010; }

.hybrid-card {
    background: #080d18; border: 1px solid #0f1e35; border-radius: 15px;
    padding: 1.8rem; margin-top: 1.4rem;
    animation: riseUp 0.6s cubic-bezier(0.16,1,0.3,1) forwards;
    opacity: 0; transform: translateY(20px);
}
.hybrid-header {
    font-family: 'Space Mono', monospace; font-size: 0.6rem;
    letter-spacing: 2.5px; text-transform: uppercase; color: #1e5a8a;
    padding-bottom: 1rem; border-bottom: 1px solid #0f1e35; margin-bottom: 0.2rem;
}
.model-row {
    display: flex; align-items: center; justify-content: space-between;
    padding: 11px 0; border-bottom: 1px solid #090f1c;
}
.model-row:last-of-type { border-bottom: none; }
.model-row-left { display: flex; flex-direction: column; gap: 2px; }
.model-row-name { font-size: 0.85rem; font-weight: 500; color: #5a8ab0; }
.model-row-acc  { font-family: 'Space Mono', monospace; font-size: 0.6rem; color: #1e3a5a; }
.model-row-right { display: flex; align-items: center; gap: 8px; }
.verdict-pill {
    padding: 4px 13px; border-radius: 100px;
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.3px;
}
.pill-c { color: #3db87a; background: rgba(61,184,122,0.1);  border: 1px solid rgba(61,184,122,0.22); }
.pill-f { color: #e05555; background: rgba(224,85,85,0.1);   border: 1px solid rgba(224,85,85,0.22);  }
.consensus {
    margin-top: 1.1rem; padding: 13px 16px; border-radius: 9px;
    font-size: 0.88rem; font-weight: 500;
    display: flex; align-items: center; gap: 8px;
}
.con-c { background: rgba(61,184,122,0.07);  border: 1px solid rgba(61,184,122,0.18); color: #3db87a; }
.con-f { background: rgba(224,85,85,0.07);   border: 1px solid rgba(224,85,85,0.18);  color: #e05555; }
.con-s { background: rgba(232,167,51,0.07);  border: 1px solid rgba(232,167,51,0.18); color: #e8a733; }

.stAlert { border-radius: 9px !important; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# NLP SETUP
# ==========================================
@st.cache_resource
def setup_nlp():
    nltk.download('stopwords', quiet=True)
    return set(stopwords.words('arabic')), ISRIStemmer()

stop_words, ar_stemmer = setup_nlp()

def clean_arabic_text(text):
    if not isinstance(text, str): return ""
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'[^\u0621-\u064A\s]', ' ', text)
    text = re.sub("[إأآا]", "ا", text)
    text = re.sub("ة", "ه", text)
    text = re.sub("ى", "ي", text)
    words = text.split()
    return " ".join([ar_stemmer.stem(w) for w in words if w not in stop_words])

# ==========================================
# LOAD MODELS + EXTRACT ACCURACY
# ==========================================
@st.cache_resource
def load_models():
    loaded = {}
    base_dir = os.path.dirname(os.path.dirname(__file__))
    model_dir = os.path.join(base_dir, 'model')
    if not os.path.exists(model_dir):
        model_dir = 'model'
    if os.path.exists(model_dir):
        for f in sorted(os.listdir(model_dir)):
            if f.endswith('.joblib'):
                path = os.path.join(model_dir, f)
                name = f.replace('_optimized_v1.joblib', '').replace('_', ' ').strip().title()
                loaded[name] = joblib.load(path)
    return loaded

KNOWN_ACCURACIES = {
    "Linear Svm":    81.23,
    "Naive Bayes":   74.15,
    "Random Forest": 81.89,
}

def get_accuracy(model_name, model_obj):
    if model_name in KNOWN_ACCURACIES:
        return KNOWN_ACCURACIES[model_name]
    try:
        clf = list(model_obj.named_steps.values())[-1] if hasattr(model_obj, 'named_steps') else model_obj
        if hasattr(clf, 'best_score_'):
            return round(clf.best_score_ * 100, 2)
        if hasattr(model_obj, 'metadata') and 'accuracy' in model_obj.metadata:
            return round(model_obj.metadata['accuracy'] * 100, 2)
        if hasattr(clf, 'oob_score_'):
            return round(clf.oob_score_ * 100, 2)
    except Exception:
        pass
    return None

def acc_display(acc):
    return f"{acc}%" if acc is not None else "—"

def acc_class(acc):
    if acc is None:  return "sb-acc-mid"
    if acc >= 85:    return "sb-acc-high"
    if acc >= 70:    return "sb-acc-mid"
    return "sb-acc-low"

models_dict      = load_models()
model_accuracies = {n: get_accuracy(n, o) for n, o in models_dict.items()}

# ==========================================
# SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown("""
    <div class="sb-header">
        <div class="sb-logo-row">
            <div class="sb-logo-icon">🛡️</div>
            <div>
                <div class="sb-logo-name">TruthLens</div>
            </div>
        </div>
        <span class="sb-version">v2.1 · ARABIC NLP</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sb-section-title">// Loaded Models</div>', unsafe_allow_html=True)
    if models_dict:
        items = ""
        for mname in models_dict:
            acc    = model_accuracies[mname]
            short  = mname if len(mname) <= 16 else mname[:14] + "…"
            items += f"""
            <div class="sb-model-item">
                <div class="sb-model-name" title="{mname}">{short}</div>
                <div class="sb-model-acc {acc_class(acc)}">{acc_display(acc)}</div>
            </div>"""
        st.markdown(items, unsafe_allow_html=True)
    else:
        st.markdown('<p style="color:#1e3a5a;font-size:0.8rem;">No models found in /model</p>', unsafe_allow_html=True)

    st.markdown('<div class="sb-section-title" style="margin-top:1.4rem;">// Team</div>', unsafe_allow_html=True)
    team = [
        {"name": "Israa Hamdy",     "color": "#2a7acc"},
        {"name": "Lojain Hussien",  "color": "#7b4fe4"},
        {"name": "Omnia Mahmoud",   "color": "#0f9a6f"},
        {"name": "Mohamed Reda",    "color": "#cc3939"},
        {"name": "Mahmoud Mansour", "color": "#1aabb5"},
    ]
    rows = "".join(f"""
    <div class="team-row">
        <div class="team-dot" style="background:{m['color']};"></div>
        <div class="team-name-text">{m['name']}</div>
    </div>""" for m in team)
    st.markdown(f'<div class="team-wrap">{rows}</div>', unsafe_allow_html=True)

    st.markdown("""
    <div style="margin-top:1.6rem; font-family:'Space Mono',monospace;
                font-size:0.55rem; letter-spacing:1.5px; color:#0d1e30;
                text-align:center; line-height:2.2;">
        Intelligent Systems COURSE · 2026<br>FAKE NEWS DETECTION SYSTEM
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# MAIN
# ==========================================
n_models    = len(models_dict)
best_acc    = max((v for v in model_accuracies.values() if v is not None), default=None)
best_acc_str = f"{best_acc}%" if best_acc else "—"

st.markdown(f"""
<div class="hero">
    <div class="hero-scan-line"></div>
    <div class="hero-grid"></div>
    <div class="hero-corner tl"></div><div class="hero-corner tr"></div>
    <div class="hero-corner bl"></div><div class="hero-corner br"></div>
    <div class="hero-eyebrow">AI · ACTIVE SYSTEM</div>
    <div class="hero-h1">Arabic <em>Fake News</em><br>Detector</div>
    <div class="hero-sub">Powered by NLP · Multi-model classification · Arabic language</div>
    <div class="hero-stats">
        <div><div class="hs-num">{n_models}</div><div class="hs-lbl">MODELS LOADED</div></div>
        <div><div class="hs-num">{best_acc_str}</div><div class="hs-lbl">BEST ACCURACY</div></div>
        <div><div class="hs-num">NLP</div><div class="hs-lbl">ARABIC PIPELINE</div></div>
        <div><div class="hs-num">ML</div><div class="hs-lbl">CLASSIFICATION</div></div>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="sec-label">Arabic News Input</div>', unsafe_allow_html=True)
user_input = st.text_area(
    label="input", label_visibility="collapsed", height=155,
    placeholder="الصق أو اكتب الخبر المراد فحصه هنا…"
)

st.markdown('<div class="sec-label" style="margin-top:1.1rem;">Analysis Settings</div>', unsafe_allow_html=True)

if models_dict:
    model_options = ["🔀  Hybrid — Run All Models"] + list(models_dict.keys())
    col_sel, col_btn = st.columns([2, 1])
    with col_sel:
        selected = st.selectbox("model", model_options)
    with col_btn:
        st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
        run_btn = st.button("⚡ Analyze", use_container_width=True)
else:
    st.error("⚠️  No models found. Place .joblib files in the /model directory.")
    selected = None
    run_btn = st.button("⚡ Analyze", use_container_width=True, disabled=True)

# ==========================================
# ANALYSIS LOGIC
# ==========================================
if run_btn:
    if not user_input.strip():
        st.warning("⚠️  Please enter an Arabic news text to analyze.")
    elif not models_dict:
        st.error("No models available.")
    else:
        bar = st.progress(0, text="⚙️  Processing Arabic text…")
        cleaned = clean_arabic_text(user_input)
        for i in range(100):
            time.sleep(0.007)
            bar.progress(i + 1, text="⚙️  Running classification…" if i > 40 else "⚙️  Processing Arabic text…")
        bar.empty()

        is_hybrid = selected and selected.startswith("🔀")

        # ---- HYBRID ----
        if is_hybrid:
            results = {mn: mo.predict([cleaned])[0] for mn, mo in models_dict.items()}
            credible_n = sum(1 for v in results.values() if v == 'credible')
            fake_n     = len(results) - credible_n

            if credible_n > fake_n:
                con_text  = f"✅  Consensus: Credible — {credible_n}/{len(results)} models agree"
                con_class = "con-c"
            elif fake_n > credible_n:
                con_text  = f"🚨  Consensus: Fake / Misinformation — {fake_n}/{len(results)} models agree"
                con_class = "con-f"
            else:
                con_text  = "⚖️  Split verdict — manual verification recommended"
                con_class = "con-s"

            rows_html = ""
            for mn, verdict in results.items():
                acc        = model_accuracies.get(mn)
                pill_cls   = "pill-c" if verdict == "credible" else "pill-f"
                pill_txt   = "✅ Credible" if verdict == "credible" else "🚨 Fake"
                acc_txt    = acc_display(acc)
                rows_html += (
                    '<div class="model-row">'
                    '<div class="model-row-left">'
                    f'<div class="model-row-name">{mn}</div>'
                    f'<div class="model-row-acc">Model accuracy: {acc_txt}</div>'
                    '</div>'
                    '<div class="model-row-right">'
                    f'<div class="verdict-pill {pill_cls}">{pill_txt}</div>'
                    '</div>'
                    '</div>'
                )

            st.markdown(f"""
            <div class="hybrid-card">
                <div class="hybrid-header">// Hybrid Analysis — All Models</div>
                {rows_html}
                <div class="consensus {con_class}">{con_text}</div>
            </div>
            """, unsafe_allow_html=True)
            if credible_n > fake_n:
                st.balloons()

        # ---- SINGLE ----
        else:
            prediction = models_dict[selected].predict([cleaned])[0]
            acc        = model_accuracies.get(selected)
            acc_str    = acc_display(acc)

            if prediction == 'credible':
                st.markdown(f"""
                <div class="res-card credible">
                    <div class="res-top">
                        <div>
                            <div class="res-verdict">✅  Credible News</div>
                            <div class="res-model-tag">MODEL · {selected.upper()} &nbsp;|&nbsp; PREDICTION: CREDIBLE</div>
                        </div>
                        <div class="res-acc-badge">ACC {acc_str}</div>
                    </div>
                    <div class="res-desc">
                        وفقاً لتحليل نموذج <strong>{selected}</strong>، تحمل صياغة هذا الخبر سمات المصادر الموثوقة —
                        مصطلحات رسمية، وبنية لغوية منطقية، وغياب أساليب الإثارة والتضليل.
                    </div>
                </div>
                """, unsafe_allow_html=True)
                st.balloons()
            else:
                st.markdown(f"""
                <div class="res-card fake">
                    <div class="res-top">
                        <div>
                            <div class="res-verdict">🚨  Fake / Misinformation</div>
                            <div class="res-model-tag">MODEL · {selected.upper()} &nbsp;|&nbsp; PREDICTION: FAKE</div>
                        </div>
                        <div class="res-acc-badge">ACC {acc_str}</div>
                    </div>
                    <div class="res-desc">
                        وفقاً لتحليل نموذج <strong>{selected}</strong>، رصد النظام مؤشرات تضليل في هذا النص —
                        كأساليب المبالغة، والصياغة غير الرسمية، أو عدم التطابق مع الأنماط اللغوية للمصادر الموثوقة.
                    </div>
                </div>
                """, unsafe_allow_html=True)