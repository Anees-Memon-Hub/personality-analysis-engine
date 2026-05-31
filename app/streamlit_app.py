import streamlit as st
import pickle
import os
import sys
import numpy as np
import time
EMOTION_TO_MBTI = {
    "joy": "ENFP",
    "love": "ENFJ",
    "sadness": "INFP",
    "anger": "ENTJ",
    "fear": "ISFJ",
    "surprise": "ENTP"
}
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from data_preprocessing import clean_text

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

@st.cache_resource
def load_models():
    with open(os.path.join(BASE_DIR, "models", "model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(BASE_DIR, "models", "vectorizer.pkl"), "rb") as f:
        vectorizer = pickle.load(f)
    with open(os.path.join(BASE_DIR, "models", "label_encoder.pkl"), "rb") as f:
        le = pickle.load(f)
    return model, vectorizer, le

model, vectorizer, le = load_models()

st.set_page_config(page_title="Persona AI", page_icon="✦", layout="wide")

TRAIT_MAP = {
    0: {
        "I": ("Energy",     "Introverted", "Draws energy from solitude and reflection"),
        "E": ("Energy",     "Extroverted", "Draws energy from people and social interaction"),
    },
    1: {
        "N": ("Perception", "Intuitive",   "Gravitates toward patterns, ideas, and possibilities"),
        "S": ("Perception", "Sensing",     "Grounded in concrete facts and present realities"),
    },
    2: {
        "T": ("Judgement",  "Thinking",    "Decisions driven by logic and objective analysis"),
        "F": ("Judgement",  "Feeling",     "Decisions shaped by values and emotional impact"),
    },
    3: {
        "J": ("Lifestyle",  "Judging",     "Thrives with structure, planning, and clear closure"),
        "P": ("Lifestyle",  "Perceiving",  "Thrives with flexibility and open-ended options"),
    },
}

def ch(s, i):
    return s[i] if len(s) > i else "?"

def analyse(text):
    cleaned = clean_text(text)
    vec     = vectorizer.transform([cleaned])

    probs   = model.predict_proba(vec)[0]
    classes = le.inverse_transform(np.arange(len(probs)))

    top_idx = np.argsort(probs)[-3:][::-1]

    emotion = classes[top_idx[0]].lower()

    # 🔥 convert emotion → MBTI-style output
    personality = EMOTION_TO_MBTI.get(emotion, "INTJ")

    return {
        "input": text,
        "personality": personality,   # UI stays SAME
        "confidence": probs[top_idx[0]] * 100,
        "probs": probs,
        "classes": classes,
    }

# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@300;400;500&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"], .stApp {
    font-family: 'Space Grotesk', sans-serif;
    background: #020008 !important;
    color: #e2d9f3;
}

/* Ambient glow background */
.stApp::before {
    content: '';
    position: fixed; inset: 0;
    background:
        radial-gradient(ellipse 80% 60% at 10% 10%, rgba(120,40,200,0.25) 0%, transparent 60%),
        radial-gradient(ellipse 60% 50% at 90% 80%, rgba(20,180,220,0.18) 0%, transparent 55%),
        radial-gradient(ellipse 50% 40% at 50% 50%, rgba(80,0,160,0.12) 0%, transparent 70%);
    pointer-events: none; z-index: 0;
}
/* Dot grid */
.stApp::after {
    content: '';
    position: fixed; inset: 0;
    background-image: radial-gradient(circle, rgba(180,140,255,0.06) 1px, transparent 1px);
    background-size: 36px 36px;
    pointer-events: none; z-index: 0;
}

.block-container {
    position: relative; z-index: 1;
    padding: 3rem 4rem !important;
    max-width: 900px !important;
}

/* ── HEADER ── */
.header { text-align: center; margin-bottom: 3rem; }
.header-tag {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem; color: #a78bfa;
    letter-spacing: 3px; text-transform: uppercase;
    border: 1px solid rgba(167,139,250,0.3);
    border-radius: 100px; padding: 5px 18px;
    margin-bottom: 1.2rem;
    background: rgba(167,139,250,0.06);
}
.header-title {
    font-size: 4rem; font-weight: 700;
    letter-spacing: -2px; line-height: 1;
    background: linear-gradient(135deg, #ffffff 0%, #c4b5fd 50%, #67e8f9 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0.75rem;
}
.header-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem; color: rgba(167,139,250,0.5);
}

/* ── CHAT TURN ── */
.turn { margin-bottom: 2.5rem; }
.bubble-row { display: flex; justify-content: flex-end; margin-bottom: 1rem; }
.bubble {
    background: linear-gradient(135deg, rgba(124,58,237,0.5), rgba(79,70,229,0.4));
    border: 1px solid rgba(167,139,250,0.25);
    border-radius: 20px 20px 4px 20px;
    padding: 11px 18px; font-size: 0.95rem; color: #ddd6fe;
    max-width: 70%; word-break: break-word;
    box-shadow: 0 4px 20px rgba(0,0,0,0.25);
}

/* ── RESULT CARD ── */
.glass {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 24px;
    backdrop-filter: blur(24px); -webkit-backdrop-filter: blur(24px);
    box-shadow: 0 0 0 1px rgba(167,139,250,0.07) inset, 0 24px 48px rgba(0,0,0,0.4);
    padding: 1.75rem 2rem;
}
.ai-row { display:flex; align-items:center; gap:10px; margin-bottom:1.25rem; }
.ai-dot {
    width:28px; height:28px; border-radius:50%;
    background: linear-gradient(135deg, #7c3aed, #67e8f9);
    display:flex; align-items:center; justify-content:center;
    font-size:0.75rem; font-weight:700; color:#fff; flex-shrink:0;
    box-shadow: 0 0 12px rgba(124,58,237,0.5);
}
.ai-name { font-family:'JetBrains Mono',monospace; font-size:0.7rem; color:rgba(167,139,250,0.5); letter-spacing:2px; text-transform:uppercase; }
.type-letters { display:flex; gap:8px; margin-bottom:0.65rem; }
.type-letter {
    width:52px; height:62px;
    background:rgba(139,92,246,0.14); border:1px solid rgba(139,92,246,0.35);
    border-radius:12px; display:flex; align-items:center; justify-content:center;
    font-size:1.7rem; font-weight:700; color:#c4b5fd;
    box-shadow:0 0 20px rgba(139,92,246,0.15), inset 0 1px 0 rgba(255,255,255,0.08);
}
.type-sub { font-family:'JetBrains Mono',monospace; font-size:0.65rem; color:rgba(167,139,250,0.4); letter-spacing:2px; text-transform:uppercase; margin-bottom:1.25rem; }
.conf-wrap { margin-bottom:1.5rem; }
.conf-header { display:flex; justify-content:space-between; margin-bottom:0.45rem; }
.conf-label { font-family:'JetBrains Mono',monospace; font-size:0.65rem; color:rgba(167,139,250,0.4); letter-spacing:1.5px; text-transform:uppercase; }
.conf-value { font-family:'JetBrains Mono',monospace; font-size:0.82rem; color:#a78bfa; font-weight:500; }
.conf-track { height:4px; background:rgba(255,255,255,0.07); border-radius:100px; overflow:hidden; }
.conf-fill  { height:4px; border-radius:100px; background:linear-gradient(90deg,#7c3aed,#67e8f9); box-shadow:0 0 10px rgba(103,232,249,0.4); }
.glass-divider { border:none; height:1px; background:linear-gradient(90deg,transparent,rgba(167,139,250,0.15),transparent); margin:1.25rem 0; }
.card-cols { display:flex; gap:1.5rem; }
.card-left { flex:1.6; }
.card-right { flex:1; }
.section-mono { font-family:'JetBrains Mono',monospace; font-size:0.62rem; color:rgba(167,139,250,0.38); letter-spacing:2px; text-transform:uppercase; margin:0 0 0.7rem; }
.traits-grid { display:grid; grid-template-columns:1fr 1fr; gap:7px; margin-bottom:1.25rem; }
.trait-chip { background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.07); border-radius:12px; padding:0.75rem 0.9rem; }
.trait-dim   { font-family:'JetBrains Mono',monospace; font-size:0.58rem; color:rgba(103,232,249,0.5); letter-spacing:1.5px; text-transform:uppercase; margin-bottom:3px; }
.trait-title { font-size:0.84rem; font-weight:600; color:#e2d9f3; margin-bottom:2px; }
.trait-desc  { font-size:0.74rem; color:rgba(167,139,250,0.5); line-height:1.4; }
.match-row   { display:flex; align-items:center; gap:10px; margin-bottom:8px; }
.match-label { font-weight:600; font-size:0.85rem; color:#c4b5fd; min-width:46px; }
.match-track { flex:1; height:3px; background:rgba(255,255,255,0.06); border-radius:100px; }
.match-fill  { height:3px; border-radius:100px; }
.match-pct   { font-family:'JetBrains Mono',monospace; font-size:0.7rem; color:rgba(167,139,250,0.4); min-width:40px; text-align:right; }
.dim-card    { background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.07); border-radius:14px; padding:0.85rem 1rem; margin-bottom:8px; }
.dim-label   { font-family:'JetBrains Mono',monospace; font-size:0.58rem; color:rgba(103,232,249,0.4); letter-spacing:1.5px; text-transform:uppercase; margin-bottom:8px; }
.dim-bar     { display:flex; border-radius:7px; overflow:hidden; height:30px; border:1px solid rgba(255,255,255,0.05); }
.dim-side    { display:flex; align-items:center; justify-content:center; font-weight:700; font-size:0.82rem; }
.dim-active  { background:linear-gradient(135deg,rgba(124,58,237,0.65),rgba(79,70,229,0.65)); color:#fff; }
.dim-inactive{ background:rgba(255,255,255,0.02); color:rgba(167,139,250,0.22); }

/* ── CLAUDE-STYLE CHATBOX ── */
.input-bar-wrap {
    position: sticky; bottom: 0; z-index: 100;
    padding: 1.5rem 0 1rem;
    background: linear-gradient(to top, #020008 65%, transparent);
}

/* Hide all streamlit labels in the input zone */
.input-bar-wrap label { display: none !important; }

/* The unified rounded box that wraps textarea + footer row */
.stTextArea > div {
    background: rgba(28, 18, 48, 0.85) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 20px !important;
    backdrop-filter: blur(20px) !important;
    -webkit-backdrop-filter: blur(20px) !important;
    padding: 0 !important;
    box-shadow: 0 0 0 1px rgba(167,139,250,0.06) inset, 0 16px 40px rgba(0,0,0,0.4) !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
}
.stTextArea > div:focus-within {
    border-color: rgba(167,139,250,0.4) !important;
    box-shadow: 0 0 0 3px rgba(139,92,246,0.1), 0 0 0 1px rgba(167,139,250,0.1) inset, 0 16px 40px rgba(0,0,0,0.4) !important;
}
.stTextArea > div > div > textarea {
    background: transparent !important;
    border: none !important;
    border-radius: 20px 20px 0 0 !important;
    color: #e2d9f3 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 1rem !important;
    line-height: 1.65 !important;
    padding: 1rem 1.25rem 0.5rem !important;
    resize: none !important;
    caret-color: #a78bfa !important;
    box-shadow: none !important;
    outline: none !important;
}
.stTextArea > div > div > textarea::placeholder {
    color: rgba(167,139,250,0.3) !important;
}
.stTextArea > div > div > textarea:focus {
    box-shadow: none !important;
    outline: none !important;
    border: none !important;
}

/* Footer row inside the box */
.chatbox-footer {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.5rem 0.75rem 0.75rem;
    border-top: 1px solid rgba(255,255,255,0.05);
}
.chatbox-footer .stButton > button {
    border-radius: 12px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
}

/* Send button — purple circle */
.send-col .stButton > button {
    background: linear-gradient(135deg, #7c3aed, #4f46e5) !important;
    color: white !important;
    border: none !important;
    width: 40px !important;
    height: 40px !important;
    min-width: 40px !important;
    border-radius: 12px !important;
    font-size: 1.1rem !important;
    padding: 0 !important;
    box-shadow: 0 4px 16px rgba(124,58,237,0.45) !important;
}
.send-col .stButton > button:hover {
    background: linear-gradient(135deg, #8b5cf6, #6366f1) !important;
    box-shadow: 0 8px 24px rgba(124,58,237,0.6) !important;
    transform: translateY(-1px) !important;
}
.send-col .stButton > button:active { transform: scale(0.95) !important; }

/* Clear button — ghost */
.clear-col .stButton > button {
    background: transparent !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    color: rgba(167,139,250,0.4) !important;
    box-shadow: none !important;
    font-size: 0.78rem !important;
    font-weight: 400 !important;
    height: 32px !important;
    padding: 0 12px !important;
    border-radius: 8px !important;
}
.clear-col .stButton > button:hover {
    background: rgba(255,255,255,0.04) !important;
    border-color: rgba(167,139,250,0.2) !important;
    color: rgba(167,139,250,0.65) !important;
    box-shadow: none !important;
    transform: none !important;
}

footer, #MainMenu, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── SESSION STATE ─────────────────────────────────────────────────────────── #
if "chat" not in st.session_state:
    st.session_state.chat = []

# ── HEADER ────────────────────────────────────────────────────────────────── #
st.markdown("""
<div class="header">
    <div class="header-tag">✦ &nbsp; neural personality engine &nbsp; ✦</div>
    <div class="header-title">Persona AI</div>
    <div class="header-sub">describe yourself &mdash; we decode the rest</div>
</div>
""", unsafe_allow_html=True)

# ── RENDER CHAT HISTORY ───────────────────────────────────────────────────── #
def render_result(r, idx):
    p    = r["personality"]
    conf = r["confidence"]

    letters_html = "".join(f'<div class="type-letter">{c}</div>' for c in p)

    traits_html = '<div class="traits-grid">'
    for i in range(4):
        c = ch(p, i)
        if c in TRAIT_MAP.get(i, {}):
            dim, title, desc = TRAIT_MAP[i][c]
            traits_html += f"""<div class="trait-chip">
                <div class="trait-dim">{dim}</div>
                <div class="trait-title">{title}</div>
                <div class="trait-desc">{desc}</div>
            </div>"""
    traits_html += "</div>"

    fills = ["linear-gradient(90deg,#7c3aed,#67e8f9)", "linear-gradient(90deg,#4f46e5,#7c3aed)", "rgba(167,139,250,0.2)"]
    top_3 = np.argsort(r["probs"])[-3:][::-1]
    matches_html = ""
    for rank, tidx in enumerate(top_3):
        lbl = r["classes"][tidx]
        pct = r["probs"][tidx] * 100
        matches_html += f"""<div class="match-row">
            <div class="match-label">{lbl}</div>
            <div class="match-track"><div class="match-fill" style="width:{pct:.1f}%;background:{fills[rank]};"></div></div>
            <div class="match-pct">{pct:.1f}%</div>
        </div>"""

    dim_pairs  = [("I","E"),("N","S"),("T","F"),("J","P")]
    dim_labels = ["Energy","Perception","Judgement","Lifestyle"]
    dims_html  = ""
    for i,(a,b) in enumerate(dim_pairs):
        c = ch(p, i); is_a = (c == a)
        wa = 72 if is_a else 28; wb = 100 - wa
        ca = "dim-active" if is_a else "dim-inactive"
        cb = "dim-active" if not is_a else "dim-inactive"
        dims_html += f"""<div class="dim-card">
            <div class="dim-label">{dim_labels[i]}</div>
            <div class="dim-bar">
                <div class="dim-side {ca}" style="width:{wa}%">{a}</div>
                <div class="dim-side {cb}" style="width:{wb}%">{b}</div>
            </div>
        </div>"""

    st.markdown(f"""
    <div class="turn">
        <div class="bubble-row"><div class="bubble">{r["input"]}</div></div>
        <div class="glass">
            <div class="ai-row">
                <div class="ai-dot">✦</div>
                <div class="ai-name">Persona AI &nbsp;·&nbsp; analysis #{idx+1}</div>
            </div>
            <div class="type-letters">{letters_html}</div>
            <div class="type-sub">Myers–Briggs Type Indicator</div>
            <div class="conf-wrap">
                <div class="conf-header">
                    <span class="conf-label">Confidence</span>
                    <span class="conf-value">{conf:.1f}%</span>
                </div>
                <div class="conf-track"><div class="conf-fill" style="width:{min(conf,100):.1f}%"></div></div>
            </div>
            <hr class="glass-divider">
            <div class="card-cols">
                <div class="card-left">
                    <div class="section-mono">Personality traits</div>
                    {traits_html}
                    <div class="section-mono">Top matches</div>
                    {matches_html}
                </div>
                <div class="card-right">
                    <div class="section-mono">Dimension breakdown</div>
                    {dims_html}
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

for i, entry in enumerate(st.session_state.chat):
    render_result(entry, i)

if not st.session_state.chat:
    st.markdown("""
    <div style="text-align:center; padding:3rem 0 2rem;">
        <div style="font-size:2.5rem; margin-bottom:1rem; opacity:0.25;">✦</div>
        <div style="font-family:'JetBrains Mono',monospace; font-size:0.78rem;
                    color:rgba(167,139,250,0.28); letter-spacing:2px; text-transform:uppercase;">
            Type something below to begin
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── CHATBOX INPUT BAR ─────────────────────────────────────────────────────── #
st.markdown('<div class="input-bar-wrap">', unsafe_allow_html=True)

user_input = st.text_area(
    label="msg",
    placeholder="Describe how you think, feel, or make decisions...",
    key="msg_input",
    label_visibility="collapsed",
    height=110,
)

# Footer row: Clear (left) + Send (right)
st.markdown('<div class="chatbox-footer">', unsafe_allow_html=True)

clear_col, spacer_col, send_col = st.columns([2, 6, 1])

with clear_col:
    st.markdown('<div class="clear-col">', unsafe_allow_html=True)
    clear = st.button("✕  Clear", key="clear_btn")
    st.markdown('</div>', unsafe_allow_html=True)

with send_col:
    st.markdown('<div class="send-col">', unsafe_allow_html=True)
    send = st.button("↑", key="send_btn")
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)   # chatbox-footer
st.markdown('</div>', unsafe_allow_html=True)   # input-bar-wrap

# ── HANDLE ACTIONS ────────────────────────────────────────────────────────── #
if send:
    raw = user_input.strip()
    if raw:
        with st.spinner("Decoding..."):
            time.sleep(0.7)
            result = analyse(raw)
        st.session_state.chat.append(result)
        st.rerun()
    else:
        st.warning("Please enter some text first.")

if clear:
    st.session_state.chat = []
    st.rerun()