import random
import os
import pickle
import re
import html
import textwrap
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import hstack, csr_matrix


# ==========================================
# ☕ DSA CAFE - APPLICATION SETTINGS
# ==========================================

st.set_page_config(
    page_title="DSA Café | Learn with a Little Coffee",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded"
)

SAVE_PATH = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SAVE_PATH, "clean_notebook_artifacts")
MODULES_PATH = os.path.join(
    MODEL_PATH, "streamlit_learning_modules.pkl"
)


# ==========================================
# 🎨 COZY CAFE DESIGN
# ==========================================

CAFE_CSS = """
<style>
:root {
    --cream: #F7F5EF;
    --paper: #FFFFFF;
    --latte: #EAE4D9;
    --mocha: #604936;
    --coffee: #342B25;
    --muted: #786F64;
    --sage: #DCE7DC;
    --sage-dark: #49664F;
    --terracotta: #B8795B;
    --line: #DDD5C9;
}

.stApp {
    background: var(--cream);
    color: var(--coffee);
    font-family: 'Segoe UI', sans-serif;
}

[data-testid="stHeader"] {
    background: rgba(247,245,239,.92);
}

.block-container {
    max-width: 1200px;
    padding-top: 1.8rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    color: var(--mocha) !important;
    font-family: Georgia, serif !important;
}

p, label, .stMarkdown {
    color: var(--coffee);
}

[data-testid="stSidebar"] {
    background: #EEE9DF;
    border-right: 1px solid var(--line);
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: var(--mocha) !important;
}

.stButton > button {
    background: #E4E0D5 !important;
    color: #40372E !important;
    border: 1px solid #CFC5B6 !important;
    border-radius: 11px !important;
    min-height: 2.7rem;
    font-weight: 650 !important;
    transition: all .2s ease;
}

.stButton > button:hover {
    background: #D8E2D6 !important;
    border-color: #9EAF9C !important;
    transform: translateY(-1px);
}

.stTextArea textarea,
.stTextInput input {
    background: #FFFFFF !important;
    color: var(--coffee) !important;
    border: 1px solid #CFC5B6 !important;
    border-radius: 11px !important;
}

[data-baseweb="select"] > div {
    background: var(--paper) !important;
    border-color: #CFC5B6 !important;
    border-radius: 10px !important;
}

[data-testid="stMetric"] {
    background: var(--paper);
    border: 1px solid var(--line);
    padding: 15px;
    border-radius: 13px;
}

[data-testid="stMetricLabel"] {
    color: var(--muted) !important;
}

[data-testid="stMetricValue"] {
    color: var(--mocha) !important;
}

[data-testid="stProgressBar"] > div > div {
    background: var(--sage-dark) !important;
}

hr {
    border-color: var(--line) !important;
}

.cafe-hero {
    background: linear-gradient(
        120deg, #E8E3D8, #F7F5EF 65%, #DDE6DC
    );
    border: 1px solid var(--line);
    border-radius: 20px;
    padding: 34px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
    box-shadow: 0 8px 24px #342B250D;
    animation: fadeUp .55s ease both;
}

.cafe-hero h1 {
    font-size: clamp(2.3rem, 5vw, 3.2rem);
    margin: 8px 0;
    color: #493729 !important;
}

.cafe-hero p {
    font-size: 1rem;
    max-width: 650px;
    color: #65584B;
}

.cafe-hero .cup {
    font-size: 68px;
    position: absolute;
    right: 38px;
    bottom: 15px;
    animation: floatCup 3.5s ease-in-out infinite;
}

.menu-card {
    background: var(--paper);
    border: 1px solid var(--line);
    border-radius: 15px;
    padding: 20px;
    min-height: 120px;
    box-shadow: 0 4px 14px #342B2508;
    transition: transform .2s ease;
}

.menu-card:hover {
    transform: translateY(-3px);
}

.menu-card h3 {
    margin: 0 0 8px;
    font-size: 1.2rem;
}

.menu-card p {
    margin: 0;
    color: var(--muted);
}

.receipt {
    background: #FFFEFA;
    color: var(--coffee);
    border: 1px dashed #BDAF9C;
    border-radius: 10px;
    padding: 26px;
    max-width: 760px;
    margin: 18px auto;
    box-shadow: 0 10px 25px #342B2510;
    animation: fadeUp .5s ease both;
}

.receipt-title {
    text-align: center;
    font-family: Georgia, serif;
    font-size: 27px;
    font-weight: 700;
    color: var(--mocha);
}

.receipt-small {
    text-align: center;
    font-size: 12px;
    color: var(--muted);
}

.receipt-line {
    border-top: 1px dashed #C9BDAE;
    margin: 16px 0;
}

.receipt-row {
    display: flex;
    justify-content: space-between;
    gap: 16px;
    margin: 10px 0;
}

.receipt-section {
    font-weight: 700;
    color: var(--mocha);
    margin: 16px 0 8px;
}

.receipt-chip {
    display: inline-block;
    padding: 6px 10px;
    margin: 4px;
    border-radius: 7px;
    background: var(--sage);
    color: #405A43;
    font-size: 13px;
}

.receipt-chip.missing {
    background: #F1E4DC;
    color: #80513D;
}

.receipt-status {
    text-align: center;
    font-weight: 800;
    color: var(--mocha);
}

.bean {
    display: inline-block;
    animation: beanFloat 2.6s ease-in-out infinite;
}

.steam {
    display: inline-block;
    animation: steam 2s ease-in-out infinite;
}

@keyframes floatCup {
    0%, 100% { transform: translateY(0) rotate(-3deg); }
    50% { transform: translateY(-7px) rotate(3deg); }
}

@keyframes beanFloat {
    0%, 100% { transform: translateY(0); }
    50% { transform: translateY(-4px); }
}

@keyframes steam {
    0%, 100% { transform: translateY(3px); opacity: .4; }
    50% { transform: translateY(-6px); opacity: 1; }
}

@keyframes fadeUp {
    from { opacity: 0; transform: translateY(9px); }
    to { opacity: 1; transform: translateY(0); }
}

@media(max-width:700px) {
    .cafe-hero { padding: 24px 20px; }
    .cafe-hero .cup { opacity: .25; right: 12px; }
    .receipt { padding: 18px; }
}

/* Readable status boxes */

[data-testid="stAlert"],
.stAlert,
div[role="alert"],
[data-baseweb="notification"],
[data-testid="stNotification"] {
    background: #FFF8E9 !important;
    background-color: #FFF8E9 !important;
    color: #342B25 !important;
    border: 1px solid #D8C7AE !important;
    border-radius: 12px !important;
    box-shadow: none !important;
}

[data-testid="stAlert"] *,
.stAlert *,
div[role="alert"] *,
[data-baseweb="notification"] *,
[data-testid="stNotification"] * {
    color: #342B25 !important;
    opacity: 1 !important;
}

[data-testid="stAlert"] svg,
.stAlert svg {
    fill: #604936 !important;
    color: #604936 !important;
}

/* Readable code boxes */

[data-testid="stCode"],
[data-testid="stCode"] pre,
[data-testid="stCode"] code {
    background: #FFFDF7 !important;
    color: #342B25 !important;
    border-radius: 10px !important;
}

/* Readable inputs */

.stTextArea textarea,
.stTextInput input {
    background: #FFFDF7 !important;
    color: #493629 !important;
    border: 1.5px solid #C9AD91 !important;
    border-radius: 12px !important;
    caret-color: #493629 !important;
}

.stTextArea textarea::placeholder,
.stTextInput input::placeholder {
    color: #9B806B !important;
    opacity: 1 !important;
}

/* Dropdowns */

div[data-baseweb="select"] > div {
    background-color: #FFFDF7 !important;
    border: 1.5px solid #C9AD91 !important;
    border-radius: 10px !important;
}

div[data-baseweb="select"] * {
    color: #493629 !important;
}

/* Labels */

.stTextArea label,
.stTextInput label,
.stSelectbox label {
    color: #604832 !important;
}

/* Expanders */

div[data-testid="stExpander"] {
    background-color: #FFFDF7 !important;
    border: 1px solid #D9C5AF !important;
    border-radius: 12px !important;
}

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {
    color: #342B25 !important;
}
</style>
"""

if hasattr(st, "html"):
    st.html(CAFE_CSS)
else:
    st.markdown(CAFE_CSS, unsafe_allow_html=True)


def render_cafe_html(markup):
    """Render HTML directly instead of displaying HTML tags as text."""
    markup = textwrap.dedent(markup).strip()

    if hasattr(st, "html"):
        st.html(markup)
    else:
        st.markdown(markup, unsafe_allow_html=True)


# ==========================================
# 📦 SHARED DATA LOADER
# ==========================================

@st.cache_resource
def load_learning_data():
    with open(MODULES_PATH, "rb") as file:
        return pickle.load(file)


# ==========================================
# 🤖 LOAD SAVED AI COMPONENTS
# ==========================================

@st.cache_resource
def load_cafe_models():

    questions = pd.read_csv(
        os.path.join(SAVE_PATH, "question_bank.csv"),
        keep_default_na=False
    )

    classifier = joblib.load(
        os.path.join(MODEL_PATH, "combined_semantic_svm.pkl")
    )

    semantic_model = SentenceTransformer(
        os.path.join(MODEL_PATH, "semantic_model"),
        device="cpu"
    )

    rubrics = joblib.load(
        os.path.join(MODEL_PATH, "question_rubrics.pkl")
    )

    aliases = joblib.load(
        os.path.join(MODEL_PATH, "concept_aliases.pkl")
    )

    optional = joblib.load(
        os.path.join(MODEL_PATH, "optional_concepts.pkl")
    )

    return (
        questions,
        classifier,
        semantic_model,
        rubrics,
        aliases,
        optional
    )


try:
    (
        questions_df,
        classifier,
        semantic_model,
        question_rubrics,
        concept_aliases,
        optional_concepts
    ) = load_cafe_models()

except Exception as error:

    st.error("☕ The café is having trouble opening its kitchen!")
    st.caption(str(error))

    st.info(
        "Check that question_bank.csv and the "
        "clean_notebook_artifacts folder are present "
        "in your app folder."
    )

    st.stop()


# ==========================================
# 🧠 TEXT AND CONCEPT FUNCTIONS
# ==========================================

def normalize_text(text):

    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def concept_is_present(answer, aliases):

    answer = normalize_text(answer)

    negations = [
        "not",
        "cannot",
        "can not",
        "cant",
        "never",
        "without",
        "no"
    ]

    for alias in aliases:

        alias = normalize_text(alias)

        if not alias:
            continue

        pattern = r"\b" + re.escape(alias) + r"\b"
        matches = list(re.finditer(pattern, answer))

        for match in matches:

            preceding_words = answer[:match.start()].split()
            context = preceding_words[-6:]

            is_negated = any(
                word in context for word in negations
            )

            if not is_negated:
                return True

    return False


def calculate_smart_coverage(answer, question_id):

    rubric = question_rubrics[question_id]

    expected = rubric["expected_concepts"]
    optional = optional_concepts.get(question_id, [])

    required = [
        concept for concept in expected
        if concept not in optional
    ]

    matched = []
    missing = []
    optional_matched = []

    for concept in required:

        aliases = concept_aliases.get(concept, [concept])

        if concept_is_present(answer, aliases):
            matched.append(concept)
        else:
            missing.append(concept)

    for concept in optional:

        aliases = concept_aliases.get(concept, [concept])

        if concept_is_present(answer, aliases):
            optional_matched.append(concept)

    coverage = (
        len(matched) / len(required)
        if required else 1.0
    )

    return {
        "matched": matched,
        "missing": missing,
        "optional_matched": optional_matched,
        "coverage": round(coverage, 2)
    }


# ==========================================
# ☕ AI BARISTA EVALUATION
# ==========================================

def evaluate_answer(question_id, student_answer):

    if not student_answer.strip():
        raise ValueError("Please write your answer first!")

    rubric = question_rubrics[question_id]

    question = rubric["question"]
    reference = rubric["reference_answer"]

    embeddings = semantic_model.encode(
        [student_answer, reference, question]
    )

    answer_emb = embeddings[0]
    reference_emb = embeddings[1]
    question_emb = embeddings[2]

    similarity = cosine_similarity(
        [answer_emb],
        [reference_emb]
    )[0][0]

    coverage_result = calculate_smart_coverage(
        student_answer,
        question_id
    )

    coverage = coverage_result["coverage"]

    semantic_features = np.concatenate([
        answer_emb,
        reference_emb,
        question_emb,
        np.abs(answer_emb - reference_emb),
        answer_emb * reference_emb,
        [similarity]
    ]).reshape(1, -1)

    final_features = hstack([
        csr_matrix(semantic_features),
        csr_matrix([[coverage]])
    ]).tocsr()

    prediction = classifier.predict(final_features)[0]

    return {
        "question_id": question_id,
        "question": question,
        "answer": student_answer,
        "prediction": prediction,
        "similarity": float(similarity),
        "coverage": coverage,
        "matched": coverage_result["matched"],
        "missing": coverage_result["missing"],
        "optional_matched": coverage_result["optional_matched"],
        "reference": reference
    }


# ==========================================
# 🧾 RECEIPT GENERATOR
# ==========================================

def show_receipt(result):

    prediction = result["prediction"]

    if prediction == "Correct":
        emoji = "🌟"
        message = "Beautifully brewed! You understood this concept."
        status = "ORDER COMPLETE"

    elif prediction == "Partial":
        emoji = "☕"
        message = "A lovely start! A few ingredients are still missing."
        status = "A LITTLE MORE BREWING"

    else:
        emoji = "🌱"
        message = "Every expert starts somewhere. Let's try another sip!"
        status = "LET'S PRACTISE AGAIN"

    matched_html = "".join(
        f'<span class="receipt-chip">✓ {html.escape(str(item))}</span>'
        for item in result["matched"]
    ) or '<span style="color:#806B5A;">Not identified yet</span>'

    missing_html = "".join(
        f'<span class="receipt-chip missing">○ {html.escape(str(item))}</span>'
        for item in result["missing"]
    ) or '<span style="color:#52704C;">Nothing missing — lovely work!</span>'

    safe_question = html.escape(str(result["question"]))
    safe_reference = html.escape(str(result["reference"]))

    coverage_pct = result["coverage"] * 100
    similarity_pct = result["similarity"] * 100

    receipt_html = f"""
    <div class="receipt">

      <div class="receipt-title">☕ DSA CAFÉ</div>
      <div class="receipt-small">YOUR PERSONAL LEARNING RECEIPT</div>
      <div class="receipt-small">
        Freshly brewed feedback · Made with care ♡
      </div>

      <div class="receipt-line"></div>

      <div class="receipt-row">
        <span>Order number</span>
        <strong>{html.escape(str(result["question_id"]))}</strong>
      </div>

      <div style="margin:14px 0;color:#604833;line-height:1.65;">
        <strong>Today's question</strong><br>
        {safe_question}
      </div>

      <div class="receipt-line"></div>

      <div style="text-align:center;font-size:34px;">{emoji}</div>

      <div class="receipt-status" style="font-size:22px;">
        {html.escape(str(prediction)).upper()}
      </div>

      <div style="text-align:center;color:#806B5A;line-height:1.6;margin-top:5px;">
        {html.escape(message)}
      </div>

      <div class="receipt-line"></div>

      <div class="receipt-row">
        <span>Concept coverage</span>
        <strong>{coverage_pct:.0f}%</strong>
      </div>

      <div style="height:9px;background:#EFE5D9;border-radius:99px;overflow:hidden;">
        <div style="height:9px;width:{coverage_pct:.0f}%;background:#A98A70;border-radius:99px;"></div>
      </div>

      <div class="receipt-row">
        <span>Semantic similarity</span>
        <strong>{similarity_pct:.1f}%</strong>
      </div>

      <div class="receipt-line"></div>

      <div class="receipt-section">🌼 WHAT YOU UNDERSTOOD</div>
      <div>{matched_html}</div>

      <div class="receipt-section">📌 WHAT TO WORK ON</div>
      <div>{missing_html}</div>

      <div class="receipt-line"></div>

      <div class="receipt-section">📖 BARISTA'S REFERENCE</div>
      <div style="line-height:1.75;color:#604833;">
        {safe_reference}
      </div>

      <div class="receipt-line"></div>

      <div class="receipt-status">{status}</div>

      <div class="receipt-small" style="margin-top:12px;">
        Thank you for learning with us ♡<br>
        One concept at a time. One cup at a time.
      </div>

    </div>
    """

    if hasattr(st, "html"):
        st.html(receipt_html)
    else:
        st.markdown(receipt_html, unsafe_allow_html=True)


# ==========================================
# 🌷 SESSION PROGRESS
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

if "beans" not in st.session_state:
    st.session_state.beans = 0

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "coding_attempts" not in st.session_state:
    st.session_state.coding_attempts = 0

if "coding_passes" not in st.session_state:
    st.session_state.coding_passes = 0

if "coding_result" not in st.session_state:
    st.session_state.coding_result = None


# ==========================================
# ☕ DSA CAFÉ - NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown("# ☕ DSA Café")
    st.caption("A little learning, a little coffee")

    st.markdown("---")
    st.markdown("## 📜 Café Menu")

    page = st.radio(
        "Choose your table",
        [
            "Café Home",
            "Coding Table",
            "AI Barista",
            "Progress Dashboard",
            "Tree & Graph Practice",
            "DSA Question Library"
        ],
        key="cafe_navigation"
    )

    st.markdown("---")
    st.markdown("## 🫘 Your Coffee Beans")

    st.markdown(
        f"<h2 style='color:#795638;'>"
        f"<span class='bean'>🫘</span> {st.session_state.beans}"
        f"</h2>",
        unsafe_allow_html=True
    )

    st.caption("Earn beans as you practise!")

    st.markdown("---")

    if st.button("🧹 Start a fresh café session"):

        st.session_state.history = []
        st.session_state.beans = 0
        st.session_state.last_result = None

        st.session_state.coding_attempts = 0
        st.session_state.coding_passes = 0
        st.session_state.coding_result = None

        for key in list(st.session_state.keys()):
            if key.startswith("drag_passed_"):
                st.session_state[key] = False

        st.rerun()


# ==========================================
# ✨ SHARED PROGRESS
# ==========================================

history = st.session_state.history
attempts = len(history)

correct_count = sum(
    item["prediction"] == "Correct"
    for item in history
)

accuracy = (
    correct_count / attempts * 100
    if attempts else 0
)


# ==========================================
# 🏡 PAGE 1 - CAFÉ HOME
# ==========================================

if page == "Café Home":

    render_cafe_html("""
    <div class="cafe-hero">
        <div style="font-size:14px; letter-spacing:2px;
                    color:#89684D; font-weight:700;">
            WELCOME TO YOUR LEARNING CORNER
        </div>
        <h1>DSA Café <span class="steam">☁️</span></h1>
        <p>
            Learn by coding, experiment with data structures,
            and let your AI Barista help you understand concepts.
        </p>
        <div class="cup">☕</div>
    </div>
    """)

    st.markdown("### ✨ Today's café specials")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="menu-card">
            <h3>💻 Coding Table</h3>
            <p>Practise C programming and solve DSA challenges.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="menu-card">
            <h3>🧑‍🍳 AI Barista</h3>
            <p>Explain concepts and receive intelligent feedback.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="menu-card">
            <h3>🌱 Your Progress</h3>
            <p>Track your attempts, accuracy and coffee beans.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### 🪴 Your café journey")

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("Explanations tried", attempts)
    m2.metric("Correct brews", correct_count)
    m3.metric("Accuracy", f"{accuracy:.0f}%")
    m4.metric("Coffee beans", st.session_state.beans)

    if attempts:
        st.progress(accuracy / 100)
    else:
        st.info("Your learning journey starts with your first cup!")

    st.markdown("---")
    st.markdown("### ☕ Ready to get started?")
    st.write(
        "Choose **Coding Table** or **AI Barista** from the sidebar."
    )


# ==========================================
# 💻 PAGE 2 - CODING TABLE
# ==========================================

elif page == "Coding Table":

    render_cafe_html("""
    <div class="cafe-hero">
        <div style="font-size:14px;letter-spacing:2px;color:#89684D;font-weight:700;">
            YOUR PROGRAMMING WORKSPACE
        </div>
        <h1>The Coding Table 💻</h1>
        <p>Seven beginner C challenges across the six DSA topics.</p>
        <div class="cup">☕</div>
    </div>
    """)

    challenges = {
        "C01 · Array Sum": {
            "topic": "Arrays",
            "task": "Store five integers in an array and calculate their sum using a loop.",
            "example": "Array: 4, 7, 2, 9, 3 | Expected sum: 25",
            "hint": "Initialize sum to zero, then add each array element.",
            "patterns": [
                r"\bint\s+\w+\s*\[",
                r"\bfor\s*\(",
                r"\bsum\b",
                r"\bprintf\s*\(",
                r"\+=|sum\s*=\s*sum\s*\+"
            ]
        },

        "C02 · Find Largest Element": {
            "topic": "Arrays",
            "task": "Find the largest value in an integer array using a loop.",
            "example": "Array: 12, 5, 28, 9, 17 | Expected largest: 28",
            "hint": "Start with the first element as the current largest and compare each value.",
            "patterns": [
                r"\bint\s+\w+\s*\[",
                r"\bfor\s*\(",
                r"\bif\s*\(",
                r"largest|max",
                r"\bprintf\s*\("
            ]
        },

        "C03 · Create a Linked List": {
            "topic": "Linked Lists",
            "task": "Define a node structure and connect nodes using next pointers.",
            "example": "Create a list containing 10 -> 20 -> 30.",
            "hint": "A node stores data and a pointer to the next node.",
            "patterns": [
                r"\bstruct\b",
                r"\bdata\b",
                r"\bnext\b",
                r"\bmalloc\b|&",
                r"\bprintf\s*\("
            ]
        },

        "C04 · Stack Operations": {
            "topic": "Stacks",
            "task": "Implement push and pop operations using an array-based stack.",
            "example": "Push 10, 20, 30; then pop once. The removed value is 30.",
            "hint": "Use top to track the last inserted element. Check overflow and underflow.",
            "patterns": [
                r"\bstack\b|\btop\b",
                r"\bpush\b",
                r"\bpop\b",
                r"\bif\s*\(",
                r"\bprintf\s*\("
            ]
        },

        "C05 · Queue Operations": {
            "topic": "Queues",
            "task": "Implement insertion and deletion using an array-based queue.",
            "example": "Enqueue 10, 20, 30; dequeue once. The removed value is 10.",
            "hint": "Maintain front and rear. A queue follows FIFO order.",
            "patterns": [
                r"\bqueue\b",
                r"\bfront\b",
                r"\brear\b",
                r"enqueue|insert",
                r"dequeue|delete"
            ]
        },

        "C06 · Binary Tree Traversal": {
            "topic": "Trees",
            "task": "Create a binary tree and display its preorder traversal.",
            "example": "For root 1, left child 2, right child 3: preorder is 1 2 3.",
            "hint": "Preorder visits root, then left subtree, then right subtree.",
            "patterns": [
                r"\bstruct\b",
                r"\bleft\b",
                r"\bright\b",
                r"preorder|traversal",
                r"\bprintf\s*\("
            ]
        },

        "C07 · Graph Representation": {
            "topic": "Graphs",
            "task": "Represent a graph using an adjacency matrix and display its connections.",
            "example": "For an undirected edge between 0 and 1, matrix[0][1] and matrix[1][0] are 1.",
            "hint": "An adjacency matrix uses rows and columns to represent vertices.",
            "patterns": [
                r"graph|adjacency",
                r"\[\s*\w+\s*\]\s*\[\s*\w+\s*\]",
                r"\bfor\s*\(",
                r"\bint\b",
                r"\bprintf\s*\("
            ]
        }
    }

    selected_challenge = st.selectbox(
        "Choose your coding challenge",
        list(challenges.keys()),
        key="coding_challenge_selector"
    )

    challenge = challenges[selected_challenge]

    st.markdown(
        f"""
        <div class="menu-card">
            <h3>{html.escape(selected_challenge)}</h3>
            <p><b>Topic:</b> {html.escape(challenge["topic"])}</p>
            <p>{html.escape(challenge["task"])}</p>
            <p><b>Example:</b> {html.escape(challenge["example"])}</p>
            <p><b>Hint:</b> {html.escape(challenge["hint"])}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    coding_code = st.text_area(
        "Write your C solution",
        height=280,
        placeholder=(
            "#include <stdio.h>\n\n"
            "int main() {\n"
            "    // Write your solution here\n"
            "    return 0;\n"
            "}"
        ),
        key="coding_code_all_challenges"
    )

    if st.button("☕ Review my code", use_container_width=True):

        if not coding_code.strip():

            st.warning(
                "Your coding table is waiting for your solution."
            )

        else:

            st.session_state.coding_attempts += 1

            checks = {
                f"Required concept {i+1}": bool(
                    re.search(pattern, coding_code, re.IGNORECASE)
                )
                for i, pattern in enumerate(challenge["patterns"])
            }

            passed = sum(checks.values())
            total = len(checks)

            if passed == total:
                st.session_state.coding_passes += 1

            st.session_state.coding_result = {
                "challenge": selected_challenge,
                "passed": passed,
                "total": total,
                "checks": checks
            }

    if st.session_state.coding_result is not None:

        result = st.session_state.coding_result

        st.markdown("### 🧾 Your coding receipt")

        st.markdown(
            f"""
            <div class="receipt">
                <div class="receipt-title">THE CODING TABLE</div>
                <div class="receipt-small">DSA CAFÉ · CODE REVIEW</div>
                <div class="receipt-line"></div>
                <div class="receipt-row">
                    <b>Challenge</b>
                    <span>{html.escape(result["challenge"])}</span>
                </div>
                <div class="receipt-row">
                    <b>Concept checks</b>
                    <b>{result["passed"]}/{result["total"]}</b>
                </div>
                <div class="receipt-status">
                    {"☕ All listed concepts found!" if result["passed"] == result["total"] else "☕ Keep improving your solution!"}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("### 🔍 Barista's code review")

        for label, passed_check in result["checks"].items():

            if passed_check:
                st.success("✓ " + label)
            else:
                st.error("✗ " + label)

        st.info(
            "This is a concept-based static review. "
            "It does not compile or execute your C program, "
            "so passing these checks does not guarantee correctness."
        )

    st.markdown("---")

    st.caption(
        "Practice all seven challenges. Test your C programs in a compiler "
        "before treating them as completed."
    )


# ==========================================
# 🧑‍🍳 PAGE 3 - AI BARISTA
# ==========================================

elif page == "AI Barista":

    render_cafe_html("""
    <div class="cafe-hero">
        <div style="font-size:14px; letter-spacing:2px;
                    color:#89684D; font-weight:700;">
            YOUR PERSONAL DSA MENTOR
        </div>
        <h1>Meet your AI Barista</h1>
        <p>
            Explain what you understand. Get feedback on your answer,
            discover missing concepts, and learn from mistakes.
        </p>
        <div class="cup">☕</div>
    </div>
    """)

    topics = [
        "Arrays",
        "Linked Lists",
        "Stacks",
        "Queues",
        "Trees",
        "Graphs"
    ]

    selected_topic = st.selectbox(
        "Choose your learning topic",
        topics
    )

    topic_questions = questions_df[
        questions_df["topic"] == selected_topic
    ].copy()

    question_options = topic_questions["question_id"].tolist()

    if not question_options:

        st.warning(
            "No questions were found for this topic in question_bank.csv."
        )
        st.stop()

    selected_question = st.selectbox(
        "Pick a question",
        question_options,
        format_func=lambda qid: (
            qid + " · " +
            question_rubrics[qid]["question"][:42] + "..."
            if len(question_rubrics[qid]["question"]) > 45
            else qid + " · " + question_rubrics[qid]["question"]
        )
    )

    st.markdown("---")
    st.markdown("### 🧑‍🍳 Your table is ready!")

    st.markdown(
        f"""
        <div class="menu-card">
            <div style="font-size:13px; color:#98785A;
                        font-weight:700; letter-spacing:1px;">
                TODAY'S ORDER · {html.escape(selected_question)}
            </div>
            <h3>
                {html.escape(question_rubrics[selected_question]["question"])}
            </h3>
            <p>
                Explain the concept in your own words.
                Include examples or code where useful.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    student_answer = st.text_area(
        "✍️ Write your explanation here",
        height=180,
        placeholder=(
            "Hey Barista! Let me explain this concept...\n\n"
            "Write what you understand in your own words."
        ),
        key="student_answer"
    )

    st.caption(
        "Little tip: Explain the idea, not just the definition. "
        "Examples are welcome!"
    )

    if st.button("☕ Serve my answer", use_container_width=True):

        if not student_answer.strip():

            st.warning(
                "Your Barista needs an answer to taste first!"
            )

        else:

            with st.spinner(
                "Your Barista is carefully tasting your explanation..."
            ):

                try:

                    result = evaluate_answer(
                        selected_question,
                        student_answer
                    )

                    st.session_state.last_result = result

                    st.session_state.history.append({
                        "question_id": selected_question,
                        "topic": selected_topic,
                        "prediction": result["prediction"]
                    })

                    if result["prediction"] == "Correct":
                        st.session_state.beans += 5

                    elif result["prediction"] == "Partial":
                        st.session_state.beans += 2

                    else:
                        st.session_state.beans += 1

                except Exception as error:

                    st.error(
                        "The Barista spilled a little coffee!"
                    )
                    st.exception(error)

    if st.session_state.last_result is not None:

        st.markdown("---")
        st.markdown("## 🧾 Your freshly brewed feedback")

        show_receipt(st.session_state.last_result)

        st.markdown(
            """
            <div style='text-align:center; color:#8A6B4D;'>
                Keep going. Every attempt helps you learn.
            </div>
            """,
            unsafe_allow_html=True
        )


# ==========================================
# 📊 PAGE 4 - PROGRESS DASHBOARD
# ==========================================

elif page == "Progress Dashboard":

    st.title("☕ Your Learning Progress")
    st.write("Your saved learning activity report.")

    try:

        learning_data = load_learning_data()
        progress = learning_data.get("student_progress")

        if progress is not None and not progress.empty:

            st.metric("Saved activities", len(progress))

            st.dataframe(
                progress,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "No saved progress records are available yet."
            )

    except Exception as error:

        st.error("Unable to load the saved progress report.")
        st.caption(str(error))

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    col1.metric("AI Barista attempts", attempts)
    col2.metric("Correct explanations", correct_count)
    col3.metric("Session accuracy", f"{accuracy:.1f}%")

    st.caption(
        "Saved activity results are shown as recorded. "
        "Sample coding tests are not the same as student quiz accuracy."
    )



# ==========================================
# 🌳 PAGE 5 - TREE & GRAPH PRACTICE
# ==========================================

elif page == "Tree & Graph Practice":

    from streamlit_sortables import sort_items
    from streamlit_flow import streamlit_flow
    from streamlit_flow.elements import (
        StreamlitFlowNode,
        StreamlitFlowEdge
    )
    from streamlit_flow.state import StreamlitFlowState
    from streamlit_flow.layouts import TreeLayout

    st.title("🌳 Tree & Graph Practice")

    st.write(
        "Build your understanding of trees by exploring "
        "a real parent-child tree. Drag nodes around, "
        "follow the connections, and practise traversals."
    )

    try:
        learning_data = load_learning_data()
        tree_data = learning_data["tree_traversals"]
        graph_data = learning_data["graph_traversals"]

    except Exception as error:
        st.error("Unable to load tree and graph practice data.")
        st.caption(str(error))
        st.stop()

    activities = [
        "Tree Inorder",
        "Tree Preorder",
        "Tree Postorder",
        "Graph BFS",
        "Graph DFS"
    ]

    activity = st.selectbox(
        "Choose your challenge",
        activities,
        key="drag_activity"
    )

    answers = {
        "Tree Inorder": tree_data["inorder"],
        "Tree Preorder": tree_data["preorder"],
        "Tree Postorder": tree_data["postorder"],
        "Graph BFS": graph_data["bfs"],
        "Graph DFS": graph_data["dfs"]
    }

    instructions = {
        "Tree Inorder":
            "Left subtree → Root → Right subtree.",

        "Tree Preorder":
            "Root → Left subtree → Right subtree.",

        "Tree Postorder":
            "Left subtree → Right subtree → Root.",

        "Graph BFS":
            "Visit neighbouring vertices level by level using a queue.",

        "Graph DFS":
            "Explore a path deeply before backtracking."
    }

    def get_nodes(sequence):
        if sequence is None:
            return []

        if isinstance(sequence, str):
            value = sequence.strip()

            if value.startswith("[") and value.endswith("]"):
                try:
                    import ast
                    parsed = ast.literal_eval(value)

                    if isinstance(parsed, (list, tuple)):
                        return [str(x).strip() for x in parsed]

                except (ValueError, SyntaxError):
                    pass

            return value.replace(",", " ").split()

        if isinstance(sequence, (list, tuple, np.ndarray, pd.Series)):
            return [str(x).strip() for x in sequence]

        return str(sequence).strip().replace(",", " ").split()

    correct_nodes = get_nodes(answers[activity])

    if not correct_nodes:
        st.warning("No traversal nodes were found for this activity.")
        st.stop()

    st.markdown("---")

    # --------------------------------------
    # 🌳 TREE PRACTICE - DRAGGABLE TREE
    # --------------------------------------

    if activity.startswith("Tree"):

        st.subheader("🌳 Your interactive binary tree")

        st.info(
            "Drag the nodes around the canvas. "
            "The connecting lines show their parent-child relationships."
        )

        inorder_nodes = get_nodes(tree_data["inorder"])
        preorder_nodes = get_nodes(tree_data["preorder"])

        # Reconstruct a binary tree using inorder + preorder.
        # This requires unique node values.
        if (
            len(inorder_nodes) != len(preorder_nodes)
            or len(set(inorder_nodes)) != len(inorder_nodes)
            or set(inorder_nodes) != set(preorder_nodes)
        ):
            st.error(
                "The saved inorder and preorder sequences cannot "
                "uniquely reconstruct this tree. Please check that "
                "both sequences describe the same tree and contain "
                "unique node values."
            )
            st.stop()

        preorder_index = [0]
        node_counter = [0]
        tree_nodes = []
        tree_edges = []

        def build_tree(left, right, parent_id=None):

            if left > right:
                return

            value = preorder_nodes[preorder_index[0]]
            preorder_index[0] += 1

            node_id = "node_" + str(node_counter[0])
            node_counter[0] += 1

            tree_nodes.append(
                StreamlitFlowNode(
                    id=node_id,
                    pos=(0, 0),
                    data={"content": str(value)},
                    node_type="default",
                    draggable=True,
                    selectable=True,
                    connectable=False,
                    style={
                        "backgroundColor": "#E8D5B9",
                        "color": "#493629",
                        "border": "2px solid #A98A70",
                        "borderRadius": "12px",
                        "fontWeight": "700",
                        "width": "75px",
                        "textAlign": "center"
                    }
                )
            )

            if parent_id is not None:
                tree_edges.append(
                    StreamlitFlowEdge(
                        id=f"edge_{parent_id}_{node_id}",
                        source=parent_id,
                        target=node_id,
                        edge_type="smoothstep",
                        animated=False,
                        style={
                            "stroke": "#A98A70",
                            "strokeWidth": 2
                        }
                    )
                )

            root_position = inorder_nodes.index(value)

            build_tree(left, root_position - 1, node_id)
            build_tree(root_position + 1, right, node_id)

        try:
            build_tree(0, len(inorder_nodes) - 1)

            if preorder_index[0] != len(preorder_nodes):
                raise ValueError("Invalid traversal sequences.")

        except (IndexError, ValueError, RecursionError):
            st.error(
                "The saved traversal sequences do not form a valid "
                "binary tree. Please check the learning data."
            )
            st.stop()

        flow_key = "tree_flow_" + activity

        # Initialize each tree only once.
        if flow_key not in st.session_state:
            st.session_state[flow_key] = StreamlitFlowState(
                nodes=tree_nodes,
                edges=tree_edges
            )

        # Interactive tree canvas.
        st.session_state[flow_key] = streamlit_flow(
            key=flow_key,
            state=st.session_state[flow_key],
            height=480,
            fit_view=True,
            show_controls=True,
            show_minimap=False,
            allow_new_edges=False,
            pan_on_drag=True,
            allow_zoom=True,
            layout=TreeLayout(
                direction="down",
                node_node_spacing=70
            )
        )

        st.caption(
            "Tip: Drag a node to reposition it. "
            "Use the canvas controls to zoom and move around."
        )

        st.markdown("---")
        st.subheader("☕ Test your traversal knowledge")

        st.write(instructions[activity])

        student_order = st.text_input(
            "Enter the traversal order",
            placeholder="Example: A B D E C",
            key="tree_answer_" + activity
        )

        if st.button(
            "☕ Check my traversal",
            use_container_width=True,
            key="tree_check_" + activity
        ):

            submitted_nodes = get_nodes(student_order)

            if not submitted_nodes:
                st.warning("Enter your traversal first.")

            elif submitted_nodes == correct_nodes:
                st.success("🌟 Perfect! Your traversal is correct!")
                st.balloons()

                passed_key = "drag_passed_" + activity

                if not st.session_state.get(passed_key, False):
                    st.session_state.beans += 5
                    st.session_state[passed_key] = True

            else:
                st.error("Almost there! Check the traversal order.")
                st.info("Remember: " + instructions[activity])

        passed_key = "drag_passed_" + activity

        if st.session_state.get(passed_key, False):
            st.success("☕ Challenge completed! You earned 5 coffee beans.")

        if st.button(
            "🔄 Reset tree layout",
            key="reset_tree_" + activity
        ):
            del st.session_state[flow_key]
            st.rerun()

    # --------------------------------------
    # 🕸️ GRAPH PRACTICE
    # --------------------------------------

    else:

        st.subheader("🕸️ Graph traversal challenge")

        st.write(
            "Drag the graph vertices into the correct traversal order."
        )

        state_key = "graph_nodes_" + activity

        if state_key not in st.session_state:

            shuffled = correct_nodes.copy()

            random.Random(
                activity + "_DSA_CAFE"
            ).shuffle(shuffled)

            if len(shuffled) > 1 and shuffled == correct_nodes:
                shuffled = shuffled[1:] + shuffled[:1]

            st.session_state[state_key] = shuffled

        arranged_nodes = sort_items(
            st.session_state[state_key],
            direction="horizontal",
            key="sortable_" + activity
        )

        arranged_nodes = get_nodes(arranged_nodes)

        st.caption(instructions[activity])

        if st.button(
            "☕ Check my arrangement",
            use_container_width=True,
            key="check_drag_" + activity
        ):

            if arranged_nodes == correct_nodes:

                st.success("🌟 Perfect! Correct graph traversal!")
                st.balloons()

                passed_key = "drag_passed_" + activity

                if not st.session_state.get(passed_key, False):
                    st.session_state.beans += 5
                    st.session_state[passed_key] = True

            else:
                st.error("Almost there! Some vertices are misplaced.")
                st.info(instructions[activity])

        if st.button(
            "🔄 Shuffle vertices again",
            key="reshuffle_" + activity
        ):

            shuffled = correct_nodes.copy()
            random.shuffle(shuffled)

            if len(shuffled) > 1 and shuffled == correct_nodes:
                shuffled = shuffled[1:] + shuffled[:1]

            st.session_state[state_key] = shuffled
            st.rerun()

    # --------------------------------------
    # 🌱 SHARED COMPLETION
    # --------------------------------------

    completed_count = sum(
        st.session_state.get("drag_passed_" + name, False)
        for name in activities
    )

    st.markdown("---")
    st.subheader("🌱 Your practice progress")

    st.progress(completed_count / len(activities))

    st.caption(
        f"Challenges completed: {completed_count}/{len(activities)}"
    )

    st.caption(
        "Complete all five challenges to strengthen your "
        "tree and graph traversal skills!"
    )



# ==========================================
# 📚 PAGE 6 - DSA QUESTION LIBRARY
# ==========================================

elif page == "DSA Question Library":

    st.title("📚 DSA Question Library")

    st.write(
        "Browse the 30 saved questions across six DSA topics."
    )

    try:

        learning_data = load_learning_data()
        bank = learning_data.get("question_bank")

    except Exception as error:

        st.error("Unable to load the DSA question library.")
        st.caption(str(error))
        st.stop()

    if bank is None or bank.empty:

        st.warning(
            "The saved question bank is empty."
        )

    else:

        if "topic" in bank.columns:

            topics = sorted(
                bank["topic"].dropna().unique().tolist()
            )

            topic = st.selectbox(
                "Choose a topic",
                topics,
                key="question_library_topic"
            )

            topic_bank = bank[
                bank["topic"] == topic
            ].reset_index(drop=True)

        else:

            topic_bank = bank.reset_index(drop=True)

        if topic_bank.empty:

            st.info(
                "No questions are available for this topic."
            )

        else:

            question_column = (
                "question"
                if "question" in topic_bank.columns
                else topic_bank.columns[0]
            )

            question_index = st.selectbox(
                "Choose a question",
                range(len(topic_bank)),
                format_func=lambda i: str(
                    topic_bank.iloc[i].get(
                        "question_id",
                        f"Question {i+1}"
                    )
                ),
                key="question_library_item"
            )

            selected = topic_bank.iloc[question_index]

            st.markdown("### Question")
            st.write(selected[question_column])

            if "reference_answer" in topic_bank.columns:

                with st.expander("View reference answer"):
                    st.write(selected["reference_answer"])

            if "expected_keywords" in topic_bank.columns:

                with st.expander("View expected concepts"):
                    st.write(selected["expected_keywords"])


# ==========================================
# 🌙 FOOTER
# ==========================================

render_cafe_html("""
<div style="text-align:center; padding:18px;">
    <div style="font-size:30px;">☕ 🌷 🫘</div>

    <div style="font-family:Georgia,serif;
                font-size:22px; color:#76513A;">
        Stay curious. Stay caffeinated.
    </div>

    <div style="font-size:12px; color:#98785A;">
        DSA Café · Brew knowledge, one concept at a time.
    </div>
</div>
""")
