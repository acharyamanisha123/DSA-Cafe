
import os
import pickle
import re
import html
import textwrap
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from datetime import datetime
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
MODULES_PATH = os.path.join(MODEL_PATH, "streamlit_learning_modules.pkl")

# This marker ensures old progress is cleared only ONCE.
PROGRESS_RESET_KEY = "_dsa_cafe_old_progress_cleared_v1"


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

/* LIGHT BARISTA REVIEW */

[data-testid="stAlert"],
[data-testid="stAlert"] > div,
[data-testid="stAlert"] > div > div,
[data-testid="stAlertContentSuccess"],
[data-testid="stAlertContentError"],
[data-testid="stAlertContentWarning"],
[data-testid="stAlertContentInfo"],
.stAlert,
div[role="alert"],
[data-baseweb="notification"],
[data-testid="stNotification"] {
    background: #FFFDF7 !important;
    background-color: #FFFDF7 !important;
    color: #493629 !important;
    border: 1px solid #D9C9B7 !important;
    border-radius: 12px !important;
    box-shadow: none !important;
}

[data-testid="stAlert"] *,
[data-testid="stAlertContentSuccess"] *,
[data-testid="stAlertContentError"] *,
[data-testid="stAlertContentWarning"] *,
[data-testid="stAlertContentInfo"] *,
.stAlert *,
div[role="alert"] *,
[data-baseweb="notification"] *,
[data-testid="stNotification"] * {
    background-color: transparent !important;
    color: #493629 !important;
    opacity: 1 !important;
}

[data-testid="stAlert"] svg {
    color: #604936 !important;
    fill: #604936 !important;
}

/* LIGHT CODE PANELS */

[data-testid="stCode"],
[data-testid="stCode"] pre,
[data-testid="stCode"] code {
    background: #F5F0E7 !important;
    color: #493629 !important;
    border-radius: 10px !important;
}

/* INPUTS */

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

div[data-baseweb="select"] > div {
    background-color: #FFFDF7 !important;
    border: 1.5px solid #C9AD91 !important;
    border-radius: 10px !important;
}

div[data-baseweb="select"] * {
    color: #493629 !important;
}

.stTextArea label,
.stTextInput label,
.stSelectbox label {
    color: #604832 !important;
}

/* LIGHT EXPANDERS */

div[data-testid="stExpander"] {
    background-color: #FFFDF7 !important;
    border: 1px solid #D9C5AF !important;
    border-radius: 12px !important;
}

div[data-testid="stExpander"] details,
div[data-testid="stExpander"] summary {
    background-color: #FFFDF7 !important;
    color: #493629 !important;
}

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {
    color: #342B25 !important;
}

/* COMPLETE SOLUTION CARD */

.solution-card {
    background: #FFFDF7;
    color: #493629;
    border: 1px solid #D9C9B7;
    border-radius: 14px;
    padding: 22px;
    line-height: 1.8;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    box-shadow: 0 4px 14px #342B2508;
}

</style>
"""

if hasattr(st, "html"):
    st.html(CAFE_CSS)
else:
    st.markdown(CAFE_CSS, unsafe_allow_html=True)


def render_cafe_html(markup):
    markup = textwrap.dedent(markup).strip()

    if hasattr(st, "html"):
        st.html(markup)
    else:
        st.markdown(markup, unsafe_allow_html=True)


# ==========================================
# 💾 SAFE FILE WRITING
# ==========================================

def write_learning_data(learning_data):
    """Safely replace the learning file after a successful write."""

    temp_path = MODULES_PATH + ".tmp"

    with open(temp_path, "wb") as file:
        pickle.dump(
            learning_data,
            file,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    os.replace(temp_path, MODULES_PATH)


# ==========================================
# 🧹 ONE-TIME OLD PROGRESS RESET
# ==========================================

def clear_old_progress_once():

    try:
        with open(MODULES_PATH, "rb") as file:
            learning_data = pickle.load(file)

        if not isinstance(learning_data, dict):
            raise ValueError(
                "The saved learning file is not in the expected dictionary format."
            )

        # If the reset marker exists, do not clear anything again.
        if learning_data.get(PROGRESS_RESET_KEY, False):
            return

        old_progress = learning_data.get("student_progress")

        # Preserve the existing columns but remove all old rows.
        if isinstance(old_progress, pd.DataFrame):
            learning_data["student_progress"] = old_progress.iloc[0:0].copy()

        elif isinstance(old_progress, list):
            learning_data["student_progress"] = []

        elif old_progress is None:
            learning_data["student_progress"] = pd.DataFrame()

        else:
            converted = pd.DataFrame(old_progress)
            learning_data["student_progress"] = converted.iloc[0:0].copy()

        # Save the marker so future app restarts never erase new progress.
        learning_data[PROGRESS_RESET_KEY] = True

        write_learning_data(learning_data)

    except Exception as error:
        st.error("Unable to initialize the progress report.")
        st.caption(str(error))
        st.stop()


# Clear the old records once, before the app starts saving new attempts.
clear_old_progress_once()


# ==========================================
# 📦 SHARED DATA LOADER
# ==========================================

@st.cache_resource
def load_learning_data():
    with open(MODULES_PATH, "rb") as file:
        return pickle.load(file)


# ==========================================
# 💾 SAVE EVERY STUDENT ACTIVITY
# ==========================================

def save_progress_activity(activity_record):

    try:
        # Always read the latest file to avoid overwriting recent activity.
        with open(MODULES_PATH, "rb") as file:
            learning_data = pickle.load(file)

        if not isinstance(learning_data, dict):
            raise ValueError(
                "The saved learning data is not in the expected format."
            )

        progress = learning_data.get("student_progress")

        if progress is None:
            progress = pd.DataFrame()

        elif not isinstance(progress, pd.DataFrame):
            progress = pd.DataFrame(progress)

        # Preserve existing columns and add any new columns.
        new_columns = list(dict.fromkeys(
            list(progress.columns) + list(activity_record.keys())
        ))

        progress = progress.reindex(columns=new_columns)

        new_row = pd.DataFrame(
            [activity_record],
            columns=new_columns
        )

        progress = pd.concat(
            [progress, new_row],
            ignore_index=True
        )

        learning_data["student_progress"] = progress

        write_learning_data(learning_data)

        # Refresh dashboard data after saving.
        load_learning_data.clear()

        return True

    except Exception as error:

        st.error(
            "Unable to save this activity to your progress report."
        )
        st.caption(str(error))

        return False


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
        "not", "cannot", "can not", "cant",
        "never", "without", "no"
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
      <div style="line-height:1.75;color:#604833;white-space:pre-wrap;">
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
# 📖 SEPARATE COMPLETE REFERENCE SOLUTION
# ==========================================

def show_complete_solution(result):

    reference_solution = str(
        result.get("reference", "")
    ).strip()

    if not reference_solution:
        return

    st.markdown("### 📖 Barista's Complete Solution")

    st.markdown(
        """
        Review this reference answer after reading your feedback.
        Compare its important concepts with your own explanation.
        """
    )

    safe_solution = html.escape(reference_solution)

    solution_html = f"""
    <div class="solution-card">
        {safe_solution}
    </div>
    """

    if hasattr(st, "html"):
        st.html(solution_html)
    else:
        st.markdown(solution_html, unsafe_allow_html=True)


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

        # This resets only temporary session information.
        # It does NOT delete saved progress.
        st.session_state.history = []
        st.session_state.beans = 0
        st.session_state.last_result = None

        st.session_state.coding_attempts = 0
        st.session_state.coding_passes = 0
        st.session_state.coding_result = None

        st.rerun()


# ==========================================
# ✨ SHARED SESSION PROGRESS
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
            "hint": "Initialize sum to zero, then add arr[i] on every loop iteration.",
            "checks": [
                ("Declares an integer array", r"\bint\s+\w+\s*\[", "Store the five values in an integer array.", "Example: int arr[5] = {4, 7, 2, 9, 3};"),
                ("Uses a loop", r"\b(for|while)\s*\(", "A loop should visit each array element.", "Use for (int i = 0; i < 5; i++)."),
                ("Adds an array element", r"(sum\s*=\s*sum\s*\+\s*\w+\s*\[\s*\w+\s*\]|sum\s*\+=\s*\w+\s*\[\s*\w+\s*\])", "The running total must add arr[i], not the index i.", "Use sum += arr[i]; inside the loop."),
                ("Initializes the total", r"\b(sum|total)\s*=\s*0\b", "Start the running total at zero.", "Write int sum = 0; before the loop."),
                ("Prints the result", r"\bprintf\s*\(", "Display the calculated sum.", 'Use printf("Sum = %d", sum);')
            ],
            "solution": '''#include <stdio.h>
int main(void) {
    int arr[5] = {4, 7, 2, 9, 3};
    int sum = 0;
    for (int i = 0; i < 5; i++) {
        sum += arr[i];
    }
    printf("Sum = %d\\n", sum);
    return 0;
}''',
            "explanation": "The loop visits indexes 0 to 4 and adds each arr[i] to sum. The final total is 25."
        },
        "C02 · Find Largest Element": {
            "topic": "Arrays",
            "task": "Find the largest value in an integer array using a loop.",
            "example": "Array: 12, 5, 28, 9, 17 | Expected largest: 28",
            "hint": "Start with the first element as largest and compare each remaining value.",
            "checks": [
                ("Declares an integer array", r"\bint\s+\w+\s*\[", "Store the values in an integer array.", "Declare int arr[5] = {12, 5, 28, 9, 17};"),
                ("Initializes largest from the first element", r"(largest|max)\s*=\s*\w+\s*\[\s*0\s*\]", "Use the first array value as the starting largest value.", "Write int largest = arr[0];"),
                ("Loops through the remaining values", r"\b(for|while)\s*\(", "Compare the values using a loop.", "Start from index 1 and continue while i < 5."),
                ("Compares each value", r"\bif\s*\([^)]*>", "Use a condition to detect a larger value.", "Use if (arr[i] > largest)."),
                ("Updates largest", r"(largest|max)\s*=\s*\w+\s*\[\s*\w+\s*\]", "Store the new value when it is larger.", "Inside the if block, write largest = arr[i];"),
                ("Prints the largest value", r"\bprintf\s*\(", "Display the final largest value.", 'Use printf("Largest = %d", largest);')
            ],
            "solution": '''#include <stdio.h>
int main(void) {
    int arr[5] = {12, 5, 28, 9, 17};
    int largest = arr[0];
    for (int i = 1; i < 5; i++) {
        if (arr[i] > largest) {
            largest = arr[i];
        }
    }
    printf("Largest = %d\\n", largest);
    return 0;
}''',
            "explanation": "Assume the first element is largest. Compare each remaining element and update largest whenever a bigger value is found."
        },
        "C03 · Create a Linked List": {
            "topic": "Linked Lists",
            "task": "Define a node structure and connect nodes using next pointers.",
            "example": "Create a list containing 10 -> 20 -> 30.",
            "hint": "Each node stores data and a next pointer. The final node points to NULL.",
            "checks": [
                ("Defines a node structure", r"\bstruct\s+\w+", "A linked-list node needs a structure.", "Define struct Node { int data; struct Node *next; };"),
                ("Stores node data", r"\bdata\b", "Each node must store its value.", "Add an int data; field."),
                ("Declares a next pointer", r"\bnext\s*;", "Each node needs a pointer to the next node.", "Add struct Node *next; inside the structure."),
                ("Creates node storage", r"\bmalloc\s*\(|\bcalloc\s*\(|\bstruct\s+\w+\s+\w+\s*;", "Create storage for nodes before connecting them.", "Use malloc(sizeof(struct Node)) and check for NULL."),
                ("Connects nodes and ends with NULL", r"(->\s*next\s*=|\.next\s*=)", "Link nodes and set the final node's next pointer to NULL.", "Use first->next = second; and last->next = NULL.")
            ],
            "solution": '''#include <stdio.h>
#include <stdlib.h>
struct Node {
    int data;
    struct Node *next;
};
int main(void) {
    struct Node *first = malloc(sizeof(struct Node));
    struct Node *second = malloc(sizeof(struct Node));
    struct Node *third = malloc(sizeof(struct Node));
    if (first == NULL || second == NULL || third == NULL) {
        printf("Allocation failed\\n");
        free(first); free(second); free(third);
        return 1;
    }
    first->data = 10; first->next = second;
    second->data = 20; second->next = third;
    third->data = 30; third->next = NULL;
    struct Node *current = first;
    while (current != NULL) {
        printf("%d ", current->data);
        current = current->next;
    }
    free(first); free(second); free(third);
    return 0;
}''',
            "explanation": "Each node contains data and a next pointer. The pointers connect the nodes in order, and NULL marks the end."
        },
        "C04 · Stack Operations": {
            "topic": "Stacks",
            "task": "Implement push and pop operations using an array-based stack.",
            "example": "Push 10, 20, 30; then pop once. The removed value is 30.",
            "hint": "A stack follows LIFO. Increment top on push and decrement it on pop.",
            "checks": [
                ("Tracks the top index", r"\btop\b", "Track the most recently inserted stack position.", "Declare int top = -1; for an empty stack."),
                ("Implements push", r"\bpush\b|top\s*\+\+|\+\+\s*top", "Push should advance top and store a value.", "After checking overflow, use stack[++top] = value;"),
                ("Implements pop", r"\bpop\b|top\s*--|--\s*top", "Pop should read and remove the current top item.", "After checking underflow, read stack[top--]."),
                ("Checks stack boundaries", r"\bif\s*\(", "Prevent overflow when full and underflow when empty.", "Check top == SIZE - 1 before push and top == -1 before pop."),
                ("Displays an operation result", r"\bprintf\s*\(", "Show the popped value or stack status.", "Print the removed value using printf.")
            ],
            "solution": '''#include <stdio.h>
#define SIZE 5
int main(void) {
    int stack[SIZE];
    int top = -1;
    if (top == SIZE - 1) {
        printf("Stack overflow\\n");
    } else {
        stack[++top] = 10;
        stack[++top] = 20;
        stack[++top] = 30;
    }
    if (top == -1) {
        printf("Stack underflow\\n");
    } else {
        printf("Popped: %d\\n", stack[top--]);
    }
    return 0;
}''',
            "explanation": "A stack follows Last In, First Out. The last pushed item is the first one popped."
        },
        "C05 · Queue Operations": {
            "topic": "Queues",
            "task": "Implement insertion and deletion using an array-based queue.",
            "example": "Enqueue 10, 20, 30; dequeue once. The removed value is 10.",
            "hint": "A queue follows FIFO. Insert at rear and remove from front.",
            "checks": [
                ("Declares queue storage", r"\bint\s+\w+\s*\[", "Use an array to store queue elements.", "Declare int queue[SIZE];"),
                ("Tracks the front position", r"\bfront\b", "Track the next element to be removed.", "Initialize front, for example front = 0."),
                ("Tracks and advances rear", r"\brear\b", "Track the last inserted position.", "On enqueue, advance rear before storing the new value."),
                ("Removes from front", r"\bfront\s*(\+\+|\+=\s*1)|\+\+\s*front", "Dequeue should advance front after reading the item.", "Read queue[front], then increment front."),
                ("Displays operation results", r"\bprintf\s*\(", "Display the removed item or queue status.", "Print the dequeued value.")
            ],
            "solution": '''#include <stdio.h>
#define SIZE 5
int main(void) {
    int queue[SIZE];
    int front = 0, rear = -1;
    if (rear < SIZE - 1) queue[++rear] = 10;
    if (rear < SIZE - 1) queue[++rear] = 20;
    if (front > rear) {
        printf("Queue is empty\\n");
    } else {
        printf("Removed: %d\\n", queue[front]);
        front++;
    }
    return 0;
}''',
            "explanation": "A queue follows First In, First Out. New values enter at rear and the oldest value leaves from front."
        },
        "C06 · Binary Tree Traversal": {
            "topic": "Trees",
            "task": "Create a binary tree and display its preorder traversal.",
            "example": "For root 1, left child 2, right child 3: preorder is 1 2 3.",
            "hint": "Preorder visits root, then left subtree, then right subtree.",
            "checks": [
                ("Defines a tree node", r"\bstruct\s+\w+", "Represent each tree node using a structure.", "Define a structure with data, left and right pointers."),
                ("Declares child pointers", r"\bleft\b", "A binary tree node needs a left child pointer.", "Add struct Node *left; and struct Node *right;."),
                ("Defines a preorder function", r"\bpreorder\s*\(", "Create a function dedicated to preorder traversal.", "Define void preorder(struct Node *root)."),
                ("Prints the root before recursion", r"printf\s*\([^;]*(data|->)", "Preorder must process the root first.", "Print root->data before recursive calls."),
                ("Visits left and right subtrees", r"preorder\s*\([^)]*left|preorder\s*\([^)]*right", "Recursively visit both child subtrees.", "Call preorder(root->left) and preorder(root->right).")
            ],
            "solution": '''#include <stdio.h>
struct Node {
    int data;
    struct Node *left;
    struct Node *right;
};
void preorder(struct Node *root) {
    if (root == NULL) return;
    printf("%d ", root->data);
    preorder(root->left);
    preorder(root->right);
}
int main(void) {
    struct Node right = {3, NULL, NULL};
    struct Node left = {2, NULL, NULL};
    struct Node root = {1, &left, &right};
    preorder(&root);
    printf("\\n");
    return 0;
}''',
            "explanation": "Preorder follows Root → Left → Right. The NULL check is the base case that stops recursion."
        },
        "C07 · Graph Representation": {
            "topic": "Graphs",
            "task": "Represent a graph using an adjacency matrix and display its connections.",
            "example": "For an undirected edge between 0 and 1, matrix[0][1] and matrix[1][0] are 1.",
            "hint": "For an undirected edge (u, v), set graph[u][v] = 1 and graph[v][u] = 1.",
            "checks": [
                ("Declares a 2D adjacency matrix", r"\w+\s*\[\s*\w+\s*\]\s*\[\s*\w+\s*\]", "An adjacency matrix needs rows and columns.", "Declare int graph[V][V] = {0};"),
                ("Uses loops to process the matrix", r"\b(for|while)\s*\(", "Use loops to visit matrix cells.", "Use nested loops to display each row and column."),
                ("Stores an edge in the matrix", r"\[\s*\w+\s*\]\s*\[\s*\w+\s*\]\s*=\s*1", "Set the matrix cell for an edge to 1.", "For edge u-v, assign graph[u][v] = 1."),
                ("Stores the reverse undirected edge", r"\]\s*=\s*1\s*;[\s\S]{0,120}\[\s*\w+\s*\]\s*\[\s*\w+\s*\]\s*=\s*1", "An undirected edge must be represented in both directions.", "Also assign graph[v][u] = 1."),
                ("Prints the matrix", r"\bprintf\s*\(", "Display the adjacency matrix.", "Print each graph[i][j] inside nested loops.")
            ],
            "solution": '''#include <stdio.h>
#define V 3
int main(void) {
    int graph[V][V] = {0};
    graph[0][1] = 1;
    graph[1][0] = 1;
    graph[1][2] = 1;
    graph[2][1] = 1;
    for (int i = 0; i < V; i++) {
        for (int j = 0; j < V; j++) {
            printf("%d ", graph[i][j]);
        }
        printf("\\n");
    }
    return 0;
}''',
            "explanation": "The cell graph[u][v] represents an edge from u to v. For an undirected graph, store each edge in both directions."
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


            check_results = []
            for label, pattern, why, fix in challenge["checks"]:
                found = bool(re.search(pattern, coding_code, re.IGNORECASE | re.DOTALL))
                check_results.append({"label": label, "passed": found, "why": why, "fix": fix})

            passed = sum(item["passed"] for item in check_results)
            total = len(check_results)
            if passed == total:
                st.session_state.coding_passes += 1

            st.session_state.coding_result = {
                "challenge": selected_challenge,
                "topic": challenge["topic"],
                "passed": passed,
                "total": total,
                "checks": check_results,
                "solution": challenge["solution"],
                "explanation": challenge["explanation"]
            }

            saved = save_progress_activity({
                "activity": "Coding Table",
                "topic": challenge["topic"],
                "question_id": selected_challenge,
                "question": challenge["task"],
                "student_answer": coding_code,
                "result": "Completed" if passed == total else "Needs Practice",
                "checks_passed": passed,
                "total_checks": total,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })
            if saved:
                st.success("Your coding attempt has been saved!")

    if st.session_state.coding_result is not None:
        result = st.session_state.coding_result
        st.markdown("### Code review report")
        st.markdown(f"**{html.escape(result['challenge'])}** · {html.escape(result['topic'])}")
        score_pct = round(result["passed"] / result["total"] * 100) if result["total"] else 0
        c1, c2, c3 = st.columns(3)
        c1.metric("Review checks", f"{result['passed']}/{result['total']}")
        c2.metric("Checklist coverage", f"{score_pct}%")
        c3.metric("Review outcome", "All checks found" if score_pct == 100 else "Needs revision")
        st.progress(score_pct / 100)

        st.markdown("#### What your code demonstrates")
        for item in result["checks"]:
            if item["passed"]:
                st.success(f"**{item['label']}** — {item['why']}")
            else:
                st.error(f"**{item['label']} not identified**")
                st.write(f"**Why it matters:** {item['why']}")
                st.write(f"**How to improve:** {item['fix']}")

        st.warning(
            "This is a static pattern-based review, not a C compiler. "
            "It checks common code structures but cannot prove that your program compiles "
            "or produces the correct output. Run it in a C compiler too."
        )

        with st.expander("View complete reference C solution", expanded=True):
            st.markdown(f"**Approach:** {result['explanation']}")
            st.code(result["solution"], language="c")
            st.caption("Study the approach, then try solving it again without looking.")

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
        "Arrays", "Linked Lists", "Stacks",
        "Queues", "Trees", "Graphs"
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

                    # SAVE EVERY AI BARISTA ATTEMPT
                    saved = save_progress_activity({
                        "activity": "AI Barista",
                        "topic": selected_topic,
                        "question_id": selected_question,
                        "question": result["question"],
                        "student_answer": student_answer,
                        "result": result["prediction"],
                        "concept_coverage": result["coverage"],
                        "semantic_similarity": result["similarity"],
                        "timestamp": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )
                    })

                    if saved:
                        st.success("Your AI Barista attempt has been saved!")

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

        # SHOW COMPLETE REFERENCE SOLUTION AFTER THE RECEIPT
        show_complete_solution(st.session_state.last_result)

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

    render_cafe_html("""
    <div class="cafe-hero">
        <div style="font-size:14px;letter-spacing:2px;color:#89684D;font-weight:700;">
            YOUR LEARNING ANALYTICS
        </div>
        <h1>Your Progress Dashboard</h1>
        <p>A clear record of what you practised, what went well, and what to revisit.</p>
        <div class="cup">📊</div>
    </div>
    """)

    try:
        load_learning_data.clear()
        learning_data = load_learning_data()
        progress = learning_data.get("student_progress")

        if progress is None:
            progress = pd.DataFrame()
        elif not isinstance(progress, pd.DataFrame):
            progress = pd.DataFrame(progress)

        # Support both the older title-case columns and the current lowercase schema.
        column_aliases = {
            "activity": ["activity", "Activity"],
            "topic": ["topic", "Topic"],
            "result": ["result", "Result", "Outcome"],
            "question_id": ["question_id", "Question ID", "Question"],
            "question": ["question", "Question text"],
            "timestamp": ["timestamp", "Timestamp", "Date"],
            "checks_passed": ["checks_passed", "Score"],
            "total_checks": ["total_checks", "Total"],
            "concept_coverage": ["concept_coverage", "Accuracy"],
            "semantic_similarity": ["semantic_similarity"]
        }

        normalized = pd.DataFrame(index=progress.index)
        for target, candidates in column_aliases.items():
            available = [col for col in candidates if col in progress.columns]
            if available:
                values = progress[available[0]].copy()
                for other in available[1:]:
                    values = values.where(values.notna(), progress[other])
                normalized[target] = values
            else:
                normalized[target] = np.nan

        # Drop rows that contain no actual activity data (e.g. legacy blank summary rows).
        if not progress.empty:
            has_activity = normalized["activity"].notna() | normalized["question_id"].notna()
            normalized = normalized.loc[has_activity].copy()

        if normalized.empty:
            st.info(
                "No saved practice yet. Complete an AI Barista explanation or a Coding Table challenge "
                "and your activity will appear here."
            )
        else:
            normalized["activity"] = normalized["activity"].fillna("Other")
            normalized["topic"] = normalized["topic"].fillna("Unspecified")
            normalized["result"] = normalized["result"].fillna("Recorded")
            total_activities = len(normalized)
            coding = normalized[normalized["activity"].str.contains("Coding Table", case=False, na=False)]
            barista = normalized[normalized["activity"].str.contains("AI Barista", case=False, na=False)]
            coding_done = int((coding["result"].str.lower() == "completed").sum())
            barista_correct = int((barista["result"].str.lower() == "correct").sum())
            barista_accuracy = (barista_correct / len(barista) * 100) if len(barista) else 0
            coding_rate = (coding_done / len(coding) * 100) if len(coding) else 0

            st.markdown("### Your learning at a glance")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total practice activities", total_activities)
            m2.metric("AI Barista attempts", len(barista))
            m3.metric("Coding Table attempts", len(coding))
            m4.metric("Coding challenges completed", f"{coding_done}/{len(coding)}")

            st.markdown("### Performance by learning area")
            a, b = st.columns(2)
            with a:
                st.markdown("**AI Barista**")
                st.metric("Correct explanations", f"{barista_correct}/{len(barista)}")
                st.progress(barista_accuracy / 100)
                st.caption(f"Correct-answer rate: {barista_accuracy:.1f}%")
            with b:
                st.markdown("**Coding Table**")
                st.metric("Challenges marked completed", f"{coding_done}/{len(coding)}")
                st.progress(coding_rate / 100)
                st.caption("Completion means all static review checks were found; it is not compiler verification.")

            st.markdown("### Topic-wise practice")
            topic_summary = (
                normalized.groupby("topic", dropna=False)
                .agg(Activities=("topic", "size"))
                .sort_values("Activities", ascending=False)
            )
            st.dataframe(topic_summary, use_container_width=True)

            st.markdown("### Recent practice history")
            display = normalized.copy()
            display["Activity"] = display["activity"]
            display["Topic"] = display["topic"]
            display["Question"] = display["question_id"].fillna(display["question"])
            display["Outcome"] = display["result"]
            display["Date"] = display["timestamp"]
            recent_columns = ["Date", "Activity", "Topic", "Question", "Outcome"]
            display = display.sort_values("Date", ascending=False, na_position="last")
            st.dataframe(display[recent_columns].head(20), use_container_width=True, hide_index=True)

            with st.expander("View detailed saved practice records"):
                st.dataframe(progress, use_container_width=True, hide_index=True)

    except Exception as error:
        st.error("Unable to load the saved progress report.")
        st.caption(str(error))

    st.caption(
        "Your saved history remains available across refreshes. Starting a fresh café session "
        "resets temporary session counters, not these saved records."
    )


# ==========================================
# 📚 PAGE 5 - DSA QUESTION LIBRARY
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
