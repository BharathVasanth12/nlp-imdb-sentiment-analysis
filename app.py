"""
Streamlit UI for the IMDB sentiment classifier.

Run:
    streamlit run app.py

Expects these artifacts in the workspace root:
    - logistic_regression_tfidf_model.joblib
      (keys: 'vectorizer', 'model', 'label_encoder')
    - linear_svc_fasttext_model.joblib
      (keys: 'embedding_model', 'model', 'label_encoder')

The LSTM (Keras) model is trained and evaluated in the notebook but is
intentionally NOT wrapped by this app — see the blog post, Step 5, for why.
"""

import warnings

from sklearn.exceptions import InconsistentVersionWarning
# Artifacts were pickled with sklearn 1.6.1; current venv has 1.9.0. The
# LabelEncoder is trivially forward-compatible — silence the noisy warning.
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

import re
from pathlib import Path

import joblib
import nltk
import numpy as np
import streamlit as st
from nltk import pos_tag, word_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer

ROOT = Path(__file__).parent
TFIDF_ARTIFACT_PATH = ROOT / "logistic_regression_tfidf_model.joblib"
FASTTEXT_ARTIFACT_PATH = ROOT / "linear_svc_fasttext_model.joblib"


# ---------------------------------------------------------------------------
# NLTK bootstrap (shared)
# ---------------------------------------------------------------------------
@st.cache_resource
def _bootstrap_nltk():
    for pkg in ("punkt", "punkt_tab", "stopwords", "wordnet",
                "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"):
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Preprocessing — each path mirrors the notebook function it was trained with
# ---------------------------------------------------------------------------
def _wordnet_pos(tag: str):
    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def preprocess_tfidf(text: str) -> str:
    """Mirrors `text_preprocessing` in the notebook: lowercase, strip punct,
    drop stopwords, POS-aware lemmatize. Returns a single space-joined string
    that TfidfVectorizer can consume."""
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<.*?>", "", text)
    tokens = [w for w in word_tokenize(text) if w not in stop_words]
    tagged = pos_tag(tokens)
    return " ".join(lemmatizer.lemmatize(w, _wordnet_pos(t)) for w, t in tagged)


def preprocess_fasttext(text: str) -> list[str]:
    """Mirrors `text_preprocessing_word2vec` in the notebook: lowercase,
    strip punct/HTML, keep tokens of length > 1. Returns a token list, since
    the FastText model averages word vectors token-by-token."""
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<.*?>", "", text)
    return [w for w in word_tokenize(text) if len(w) > 1]


def avg_fasttext_vector(model, tokens: list[str]) -> np.ndarray:
    """Average word vectors. FastText handles OOV via char n-grams, but we
    still guard against an empty token list."""
    if not tokens:
        return np.zeros(model.vector_size)
    vectors = [model.wv[tok] for tok in tokens if tok in model.wv]
    if not vectors:
        return np.zeros(model.vector_size)
    return np.mean(vectors, axis=0)


# ---------------------------------------------------------------------------
# Artifact loading (cached per file)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_tfidf_bundle():
    bundle = joblib.load(TFIDF_ARTIFACT_PATH)
    return bundle["vectorizer"], bundle["model"], bundle["label_encoder"]


@st.cache_resource
def load_fasttext_bundle():
    bundle = joblib.load(FASTTEXT_ARTIFACT_PATH)
    return bundle["embedding_model"], bundle["model"], bundle["label_encoder"]


# ---------------------------------------------------------------------------
# Shared rendering for a prediction result
# ---------------------------------------------------------------------------
def _render_prediction(pred_label: str, proba_dict: dict[str, float], debug_view: str):
    pred_proba = proba_dict[pred_label]

    col1, col2 = st.columns(2)
    if pred_label == "positive":
        col1.success(f"Prediction: **{pred_label.upper()}** 👍")
    else:
        col1.error(f"Prediction: **{pred_label.upper()}** 👎")
    col2.metric("Confidence", f"{pred_proba * 100:.2f}%")

    st.subheader("Class probabilities")
    st.bar_chart(proba_dict)

    with st.expander("See what the model actually saw"):
        st.code(debug_view or "<empty after preprocessing>")


# ---------------------------------------------------------------------------
# Per-tab handlers
# ---------------------------------------------------------------------------
def render_tfidf_tab(review: str, submitted: bool):
    st.caption("TF-IDF (10k features, 1–2 grams) + Logistic Regression — tuned with Optuna")
    try:
        vectorizer, model, le = load_tfidf_bundle()
    except FileNotFoundError:
        st.warning(
            f"`{TFIDF_ARTIFACT_PATH.name}` not found. "
            "Run the TF-IDF artifact cell in the notebook first."
        )
        return

    if not submitted:
        return

    try:
        cleaned = preprocess_tfidf(review)
        features = vectorizer.transform([cleaned])
        pred_idx = int(model.predict(features)[0])
        pred_label = le.inverse_transform([pred_idx])[0]

        proba = model.predict_proba(features)[0]
        proba_dict = {
            le.inverse_transform([i])[0]: float(p) for i, p in enumerate(proba)
        }
    except Exception as exc:
        st.exception(exc)
        return
    _render_prediction(pred_label, proba_dict, cleaned)


def render_fasttext_tab(review: str, submitted: bool):
    st.caption("FastText (100-dim, char n-grams 3–6) + LinearSVC")
    try:
        embedding_model, model, le = load_fasttext_bundle()
    except FileNotFoundError:
        st.warning(
            f"`{FASTTEXT_ARTIFACT_PATH.name}` not found. "
            "Run the FastText artifact cell in the notebook first."
        )
        return

    if not submitted:
        return

    try:
        tokens = preprocess_fasttext(review)
        features = avg_fasttext_vector(embedding_model, tokens).reshape(1, -1)
        pred_idx = int(model.predict(features)[0])
        pred_label = le.inverse_transform([pred_idx])[0]

        # LinearSVC has no predict_proba. Squash decision_function through a
        # sigmoid so we can show a comparable "confidence" bar. Not calibrated —
        # mention this in the blog post as motivation for CalibratedClassifierCV.
        score = float(model.decision_function(features)[0])
        pos_idx = int(np.where(le.classes_ == "positive")[0][0])
        pos_proba = 1 / (1 + np.exp(-score)) if pos_idx == 1 else 1 - 1 / (1 + np.exp(-score))
        proba_dict = {
            le.inverse_transform([0])[0]: float(1 - pos_proba),
            le.inverse_transform([1])[0]: float(pos_proba),
        }
        debug = " ".join(tokens)
    except Exception as exc:
        st.exception(exc)
        return
    _render_prediction(pred_label, proba_dict, debug)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="IMDB Sentiment Analyzer", page_icon="🎬", layout="centered")
st.title("🎬 IMDB Sentiment Analyzer")
st.caption("Pick a model, paste a review, and see what it predicts.")

_bootstrap_nltk()

MODEL_OPTIONS = {
    "TF-IDF + Logistic Regression": render_tfidf_tab,
    "FastText + LinearSVC": render_fasttext_tab,
}

# Curated stress-test corpus mirrored in the blog post. Grouped so a reader
# can pick a category and see how each model behaves on the easy vs. hard cases.
SAMPLE_REVIEWS = {
    "Clearly positive (model should nail these)": [
        (
            "1. Masterpiece",
            "An absolute masterpiece. The director weaves together stunning cinematography, "
            "a haunting score, and career-defining performances from the entire cast. I walked "
            "out of the theater speechless. Every frame feels intentional, every line earns its "
            "place. This is the kind of film that reminds me why I fell in love with cinema in "
            "the first place.",
        ),
        (
            "2. Favorite of the year",
            "Brilliantly written, beautifully acted, and emotionally devastating in the best "
            "possible way. The pacing is perfect — not a single wasted scene. I laughed, I cried, "
            "and I'm already planning to watch it again. Easily my favorite film of the year.",
        ),
        (
            "3. Wonderful surprise",
            "A wonderful surprise. The chemistry between the leads is electric, the soundtrack "
            "is fantastic, and the script is genuinely funny without ever feeling cheap. "
            "Heartwarming without being saccharine. Highly recommended.",
        ),
    ],
    "Clearly negative (model should nail these)": [
        (
            "4. Complete waste",
            "A complete waste of two hours. The plot makes no sense, the dialogue is laughably "
            "bad, and the special effects look like they were rendered on a calculator. I kept "
            "checking my watch waiting for it to end. Avoid at all costs.",
        ),
        (
            "5. Boring and predictable",
            "Boring, predictable, and painfully overlong. The characters are flat, the villains "
            "are cartoonish, and the twist ending was obvious from the first ten minutes. The "
            "lead actor sleepwalks through every scene. One of the worst films I've seen this decade.",
        ),
        (
            "6. Disappointment",
            "What a disappointment. The trailer promised an exciting thriller and what we got "
            "was a slow, incoherent mess. Terrible pacing, awful editing, and a script that "
            "feels like it was written by a committee that hated each other. I want my money back.",
        ),
    ],
    "Mixed / subtle (confidence is telling)": [
        (
            "7. Genuinely mixed",
            "The visuals are absolutely stunning and the lead performance is one of the best of "
            "the year. Unfortunately, the screenplay is a complete mess — half the subplots go "
            "nowhere and the third act collapses under its own weight. A frustrating watch that "
            "could have been great.",
        ),
        (
            "8. Positive review of a dark subject",
            "Bleak, brutal, and uncompromising. The film refuses to look away from the horror "
            "of war, and the performances are devastating in their realism. It is not an easy "
            "watch — I felt physically sick by the end — but it is essential cinema. Unforgettable.",
        ),
    ],
    "Adversarial (where simple TF-IDF models tend to fail)": [
        (
            "9. Sarcasm",
            "Oh sure, another superhero origin story. Just what the world was crying out for. "
            "Groundbreaking stuff, truly. I was on the edge of my seat wondering whether the "
            "hero would, against all odds, defeat the villain in the final act. Bravo. Genius. "
            "A bold new direction for cinema.",
        ),
        (
            "10. Double negation",
            "Honestly, not bad at all. I wasn't expecting much going in, but the film is never "
            "boring and the ending isn't nearly as predictable as the reviews suggested. "
            "Nothing groundbreaking, but I didn't hate it.",
        ),
    ],
}

model_choice = st.selectbox("Model", list(MODEL_OPTIONS.keys()), index=0)

# Sample reviews live above the input so they're easy to discover. Clicking
# "Load" writes into session_state['review_text'], which is the same key the
# text_area is bound to — so the next rerun shows the sample in the textbox.
# We build the collapsible panel manually (toggle button + conditional
# container) instead of using st.expander / st.popover, because neither
# reliably closes on an inner button click in Streamlit 1.58 when the button
# is nested inside st.columns. Manual state gives us guaranteed close-on-Load.
if "samples_open" not in st.session_state:
    st.session_state["samples_open"] = False

toggle_label = (
    "📋 Hide sample reviews"
    if st.session_state["samples_open"]
    else "📋 Try a sample review (10 curated test cases)"
)
if st.button(toggle_label, key="samples_toggle"):
    st.session_state["samples_open"] = not st.session_state["samples_open"]
    st.rerun()

if st.session_state["samples_open"]:
    with st.container(border=True):
        st.caption(
            "These are the same reviews used to stress-test the models in the blog post. "
            "Click **Load** to drop one into the textbox, then click **Predict sentiment**."
        )
        for category, items in SAMPLE_REVIEWS.items():
            st.markdown(f"**{category}**")
            for title, text in items:
                col_text, col_btn = st.columns([5, 1])
                col_text.markdown(f"_{title}_ — {text}")
                if col_btn.button("Load", key=f"load_{title}"):
                    st.session_state["review_text"] = text
                    st.session_state["samples_open"] = False
                    st.rerun()
            st.markdown("---")

review = st.text_area(
    "Paste a movie review",
    height=200,
    placeholder="The cinematography was breathtaking and the lead performance was unforgettable...",
    key="review_text",
)
submitted = st.button("Predict sentiment", type="primary", use_container_width=True)

if submitted and not review.strip():
    st.warning("Please enter a review first.")
    submitted = False

st.divider()
st.subheader("Result")
MODEL_OPTIONS[model_choice](review, submitted)
if not submitted:
    st.caption("_Paste a review above and click_ **Predict sentiment** _to see the model's output here._")
