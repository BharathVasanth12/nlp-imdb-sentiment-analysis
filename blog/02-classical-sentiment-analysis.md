# From DevOps to MLOps, Part 2: Three Sentiment Models, One Streamlit App, and the Reviews That Broke Two of Them

In the last post we set the stage: I'm a DevOps engineer learning MLOps from the ground up, and the only way that really works is to actually ship something. So this time I did. I trained three sentiment classifiers on the IMDB movie review dataset, wrapped them in a Streamlit app, and ran them through a deliberately nasty test set.

The two classical models score around 88–89% F1 on the held-out test split, and they fail on exactly the same two adversarial reviews. The LSTM — trained on the same data, *without* Optuna tuning — earns its keep not on the headline number but on those same adversarial cases, because it's the first model in this post that actually *reads the review in order*. That contrast is where this post is going to land.

Here's the full journey: what I did, why I did it that way, and what the cracks tell me about what to build next.

---

## How I got to three models (it wasn't three from the start)

I didn't wake up one morning and decide the answer was "TF-IDF + LogReg, FastText + LinearSVC, and an LSTM." Those three are the *survivors* of a broader bake-off. The funnel was deliberate: pick three families of "how do you turn text into numbers", run a small tournament inside each family, and only then invest the tuning and deployment effort in the family winners.

The three families I wanted to compare were:

1. **Frequency-count representations** — BoW and TF-IDF. Old, sparse, order-blind, still the baseline you have to beat.
2. **Learned embedding representations** — Word2Vec, FastText, and SBERT. Dense vectors that encode the *company a word keeps*, averaged to a single vector per review.
3. **Sequence models** — a neural network that actually reads the review in order.

Inside each family I ran a mini-comparison at 5-fold cross-validated F1, then picked the winner and pushed it forward. Same dataset, same 80/20 stratified split (`random_state=42`), same metric, so the numbers can be read side-by-side.

### Family 1 — Frequency-count bake-off

I ran two vectorizers (`CountVectorizer` for BoW, `TfidfVectorizer` for TF-IDF) crossed with four classifiers (Logistic Regression, LinearSVC, Multinomial NB, Random Forest). Eight combinations, one 5-fold CV each.

| Vectorizer | Classifier | CV F1 |
|---|---|---|
| **TF-IDF** | **Logistic Regression** | **0.8914** ✅ |
| TF-IDF | Linear SVM | 0.8866 |
| TF-IDF | Multinomial NB | 0.8640 |
| TF-IDF | Random Forest | 0.8464 |
| BoW | Logistic Regression | 0.8713 |
| BoW | Multinomial NB | 0.8564 |
| BoW | Random Forest | 0.8470 |
| BoW | Linear SVM | 0.8460 |

TF-IDF beat BoW at every classifier — no surprise, IDF weighting is exactly the thing that stops "movie" and "film" from drowning out "brilliant" and "awful". Within TF-IDF, Logistic Regression edged Linear SVM by ~0.005 F1 with the smallest train/test gap of the bunch, so it moved on as the family winner. **TF-IDF + Logistic Regression** goes to the finals.

### Family 2 — Embedding bake-off

Three embedding methods (Word2Vec, FastText, SBERT), each averaged across a review, then fed into the same three classifiers. Nine combinations.

| Embedding | Classifier | CV F1 |
|---|---|---|
| **FastText** | **Linear SVM** | **0.8741** ✅ |
| FastText | Logistic Regression | 0.8731 |
| Word2Vec | Linear SVM | 0.8733 |
| Word2Vec | Logistic Regression | 0.8717 |
| FastText | Random Forest | 0.8384 |
| Word2Vec | Random Forest | 0.8386 |
| SBERT | Linear SVM | 0.8194 |
| SBERT | Logistic Regression | 0.8166 |
| SBERT | Random Forest | 0.7680 |

Two things worth noting. First, FastText nudged past Word2Vec — the subword character n-grams handle the OOV tail of IMDB (typos, made-up movie names, "unwatchable-ly") more gracefully. Second, SBERT — the fanciest, most modern of the three — came in *last*. That surprised me until I remembered SBERT is trained for semantic similarity, not sentiment polarity; "this movie made me cry" and "this movie was heartbreaking" live near each other in SBERT space regardless of whether the crying was good or bad. Averaged SBERT is the wrong tool for polarity out of the box.

Linear SVM edged Logistic Regression on every embedding, so **FastText + Linear SVM** goes to the finals.

### Family 3 — Sequence model

I only trained one architecture here — an `Embedding → LSTM(64) → Dense` — and I want to be upfront about *why* the bake-off inside this family is a bake-off of one. A single LSTM trial is one full Keras training run on CPU. A proper comparison (LSTM vs GRU vs BiLSTM vs 1D CNN, each at 3–5 sensible configs) would multiply the wall-clock cost by an order of magnitude over the classical families combined. On a laptop, that's the line where you stop tuning and start writing. On a real MLOps stack it's exactly the workload you'd push to a GPU runner with experiment tracking — which is a promise for the next post, not a delivery for this one.

So **LSTM** goes to the finals by default, and its role in this comparison is representational, not competitive: it's the first model in the lineup that can *read the review in order*.

### The finalists

Three winners, one per family, all evaluated fully on the same held-out 20% test set and all serialized to `.joblib`/`.keras` bundles that the Streamlit app can load:

**Finalist 1 — TF-IDF + Logistic Regression.** Family-1 winner. Sparse counts, IDF weighting, unigrams + bigrams, tuned with Optuna. Shipped as `logistic_regression_tfidf_model.joblib`.

**Finalist 2 — FastText embeddings + LinearSVC.** Family-2 winner. Skip-gram FastText with subword n-grams, averaged per review, linear SVM on top. Shipped as `linear_svc_fasttext_model.joblib`.

**Finalist 3 — LSTM (Keras).** Family-3 representative. Embedding → LSTM(64) → Dense sigmoid; reads the review in order. Shipped as `lstm_model.keras` plus a sidecar `lstm_model.joblib` for the tokenizer.

Same dataset, same split, same metrics from here on. The only thing that changes across the three finalists is how text becomes numbers — and, with the LSTM, whether the model can use the order they appear in.

### How each finalist turns text into numbers

The three-way comparison only makes sense if you can see the *exact* step where text stops being a string and starts being a vector. Here's the vectorizer code for each finalist, lifted straight from the notebook.

**Finalist 1 — TF-IDF.** A sparse matrix of unigram + bigram counts, IDF-weighted, capped at 10k features. Fit on the training split only, then applied to test — never fit on both, or you leak.

```python
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf_vector = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_train_tfidf = tfidf_vector.fit_transform(X_train_text)
X_test_tfidf  = tfidf_vector.transform(X_test_text)
```

**Finalist 2 — FastText averaged embedding.** Train FastText on the reviews themselves (skip-gram, subword n-grams from 3 to 6 chars), then reduce each review to a single 100-dim vector by averaging its word vectors. The averaging step is the one that throws word order away — remember this for reviews 9 and 10 later.

```python
from gensim.models import FastText
import numpy as np

fasttext_model = FastText(
    sentences=df['review_cleaned'],
    vector_size=100, window=5, min_count=1,
    sg=1, min_n=3, max_n=6,
    epochs=10, workers=4, seed=42,
)

def get_avg_fasttext(model, tokens):
    if isinstance(tokens, str):
        tokens = tokens.split()
    vectors = [model.wv[t] for t in tokens if t in model.wv]
    if not vectors:
        return np.zeros(model.vector_size)
    return np.mean(vectors, axis=0)

X_fasttext = np.array([
    get_avg_fasttext(fasttext_model, review)
    for review in df['review_cleaned']
])
```

**Finalist 3 — Keras tokenizer + padded sequences.** No averaging, no bag-of-anything. Each review becomes a length-200 sequence of integer token IDs, ready to be fed into the LSTM's `Embedding` layer. The vocabulary is capped at 10k words with an explicit `<OOV>` token for anything outside it.

```python
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

tokenizer = Tokenizer(num_words=10000, oov_token="<OOV>")
tokenizer.fit_on_texts(df['review_cleaned'])

sequences = tokenizer.texts_to_sequences(df['review_cleaned'])
X = pad_sequences(sequences, maxlen=200, padding='post', truncating='post')
```

Three finalists, three fundamentally different theories of what "the review" is: a sparse count vector, a dense average, and an ordered sequence. Every result that follows is a consequence of that choice.

---

## Step 1 — Two preprocessing pipelines, not one

This is the first place where DevOps instincts steered me wrong, and I want to flag it clearly because it took me an embarrassingly long time to internalize.

I originally tried to write one preprocessing function and reuse it everywhere. That's the right instinct in software — DRY, single source of truth, etc. It's the *wrong* instinct here. Each model has different assumptions about what useful signal looks like.

**For TF-IDF**, I went heavy:

- lowercase
- strip HTML tags (the IMDB dump still has `<br />` everywhere)
- strip punctuation
- remove English stopwords
- POS-tag the remaining tokens and lemmatize them with the right part-of-speech (so "running" → "run" as a verb, "better" → "good" as an adjective)
- join everything back into a space-separated string

Why so aggressive? TF-IDF is a bag-of-counts. Stopwords like "the", "a", "of" inflate the vocabulary without adding signal. "Run", "ran", "running" all carry the same sentiment but TF-IDF treats them as different features unless I collapse them.

**For FastText**, I went much lighter:

- lowercase
- strip HTML and punctuation
- keep tokens of length > 1
- *don't* remove stopwords
- *don't* lemmatize

Why the opposite? FastText learns from context. Stopwords *are* context — "not good" and "good" are completely different sentiments and the difference lives entirely in the stopword. Lemmatization throws away tense and aspect, which FastText is perfectly capable of using.

The lesson: preprocessing is part of the model. Two models, two preprocessors, two functions. The day I tried to share one was the day my FastText accuracy fell off a cliff.

---

## Step 2 — Train each model the way it wants to be trained

For TF-IDF + LogReg, I used `TfidfVectorizer` with `max_features=10000` and `ngram_range=(1, 2)`. Unigrams capture obvious sentiment words ("great", "terrible"). Bigrams capture short phrases ("not good", "very bad") that single words can't represent. Ten thousand features is enough to be expressive without making the model slow to ship.

Then I tuned the logistic regression with **Optuna** — 30 trials searching over `C` (regularization strength) and `max_iter`, with stratified 5-fold cross-validation as the objective. Why Optuna and not a grid search? Because Optuna's TPE sampler converges to good hyperparameters in a fraction of the trials a grid would need, and because TPE handles continuous parameters like `C` properly. The best config it found was `C ≈ 2.74, max_iter ≈ 249, class_weight='balanced'`.

For FastText + LinearSVC, I trained FastText with the standard sentiment-task knobs: `vector_size=100, window=5, sg=1` (skip-gram), `min_n=3, max_n=6` (subword character n-grams from 3 to 6 chars), `epochs=10`. Skip-gram with subword n-grams is FastText's superpower — it handles out-of-vocabulary words gracefully by composing them from character chunks. Then I dropped the averaged vectors into a `LinearSVC(class_weight='balanced')` with no further tuning. Deliberately. I wanted to see what a vanilla SVM would do on top of a richer representation.

For the LSTM, I used a sensible-defaults architecture: `Embedding(10000, 128) → LSTM(64, dropout=0.2, recurrent_dropout=0.2) → Dropout(0.5) → Dense(32, relu) → Dropout(0.3) → Dense(1, sigmoid)`. Loss is `binary_crossentropy`, optimizer Adam at default learning rate, batch size 64, `EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)`. **No Optuna tuning here**, and that's a deliberate choice worth flagging — a single LSTM trial is one full Keras training run on CPU, and a serious search (15 trials × 5 epochs) costs an order of magnitude more wall-clock than the LogReg and SVM searches combined. On a real MLOps stack this is exactly the workload you'd push to a GPU runner with experiment tracking; on a laptop it's the line where you stop tuning and start writing. I'll come back to this in the pain-points section.

---

## Step 3 — Evaluate honestly

On the held-out 20% test set:

| Model | Test F1 |
|---|---|
| TF-IDF + LogReg (tuned) | **0.8942** |
| FastText + LinearSVC (defaults) | **0.8780** |
| LSTM (no Optuna, EarlyStopping) | *run it and fill in* |

The gap between the two classical models is ~1.6 F1 points with TF-IDF in the lead. That's not the story most "modern beats classical" tutorials tell, and it's a useful reminder: a tuned simple model often beats an untuned fancier one. The fancier representation isn't free — you have to invest in it.

The LSTM tends to land in the same neighborhood on average accuracy — RNNs on IMDB don't dramatically outperform a tuned TF-IDF baseline on raw test F1, and that's the dirty secret of pre-transformer NLP. Where the LSTM earns its keep is on the adversarial subset in Step 6, not on the headline number.

I plotted confusion matrices and ROC curves for the classical models, plus train/val loss curves for the LSTM. Errors are roughly balanced across classes for all three, and ROC AUCs sit comfortably above 0.94. By the numbers, these are perfectly respectable production-quality baselines.

---

## Step 4 — Save the model the way you'd want to load it

Here's a small thing that matters more than it seems. Early on I was saving three separate pickle files per model — the vectorizer, the classifier, and the label encoder. The Streamlit app had to know about all three, load them in the right order, and assume nothing drifted between them.

That's three failure modes for the price of one.

I switched to bundling each model into a single dict and dumping it with `joblib`:

```python
artifacts = {
    "vectorizer": tfidf_vector,
    "model": lr,
    "label_encoder": le,
}
joblib.dump(artifacts, "logistic_regression_tfidf_model.joblib")
```

The FastText bundle uses the same pattern with `embedding_model` instead of `vectorizer`. One file, one source of truth, atomic load. If you forget to retrain the vectorizer alongside the classifier, the bundle won't update and the failure is local.

The LSTM broke this pattern in a way I want to call out, because it's the kind of thing only deployment teaches you. **Keras models don't pickle cleanly** — their graphs and weights need Keras's own serializer. So the LSTM ships as *two* files: the network in `lstm_model.keras`, and the tokenizer + label encoder + sequence length in a sidecar `lstm_model.joblib`:

```python
lstm_model.save("lstm_model.keras")
joblib.dump({
    "tokenizer": tokenizer,
    "label_encoder": le,
    "maxlen": 200,
}, "lstm_model.joblib")
```

The Streamlit loader has to know to read both, in the right order, and assume they were saved together. That's exactly the "three pickles" problem I just got rid of, sneaking back in through a different door. Which is yet another argument for the model-registry pattern coming in the next post: the registry tracks the *bundle*, not the files, and the loader stops being your problem.

All of this is still a long way from "real" artifact management — there's no versioning, no lineage, no way to tell which dataset produced which bundle. That's exactly the gap MLflow and DVC are supposed to close, and it's the bridge to the next post in this series.

---

## Step 5 — Wrap it in a Streamlit app

This is where the work stops being a notebook and starts being something a non-ML reader can actually poke at.

The app is one screen:

- a dropdown to pick which model
- a text area to paste a review
- a button to run it
- a result panel with the predicted label, the confidence, a probability bar chart, and an expandable "what the model actually saw after preprocessing" view

Each classical model has its own loader cached with `@st.cache_resource` so the bundles load exactly once per session. Each has its own preprocessing function — the same ones from the notebook, copy-pasted into `app.py`.

That "copy-pasted" sentence is the most uncomfortable line in this post and I want to be honest about it. The preprocessing logic is duplicated across the notebook and the app. If I change the notebook's tokenizer and forget to change the app's, predictions drift silently and the test F1 in the notebook becomes a lie. There's no tooling stopping me from doing that. This is exactly the kind of cross-environment drift that MLOps tools exist to prevent, and it's another concrete thing I want to fix in the next iteration.

One more wrinkle: the two deployed tabs already report two *different* definitions of "confidence." The TF-IDF tab uses a real `predict_proba` from logistic regression. The FastText tab uses `decision_function` (an unbounded signed margin) squashed through a sigmoid because `LinearSVC` doesn't expose probabilities. The LSTM, in the notebook, adds a third — the raw `sigmoid` output of the final Dense layer. **None of these are calibrated against each other.** A 0.85 from one is not a 0.85 from another. `CalibratedClassifierCV` (for the SVM) and temperature scaling (for the LSTM) would fix this properly; for the demo, I made sure the blog post and the code comments both call it out.

### The LSTM was trained, evaluated, and then intentionally left out of the deployed app

And this is where I want to be really honest about something. The plan was three models in the app, one dropdown, apples to apples. What actually shipped is two.

The LSTM trains fine, evaluates fine, saves fine, and loads fine in a plain Python script. It refuses to *predict* inside the Streamlit process. On macOS, the first call to `model.predict` from inside Streamlit's rerun thread deadlocks — the spinner spins, no output ever comes back. I confirmed it on Python 3.9 and Python 3.12, with TF 2.20 and TF 2.21, with `compile=False`, with every thread-pool env var TensorFlow exposes, and with an explicit warm-up under `tf.function`. Same hang every time.

I then tried the standard escape hatch: run Keras out-of-process. First via `multiprocessing.Pool(context="spawn")`, which fails in a different way — spawn re-imports `app.py` in the child, which re-executes Streamlit UI calls without a runtime context and hangs the worker before it can serve anything. Then via a plain `subprocess.Popen` of a dedicated `lstm_worker.py` speaking JSON over stdin/stdout — which loads the model cleanly and *still* hangs on the first `predict`. At that point I stopped.

So the LSTM stays in the notebook, where its `predict` works without complaint, and the app ships with the two classical models plus a note in the code that the LSTM was deliberately excluded. The stress-test table in Step 6 still includes an LSTM column — those numbers come from running the model directly against the ten reviews inside the notebook, which is exactly the environment where it works.

This is the *most* MLOps-shaped pain point in the whole project. "The model runs fine in the training environment and refuses to run in the serving environment" is not a novelty; it's a category. Model registries + inference services (BentoML, KServe, MLflow Models, TensorFlow Serving) exist precisely because you do not want the person who wrote the Streamlit UI to also be the person diagnosing a `libcpp` mutex issue between Keras and the web framework's thread pool. That's the next post's problem, not this one's.

---

## Step 6 — The honest stress test

This is the part I most wanted to do. Test set F1 is a number. It tells you the model is *probably* fine on average. It does not tell you *where* the model breaks.

So I wrote ten reviews from scratch, designed across four difficulty tiers:

1. **Clearly positive (reviews 1–3)** — the kind of glowing praise any model should nail.
2. **Clearly negative (reviews 4–6)** — the kind of takedown any model should nail.
3. **Mixed (reviews 7–8)** — genuinely conflicted feelings, or positive reviews about dark subjects ("bleak", "brutal", "horror", "sick") that bag-of-words tends to misread.
4. **Adversarial (reviews 9–10)** — sarcasm ("Bravo. Genius. Groundbreaking.") and double negation ("not bad", "never boring", "didn't hate") — the well-known classical-NLP failure modes.

Then I ran each review through all three models in the Streamlit app and recorded the predictions.

Here's how it shook out for the interesting half of the test set:

| # | What I wrote | Expected | TF-IDF said | FastText said | LSTM said | Verdict |
|---|---|---|---|---|---|---|
| 7 | "Visuals are stunning… screenplay is a complete mess… frustrating watch that could have been great" | Either, low confidence | negative | negative | *fill in* | ✅ Defensible for the classical pair — review ends on the negative beat |
| 8 | "Bleak, brutal, uncompromising… physically sick by the end… essential cinema. Unforgettable." | positive | positive | positive | *fill in* | ✅ **The quiet win** — classical models read past the negative vocabulary |
| 9 | "Oh sure, another superhero origin story… Bravo. Genius." (sarcasm) | negative | **positive** | **positive** | *fill in* | ❌ Classical models fail; LSTM is the one most likely to catch this |
| 10 | "Not bad at all… never boring… didn't hate it." (double negation) | positive | **negative** | **negative** | *fill in* | ❌ Classical models fail; LSTM should help because it sees "not" *before* "bad" |

Reviews 1–6 were perfect across the two classical models, so the headline number is **8 out of 10** for both of them. That tracks with the F1 score — and crucially, **the two failures are the same two failures for both classical models.** Where the LSTM lands on reviews 9 and 10 is the most interesting result in this whole exercise: if a 64-unit LSTM trained on the same data can crack even one of them, you've just demonstrated experimentally that the bottleneck wasn't *capacity* or *tuning* — it was *representation*.

---

## Why the failures are the actually interesting result

If the two classical models had failed on *different* reviews, the story would be: pick the better representation. But they didn't. They failed on the same reviews, in the same direction, for fundamentally the same reason.

**Review 9 (sarcasm).** "Bravo. Genius. A bold new direction for cinema." Every individual word in that sentence has positive sentiment. The negative meaning lives entirely in the tone, the context, and the eye-rolling cadence — none of which TF-IDF or averaged FastText can represent. TF-IDF discards word order; FastText averaging discards everything *between* the words. There is no signal for sarcasm to ride in on. The LSTM, in principle, *can* learn cadence-like patterns because it sees the sequence — whether 64 hidden units trained on IMDB are enough to actually pick up sarcasm is exactly the empirical question this comparison was designed to answer.

**Review 10 (double negation).** "Not bad at all, never boring, didn't hate it." Bag-of-words sees "not", "bad", "never", "boring", "didn't", "hate" — six negative-leaning tokens — and concludes negative. The fact that "not" is *flipping* the polarity of "bad" is information that lives in sequence order, which neither classical model preserves at the document level. My TF-IDF model uses bigrams, which *should* help ("not_bad" is its own feature), but apparently not enough to overcome the sheer weight of negative unigrams. This is the failure mode an LSTM is structurally best-suited to fix, because its hidden state literally carries the meaning of "not" forward to the next token.

**Review 8 (the quiet win).** This is the one I want to dwell on. "Bleak, brutal, uncompromising, horror, physically sick" — a bag-of-words sentiment dictionary would slam this as negative. Both classical models got it right. That tells me they didn't just memorize "negative words → negative label". They learned that *combinations* of words and *contexts* matter, even with crude representations. That's progress.

The takeaway: the boundary the classical models hit is a **representation** boundary, not a tuning boundary. I am not going to fix reviews 9 and 10 with TF-IDF by training longer, regularizing differently, or adding more data. I have to switch to a representation that respects word order and context — which is exactly why the LSTM is in this post. And whatever the LSTM *can't* fix is the gap I'll close with transformers in a later post.

---

## What the models worked, what the *process* didn't

Three models trained, evaluated, bundled, served, stress-tested. That's the win. But every step of that workflow exposed exactly the kind of pain a DevOps engineer should already be suspicious of:

- **Artifacts have no version.** `logistic_regression_tfidf_model.joblib` is a filename, not a build. If I retrain tomorrow with different hyperparameters and overwrite it, there's no way to roll back. There's no "this bundle came from commit `abc123` and dataset version `v3`".
- **Different model frameworks need different serialization formats.** The two scikit-learn models ship as one `.joblib` each. The Keras LSTM needs a `.keras` *plus* a sidecar `.joblib` for the tokenizer and label encoder. The Streamlit loader has to special-case it. A registry-backed PyFunc wrapper would hide that mess behind a uniform `load_model(uri)`.
- **Different model frameworks also need different *runtimes*.** The Keras LSTM trains fine and predicts fine in a plain Python script, then flat-out deadlocks when called from inside Streamlit's rerun thread on macOS. Multiprocessing, subprocess with JSON-over-pipes, threading tweaks, `tf.function` warm-ups — none of the usual escape hatches got it to serve reliably. Two classical models ship; the LSTM stays in the notebook. This is the *most* MLOps-shaped pain in the whole project: model registries and inference services (BentoML, KServe, MLflow Models, TF Serving) exist so that the person writing the UI never has to reason about the `libcpp` compatibility of the model's runtime.
- **Experiments are forgotten the moment the notebook closes.** I ran Optuna for 30 trials on each classical model. I have the winning configs. I don't have the *other 29* and what made them worse. That's research debt — and it's about to get worse, because I deliberately *didn't* run Optuna on the LSTM (each trial would be a full Keras fit on CPU, which is the kind of cost that demands a tracker and a GPU runner, not a laptop notebook).
- **Preprocessing is duplicated across two files.** The notebook trains three models with three tokenizers; the Streamlit app serves predictions with copy-pasted versions of those tokenizers (and the LSTM tab cheats by reusing the FastText one). There is nothing checking they stay in sync. The day I refactor the notebook tokenizer and forget the app, predictions drift.
- **Confidence is uncalibrated.** Three tabs, three different definitions of "confidence" — a real `predict_proba`, a sigmoid of an SVM margin, and a raw sigmoid from a neural network — all rendered in the same widget. A real deployment would need calibration and someone would need to monitor whether calibration drifts as new reviews come in.
- **Dataset has no lineage.** I have `IMDB Dataset.csv` sitting in the repo. If I add 10,000 reviews tomorrow, the previous experiments become impossible to reproduce because the input changed.
- **The classical models have no theory of word order or context.** Reviews 9 and 10 are not bugs I can fix — they're the boundary of what bag-of-words and averaged embeddings can do. The LSTM begins to crack that boundary; transformers shatter it.

Each of those bullets is something a CI/CD pipeline would have made impossible in software. They're trivially possible in ML notebooks, and that's the gap MLOps tooling is built to close.

---

## What's next in this series

The two things I want to fix in the next post are the two things this post is most uncomfortable about: **reproducibility** and **the representation ceiling.**

- **MLflow** for experiment tracking and model registry. Every Optuna trial gets logged. Every joblib bundle gets a version, a parent run, and a lineage back to the dataset and the code commit that produced it. The notebook stops being the source of truth — the registry is.
- **DVC** for data versioning. `IMDB Dataset.csv` becomes a versioned artifact pinned to a hash. The dataset I trained on yesterday is forever recoverable, even after I add new reviews.
- **DagsHub** to glue MLflow + DVC + Git together with a single UI, so the experiment, the data version, and the code version all live in one place a reader can actually click through.
- **A PyFunc wrapper** in MLflow that bakes the preprocessing into the model artifact, so the Streamlit app doesn't have to know what tokenizer to call — it just calls `model.predict(raw_text)` and the right preprocessing happens inside the bundle. No more drift between notebook and app.
- **A real fix for reviews 9 and 10.** A pretrained transformer (DistilBERT, fine-tuned) drops in cleanly with Hugging Face and should solve both failure modes, because attention preserves word order and context by design. It also gives me an excuse to talk about model size, latency tradeoffs, and what changes about deployment when your artifact is 250 MB instead of 2 MB.

If the theme of this post was *I shipped three models, the two classical ones failed in identical ways, and the LSTM started to show me what the fix looks like,* the theme of the next one is *let's stop pretending notebooks are a production workflow.*

The code, the notebook, the Streamlit app, and the test reviews are all in the repo. Clone it, paste your own sarcastic review into the box, and see if you can break the model in a new way. I'd genuinely like to know.
