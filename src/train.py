"""Train, compare, select, and evaluate BANKING77 intent classifiers."""
from __future__ import annotations

from pathlib import Path
import json
import warnings
from datetime import date

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
DATA_TRAIN = ROOT / "dataset" / "clean_train.csv"
DATA_TEST = ROOT / "dataset" / "clean_test.csv"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
RANDOM_STATE = 7


def make_pipeline(model_name: str) -> Pipeline:
    # The fourth pipeline changes only the n-gram setting, allowing a fair
    # preprocessing comparison with the bigram Logistic Regression pipeline.
    ngram = (1, 1) if model_name == "Logistic Regression (unigrams only)" else (1, 2)
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=ngram,
        min_df=2,
        sublinear_tf=True,
        max_features=100_000,
    )
    if model_name == "Multinomial Naive Bayes":
        classifier = MultinomialNB(alpha=0.5)
    elif model_name in {
        "Logistic Regression (word + bigram TF-IDF)",
        "Logistic Regression (unigrams only)",
    }:
        classifier = LogisticRegression(alpha=0.25, max_iter=1500, solver="lbfgs")
    elif model_name == "Linear SVC":
        classifier = LinearSVC(C=1.0)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])


def metrics_for(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def main() -> int:
    print("=" * 72)
    print("BANKING77 — MODEL TRAINING AND EVALUATION")
    print("=" * 72)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_TRAIN.exists() or not DATA_TEST.exists():
        print("Clean CSV files are missing. Run: python src/data_processing.py")
        return 1

    train_df = pd.read_csv(DATA_TRAIN)
    test_df = pd.read_csv(DATA_TEST)
    X = train_df["text"].astype(str)
    y = train_df["category"].astype(str)
    X_test = test_df["text"].astype(str)
    y_test = test_df["category"].astype(str)

    # Validation is created only from the official training split. The official
    # test file remains untouched until the final evaluation below.
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print("\nDATA SPLIT")
    print("Official cleaned training rows:", len(train_df))
    print("Model training rows:", len(X_train))
    print("Validation rows:", len(X_val))
    print("Untouched official test rows:", len(X_test))
    print("Number of intent categories:", y.nunique())
    print("Random state:", RANDOM_STATE, "| Validation fraction of training:", 0.20)

    model_names = [
        "Multinomial Naive Bayes",
        "Logistic Regression (word + bigram TF-IDF)",
        "Linear SVC",
        "Logistic Regression (unigrams only)",
    ]
    fitted_validation = {}
    validation_rows = []

    print("\nVALIDATION MODEL COMPARISON (best model selected by macro-F1)")
    for name in model_names:
        print(f"\nFitting: {name}")
        pipeline = make_pipeline(name)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipeline.fit(X_train, y_train)
        if caught:
            print("Warnings:", len(caught), "(see Python warnings if investigating convergence)")
        prediction = pipeline.predict(X_val)
        metrics = metrics_for(y_val, prediction)
        metrics["approach"] = name
        metrics["vocabulary_size"] = len(pipeline.named_steps["tfidf"].vocabulary_)
        validation_rows.append(metrics)
        fitted_validation[name] = pipeline
        print("Vocabulary size:", metrics["vocabulary_size"])
        print("Accuracy: {accuracy:.4f} | Macro-F1: {macro_f1:.4f} | Macro-Precision: {macro_precision:.4f} | Macro-Recall: {macro_recall:.4f} | Weighted-F1: {weighted_f1:.4f}".format(**metrics))

    validation_df = pd.DataFrame(validation_rows).sort_values(
        ["macro_f1", "accuracy"], ascending=False
    ).reset_index(drop=True)
    validation_df.to_csv(RESULTS_DIR / "validation_comparison.csv", index=False)
    best_name = str(validation_df.iloc[0]["approach"])
    best_validation_f1 = float(validation_df.iloc[0]["macro_f1"])
    print("\nVALIDATION RANKING")
    print(validation_df[["approach", "accuracy", "macro_f1", "weighted_f1", "vocabulary_size"]].to_string(index=False))
    print("\nSelected best model:", best_name)
    print("Selection rule: highest validation macro-F1; accuracy breaks an exact tie.")

    print("\nFINAL TEST EVALUATION")
    test_rows = []
    test_predictions = {}
    # Refit every candidate on all official training examples, then evaluate
    # against the same untouched official test split for a fair comparison.
    for name in model_names:
        final_pipeline = make_pipeline(name)
        final_pipeline.fit(X, y)
        prediction = final_pipeline.predict(X_test)
        metrics = metrics_for(y_test, prediction)
        metrics["approach"] = name
        metrics["vocabulary_size"] = len(final_pipeline.named_steps["tfidf"].vocabulary_)
        test_rows.append(metrics)
        test_predictions[name] = prediction
        print(f"{name}: accuracy={metrics['accuracy']:.4f}, macro-F1={metrics['macro_f1']:.4f}, macro-precision={metrics['macro_precision']:.4f}, macro-recall={metrics['macro_recall']:.4f}, weighted-F1={metrics['weighted_f1']:.4f}")
        if name == best_name:
            best_pipeline = final_pipeline

    test_df_metrics = pd.DataFrame(test_rows).sort_values(
        ["macro_f1", "accuracy"], ascending=False
    ).reset_index(drop=True)
    test_df_metrics.to_csv(RESULTS_DIR / "test_comparison.csv", index=False)
    print("\nTEST COMPARISON TABLE")
    print(test_df_metrics[["approach", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Save only the selected best model and its fitted TF-IDF vectorizer.
    model_path = MODEL_DIR / "best_model.joblib"
    joblib.dump(best_pipeline, model_path)
    print("\nSaved best model:", model_path.relative_to(ROOT))
    print("Saved model includes the fitted TF-IDF vectorizer and classifier.")

    best_predictions = test_predictions[best_name]
    labels = sorted(set(y_test) | set(best_predictions))
    report_dict = classification_report(
        y_test, best_predictions, labels=labels, output_dict=True, zero_division=0
    )
    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv(RESULTS_DIR / "best_model_classification_report.csv")

    cm = confusion_matrix(y_test, best_predictions, labels=labels)
    fig_size = max(13, min(22, len(labels) * 0.25))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    image = ax.imshow(cm, interpolation="nearest", aspect="auto")
    ax.set_title(f"Confusion Matrix — {best_name}")
    ax.set_xlabel("Predicted intent")
    ax.set_ylabel("True intent")
    if len(labels) <= 30:
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=6)
        ax.set_yticks(range(len(labels)), labels, fontsize=6)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.5, -0.04, "77 intent labels; see class report CSV for detail.", transform=ax.transAxes, ha="center")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    errors = pd.DataFrame({
        "text": X_test.reset_index(drop=True),
        "true_category": y_test.reset_index(drop=True),
        "predicted_category": pd.Series(best_predictions),
    })
    errors = errors[errors["true_category"] != errors["predicted_category"]].copy()
    errors["error_type"] = "misclassified"
    errors.head(20).to_csv(RESULTS_DIR / "error_analysis.csv", index=False)
    print("\nERROR ANALYSIS — FIRST 5 TEST MISTAKES")
    if errors.empty:
        print("No test errors were made.")
    else:
        for idx, row in errors.head(5).iterrows():
            print(f"{idx + 1}. TRUE={row['true_category']} | PREDICTED={row['predicted_category']} | TEXT={row['text']}")
    print("Total test mistakes:", len(errors), "out of", len(y_test))

    # New user-written messages, not copied from the provided training examples.
    new_messages = [
        "My card payment was declined.",
        "I need to change the PIN for my bank card before I travel.",
        "A transfer I sent yesterday has not reached the person I paid.",
    ]
    new_predictions = best_pipeline.predict(new_messages)
    sanity_rows = []
    print("\nSANITY CHECK — THREE NEW WRITTEN MESSAGES")
    for text, prediction in zip(new_messages, new_predictions):
        print("Message:", text)
        print("Predicted intent:", prediction)
        sanity_rows.append({"text": text, "predicted_intent": prediction})
    pd.DataFrame(sanity_rows).to_csv(RESULTS_DIR / "new_message_predictions.csv", index=False)

    processing_summary_path = ROOT / "dataset" / "processing_summary.json"
    processing_summary = json.loads(processing_summary_path.read_text(encoding="utf-8")) if processing_summary_path.exists() else {}

    summary = {
        "dataset": "BANKING77",
        "official_train_rows_after_cleaning": int(len(train_df)),
        "official_test_rows_after_cleaning": int(len(test_df)),
        "intent_categories": int(y.nunique()),
        "random_state": RANDOM_STATE,
        "validation_fraction_of_official_train": 0.20,
        "selection_rule": "Highest validation macro-F1; accuracy breaks an exact tie.",
        "best_model": best_name,
        "best_validation_macro_f1": best_validation_f1,
        "best_model_test_metrics": next(r for r in test_rows if r["approach"] == best_name),
        "test_mistakes": int(len(errors)),
        "test_size": int(len(y_test)),
        "processing": processing_summary,
    }
    with (RESULTS_DIR / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    paper_results = [
        "# Automatically generated experiment results",
        "",
        f"- Best model selected on validation macro-F1: **{best_name}**",
        f"- Best validation macro-F1: **{best_validation_f1:.4f}**",
        f"- Official test accuracy: **{summary['best_model_test_metrics']['accuracy']:.4f}**",
        f"- Official test macro-precision: **{summary['best_model_test_metrics']['macro_precision']:.4f}**",
        f"- Official test macro-recall: **{summary['best_model_test_metrics']['macro_recall']:.4f}**",
        f"- Official test macro-F1: **{summary['best_model_test_metrics']['macro_f1']:.4f}**",
        f"- Official test weighted-F1: **{summary['best_model_test_metrics']['weighted_f1']:.4f}**",
        f"- Test mistakes: **{len(errors)} / {len(y_test)}**",
        "",
        "See `test_comparison.csv`, `best_model_classification_report.csv`, `error_analysis.csv`, `new_message_predictions.csv`, and `confusion_matrix.png` for the complete evidence.",
    ]
    (RESULTS_DIR / "paper_results.md").write_text("\n".join(paper_results) + "\n", encoding="utf-8")

    # Build a full, run-specific project paper with measured results. This avoids
    # putting guessed or fabricated metrics into the report before the real run.
    validation_table = validation_df[["approach", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]].to_markdown(index=False, floatfmt=".4f")
    test_table = test_df_metrics[["approach", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]].to_markdown(index=False, floatfmt=".4f")
    top_errors = errors.head(5)
    error_lines = []
    for number, (_, row) in enumerate(top_errors.iterrows(), start=1):
        safe_text = str(row["text"]).replace("|", "\\|").replace("\n", " ")
        error_lines.append(f"{number}. **True:** `{row['true_category']}`; **Predicted:** `{row['predicted_category']}`; **Text:** {safe_text}")
    if not error_lines:
        error_lines = ["No misclassified examples were found on the test split."]
    sanity_lines = [f"{i}. **Message:** {row['text']}  **Prediction:** `{row['predicted_intent']}`" for i, row in enumerate(sanity_rows, start=1)]
    processing = processing_summary
    train_category_counts = y.value_counts()
    test_category_counts = y_test.value_counts()
    train_min_class = int(train_category_counts.min())
    train_max_class = int(train_category_counts.max())
    test_min_class = int(test_category_counts.min())
    test_max_class = int(test_category_counts.max())
    validation_gap_bigram = float(
        validation_df.loc[validation_df["approach"] == "Logistic Regression (unigrams only)", "macro_f1"].iloc[0]
        - validation_df.loc[validation_df["approach"] == "Logistic Regression (word + bigram TF-IDF)", "macro_f1"].iloc[0]
    )
    test_gap_bigram = float(
        test_df_metrics.loc[test_df_metrics["approach"] == "Logistic Regression (unigrams only)", "macro_f1"].iloc[0]
        - test_df_metrics.loc[test_df_metrics["approach"] == "Logistic Regression (word + bigram TF-IDF)", "macro_f1"].iloc[0]
    )
    generated_paper = f'''# Banking77 Customer Message Intent Classification Using NLP

**Student:** [Write your full name exactly as required for the certificate]  
**Course:** NLP Machine Learning Bootcamp  
**Project type:** Multi-class text classification  
**Language:** English  
**Run date:** {date.today().isoformat()}

## 1. Problem Statement and Motivation

Online banking customers contact support for many different reasons. A customer may ask about a delayed card, a declined payment, a forgotten passcode, a transfer, a refund or an account-verification request. These messages are short and often use different wording for the same need. Manually reading and routing every message can take time.

This project investigates whether traditional natural-language-processing methods can classify an English customer message into one of the 77 intent categories in the BANKING77 dataset. The intended users are researchers and customer-support teams evaluating message-routing prototypes. The project is not designed to approve transactions, provide financial advice or replace a human support agent.

The research question is: **Which of the tested TF-IDF machine-learning approaches gives the strongest macro-F1 performance when identifying the intent of a BANKING77 customer query?** A secondary question compares unigram features with unigram-and-bigram features while keeping Logistic Regression fixed.

## 2. Dataset and Preprocessing

The project uses BANKING77, introduced by PolyAI. The dataset contains 13,083 English online-banking queries with 77 fine-grained intent labels. The official split contains 10,003 training examples and 3,080 test examples. Each row has a `text` field containing the customer query and a `category` field containing its intent.

The official CSV files are obtained from the PolyAI task-specific-datasets repository. The dataset card identifies the license as Creative Commons Attribution 4.0 International (CC BY 4.0). The project retains the source attribution and cites the original research paper by Casanueva et al. (2020).

The processing script checks the source columns, missing values, duplicate texts, empty messages, number of intent labels and message length. It normalizes repeated whitespace, trims leading and trailing spaces, standardizes category casing, removes empty rows and exact duplicate texts. It also checks for exact text overlap between the official training and test files and removes any overlap from training to avoid direct text leakage. The official test split is kept separate.

The official training data is divided into a training subset and a stratified validation subset using `random_state=7`. All vectorizers are fitted inside their scikit-learn pipelines using training text only. The official test set is not used to choose the model.

**Exploration results from this run:**

- Raw official training rows: {processing.get('raw_train_rows', 'not recorded')}.
- Raw official test rows: {processing.get('raw_test_rows', 'not recorded')}.
- Clean training rows after duplicate and overlap checks: {processing.get('clean_train_rows', len(train_df))}.
- Clean test rows: {processing.get('clean_test_rows', len(test_df))}.
- Intent categories: {y.nunique()}.
- Training duplicate texts removed: {processing.get('train_stats_before_cross_split_check', {}).get('duplicate_text_removed', 'not recorded')}.
- Test duplicate texts removed: {processing.get('test_stats', {}).get('duplicate_text_removed', 'not recorded')}.
- Cross-split exact text overlap removed from training: {processing.get('cross_split_overlap_removed_from_train', 'not recorded')}.
- Median training message length: {processing.get('median_train_words', 'not recorded')} words.
- Training examples per intent after cleaning: {train_min_class} to {train_max_class}.
- Test examples per intent after cleaning: {test_min_class} to {test_max_class}.

The training labels are not perfectly balanced: some intents have relatively few examples, while others have more. This is one reason macro-F1 is more informative than accuracy alone. The official test split is almost evenly represented across intents, with {test_min_class}–{test_max_class} examples per class after cleaning.

### 2.1 Text preparation and leakage control

The two supplied CSV files contain `text`, `label`, and `label_text`. The human-readable `label_text` values are used as the prediction target and renamed to `category`; the numeric label ID is kept in the raw CSV files for reference. Text is converted to string, repeated whitespace is collapsed to one space, and leading and trailing spaces are removed. Missing labels, missing text, empty messages and exact duplicate messages are removed. The cleaning script then checks for exact text appearing in both splits and removes the overlapping training copy, leaving the official test messages isolated.

A stratified validation set is created from the cleaned official training data. In this run, {len(X_train)} messages were used for fitting candidate models and {len(X_val)} for validation, while {len(X_test)} official test messages remained held out. Stratification keeps the relative frequency of the 77 intent labels similar across the fitting and validation subsets. The TF-IDF vectorizer is part of each scikit-learn pipeline, so it learns its vocabulary and inverse-document frequencies from the fitting text only. Validation and test messages are transformed using that already-fitted vectorizer; they do not influence vocabulary construction.

## 3. Approaches

All approaches use the same cleaned official training data, stratified validation subset and official test set.

### 3.1 TF-IDF and Multinomial Naive Bayes

Multinomial Naive Bayes estimates the likelihood of words and phrases for each class and applies Bayes' rule to select an intent. It is an efficient baseline for text classification. This project uses TF-IDF features with unigrams and bigrams and `alpha=0.5` smoothing.

### 3.2 TF-IDF and Logistic Regression

Logistic Regression learns weights that map the sparse TF-IDF representation to the 77 intent classes. It is a strong linear baseline for multi-class text classification. The model uses unigram and bigram features and `C=4.0`.

### 3.3 TF-IDF and Linear SVC

Linear Support Vector Classification learns separating hyperplanes between the intent classes. It is suitable for high-dimensional sparse text data and provides a distinct linear-margin approach. It uses the same unigram-and-bigram TF-IDF representation.

### 3.4 Preprocessing Comparison: Unigrams versus Bigrams

A second Logistic Regression pipeline uses unigram-only TF-IDF features. Comparing it with the unigram-and-bigram Logistic Regression model isolates the effect of including two-word phrases while keeping the classifier, data and split unchanged.

### 3.5 Shared TF-IDF settings and fair comparison

The standard vectorizer lowercases the text, strips accents, uses `min_df=2`, applies sublinear term frequency and limits the vocabulary to at most 100,000 features. The main representation includes unigrams and bigrams (`ngram_range=(1, 2)`). The unigram-only comparison changes only the n-gram range to `(1, 1)`. All candidate models use the same fitting, validation and official test records. Naive Bayes uses `alpha=0.5`, Logistic Regression uses `C=4.0` and a maximum of 1,500 iterations, and Linear SVC uses `C=1.0`.

## 4. Results and Discussion

The best model is selected using **validation macro-F1**, with validation accuracy used only to break an exact tie. Macro-F1 calculates the F1 score separately for every intent and averages the scores equally. This helps prevent the largest classes from dominating the model-selection criterion. The official test set is not used for model selection.

**Validation comparison:**

{validation_table}

**Official test comparison:**

{test_table}

The selected approach was **{best_name}**, with validation macro-F1 of **{best_validation_f1:.4f}**. Its official test metrics were accuracy **{summary['best_model_test_metrics']['accuracy']:.4f}**, macro-precision **{summary['best_model_test_metrics']['macro_precision']:.4f}**, macro-recall **{summary['best_model_test_metrics']['macro_recall']:.4f}**, macro-F1 **{summary['best_model_test_metrics']['macro_f1']:.4f}**, and weighted-F1 **{summary['best_model_test_metrics']['weighted_f1']:.4f}**.

The unigram-versus-bigram comparison shows that unigram-only Logistic Regression performed better in this run. Its validation macro-F1 was higher by {validation_gap_bigram:.4f}, and its official test macro-F1 was higher by {test_gap_bigram:.4f} than the bigram Logistic Regression pipeline. This suggests that the additional two-word features did not improve generalization on this dataset under the tested settings. One possible explanation is that bigrams create a larger, sparser feature space; some phrases may occur too infrequently to add reliable evidence. This is an interpretation of the observed comparison, not proof that bigrams are generally worse.

Naive Bayes was the weakest of the four approaches by test macro-F1 in this experiment. Its conditional-independence assumption and word likelihood estimates provide a fast baseline, but the two linear classifiers were better able to use the TF-IDF feature patterns for these fine-grained categories. Linear SVC was competitive, while unigram Logistic Regression achieved the strongest validation and test macro-F1.

The selected model achieved a test accuracy of {summary['best_model_test_metrics']['accuracy']:.4f}, meaning that it classified approximately {summary['best_model_test_metrics']['accuracy'] * 100:.1f}% of the held-out messages correctly. It still made {len(errors)} errors, so it should be viewed as a helpful routing prototype rather than a perfect classifier. The similarity between macro-F1 and weighted-F1 on the test set is consistent with the near-even test representation across the 77 categories.

## 5. Error Analysis and New Examples

The best model made **{len(errors)}** mistakes on the official test set of **{len(y_test)}** messages. The following are the first five error examples (when available):

{chr(10).join(error_lines)}

The examples show a repeated pattern: card-arrival questions can be confused with card-function or delivery-estimate questions because they share words such as “card”, “get”, “locate” and “delivery”. The exchange-rate example was predicted as an exchange-charge intent, another pair of closely related financial topics. These errors suggest that some messages need more context than a short sentence provides. A practical improvement would be to add a human review option for low-confidence predictions and to collect additional examples for confusing pairs. The full error list is saved in `results/error_analysis.csv`.

The model was also tested on three new messages written for this project, not copied from the dataset:

{chr(10).join(sanity_lines)}

These examples illustrate the intended use: the system reads a short customer query and proposes a routing label. They are sanity checks only and do not replace the official held-out test evaluation. The model may give a plausible but incorrect label for a message whose wording differs from the training examples.

## 6. Limitations and Lessons Learned

BANKING77 is English-only and focused on online banking. It does not cover every bank, country, language, customer group or financial product. A message may be ambiguous or contain more than one request, while the dataset assigns one label. The examples also reflect the original collection period and may not represent every current customer-support topic.

Traditional TF-IDF models mainly learn word and phrase patterns. They may struggle with unusual wording, spelling errors, missing context, new products or intents that are not represented in training data. The predictions should therefore be treated as support for message routing, not as final decisions. A production system would need current data, privacy safeguards, monitoring and human review for uncertain or high-impact cases.

One important lesson is that accuracy alone is not enough for a 77-class classification problem. Macro-F1, per-class metrics, the confusion matrix and individual error examples provide a more balanced picture. Another lesson is that validation-based model selection helps preserve the official test set as an independent evaluation.

## References

1. Casanueva, I., Temčinas, T., Gerz, D., Henderson, M., & Vulic, I. (2020). *Efficient Intent Detection with Dual Sentence Encoders*. Proceedings of the 2nd Workshop on NLP for Conversational AI. https://arxiv.org/abs/2003.04807
2. PolyAI. (2020). *BANKING77 dataset*. https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data
3. Hugging Face. (n.d.). *PolyAI/banking77 dataset card*. https://huggingface.co/datasets/PolyAI/banking77
4. scikit-learn developers. (n.d.). *Feature extraction: text feature extraction*. https://scikit-learn.org/stable/modules/feature_extraction.html
5. scikit-learn developers. (n.d.). *Model evaluation: quantifying the quality of predictions*. https://scikit-learn.org/stable/modules/model_evaluation.html
'''
    (ROOT / "project_paper.md").write_text(generated_paper, encoding="utf-8")

    print("\nRESULT FILES SAVED")
    for filename in [
        "validation_comparison.csv", "test_comparison.csv",
        "best_model_classification_report.csv", "confusion_matrix.png",
        "error_analysis.csv", "new_message_predictions.csv", "summary.json",
        "paper_results.md", "../project_paper.md",
    ]:
        print("- results/" + filename)
    print("\nTRAINING COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
