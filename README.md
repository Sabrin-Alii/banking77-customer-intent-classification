# Banking77 Customer Message Intent Classification Using NLP

**Student:** Saabiriin Cali Xuseen  
**Course:** NLP Machine Learning Bootcamp  
**Project Type:** Multi-class Text Classification  
**Language:** English

## Project Overview

This project uses Natural Language Processing (NLP) and machine learning to classify short online-banking customer messages into one of 77 customer-support intent categories.

For example, a customer may ask about a delayed bank card, a declined payment, a forgotten PIN, a transfer or a refund. The model reads the message and predicts the most likely intent category. This type of system could help customer-support teams organize and route incoming messages.

The project compares four TF-IDF-based approaches and selects the best model using validation Macro-F1.

## Dataset

The project uses the **BANKING77** dataset introduced by PolyAI.

- Total original messages: 13,083
- Training examples: 10,003
- Test examples: 3,080
- Intent categories: 77
- Language: English
- Text column: `text`
- Target column: `category` (created from the original `label_text` column)

The original CSV files contain `text`, `label`, and `label_text`. During preprocessing, `label_text` is renamed to `category` and used as the prediction target.

**Dataset source:** [PolyAI BANKING77 on GitHub](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data)

**Dataset card:** [BANKING77 on Hugging Face](https://huggingface.co/datasets/PolyAI/banking77)

**License:** Creative Commons Attribution 4.0 International (CC BY 4.0). PolyAI is credited as the dataset source, and the original research paper is cited below.

The separately supplied `dev.csv` was not included because it was an exact duplicate of `test.csv`.

## Data Cleaning and Preprocessing

The data-processing script performs the following steps:

1. Loads the official training and test CSV files.
2. Checks missing values, duplicate texts, empty messages and category counts.
3. Normalizes whitespace and removes leading and trailing spaces.
4. Removes empty messages and duplicate texts.
5. Checks for exact text overlap between training and test data and removes overlapping copies from training.
6. Converts the human-readable `label_text` column into the `category` target column.

The cleaning results from the completed run were:

| Data | Original rows | Clean rows |
|---|---:|---:|
| Training | 10,003 | 9,992 |
| Test | 3,080 | 3,079 |
| **Total** | **13,083** | **13,071** |

The cleaned data contains all 77 intent categories.

The cleaned official training data was divided into a fitting subset and a stratified validation subset using `random_state=7`. The official test set remained separate and was not used to select the best model.

## Approaches Compared

Four approaches were trained and evaluated on the same data split:

1. **TF-IDF (unigrams and bigrams) + Multinomial Naive Bayes**
2. **TF-IDF (unigrams and bigrams) + Logistic Regression**
3. **TF-IDF (unigrams and bigrams) + Linear SVC**
4. **TF-IDF (unigrams only) + Logistic Regression**

The fourth approach compares unigram features with unigram-and-bigram features while keeping Logistic Regression as the classifier.

The standard TF-IDF settings include lowercasing, `min_df=2`, sublinear term frequency and a maximum vocabulary size of 100,000 features. Multinomial Naive Bayes uses `alpha=0.5`. Logistic Regression uses `alpha=0.25` and `max_iter=1500`. Linear SVC uses `C=1.0`.

## Model Comparison

The best model was selected using the highest **validation Macro-F1**. The official test set was kept separate for final evaluation.

| Approach | Validation Macro-F1 | Test Accuracy | Test Macro-F1 |
|---|---:|---:|---:|
| Naive Bayes | 0.7916 | 0.8236 | 0.8155 |
| Logistic Regression (unigrams + bigrams) | 0.8677 | 0.8870 | 0.8873 |
| Linear SVC | 0.8654 | 0.8902 | 0.8902 |
| Logistic Regression (unigrams only) | **0.8708** | **0.8990** | **0.8993** |

### Selected Best Model

**TF-IDF (unigrams only) + Logistic Regression**

This model achieved the highest validation Macro-F1 of **0.8708**, so it was selected before evaluating the official test set.

Its final test results were:

- Accuracy: **0.8990**
- Macro-Precision: **0.9040**
- Macro-Recall: **0.8990**
- Macro-F1: **0.8993**
- Weighted-F1: **0.8993**

The results indicate that unigram-only Logistic Regression performed best among the tested approaches on this dataset and under the selected settings.

## Evaluation and Error Analysis

The selected model made 311 mistakes out of 3,079 official test messages. Several mistakes involved similar customer intentions, such as card-arrival questions being confused with card-delivery estimates or card-function problems.

The project includes:

- A validation comparison table.
- An official test comparison table.
- A classification report for all 77 categories.
- A confusion matrix.
- An error-analysis file containing incorrect predictions.
- Predictions for three new messages written for this project.

The confusion matrix is available at `results/confusion_matrix.png`, and the full error list is available at `results/error_analysis.csv`.

## Example Predictions

The selected model was tested on three new messages that were written for this project:

| New customer message | Predicted intent |
|---|---|
| My card payment was declined. | `declined_card_payment` |
| I need to change the PIN for my bank card before I travel. | `change_pin` |
| A transfer I sent yesterday has not reached the person I paid. | `transfer_not_received_by_recipient` |

These examples are sanity checks and do not replace the official test evaluation.

## Project Structure

```text
Banking77_NLP_Project/
│
├── README.md
├── START_HERE_SOMALI.md
├── project_paper.md
├── requirements.txt
├── run_all.py
│
├── dataset/
│   ├── train.csv
│   ├── test.csv
│   ├── clean_train.csv
│   ├── clean_test.csv
│   ├── banking77_clean.csv
│   └── processing_summary.json
│
├── src/
│   ├── data_processing.py
│   ├── train.py
│   └── predict.py
│
├── models/
│   └── best_model.joblib
│
└── results/
    ├── output.txt
    ├── validation_comparison.csv
    ├── test_comparison.csv
    ├── best_model_classification_report.csv
    ├── confusion_matrix.png
    ├── error_analysis.csv
    ├── new_message_predictions.csv
    ├── summary.json
    └── paper_results.md
```

## Installation and Setup

Python 3.10 or newer is recommended.

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the required packages:

```powershell
python -m pip install -r requirements.txt
```

## Run the Complete Project

From the project root folder, run:

```powershell
python run_all.py
```

The script processes the supplied CSV files, trains and compares the four approaches, selects the best model using validation Macro-F1, evaluates the models on the official test set, saves the best model and writes the full output to `results/output.txt`.

## Predict a New Customer Message

After training, run:

```powershell
python src/predict.py "My card payment was declined even though I have enough money."
```

The saved `models/best_model.joblib` file includes the fitted TF-IDF vectorizer and the selected Logistic Regression classifier.

## Limitations

BANKING77 contains English online-banking messages and may not represent every bank, country, language or customer-support situation. Some intent categories are closely related, so short messages can be difficult to classify correctly.

The model is an educational message-routing prototype. It should support human customer-service staff rather than replace them or make financial decisions.

## Research Reference

Casanueva, I., Temčinas, T., Gerz, D., Henderson, M., & Vulić, I. (2020). *Efficient Intent Detection with Dual Sentence Encoders*. Proceedings of the 2nd Workshop on Natural Language Processing for Conversational AI, 38–45. Association for Computational Linguistics.

https://doi.org/10.18653/v1/2020.nlp4convai.5