# Banking77 Customer Message Intent Classification Using NLP

**Student:** Saabiriin Cali Xuseen  
**Course:** NLP Machine Learning Bootcamp  
**Project type:** Multi-class text classification  
**Language:** English  
**Run date:** 2026-12-18

## 1. Problem Statement and Motivation

Online banking customers contact support for many different reasons. A customer may ask about a delayed card, a declined payment, a forgotten passcode, a transfer, a refund or an account-verification request. These messages are short and often use different wording for the same need. Manually reading and routing every message can take time.

This project investigates whether traditional natural-language-processing methods can classify an English customer message into one of the 77 intent categories in the BANKING77 dataset. The intended users are researchers and customer-support teams evaluating message-routing prototypes. The project is not designed to approve transactions, provide financial advice or replace a human support agent.

The research question is: **Which of the tested TF-IDF machine-learning approaches gives the strongest macro-F1 performance when identifying the intent of a BANKING77 customer query?** A secondary question compares unigram features with unigram-and-bigram features while keeping Logistic Regression fixed.

## 2. Dataset and Preprocessing

The project uses BANKING77, introduced by PolyAI. The dataset contains 13,083 English online-banking queries with 77 fine-grained intent labels. The official split contains 10,003 training examples and 3,080 test examples.

The original CSV files contain three columns: `text`, `label`, and `label_text`. The `text` column contains the customer query, while `label_text` contains the human-readable intent category. During preprocessing, `label_text` is renamed to `category` and used as the prediction target. The numeric `label` column is retained in the original CSV files for reference.

The official CSV files are obtained from the PolyAI task-specific-datasets repository. The dataset card identifies the license as Creative Commons Attribution 4.0 International (CC BY 4.0). The project retains the source attribution and cites the original research paper by Casanueva et al. (2020).

The processing script checks the source columns, missing values, duplicate texts, empty messages, number of intent labels and message length. It normalizes repeated whitespace, trims leading and trailing spaces, standardizes category casing, removes empty rows and exact duplicate texts. It also checks for exact text overlap between the official training and test files and removes any overlap from training to avoid direct text leakage. The official test split is kept separate.

The official training data is divided into a training subset and a stratified validation subset using `random_state=7`. All vectorizers are fitted inside their scikit-learn pipelines using training text only. The official test set is not used to choose the model.

**Exploration results from this run:**

- Raw official training rows: 10,003.
- Raw official test rows: 3,080.
- Clean training rows after duplicate and overlap checks: 9,992.
- Clean test rows: 3,079.
- Intent categories: 77.
- Training duplicate texts removed: 4.
- Test duplicate texts removed: 1.
- Cross-split exact text overlap removed from training: 7.
- Median training message length: 10.0 words.
- Training examples per intent after cleaning: 35 to 187.
- Test examples per intent after cleaning: 39 to 40.

The training labels are not perfectly balanced: some intents have relatively few examples, while others have more. This is one reason macro-F1 is more informative than accuracy alone. The official test split is almost evenly represented across intents, with 39–40 examples per class after cleaning.

### 2.1 Text Preparation and Leakage Control

The two supplied CSV files contain `text`, `label`, and `label_text`. The human-readable `label_text` values are used as the prediction target and renamed to `category`; the numeric label ID is kept in the raw CSV files for reference. Text is converted to string, repeated whitespace is collapsed to one space, and leading and trailing spaces are removed. Missing labels, missing text, empty messages and exact duplicate messages are removed. The cleaning script then checks for exact text appearing in both splits and removes the overlapping training copy, leaving the official test messages isolated.

A stratified validation set is created from the cleaned official training data. In this run, 7,993 messages were used for fitting candidate models and 1,999 for validation, while 3,079 official test messages remained held out. Stratification keeps the relative frequency of the 77 intent labels similar across the fitting and validation subsets. The TF-IDF vectorizer is part of each scikit-learn pipeline, so it learns its vocabulary and inverse-document frequencies from the fitting text only. Validation and test messages are transformed using that already-fitted vectorizer; they do not influence vocabulary construction.

## 3. Approaches

All approaches use the same cleaned official training data, stratified validation subset and official test set.

### 3.1 TF-IDF and Multinomial Naive Bayes

Multinomial Naive Bayes estimates the likelihood of words and phrases for each class and applies Bayes' rule to select an intent. It is an efficient baseline for text classification. This project uses TF-IDF features with unigrams and bigrams and `alpha=0.5` smoothing.

### 3.2 TF-IDF and Logistic Regression

Logistic Regression learns weights that map the sparse TF-IDF representation to the 77 intent classes. It is a strong linear approach for multi-class text classification. The model uses unigram and bigram features, `alpha=0.25`, and a maximum of 1,500 iterations. This regularization setting is equivalent to the previous `C=4.0` parameterization.

### 3.3 TF-IDF and Linear SVC

Linear Support Vector Classification learns separating hyperplanes between the intent classes. It is suitable for high-dimensional sparse text data and provides a distinct linear-margin approach. It uses the same unigram-and-bigram TF-IDF representation.

### 3.4 Preprocessing Comparison: Unigrams versus Bigrams

A second Logistic Regression pipeline uses unigram-only TF-IDF features. Comparing it with the unigram-and-bigram Logistic Regression model isolates the effect of including two-word phrases while keeping the classifier, data and split unchanged.

### 3.5 Shared TF-IDF Settings and Fair Comparison

The standard vectorizer lowercases the text, strips accents, uses `min_df=2`, applies sublinear term frequency and limits the vocabulary to at most 100,000 features. The main representation includes unigrams and bigrams (`ngram_range=(1, 2)`). The unigram-only comparison changes only the n-gram range to `(1, 1)`. All candidate models use the same fitting, validation and official test records. Naive Bayes uses `alpha=0.5`, Logistic Regression uses `alpha=0.25` and a maximum of 1,500 iterations, and Linear SVC uses `C=1.0`.

## 4. Results and Discussion

The best model is selected using **validation macro-F1**, with validation accuracy used only to break an exact tie. Macro-F1 calculates the F1 score separately for every intent and averages the scores equally. This helps prevent the largest classes from dominating the model-selection criterion. The official test set is not used for model selection.

**Validation comparison:**

| Approach | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | Weighted-F1 |
|:--|--:|--:|--:|--:|--:|
| Logistic Regression (unigrams only) | 0.8739 | 0.8826 | 0.8674 | 0.8708 | 0.8740 |
| Logistic Regression (word + bigram TF-IDF) | 0.8704 | 0.8796 | 0.8639 | 0.8677 | 0.8705 |
| Linear SVC | 0.8694 | 0.8731 | 0.8641 | 0.8654 | 0.8693 |
| Multinomial Naive Bayes | 0.8124 | 0.8396 | 0.7838 | 0.7916 | 0.8072 |

**Official test comparison:**

| Approach | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | Weighted-F1 |
|:--|--:|--:|--:|--:|--:|
| Logistic Regression (unigrams only) | 0.8990 | 0.9040 | 0.8990 | 0.8993 | 0.8993 |
| Linear SVC | 0.8902 | 0.8939 | 0.8902 | 0.8902 | 0.8902 |
| Logistic Regression (word + bigram TF-IDF) | 0.8870 | 0.8924 | 0.8870 | 0.8873 | 0.8873 |
| Multinomial Naive Bayes | 0.8236 | 0.8487 | 0.8236 | 0.8155 | 0.8155 |

The selected approach was **Logistic Regression (unigrams only)**, with validation macro-F1 of **0.8708**. Its official test metrics were accuracy **0.8990**, macro-precision **0.9040**, macro-recall **0.8990**, macro-F1 **0.8993**, and weighted-F1 **0.8993**.

The unigram-versus-bigram comparison shows that unigram-only Logistic Regression performed better in this run. Its validation macro-F1 was higher by 0.0032, and its official test macro-F1 was higher by 0.0120 than the bigram Logistic Regression pipeline. This suggests that the additional two-word features did not improve generalization on this dataset under the tested settings. One possible explanation is that bigrams create a larger, sparser feature space; some phrases may occur too infrequently to add reliable evidence. This is an interpretation of the observed comparison, not proof that bigrams are generally worse.

Naive Bayes was the weakest of the four approaches by test macro-F1 in this experiment. Its conditional-independence assumption and word likelihood estimates provide a fast baseline, but the two linear classifiers were better able to use the TF-IDF feature patterns for these fine-grained categories. Linear SVC was competitive, while unigram Logistic Regression achieved the strongest validation and test macro-F1.

The selected model achieved a test accuracy of 0.8990, meaning that it classified approximately 89.9% of the held-out messages correctly. It still made 311 errors, so it should be viewed as a helpful routing prototype rather than a perfect classifier. The similarity between macro-F1 and weighted-F1 on the test set is consistent with the near-even test representation across the 77 categories.

### 4.1 Per-Class Evaluation and Confusion Matrix

The classification report provides precision, recall, F1-score and support for each of the 77 intent categories. These results are saved in `results/best_model_classification_report.csv`.

The confusion matrix provides a visual comparison between the actual and predicted intent categories. It helps identify which intents are frequently confused by the model. The confusion matrix is saved in `results/confusion_matrix.png`.

**Figure 1. Confusion matrix for the selected Logistic Regression model.**

![Confusion Matrix](results/confusion_matrix.png)

## 5. Error Analysis and New Examples

The best model made **311** mistakes on the official test set of **3,079** messages. The following are the first five error examples:

1. **True:** `card_arrival`; **Predicted:** `card_not_working`; **Text:** How do I locate my card?
2. **True:** `card_arrival`; **Predicted:** `card_delivery_estimate`; **Text:** When will I get my card?
3. **True:** `card_arrival`; **Predicted:** `card_delivery_estimate`; **Text:** How long does a card delivery take?
4. **True:** `card_arrival`; **Predicted:** `card_delivery_estimate`; **Text:** How do I know when my card will arrive?
5. **True:** `exchange_rate`; **Predicted:** `exchange_charge`; **Text:** Is it a good time to exchange?

The examples show a repeated pattern: card-arrival questions can be confused with card-function or delivery-estimate questions because they share words such as “card”, “get”, “locate” and “delivery”. The exchange-rate example was predicted as an exchange-charge intent, another pair of closely related financial topics. These errors suggest that some messages need more context than a short sentence provides. A practical improvement would be to add a human review option for low-confidence predictions and to collect additional examples for confusing pairs. The full error list is saved in `results/error_analysis.csv`.

The model was also tested on three new messages written for this project, not copied from the dataset:

1. **Message:** My card payment was declined. **Prediction:** `declined_card_payment`
2. **Message:** I need to change the PIN for my bank card before I travel. **Prediction:** `change_pin`
3. **Message:** A transfer I sent yesterday has not reached the person I paid. **Prediction:** `transfer_not_received_by_recipient`

These examples illustrate the intended use: the system reads a short customer query and proposes a routing label. They are sanity checks only and do not replace the official held-out test evaluation. The model may give a plausible but incorrect label for a message whose wording differs from the training examples.

## 6. Limitations and Lessons Learned

BANKING77 is English-only and focused on online banking. It does not cover every bank, country, language, customer group or financial product. A message may be ambiguous or contain more than one request, while the dataset assigns one label. The examples also reflect the original collection period and may not represent every current customer-support topic.

Traditional TF-IDF models mainly learn word and phrase patterns. They may struggle with unusual wording, spelling errors, missing context, new products or intents that are not represented in training data. The predictions should therefore be treated as support for message routing, not as final decisions. A production system would need current data, privacy safeguards, monitoring and human review for uncertain or high-impact cases.

One important lesson is that accuracy alone is not enough for a 77-class classification problem. Macro-F1, per-class metrics, the confusion matrix and individual error examples provide a more balanced picture. Another lesson is that validation-based model selection helps preserve the official test set as an independent evaluation.

## References

1. Casanueva, I., Temčinas, T., Gerz, D., Henderson, M., & Vulić, I. (2020). *Efficient Intent Detection with Dual Sentence Encoders*. Proceedings of the 2nd Workshop on Natural Language Processing for Conversational AI, 38–45. Association for Computational Linguistics. https://doi.org/10.18653/v1/2020.nlp4convai.5

2. PolyAI. (2020). *BANKING77 Dataset*. GitHub. https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data

3. Hugging Face. (n.d.). *PolyAI/BANKING77 Dataset Card*. https://huggingface.co/datasets/PolyAI/banking77

4. scikit-learn developers. (n.d.). *Feature extraction: text feature extraction*. https://scikit-learn.org/stable/modules/feature_extraction.html

5. scikit-learn developers. (n.d.). *Model evaluation: quantifying the quality of predictions*. https://scikit-learn.org/stable/modules/model_evaluation.html