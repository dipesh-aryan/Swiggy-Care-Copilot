
# Part C: Text Processing and Ticket Classification Report

## 1. Objective

The objective of Part C is to build a customer support ticket classification system using traditional NLP techniques and a neural network.

The system classifies customer tickets into six categories:

- refund_status
- wrong_or_missing_item
- payment_failure
- late_delivery
- app_or_account
- food_quality

A total of 900 synthetic customer support tickets were used.

## 2. Text Preprocessing

Two preprocessing functions were implemented in `src/text.py`.

### clean_text()

The function performs:

1. Converts text to lowercase.
2. Removes URLs.
3. Removes mentions and hashtags.
4. Removes order references such as ORD000266.
5. Removes punctuation.
6. Removes digits.
7. Removes extra spaces.
8. Tokenizes text into words.

### preprocess_text()

This function additionally:

1. Removes common English stopwords.
2. Applies simple suffix-based stemming to selected words.

The stemming implementation is a lightweight heuristic, not a formal linguistic stemmer.

### Five preprocessing examples

| Original text | Cleaned text |
|---|---|
| I was promised a refund but nothing has come back to my account!!! | promised refund nothing come back account |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED | got paneer instead chicken wrong item deliver |
| CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING | card charged app say payment pend |
| incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order deliver raita absent |
| order delayed by almost an hour, nobody is updating me | order delay almost hour nobody updating |

## 3. Bag of Words and TF-IDF

Bag of Words and TF-IDF representations were generated using the cleaned ticket text.

| Metric | Result |
|---|---:|
| Total documents | 900 |
| BoW vocabulary size | 245 |
| BoW matrix shape | 900 × 245 |
| TF-IDF vocabulary size | 245 |
| TF-IDF matrix shape | 900 × 245 |
| Matrix sparsity | 95.06% |

### Manual TF-IDF calculation

Consider three documents:

- refund delayed refund
- payment failed
- refund payment pending

For the term `refund`:

Term Frequency:

TF = 2 / 3 = 0.6667

Document Frequency:

DF = 2

Inverse Document Frequency:

IDF = ln(3 / 2) = 0.4055

TF-IDF:

TF-IDF = 0.6667 × 0.4055 = 0.2703

### Top five average TF-IDF terms

Using the preprocessed ticket text:

| Term | Mean TF-IDF |
|---|---:|
| order | 0.071762 |
| refund | 0.038250 |
| also | 0.037977 |
| payment | 0.035318 |
| item | 0.031315 |

## 4. Text Processing Technique Comparison

Three techniques were considered:

| Technique | Description | Advantages | Limitations |
|---|---|---|---|
| Bag of Words | Represents word occurrence/counts | Simple and interpretable | Does not understand context |
| TF-IDF | Weights words based on document frequency | Reduces influence of common terms | Does not understand semantic similarity |
| Sentence Embeddings | Represents sentences as dense numerical vectors | Captures semantic meaning and context | Requires a pretrained embedding model |

TF-IDF was selected for the traditional machine learning classifier because it is lightweight and interpretable.

Sentence embeddings were used with the neural network to capture contextual information.

## 5. Ticket Category Distribution

The dataset contains 900 tickets across six balanced categories.

| Category | Tickets | Percentage |
|---|---:|---:|
| refund_status | 150 | 16.67% |
| wrong_or_missing_item | 150 | 16.67% |
| payment_failure | 150 | 16.67% |
| late_delivery | 150 | 16.67% |
| app_or_account | 150 | 16.67% |
| food_quality | 150 | 16.67% |
| Total | 900 | 100% |

## 6. TF-IDF + Logistic Regression

A Logistic Regression classifier was trained using TF-IDF features.

Configuration:

- Train/test split: 80/20
- Random state: 42
- Stratified sampling: Yes
- Maximum TF-IDF features: 5,000
- N-gram range: 1 to 2
- Maximum iterations: 1,000

The vectorizer was fitted only on the training dataset to prevent data leakage.

### Evaluation results

| Metric | Result |
|---|---:|
| Training samples | 720 |
| Testing samples | 180 |
| Accuracy | 95.56% |
| Macro Precision | 0.9560 |
| Macro Recall | 0.9556 |
| Macro F1 | 0.9554 |

The model exceeded the required Macro F1 target of 0.85.

## 7. Sentence Embeddings and PyTorch MLP

The pretrained `all-MiniLM-L6-v2` model generated 384-dimensional embeddings.

A PyTorch Multi-Layer Perceptron was implemented with:

- Input layer: 384 features
- Hidden layer 1: 128 neurons
- Hidden layer 2: 64 neurons
- Output layer: 6 classes
- Activation: ReLU
- Dropout: 0.2
- Loss: CrossEntropyLoss
- Optimizer: Adam
- Weight decay: 0.0001
- Batch size: 32
- Training epochs: 100

The model was trained using integer-encoded labels and raw output logits.

### MLP evaluation results

| Metric | Result |
|---|---:|
| Training samples | 720 |
| Testing samples | 180 |
| Accuracy | 98.33% |
| Macro F1 | 0.9834 |

The MLP exceeded the required Macro F1 target.

Saved model: `models/ticket_mlp_v1.pt`

## 8. Model Comparison

Both classifiers were evaluated on the same stratified test dataset.

| Metric | Logistic Regression | PyTorch MLP |
|---|---:|---:|
| Accuracy | 95.56% | 98.33% |
| Macro F1 | 0.9554 | 0.9834 |
| Test samples | 180 | 180 |
| Misclassified samples | 8 | 3 |

The PyTorch MLP achieved better performance on the test dataset.

### MLP misclassification analysis

Three MLP errors were observed:

1. Expected: refund_status; Predicted: app_or_account. The ticket mentioned both a refund issue and an app crash.
2. Expected: food_quality; Predicted: refund_status. The ticket mentioned cold food and a missing refund.
3. Expected: late_delivery; Predicted: app_or_account. The ticket mentioned delivery delay and an app issue.

These errors demonstrate that tickets containing multiple issues can create ambiguity when assigning one primary category.

## 9. Final Model Selection

The PyTorch MLP was selected as the preferred ticket classification model because:

- It achieved 98.33% accuracy.
- It achieved a Macro F1 score of 0.9834.
- It produced only three errors on the 180-ticket test set.
- It uses sentence embeddings to capture semantic information.

The Logistic Regression model is retained as a traditional baseline.

The prediction function `classify_ticket_mlp()` loads the saved neural network and classifies new customer support tickets.

Example:

Input: `my order has not arrived and it is late`

Predicted category: `late_delivery`

Confidence: 1.0000

## 10. Saved Artifacts

| File | Purpose |
|---|---|
| `src/text.py` | Text cleaning and preprocessing |
| `src/ticket_model.py` | TF-IDF and Logistic Regression |
| `src/ticket_mlp.py` | PyTorch neural network and prediction |
| `models/ticket_classifier_v1.pkl` | Trained Logistic Regression |
| `models/ticket_tfidf_v1.pkl` | Fitted TF-IDF vectorizer |
| `models/ticket_mlp_v1.pt` | Trained PyTorch MLP |

## 11. Limitations

- The dataset is synthetic and may not represent all real customer language.
- The dataset is balanced, while real-world ticket distributions may be imbalanced.
- Tickets containing multiple issues can be difficult to classify into one category.
- Model performance should be validated on new real-world data before production use.
- The confidence score is a model probability and should not automatically be interpreted as a calibrated probability of correctness.
