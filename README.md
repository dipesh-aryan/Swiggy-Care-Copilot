# Swiggy Care Copilot

An end-to-end AI and machine-learning customer-support project combining refund-risk prediction, customer segmentation, ticket classification, Retrieval-Augmented Generation (RAG), conversational agents, conversation memory, and REST APIs.

> **Project status:** Parts A–F implemented and evaluated as a learning and demonstration project. The datasets are synthetic; this is not an official Swiggy product or a production customer-support system.

---

## 1. Project Overview

Swiggy Care Copilot demonstrates how machine learning and AI techniques can support common food-delivery customer-service workflows.

The system can:

- Analyse order and customer data.
- Segment customers based on purchasing behaviour.
- Predict potential refund risk.
- Classify customer-support tickets.
- Retrieve relevant customer-support policies.
- Reject questions that are not supported by the policy knowledge base.
- Use tools to retrieve order information and calculate delivery compensation.
- Maintain context across multiple conversation turns.
- Expose its capabilities through REST API endpoints.

The project uses synthetic order and support-ticket datasets to demonstrate the complete development workflow.

## 2. Project Architecture

```text
Customer / API Request
         |
         v
    FastAPI Application
         |
         +--------------------------+
         |                          |
         v                          v
   Refund Risk API             Ticket Triage API
         |                          |
         v                          v
   Feature Engineering        Text Classification
         |                          |
         v                          v
   Trained ML Model           TF-IDF / MLP Models
         |
         |
         v
   Conversational Agent
         |
         +---------------------------+
         |             |             |
         v             v             v
    Order Lookup   Compensation   Refund Risk
         |             |             |
         +-------------+-------------+
                       |
                       v
                  Policy Search
                       |
                       v
                  RAG Pipeline
                       |
                       v
                Conversation Memory
                       |
                       v
                  Agent Response
```

The architecture is a demonstration of integrated ML and AI components. It does not represent a live Swiggy infrastructure integration.

## 3. Project Components

### Part A — Data Analysis and Feature Engineering

- Generated synthetic order and customer-support ticket datasets.
- Audited missing values, duplicate records, and outliers.
- Cleaned and prepared order data.
- Created additional features for machine-learning models.
- Performed exploratory data analysis.

**Dataset summary**

| Dataset | Records | Columns |
|---|---:|---:|
| Raw orders | 4,080 | 21 |
| Support tickets | 900 | 4 |
| Cleaned orders | 4,000 | 22 |
| Engineered order features | 4,000 | 40 |

Data preparation findings:

- Identified 80 duplicate order records.
- Found missing restaurant ratings and customer ages.
- Applied median-based missing-value treatment.
- Used IQR-based outlier detection.
- Flagged 410 records using the high-value-order feature; these records were not automatically removed.

Important files: `src/data.py`, `src/features.py`, `src/generate_data.py`.

### Part B — Customer Segmentation and Refund-Risk Prediction

**Customer segmentation**

K-Means clustering was evaluated across multiple cluster counts.

| Clusters | Silhouette score |
|---:|---:|
| 2 | 0.5337 |
| 3 | 0.7000 |
| 4 | 0.5825 |
| 5 | 0.5770 |
| 6 | 0.4918 |

Three customer groups were selected:

1. New / Low Engagement Customers
2. Frequent Customers
3. High-Value Customers

**Refund-risk modelling**

The project evaluated:

- Logistic Regression
- Random Forest
- XGBoost
- Hyperparameter tuning
- Stratified cross-validation
- Feature importance
- Probability thresholds

Reported held-out evaluation for the initial XGBoost candidate:

| Metric | Result |
|---|---:|
| Accuracy | 91.00% |
| Precision | 76.00% |
| Recall | 22.35% |
| F1-score | 34.55% |
| ROC-AUC | 75.20% |

The tuned XGBoost model (`model_v2`) achieved a cross-validation F1-score of 0.2780. A provisional refund-risk threshold of 0.20 was selected using a cost comparison. This threshold should be re-evaluated on independent validation data before production use.

### Ticket Classification

Two approaches were evaluated using 900 synthetic support tickets:

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 95.56% | 95.54% |
| Sentence Embeddings + MLP | 98.33% | 98.34% |

The embedding model used `all-MiniLM-L6-v2`. The evaluation used a test set of 180 tickets.

### RAG Evaluation

The retrieval evaluation used a small labelled question set:

| Retrieval method | Hit@1 | Hit@3 |
|---|---:|---:|
| Semantic retrieval | 100% | 100% |
| Fixed-size semantic retrieval | 100% | 100% |
| Keyword retrieval | 75.0% | 91.7% |

The hallucination checks passed all 15 test cases: 12 supported questions and 3 unsupported questions. This is an initial test result, not proof of production-level reliability.

### Agent Evaluation

The agent integrates four tools:

- Order lookup
- Delay compensation calculation
- Refund-risk prediction
- Policy search

It also uses conversation memory for recent messages, key facts, and semantic context. The agent test suite passed 8 of 8 scenarios.

### API and Performance

The FastAPI application exposes four endpoints:

| Endpoint | Purpose |
|---|---|
| `GET /health` | Health and model status |
| `POST /predict-risk` | Predict refund risk for an order |
| `POST /triage` | Classify a support ticket |
| `POST /ask` | Interact with the support agent |

The benchmark processed 4,000 orders in approximately 0.1217 seconds using batch prediction. Average single-order prediction time was approximately 36.97 ms in the measured test environment. Single and batch predictions matched in the tested comparisons.

## 7. Responsible AI and Evaluation

The project includes several initial responsible-AI checks:

- Duplicate and missing-value audits during data preparation.
- Outlier flagging rather than automatic deletion.
- Evaluation using precision, recall, F1-score, and ROC-AUC instead of accuracy alone.
- A preliminary comparison of refund-risk performance across Metro and Tier-2 customer groups.
- Explicit handling of unsupported policy questions in the RAG component.
- Input validation for API requests.

The fairness comparison has limited statistical strength because the Tier-2 test group contains only 18 actual refund cases. The results should not be treated as conclusive evidence of fairness.

The project uses synthetic data. Production deployment would require privacy controls, access restrictions, security testing, human escalation, and evaluation on representative real-world data.

## 8. Monitoring and Retraining Recommendations

The following are proposed monitoring checks. They are recommendations, not currently implemented automated alerts.

| Monitoring area | Suggested trigger |
|---|---|
| Refund rate | More than 20% relative change from the trailing four-week baseline |
| Delivery delay | More than 20% increase in p95 delay |
| Ticket distribution | More than 10 percentage-point change in a category |
| Model quality | More than 5 percentage-point decline in precision, recall, or F1 |
| Feature drift | Population Stability Index (PSI) above 0.20 |

Before retraining, investigate data quality, feature drift, label quality, and changes in business policy. Retraining should include fresh validation and comparison against the existing model.

## 9. Versioning and Reproducibility

Git is used to track source code, documentation, configuration, and tests.

DVC is a recommended future addition for managing larger datasets and model artifacts. It is not currently configured in this project.

For reproducibility, the project records model evaluation results, uses fixed random seeds where applicable, and keeps generated outputs separate from raw input data.

## 10. Limitations

- The datasets are synthetic and may not represent real Swiggy customer behaviour.
- Model performance may change on real-world data.
- The refund-risk threshold is provisional and requires independent validation.
- The RAG evaluation uses a small labelled question set.
- The policy-answer generator is deterministic/mock logic, not a production LLM.
- Agent routing includes manually defined rules and may misclassify ambiguous messages.
- API session memory is maintained in application memory and is not a production persistence solution.
- Monitoring thresholds are documented recommendations, not automated monitoring.
- Production authentication, authorization, privacy, security, and human escalation workflows are not fully implemented.

## 11. Future Improvements

1. Validate models on representative, real-world data.
2. Expand RAG evaluation with a larger, independently labelled question set.
3. Integrate a production LLM with grounded responses and citation checks.
4. Improve ticket classification for ambiguous and multi-intent messages.
5. Add persistent conversation storage and session management.
6. Implement automated model and data-drift monitoring.
7. Add authentication, authorization, audit logging, and production security controls.
8. Configure DVC for dataset and model versioning.
9. Conduct more robust fairness analysis with adequate group sample sizes.

## 12. Conclusion

Swiggy Care Copilot demonstrates an end-to-end customer-support AI workflow, covering data preparation, customer segmentation, refund-risk prediction, ticket classification, policy retrieval, tool-using agents, conversation memory, and API deployment.

The project is an educational prototype built with synthetic data. Its evaluation results demonstrate the working pipeline and provide a foundation for further validation and production-oriented improvements.