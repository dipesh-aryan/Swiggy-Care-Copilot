

\# API Testing and Performance Log



\## 1. API Overview



The Swiggy Care Copilot exposes REST APIs using FastAPI.



| Item | Details |

|---|---|

| Framework | FastAPI |

| Server | Uvicorn |

| Local Base URL | http://127.0.0.1:8000 |

| Interactive API Documentation | http://127.0.0.1:8000/docs |

| Health Endpoint | GET /health |

| Refund Risk Endpoint | POST /predict-risk |

| Ticket Classification Endpoint | POST /triage |

| Conversational Agent Endpoint | POST /ask |



\### Server Start Command



```powershell

python -m uvicorn app:app --reload

```



The server was kept running in a separate terminal while API requests were tested.



\---



\## 2. Health Check



\*\*Request\*\*



```http

GET /health

```



\*\*Response\*\*



```json

{

&#x20; "status": "healthy",

&#x20; "model\_version": "model\_v2",

&#x20; "risk\_threshold": 0.2

}

```



\*\*Result:\*\* Passed.



\---



\## 3. Ticket Classification API – POST /triage



This endpoint classifies customer support messages into predefined ticket categories using the trained text classification model.



\### Test Case 1 – Late Delivery



\*\*Request\*\*



```json

{

&#x20; "ticket\_text": "My order is late and I have not received it yet."

}

```



\*\*Response\*\*



```json

{

&#x20; "category": "late\_delivery",

&#x20; "confidence": 0.9996

}

```



\*\*Response time:\*\* 1680.58 ms (initial model-loading request).



\*\*Result:\*\* Passed.



\### Test Case 2 – Payment Failure



\*\*Request\*\*



```json

{

&#x20; "ticket\_text": "I paid through UPI but the money was deducted and my order was not confirmed."

}

```



\*\*Response\*\*



```json

{

&#x20; "category": "payment\_failure",

&#x20; "confidence": 0.9994

}

```



\*\*Response time:\*\* 32.38 ms.



\*\*Result:\*\* Passed.



\### Test Case 3 – Order Cancellation



\*\*Request\*\*



```json

{

&#x20; "ticket\_text": "I want to cancel my order. Please help me with the cancellation."

}

```



\*\*Response\*\*



```json

{

&#x20; "category": "refund\_status",

&#x20; "confidence": 0.997

}

```



\*\*Response time:\*\* 38.82 ms.



\*\*Result:\*\* API execution passed. The predicted category indicates a classification limitation: cancellation requests may need a dedicated category or improved training examples.



\### Test Case 4 – Invalid Empty Input



\*\*Request\*\*



```json

{

&#x20; "ticket\_text": ""

}

```



\*\*Response\*\*



```json

{

&#x20; "detail": \[

&#x20;   {

&#x20;     "type": "string\_too\_short",

&#x20;     "loc": \["body", "ticket\_text"],

&#x20;     "msg": "String should have at least 1 character",

&#x20;     "input": "",

&#x20;     "ctx": {

&#x20;       "min\_length": 1

&#x20;     }

&#x20;   }

&#x20; ]

}

```



\*\*HTTP Status:\*\* 422 Unprocessable Entity.



\*\*Result:\*\* Passed. Invalid input was rejected.



\---



\## 4. Refund Risk Prediction API – POST /predict-risk



This endpoint predicts the probability of a refund request using the trained machine learning model.



The model uses a risk threshold of 0.20.



\### Test Case 1 – High-Risk Order



\*\*Request\*\*



```json

{

&#x20; "order\_id": "ORD001627",

&#x20; "customer\_id": "C0878",

&#x20; "order\_date": "2026-03-16",

&#x20; "order\_hour": 22,

&#x20; "city": "Mumbai",

&#x20; "city\_tier": "Metro",

&#x20; "cuisine\_category": "Biryani",

&#x20; "membership\_level": "Silver",

&#x20; "payment\_mode": "UPI",

&#x20; "weather": "Clear",

&#x20; "items\_count": 4,

&#x20; "order\_value\_inr": 864,

&#x20; "delivery\_distance\_km": 3.0,

&#x20; "promised\_eta\_min": 33,

&#x20; "actual\_delivery\_min": 57,

&#x20; "restaurant\_rating": 3.4,

&#x20; "customer\_age": 29,

&#x20; "customer\_tenure\_days": 654,

&#x20; "orders\_last\_90d": 4,

&#x20; "avg\_order\_value\_inr": 766,

&#x20; "is\_high\_value\_order": true

}

```



\*\*Response\*\*



```json

{

&#x20; "refund\_probability": 0.20322185754776,

&#x20; "is\_risky": true,

&#x20; "risk\_threshold": 0.2,

&#x20; "segment": "High-Value Customers"

}

```



\*\*Response time:\*\* 325.76 ms.



\*\*Result:\*\* Passed. Predicted probability exceeded the risk threshold.



\### Test Case 2 – Low-Risk Order



\*\*Request\*\*



```json

{

&#x20; "order\_id": "ORD001259",

&#x20; "customer\_id": "C0788",

&#x20; "order\_date": "2026-06-17",

&#x20; "order\_hour": 14,

&#x20; "city": "Jaipur",

&#x20; "city\_tier": "Tier-2",

&#x20; "cuisine\_category": "North Indian",

&#x20; "membership\_level": "Gold",

&#x20; "payment\_mode": "UPI",

&#x20; "weather": "Clear",

&#x20; "items\_count": 4,

&#x20; "order\_value\_inr": 276,

&#x20; "delivery\_distance\_km": 6.5,

&#x20; "promised\_eta\_min": 44,

&#x20; "actual\_delivery\_min": 55,

&#x20; "restaurant\_rating": 4.1,

&#x20; "customer\_age": 21,

&#x20; "customer\_tenure\_days": 633,

&#x20; "orders\_last\_90d": 21,

&#x20; "avg\_order\_value\_inr": 337,

&#x20; "is\_high\_value\_order": false

}

```



\*\*Response\*\*



```json

{

&#x20; "refund\_probability": 0.02372351847589016,

&#x20; "is\_risky": false,

&#x20; "risk\_threshold": 0.2,

&#x20; "segment": "Frequent Customers"

}

```



\*\*Response time:\*\* 85.50 ms.



\*\*Result:\*\* Passed.



\### Test Case 3 – Low-Risk Order with No Delivery Delay



\*\*Request\*\*



```json

{

&#x20; "order\_id": "ORD003630",

&#x20; "customer\_id": "C0361",

&#x20; "order\_date": "2026-02-27",

&#x20; "order\_hour": 23,

&#x20; "city": "Delhi",

&#x20; "city\_tier": "Metro",

&#x20; "cuisine\_category": "Fast Food",

&#x20; "membership\_level": "Gold",

&#x20; "payment\_mode": "UPI",

&#x20; "weather": "Clear",

&#x20; "items\_count": 3,

&#x20; "order\_value\_inr": 241,

&#x20; "delivery\_distance\_km": 3.4,

&#x20; "promised\_eta\_min": 25,

&#x20; "actual\_delivery\_min": 25,

&#x20; "restaurant\_rating": 4.1,

&#x20; "customer\_age": 35,

&#x20; "customer\_tenure\_days": 555,

&#x20; "orders\_last\_90d": 15,

&#x20; "avg\_order\_value\_inr": 290,

&#x20; "is\_high\_value\_order": false

}

```



\*\*Response\*\*



```json

{

&#x20; "refund\_probability": 0.0211245808750391,

&#x20; "is\_risky": false,

&#x20; "risk\_threshold": 0.2,

&#x20; "segment": "Frequent Customers"

}

```



\*\*Response time:\*\* 75.37 ms.



\*\*Result:\*\* Passed.



\### Test Case 4 – Invalid Order Hour



\*\*Request\*\*



The complete order payload from Test Case 1 was reused, with this field changed:



```json

{

&#x20; "order\_hour": 25

}

```



\*\*Validation Rule\*\*



The Pydantic model defines:



\- Minimum: 0

\- Maximum: 23



\*\*HTTP Status:\*\* 422 Unprocessable Entity.



\*\*Result:\*\* Passed. Invalid hour was rejected.



\---



\## 5. Conversational Agent API – POST /ask



This endpoint accepts customer messages and a session ID. It uses ticket classification, tools, policy retrieval, and conversation memory to generate responses.



\### Test Case 1 – Order Status and Compensation



\*\*Request\*\*



```json

{

&#x20; "message": "Please check my order ORD000266. It is late.",

&#x20; "session\_id": "test\_session\_01"

}

```



\*\*Response Summary\*\*



```json

{

&#x20; "answer": "The order was delivered in 134 minutes against a promised ETA of 30 minutes. The delay was 104 minutes. Under policy P01, compensation of Rs. 100 is applicable and will be credited to the wallet automatically within 24 hours.",

&#x20; "ticket\_classification": {

&#x20;   "category": "late\_delivery",

&#x20;   "confidence": 0.9997

&#x20; },

&#x20; "tools\_used": \[

&#x20;   "get\_order\_details",

&#x20;   "check\_delay\_compensation"

&#x20; ]

}

```



\*\*Response time:\*\* 201.77 ms.



\*\*Result:\*\* Passed.



\### Test Case 2 – Payment Deducted but Order Not Confirmed



\*\*Request\*\*



```json

{

&#x20; "message": "What should I do if my payment was deducted but my order was not confirmed?",

&#x20; "session\_id": "test\_session\_02"

}

```



\*\*Response Summary\*\*



```json

{

&#x20; "answer": "As per policy P05, the payment reversal is processed automatically within 48 hours. If the amount is not reversed after 48 hours, contact customer care with the transaction reference.",

&#x20; "ticket\_classification": {

&#x20;   "category": "payment\_failure",

&#x20;   "confidence": 0.98

&#x20; },

&#x20; "tools\_used": \[

&#x20;   "search\_policy",

&#x20;   "mock\_llm"

&#x20; ]

}

```



\*\*Response time:\*\* 239.47 ms.



\*\*Result:\*\* Passed.



\### Test Case 3 – UPI Refund Timeline



\*\*Request\*\*



```json

{

&#x20; "message": "How long will my approved UPI refund take to reach my bank account?",

&#x20; "session\_id": "test\_session\_03"

}

```



\*\*Response Summary\*\*



```json

{

&#x20; "answer": "According to policy P02, UPI refunds generally take 2-3 business days. Wallet refunds are instant, while card refunds take 5-7 business days. The timeline starts when the refund is approved.",

&#x20; "tools\_used": \[

&#x20;   "search\_policy",

&#x20;   "mock\_llm"

&#x20; ]

}

```



\*\*Response time:\*\* 71.03 ms.



\*\*Result:\*\* Passed.



\### Additional Test – Conversation Memory



The following follow-up was sent using the same session ID as Test Case 1.



\*\*Request\*\*



```json

{

&#x20; "message": "What was the compensation amount for my order?",

&#x20; "session\_id": "test\_session\_01"

}

```



\*\*Observed Result\*\*



The agent correctly recalled the previous order and returned the compensation amount of Rs. 100 without requiring the customer to provide the order ID again.



\*\*Tools used\*\*



\- get\_order\_details

\- check\_delay\_compensation



\*\*Response time:\*\* 113.62 ms.



\*\*Result:\*\* Passed. Conversation memory worked across requests.



\### Test Case 4 – Invalid Empty Message



\*\*Request\*\*



```json

{

&#x20; "message": "",

&#x20; "session\_id": "test\_session\_01"

}

```



\*\*Response\*\*



```json

{

&#x20; "detail": \[

&#x20;   {

&#x20;     "type": "string\_too\_short",

&#x20;     "loc": \["body", "message"],

&#x20;     "msg": "String should have at least 1 character",

&#x20;     "input": "",

&#x20;     "ctx": {

&#x20;       "min\_length": 1

&#x20;     }

&#x20;   }

&#x20; ]

}

```



\*\*HTTP Status:\*\* 422 Unprocessable Entity.



\*\*Result:\*\* Passed. Invalid input was rejected.



\---



\## 6. API Response Time Summary



The following timings were measured during local API testing.



| Endpoint / Scenario | Response Time |

|---|---:|

| /triage – Initial request | 1680.58 ms |

| /triage – Payment failure | 32.38 ms |

| /triage – Cancellation | 38.82 ms |

| /predict-risk – High risk | 325.76 ms |

| /predict-risk – Low risk | 85.50 ms |

| /predict-risk – No delivery delay | 75.37 ms |

| /ask – Order and compensation | 201.77 ms |

| /ask – Payment policy | 239.47 ms |

| /ask – UPI refund policy | 71.03 ms |

| /ask – Memory follow-up | 113.62 ms |



\*\*Observation:\*\* The initial ticket classification request took longer because the model was loaded. Subsequent requests were significantly faster after model initialization.



These are local development measurements, not production latency guarantees.



\---



\## 7. Input Validation and Error Handling



The API uses Pydantic validation through FastAPI.



The following invalid inputs were tested:



| Endpoint | Invalid Input | Expected HTTP Status | Observed |

|---|---|---:|---:|

| /triage | Empty ticket\_text | 422 | 422 |

| /predict-risk | order\_hour = 25 | 422 | 422 |

| /ask | Empty message | 422 | 422 |



The validation layer prevents malformed requests from reaching the prediction or conversational logic.



\---



\## 8. API Testing Conclusion



All three POST endpoints were tested with valid requests and invalid inputs.



Key observations:



1\. Ticket classification successfully identifies common customer support categories.

2\. Refund risk prediction returns probabilities and customer segments.

3\. The conversational agent retrieves order information and policy details.

4\. Conversation memory can retain relevant information across requests in the same session.

5\. FastAPI rejects invalid requests with HTTP 422.

6\. The initial model-loading request is slower than subsequent requests.



The API is functional for local development and testing. Further testing with larger datasets, concurrent requests, authentication, monitoring, and production infrastructure is required before deployment.


---

## 9. Prediction Performance Benchmark

A dedicated benchmark was executed using `src/benchmark.py`.

The benchmark used the complete processed dataset containing 4,000 orders and the trained `model_v2.pkl` model.

### 9.1 Real-Time and Batch Prediction Agreement

Twenty orders were selected to compare individual predictions against batch predictions.

| Metric | Result |
|---|---:|
| Orders compared | 20 |
| Maximum probability difference | 0.000000000000 |
| Required tolerance | 1e-9 |
| Agreement | Passed |

Both methods produced identical refund probabilities.

### 9.2 CSV Batch Prediction Verification

Batch predictions were generated for all 4,000 orders and saved to:

`outputs/batch_predictions.csv`

| Metric | Result |
|---|---:|
| Orders processed | 4,000 |
| Maximum probability difference | 0.000000000000 |
| Required tolerance | 1e-6 |
| Agreement | Passed |
| CSV generation time | 0.1973 seconds |

### 9.3 Real-Time Prediction Performance

The benchmark executed 100 individual predictions using an already-loaded model.

| Metric | Result |
|---|---:|
| Prediction iterations | 100 |
| Total execution time | 3.696844 seconds |
| Average prediction time | 36.9684 ms |

### 9.4 Full Batch Prediction Performance

The benchmark processed all 4,000 orders together.

| Metric | Result |
|---|---:|
| Total orders | 4,000 |
| Total processing time | 0.1217 seconds |
| Average processing time per order | 0.0304 ms |

### 9.5 Benchmark Summary

All prediction agreement checks passed.

The real-time and batch prediction implementations returned identical probabilities for the tested data. CSV output also matched the expected model predictions.

Batch processing demonstrated significantly higher throughput than individual prediction calls.

### 9.6 Batch vs Real-Time Use Cases

**Real-Time Prediction**

- Evaluating refund risk when a customer places an order.
- Prioritizing potentially risky orders for customer support.
- Triggering immediate operational alerts.
- Supporting individual order-level decisions.

**Batch Prediction**

- Daily or weekly analysis of large order datasets.
- Identifying customers and orders with elevated refund risk.
- Generating operational reports for management.
- Monitoring refund-risk trends across customer segments.

**Conclusion:** Real-time prediction is suitable for individual order decisions, while batch prediction is more efficient for large-scale analysis and reporting.

Note: These measurements represent local execution on the development environment and are not production performance guarantees.


