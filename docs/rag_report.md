
# Part D – Retrieval-Augmented Generation (RAG) Report

## 1. Objective

The objective of Part D is to build a Retrieval-Augmented Generation (RAG) pipeline that answers customer questions using Swiggy policy documents.

The pipeline includes:

- Fixed-size and section-based text chunking.
- Text embeddings using Sentence Transformers.
- Semantic retrieval using cosine similarity.
- Keyword-based retrieval as a baseline.
- Rule-based query expansion and policy intent detection.
- Retrieval evaluation using labelled questions.
- Similarity threshold and intent-based filtering.
- Policy-grounded answer generation.
- Unsupported question detection and source validation.

The embedding model used is `all-MiniLM-L6-v2`.

## 2. Fixed-Size Chunking Analysis

The policy document was divided into fixed-size chunks of 200 characters.

- Total document length: 2,976 characters
- Number of fixed-size chunks: 15
- Chunk size: 200 characters
- Final chunk length: 176 characters

### Examples of Chunk Boundary Problems

Fixed-size chunking does not understand sentence or document structure. It can split words and separate related information.

| Previous chunk ends with | Next chunk starts with | Correct word |
|---|---|---|
| `paym` | `ent method` | payment |
| `pl` | `aced` | placed |
| `ref` | `und of up to 100` | refund |

### Observation

These examples demonstrate that fixed-size chunking can break words and separate related information.

Section-based chunking is more suitable for this policy document because it preserves complete policy sections and their original IDs.

## 3. Section-Based Semantic Retrieval

The policy document contains 12 policy sections, identified as P01 to P12.

Each section was embedded using `all-MiniLM-L6-v2`.

The retrieval process:

1. Accept a customer question.
2. Detect the policy intent and expand the question using relevant policy terminology.
3. Generate a query embedding.
4. Calculate cosine similarity against stored policy embeddings.
5. Prioritise the detected matching policy intent and rank the results.
6. Return the top three relevant sections.

### Query Expansion and Intent Detection

Rule-based query expansion and policy intent detection were introduced to improve retrieval when customers use wording different from the original policy document.

Examples:

- Late delivery: promised ETA, wallet credit, delivery compensation.
- Failed payment: amount deducted, order not confirmed, automatic reversal.
- Wrong item: missing item, incorrect food item, affected item refund.
- Escalation: unresolved complaint, customer care, senior care executive.
- Promo code: coupon, discount code, checkout offer.

The intent detector uses whole-word and phrase matching to avoid incorrect substring matches. For example, it distinguishes `code` from `cod` and `escalate` from `late`.

The detected policy intent is prioritised in the retrieval results while retaining semantic similarity scores.

This improvement corrected earlier ranking problems for promo code questions (P08) and escalation questions (P12).

## 4. Comparison of Three Retrieval Methods

Three retrieval approaches were evaluated using 12 labelled customer questions.

### Methods

1. **Section-based semantic retrieval:**

   Policy sections were embedded using Sentence Transformers. Query expansion and policy intent prioritisation were applied.

2. **Fixed-size semantic retrieval:**

   Policy text was divided into 200-character chunks. The same embedding model and query expansion were used.

3. **Keyword retrieval:**

   Policy text was searched using keyword overlap as a baseline.

### Final Evaluation Results

| Retrieval Method | Hit@1 | Hit@3 |
|---|---:|---:|
| Section Semantic | 100% (12/12) | 100% (12/12) |
| Fixed-Size Semantic | 100% (12/12) | 100% (12/12) |
| Keyword Baseline | 75.0% (9/12) | 91.7% (11/12) |

### Findings

- Section-based semantic retrieval achieved 100% Hit@1 and 100% Hit@3.
- Fixed-size semantic retrieval achieved 100% Hit@1 and 100% Hit@3.
- Keyword retrieval achieved 75% Hit@1 and 91.7% Hit@3.
- Both semantic approaches retrieved all expected policies in the first position for this evaluation dataset.
- Semantic retrieval performed better than simple keyword matching.
- Policy intent detection and query expansion improved retrieval for questions involving different customer terminology.

### Evaluation Limitation

The fixed-size evaluation maps retrieved chunks to policy sections using character-range overlap. A chunk can overlap more than one policy section. Therefore, its results are not perfectly equivalent to section-based and keyword retrieval metrics.

The evaluation contains only 12 synthetic questions, with one question per policy. A larger, independently reviewed dataset is required before drawing production-level conclusions.

## 5. Similarity Threshold and Intent-Based Filtering

A filtering mechanism was introduced to prevent the system from answering questions using unrelated policy information.

The final implementation uses two acceptance conditions:

**Condition 1: Semantic similarity**

A retrieved policy is accepted if its similarity score is greater than or equal to 0.50.

**Condition 2: Policy intent match**

A retrieved policy is also accepted if its `intent_match` value is True, even when its similarity score is below 0.50.

The implemented logic is:

```python
score = chunk.get("score", 0)

intent_match = chunk.get("intent_match", False)

if score >= MIN_SCORE or intent_match:
    accepted_chunks.append(chunk)
```

The minimum semantic similarity threshold is:

`MIN_SCORE = 0.50`

### Why Intent-Based Filtering Was Added

During testing, the escalation question for P12 received a similarity score of approximately 0.3189.

Although the retrieval system correctly identified P12 through policy intent matching, a strict similarity threshold of 0.50 rejected it.

The filtering mechanism was therefore improved to accept either:

- A policy with a similarity score of at least 0.50.
- A policy explicitly identified through intent matching.

This allows relevant policy matches with lower semantic scores to be retained without accepting every unrelated low-scoring policy.

### Latest Threshold and Intent Evaluation

| Test | Result |
|---|---:|
| Supported questions accepted | 12/12 |
| Supported questions incorrectly rejected | 0 |
| Unsupported questions rejected | 3/3 |
| Total accept/reject decisions correct | 15/15 |

### Unsupported Question Tests

| Unsupported Question | Decision |
|---|---|
| What is the capital of France? | Rejected |
| I want a free holiday package. | Rejected |
| Which luxury car should I buy? | Rejected |

All three unsupported questions returned the exact response:

`No policy found for this question.`

### Important Evaluation Limitation

The 15/15 result represents successful decisions on this small test set. It does not establish 100% generalisation or guarantee correct refusal for unseen questions.

Intent matching depends on manually defined rules and terminology. An incorrect intent match could potentially allow an irrelevant policy to pass the filter.

Similarity scores are also not calibrated probabilities of relevance.

The threshold and intent rules require further validation using a larger, independently labelled dataset.

## 6. Answer Generation and Policy Grounding

The answer-generation pipeline uses retrieved policy sections as its context.

The `build_prompt()` function prepares:

- Customer question.
- Retrieved policy context.
- Key facts.
- Conversation history.
- System instructions.
- Answer formatting requirements.

The current implementation uses a deterministic `mock_llm()` function rather than a live generative AI API.

The mock generator selects the first accepted policy section and returns its policy text with the policy ID.

### Verified Answer Examples

**Example 1: Wrong food item**

Question: I received a different food item from what I ordered. What can I do?

Retrieved policy: P03

The generated answer correctly includes the policy conditions:

- Report the issue within two hours of delivery.
- Receive a refund for the affected item or a replacement delivery, according to the policy.

**Example 2: Unresolved complaint**

Question: I have already contacted customer support but my issue is unresolved. How can I escalate it?

Retrieved policy: P12

The generated answer correctly includes:

- Escalation after 48 hours if the ticket remains unresolved.
- A senior care executive must respond within 24 hours.

Both examples were tested using the actual retrieval and answer functions.

### Hallucination and Source Validation

The test script `src/test_hallucination.py` evaluates supported and unsupported questions.

The supported-question test checks that:

1. The answer is not the no-policy response.
2. The first source used by the answer generator matches the expected policy ID.

The unsupported-question test checks that the answer function returns the exact no-policy response.

### Latest Test Results

| Test Category | Passed | Total |
|---|---:|---:|
| Supported questions | 12 | 12 |
| Unsupported questions | 3 | 3 |
| Overall | 15 | 15 |

The observed pass rate was 100% on the 15 test questions.

This is a test-set result, not a guarantee that the system cannot hallucinate on other questions.

## 7. RAG Versus Fine-Tuning

| RAG | Fine-Tuning |
|---|---|
| Retrieves information from external documents. | Updates model parameters through additional training. |
| Policy updates can be made by changing the knowledge source. | Policy changes may require additional training. |
| Provides retrieved policy context. | Learns patterns from training examples. |
| Can provide policy references. | Does not automatically provide source references. |
| Useful for frequently changing company policies. | Useful for adapting model behaviour and response style. |

For this project, RAG is more suitable because company policies may change and the system should retrieve the latest available policy information.

## 8. Limitations

1. The evaluation dataset contains only 12 labelled customer questions and three unsupported questions.
2. Query expansion and policy intent detection currently use manually defined rules and terminology.
3. Intent matching can potentially accept an irrelevant policy if the manually defined rules produce an incorrect match.
4. The fixed-size chunking strategy can split words and sentences.
5. Similarity scores are not calibrated probabilities of relevance.
6. The threshold was selected using a small test dataset and requires further validation.
7. The current answer generator is a deterministic mock function, not a real LLM.
8. The mock generator returns retrieved policy text rather than generating a fully contextual natural-language response.
9. Retrieval accuracy on synthetic questions may differ from performance on real customer conversations.
10. Correct source selection does not guarantee that every generated answer will be complete or appropriate for every customer situation.

## 9. Future Improvements

- Expand the evaluation dataset with real-world customer question variations.
- Introduce a cross-encoder reranker for improved retrieval ranking.
- Test different chunk sizes and overlapping chunk strategies.
- Integrate a real LLM API for contextual answer generation.
- Add automated policy citation validation.
- Evaluate refusal behaviour using a larger out-of-scope question dataset.
- Monitor retrieval performance and update the threshold using independently labelled validation data.
- Improve policy intent detection and evaluate false intent matches.
- Add human review for sensitive refund and compensation decisions.

## 10. Conclusion

The RAG pipeline successfully demonstrates policy document processing, chunking, semantic retrieval, keyword-based comparison, query expansion, policy intent detection, similarity thresholding and policy-grounded mock answer generation.

Final section-based semantic retrieval achieved 100% Hit@1 and 100% Hit@3 on the 12-question evaluation dataset. Fixed-size semantic retrieval also achieved 100% Hit@1 and Hit@3, while keyword retrieval achieved 75% Hit@1 and 91.7% Hit@3.

The final answer filtering mechanism uses a minimum similarity threshold of 0.50 together with an alternative intent-match condition.

The updated hallucination and source-validation tests passed all 15 cases: 12 supported questions and three unsupported questions.

The project demonstrates the core RAG workflow while clearly identifying the limitations of the small evaluation dataset, manually defined intent rules and deterministic mock answer generator.
