# Part E — Agent, Tools and Memory Report

## 1. Project Overview

The Swiggy Care Copilot is a tool-using customer-support agent that handles order-related questions, delivery compensation, refund-risk checks, policy questions and conversation memory.

The agent is implemented in Python and uses existing machine-learning and retrieval components from earlier project parts.

The main entry point is `run_agent(message, session)` in `src/agent.py`.

## 2. Agent Architecture

The agent follows a Perceive → Reason → Act → Observe workflow.

| Stage | Implementation |
|---|---|
| Perceive | Receives the customer's message and extracts order IDs and ticket category. |
| Reason | Validates the message, identifies the request and selects the appropriate action. |
| Act | Calls the relevant business tool or retrieves conversation memory. |
| Observe | Reads tool results and uses them to prepare the response. |
| Respond | Returns the answer, tool history, classification and memory statistics. |

### Main components

- `src/agent.py`: Main agent orchestration and routing.
- `src/tools.py`: Order lookup, compensation, refund-risk prediction and policy search.
- `src/memory.py`: Conversation buffer, key facts and semantic memory.
- `src/llm.py`: Policy-grounded response generation.
- `src/test_agent.py`: Automated agent evaluation.

## 3. Available Tools

| Tool | Purpose |
|---|---|
| `get_order_details` | Retrieves order information from the cleaned order dataset. |
| `check_delay_compensation` | Calculates compensation under policy P01. |
| `predict_refund_risk` | Predicts refund risk using the trained model. |
| `search_policy` | Retrieves relevant customer-support policies. |

The agent records tool calls and observations in its execution trace.

## 4. Tool Routing Rules

| Customer request | Agent action |
|---|---|
| Valid order ID provided | Retrieve order details. |
| Valid order with delivery-delay question | Retrieve order details and calculate compensation. |
| Refund-risk question with valid order ID | Retrieve order details and run refund-risk prediction. |
| Policy question | Search the policy knowledge base. |
| Follow-up about a previously mentioned delayed order | Reuse the remembered order ID and retrieve relevant details. |
| Greeting | Respond without calling business tools. |
| Question about previous conversation | Retrieve relevant memory or key facts. |
| Malformed order ID | Reject without calling business tools. |
| Well-formed but unknown order ID | Perform one order lookup and return a polite not-found response. |

Order-ID validation requires the format `ORD` followed by exactly six digits.

## 5. Conversation Memory

The `Memory` class in `src/memory.py` maintains three types of memory.

### 5.1 Conversation buffer

Stores user and AI messages in chronological order.

### 5.2 Key facts

Extracts important information such as:

- Customer name.
- Customer city.
- Last mentioned order ID.

These facts remain available even when older conversation messages are excluded from the prompt.

### 5.3 Semantic vector memory

Each user message is embedded using the `all-MiniLM-L6-v2` sentence-transformer model.

The agent uses cosine similarity to retrieve relevant earlier messages.

The default retrieval limit is two memories.

### 5.4 Context-window management

The prompt history is limited to 150 approximate whitespace-separated tokens.

The newest complete messages are selected first. Older messages are excluded from the prompt when the limit is reached, but the conversation buffer, key facts and vector memories are retained.

## 6. Twelve-Turn Conversation Test

A single memory session was used to test a 12-turn conversation.

| Turn | Customer request | Expected behaviour | Result |
|---:|---|---|---|
| 1 | Greeting and introduction | Personalised greeting and save name/city | Passed |
| 2 | Late order ORD000266 | Retrieve order and calculate compensation | Passed |
| 3 | Follow-up about compensation | Reuse remembered order ID | Passed |
| 4 | UPI refund timeline | Retrieve refund policy | Passed |
| 5 | Promo-code question | Retrieve promo-code policy | Passed |
| 6 | Change registered mobile number | Retrieve account policy | Passed |
| 7 | Gold membership delivery | Retrieve membership policy | Passed |
| 8 | App freezes on cart page | Retrieve technical-support policy | Passed |
| 9 | Cancellation fee | Retrieve cancellation policy | Passed |
| 10 | COD limit | Retrieve payment policy | Passed |
| 11 | Recall name and order ID | Retrieve key facts | Passed |
| 12 | Recall earlier mobile-number question | Retrieve relevant conversation turn | Passed |

### Memory test results

- Total conversation messages: 24.
- User messages stored in semantic memory: 12.
- Messages included in final prompt context: 6.
- Approximate context tokens: 110.
- Older messages excluded from prompt context: 18.
- Remembered customer name: Aarav.
- Remembered customer city: Pune.
- Remembered order ID: ORD000266.

The agent successfully recalled the customer's name, order ID and earlier mobile-number question.

## 7. Eight-Scenario Agent Evaluation

The automated test suite in `src/test_agent.py` evaluates eight scenarios.

| Test | Scenario | Expected result | Result |
|---:|---|---|---|
| 1 | ORD000266, late delivery | Compensation ₹100 | Passed |
| 2 | ORD000047, late delivery | Compensation ₹50 | Passed |
| 3 | ORD000009, 30-minute delay | Compensation ₹50 | Passed |
| 4 | ORD000001, 29-minute delay | Compensation ₹0 | Passed |
| 5 | ORD000002, 8-minute delay | Compensation ₹0 | Passed |
| 6 | ORD999999, unknown order | One order lookup and not-found response | Passed |
| 7 | ORD00026, malformed order ID | Reject without business-tool calls | Passed |
| 8 | Card refund timeline | Search refund policy | Passed |

### Evaluation summary

<escape>**Total tests:** 8

**Passed:** 8

**Failed:** 0

**Test pass rate:** 100%</escape>

The results confirm that the tested order validation, compensation calculations and basic tool-routing behaviour work as expected.

## 8. Single-Agent vs Multi-Agent Architecture

1. The current project uses a single-agent architecture.
2. One agent receives the customer message and coordinates the available tools.
3. This design is simpler to develop, test and maintain.
4. It also reduces communication overhead between components.
5. A multi-agent design could use separate order-support, refund-risk and policy agents.
6. Each specialised agent could have its own instructions and responsibilities.
7. A central coordinator would route customer requests to the appropriate agent.
8. The agents would need to exchange order IDs, customer context and tool results.
9. Multi-agent architecture may help when workflows become more complex, but it also introduces additional coordination and debugging challenges.

For the current project, a single agent is appropriate because the number of tools and workflows is manageable.

## 9. Limitations and Future Improvements

- The order and ticket datasets are synthetic and may not represent real customer behaviour.
- The automated evaluation contains only eight targeted scenarios; it does not guarantee performance on every possible customer request.
- The policy response component uses deterministic project logic rather than a live external LLM.
- Semantic memory depends on the quality of sentence embeddings and similarity retrieval.
- The current memory token counter uses approximate whitespace-separated tokens.
- More tests should be added for ambiguous requests, multiple order IDs, contradictory information and tool failures.
- A production deployment should include authentication, logging, privacy controls and human escalation.

## 10. Conclusion

Part E implements a tool-using customer-support agent with order lookup, compensation calculation, refund-risk prediction, policy retrieval and conversation memory.

The 12-turn conversation test demonstrated successful multi-turn context handling and memory recall. The eight-scenario evaluation achieved a 100% pass rate on the tested cases.

The implementation provides a foundation for serving the agent through an API in Part F.