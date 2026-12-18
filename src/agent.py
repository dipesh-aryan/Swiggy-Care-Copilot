
import re

from src.tools import (
    get_order_details,
    check_delay_compensation,
    predict_refund_risk,
    search_policy
)

from src.memory import Memory

from src.ticket_inference import classify_ticket

from src.llm import answer as generate_policy_answer


# ==================================================
# CONFIGURATION
# ==================================================

ORDER_PATTERN = re.compile(
    r"\bORD\d+\b",
    re.IGNORECASE
)

VALID_ORDER_PATTERN = re.compile(
    r"ORD\d{6}",
    re.IGNORECASE
)

DELAY_KEYWORDS = [
    "late",
    "delay",
    "delayed",
    "minutes after",
    "delivery time",
    "compensation",
    "arrived after",
    "promised eta",
    "very slow delivery"
]

RISK_KEYWORDS = [
    "refund risk",
    "refund probability",
    "risky",
    "risk prediction",
    "chance of refund"
]

GREETING_PATTERN = re.compile(
    r"^(hi|hello|hey|good morning|good afternoon|good evening|"
    r"namaste|howdy)"
    r"(?:[!. ,]+(?:(?:i am|i'm)\s+[A-Za-z][A-Za-z'-]*"
    r"(?:\s+from\s+[A-Za-z][A-Za-z .'-]*)?|"
    r"my name is\s+[A-Za-z][A-Za-z'-]*))?"
    r"[!. ,]*$",
    re.IGNORECASE
)

MEMORY_KEYWORDS = [
    "remind me",
    "my name",
    "which order",
    "what did i ask",
    "what did i say",
    "earlier",
    "previously",
    "remember",
    "changing my number",
    "change my number"
]


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def contains_keyword(text, keywords):
    """Check whether text contains any supplied keyword."""

    text = text.lower()

    return any(
        keyword in text
        for keyword in keywords
    )


def add_trace(
    trace,
    thought,
    action,
    action_input,
    observation
):
    """Add a structured execution trace entry."""

    trace.append({
        "thought": thought,
        "action": action,
        "action_input": action_input,
        "observation": observation
    })


def format_order_response(
    details,
    compensation=None,
    risk=None
):
    """Format order, compensation and risk results."""

    if not details.get("success"):

        return (
            "I could not find that order. "
            "Please check your order ID and try again."
        )

    response = [
        f"Here are the details for order {details['order_id']}.",
        f"City: {details['city']}.",
        f"Order value: Rs. {details['order_value_inr']:.2f}.",
        f"Promised delivery: {details['promised_eta_min']:.0f} minutes.",
        f"Actual delivery: {details['actual_delivery_min']:.0f} minutes.",
        f"Delivery delay: {details['delay_min']:.0f} minutes."
    ]

    if compensation and compensation.get("success"):

        amount = compensation["compensation_inr"]

        response.append(
            f"According to policy P01, your applicable "
            f"compensation is Rs. {amount}."
        )

        if amount > 0:

            response.append(
                "The policy states that wallet credit "
                "is added automatically within 24 hours."
            )

        else:

            response.append(
                "The delay is below the 30-minute "
                "compensation threshold."
            )

    if risk and risk.get("success"):

        probability = risk["refund_probability"] * 100

        status = (
            "Risky"
            if risk["is_risky"]
            else "Not classified as risky"
        )

        response.append(
            f"Refund risk probability: {probability:.2f}%."
        )

        response.append(
            f"Risk classification: {status}."
        )

        response.append(
            "This is a model prediction, not a guarantee "
            "that a refund will be requested or approved."
        )

    return " ".join(response)


def build_memory_context(key_facts, recalled_memories):
    """Build a memory context chunk for the prompt."""

    memory_lines = []

    for key, value in key_facts.items():

        if value is not None:

            memory_lines.append(
                f"{key}: {value}"
            )

    for item in recalled_memories:

        memory_lines.append(
            f"Earlier turn {item['turn_number']}: "
            f"{item['text']}"
        )

    memory_text = "\n".join(memory_lines)

    return {
        "chunk_id": "[MEMORY]",
        "title": "Relevant conversation memory",
        "text": memory_text,
        "score": 1.0,
        "intent_match": True
    }


def answer_memory_question(
    message,
    key_facts,
    recalled_memories
):
    """Answer questions using persistent memory."""

    lower_message = message.lower()

    if (
        "name" in lower_message
        or "which order" in lower_message
    ):

        name = key_facts.get(
            "customer_name",
            "not available"
        )

        order_id = key_facts.get(
            "last_order_id",
            "not available"
        )

        parts = []

        if "name" in lower_message:

            parts.append(
                f"Your name is {name}."
            )

        if (
            "order" in lower_message
            or "complained" in lower_message
        ):

            parts.append(
                f"The order you previously mentioned was {order_id}."
            )

        return " ".join(parts)

    # Find the most relevant recalled message.
    if recalled_memories:

        candidates = recalled_memories

        if (
            "number" in lower_message
            or "mobile" in lower_message
        ):

            matching = [
                item for item in recalled_memories
                if (
                    "number" in item["text"].lower()
                    or "mobile" in item["text"].lower()
                )
            ]

            if matching:
                candidates = matching

        best = candidates[0]

        return (
            f"Earlier, in turn {best['turn_number']}, "
            f"you asked: \"{best['text']}\""
        )

    return (
        "I could not find a sufficiently relevant "
        "previous message in the available conversation memory."
    )


def finish_response(session, response):
    """Store the AI response and return memory statistics."""

    session.add_message("AI", response)

    return session.get_memory_stats()


# ==================================================
# MAIN AGENT
# ==================================================

def run_agent(message, session=None):
    """
    Run the customer support agent.

    Workflow:
    Perceive -> Reason -> Act -> Observe -> Respond

    Parameters:
        message: Customer message.
        session: Memory object for the conversation.

    Returns:
        Answer, trace, tools, classification and memory information.
    """

    # ----------------------------------------------
    # INITIALIZE SESSION
    # ----------------------------------------------

    if session is None:

        session = Memory()

    if not isinstance(session, Memory):

        raise TypeError(
            "session must be a Memory object."
        )

    trace = []
    tools_used = []

    # ----------------------------------------------
    # 1. PERCEIVE: VALIDATE MESSAGE
    # ----------------------------------------------

    if not isinstance(message, str) or not message.strip():

        response = (
            "Please enter your question so I can help you."
        )

        add_trace(
            trace,
            "The customer message is empty.",
            "none",
            None,
            "No tool was called."
        )

        return {
            "answer": response,
            "trace": trace,
            "tools_used": [],
            "ticket_classification": None,
            "memory_stats": session.get_memory_stats(),
            "recalled_memories": []
        }

    message = message.strip()

    # Recall relevant previous user messages before
    # storing the current message.
    recalled_memories = session.recall(
        message,
        k=2
    )

    # ----------------------------------------------
    # 2. PERCEIVE: CLASSIFY TICKET
    # ----------------------------------------------

    try:

        ticket_classification = classify_ticket(message)

    except Exception as error:

        ticket_classification = {
            "category": "unknown",
            "confidence": 0.0,
            "error": str(error)
        }

    add_trace(
        trace,
        "Classify the customer's message using the trained ticket MLP.",
        "classify_ticket",
        {"message": message},
        ticket_classification
    )

    category = ticket_classification.get(
        "category",
        "unknown"
    )

    # ----------------------------------------------
    # 3. PERCEIVE: IDENTIFY ORDER ID
    # ----------------------------------------------

    order_matches = ORDER_PATTERN.findall(message)

    order_id = None

    malformed_ids = [
        candidate
        for candidate in order_matches
        if not VALID_ORDER_PATTERN.fullmatch(candidate)
    ]

    # Reject malformed IDs before calling order tools.
    if malformed_ids:

        session.add_message("user", message)

        response = (
            "The order ID format appears incorrect. "
            "Please provide an ID containing exactly six digits, "
            "for example ORD000123."
        )

        add_trace(
            trace,
            "An order ID was provided in an invalid format.",
            "none",
            malformed_ids,
            "Order tools were not called."
        )

        memory_stats = finish_response(
            session,
            response
        )

        return {
            "answer": response,
            "trace": trace,
            "tools_used": [],
            "ticket_classification": ticket_classification,
            "memory_stats": memory_stats,
            "recalled_memories": recalled_memories,
            "key_facts": session.get_key_facts()
        }

    if order_matches:

        order_id = order_matches[-1].upper()

    # ----------------------------------------------
    # 4. REASON: IDENTIFY QUESTION TYPE
    # ----------------------------------------------

    is_delay_question = contains_keyword(
        message,
        DELAY_KEYWORDS
    )

    is_risk_question = contains_keyword(
        message,
        RISK_KEYWORDS
    )

    is_memory_question = contains_keyword(
        message,
        MEMORY_KEYWORDS
    )

    # Reuse a remembered order ID when a follow-up
    # concerns delivery delay or compensation.
    if (
        order_id is None
        and is_delay_question
    ):

        order_id = session.key_facts.get(
            "last_order_id",
            None
        )

    # Store the current user message after recalling.
    session.add_message(
        "user",
        message
    )

    key_facts = session.get_key_facts()

    # ----------------------------------------------
    # 5. ACT: HANDLE GREETINGS
    # ----------------------------------------------

    if (
        GREETING_PATTERN.fullmatch(message)
        and not order_id
    ):

        customer_name = key_facts.get(
            "customer_name"
        )

        if customer_name:

            response = (
                f"Hello {customer_name}! "
                "How can I help you with your Swiggy order today?"
            )

        else:

            response = (
                "Hello! How can I help you with your Swiggy order today?"
            )

        add_trace(
            trace,
            "The message is a greeting rather than a support request.",
            "none",
            {"message": message},
            "Respond with a friendly greeting; no business tool was called."
        )

        memory_stats = finish_response(
            session,
            response
        )

        return {
            "answer": response,
            "trace": trace,
            "tools_used": tools_used,
            "ticket_classification": ticket_classification,
            "memory_stats": memory_stats,
            "recalled_memories": recalled_memories,
            "key_facts": session.get_key_facts()
        }

    # ----------------------------------------------
    # 6. ACT: HANDLE MEMORY QUESTIONS
    # ----------------------------------------------

    if is_memory_question:

        memory_chunk = build_memory_context(
            key_facts,
            recalled_memories
        )

        # The memory chunk is the first Context chunk.
        # It is tagged [MEMORY] for prompt inspection.
        generated = generate_policy_answer(
            query=message,
            context_chunks=[memory_chunk],
            key_facts=key_facts,
            conversation_history=session.history_for_prompt()
        )

        response = answer_memory_question(
            message,
            key_facts,
            recalled_memories
        )

        add_trace(
            trace,
            "Use key facts and recalled conversation turns to answer the memory question.",
            "mock_llm",
            {
                "query": message,
                "context_tag": "[MEMORY]"
            },
            {
                "answer": response,
                "sources": generated["sources"],
                "memory": memory_chunk
            }
        )

    # ----------------------------------------------
    # 7. ACT: HANDLE ORDER QUESTIONS
    # ----------------------------------------------

    elif order_id:

        add_trace(
            trace,
            "A valid order ID was identified. Retrieve order details.",
            "get_order_details",
            {"order_id": order_id},
            "Order lookup initiated."
        )

        order_details = get_order_details(
            order_id
        )

        tools_used.append(
            "get_order_details"
        )

        trace[-1]["observation"] = order_details

        # Unknown order: stop after the one lookup.
        if not order_details.get("success"):

            response = (
                "I could not find that order. "
                "Please check your order ID and try again."
            )

        else:

            # Every valid order lookup also checks
            # compensation, regardless of ticket category.
            compensation = check_delay_compensation(
                order_id
            )

            tools_used.append(
                "check_delay_compensation"
            )

            add_trace(
                trace,
                "Check applicable delivery compensation under policy P01.",
                "check_delay_compensation",
                {"order_id": order_id},
                compensation
            )

            risk = None

            # Refund-risk prediction is conditional.
            if is_risk_question:

                risk = predict_refund_risk(
                    order_id
                )

                tools_used.append(
                    "predict_refund_risk"
                )

                add_trace(
                    trace,
                    "The customer asked for a refund-risk prediction.",
                    "predict_refund_risk",
                    {"order_id": order_id},
                    risk
                )

            response = format_order_response(
                order_details,
                compensation,
                risk
            )

    # ----------------------------------------------
    # 8. ACT: POLICY SEARCH
    # ----------------------------------------------

    else:

        policy_results = search_policy(
            message
        )

        tools_used.append(
            "search_policy"
        )

        add_trace(
            trace,
            "Search the policy knowledge base for relevant information.",
            "search_policy",
            {"query": message},
            policy_results
        )

        if policy_results.get("success"):

            context_chunks = policy_results.get(
                "results",
                []
            )

        else:

            context_chunks = []

        # Conversation history is limited by the
        # memory implementation's 150-token budget.
        history = session.history_for_prompt()

        # Add relevant recalled messages to prompt history.
        for recalled in recalled_memories:

            history.append({
                "role": "previous_memory",
                "text": (
                    f"Earlier turn {recalled['turn_number']}: "
                    f"{recalled['text']}"
                )
            })

        generated = generate_policy_answer(
            query=message,
            context_chunks=context_chunks,
            key_facts=key_facts,
            conversation_history=history
        )

        response = generated["answer"]

        add_trace(
            trace,
            "Generate an answer using retrieved policy context and conversation memory.",
            "mock_llm",
            {
                "query": message,
                "sources": generated["sources"]
            },
            {
                "answer": response,
                "sources": generated["sources"],
                "retrieval_score": generated["retrieval_score"]
            }
        )

    # ----------------------------------------------
    # 9. OBSERVE: UPDATE MEMORY
    # ----------------------------------------------

    memory_stats = finish_response(
        session,
        response
    )

    # ----------------------------------------------
    # 10. RETURN AGENT RESULT
    # ----------------------------------------------

    return {
        "answer": response,
        "trace": trace,
        "tools_used": tools_used,
        "ticket_classification": ticket_classification,
        "memory_stats": memory_stats,
        "recalled_memories": recalled_memories,
        "key_facts": session.get_key_facts()
    }
