
from src.agent import run_agent
from src.memory import Memory


# ==================================================
# PART E: AGENT SCENARIO EVALUATION
# ==================================================

TEST_CASES = [
    {
        "name": "60+ minute delivery delay",
        "message": "ORD000266 was delivered so late, what do I get?",
        "expected_tools": [
            "get_order_details",
            "check_delay_compensation"
        ],
        "expected_amount": 100
    },
    {
        "name": "30-59 minute delivery delay",
        "message": "Order ORD000047 arrived late",
        "expected_tools": [
            "get_order_details",
            "check_delay_compensation"
        ],
        "expected_amount": 50
    },
    {
        "name": "Exactly 30 minute delivery delay",
        "message": "ORD000009 reached after a long wait",
        "expected_tools": [
            "get_order_details",
            "check_delay_compensation"
        ],
        "expected_amount": 50
    },
    {
        "name": "Below 30 minute delivery delay",
        "message": "ORD000001 was a bit late",
        "expected_tools": [
            "get_order_details",
            "check_delay_compensation"
        ],
        "expected_amount": 0
    },
    {
        "name": "Small delivery delay",
        "message": "ORD000002 was fine, just checking the status",
        "expected_tools": [
            "get_order_details",
            "check_delay_compensation"
        ],
        "expected_amount": 0
    },
    {
        "name": "Unknown valid order ID",
        "message": "ORD999999 never reached me",
        "expected_tools": [
            "get_order_details"
        ],
        "expected_amount": None
    },
    {
        "name": "Malformed order ID",
        "message": "Where is ORD00026?",
        "expected_tools": [],
        "expected_amount": None
    },
    {
        "name": "Policy question without order ID",
        "message": "How long does a card refund take?",
        "expected_tools": [
            "search_policy"
        ],
        "expected_amount": None
    }
]


def get_compensation_from_trace(trace):
    """Extract compensation amount from the agent trace."""

    for item in trace:

        if item["action"] == "check_delay_compensation":

            observation = item["observation"]

            if observation.get("success"):

                return observation.get("compensation_inr")

    return None


def run_evaluation():

    passed = 0
    failed = 0

    print("\n")
    print("=" * 65)
    print("PART E: EIGHT SCENARIO AGENT EVALUATION")
    print("=" * 65)

    for index, test in enumerate(TEST_CASES, start=1):

        session = Memory()

        result = run_agent(
            test["message"],
            session
        )

        actual_tools = result["tools_used"]

        tools_match = (
            actual_tools == test["expected_tools"]
        )

        actual_amount = get_compensation_from_trace(
            result["trace"]
        )

        if test["expected_amount"] is None:

            amount_match = True

        else:

            amount_match = (
                actual_amount == test["expected_amount"]
            )

        test_passed = (
            tools_match
            and amount_match
        )

        if test_passed:

            passed += 1
            status = "PASS"

        else:

            failed += 1
            status = "FAIL"

        print("\n" + "-" * 65)

        print(
            f"TEST {index}: {test['name']}"
        )

        print(
            f"INPUT: {test['message']}"
        )

        print(
            f"ANSWER: {result['answer']}"
        )

        print(
            f"EXPECTED TOOLS: {test['expected_tools']}"
        )

        print(
            f"ACTUAL TOOLS: {actual_tools}"
        )

        print(
            f"EXPECTED COMPENSATION: {test['expected_amount']}"
        )

        print(
            f"ACTUAL COMPENSATION: {actual_amount}"
        )

        print(
            f"STATUS: {status}"
        )

    print("\n")
    print("=" * 65)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 65)

    print(f"Total tests: {len(TEST_CASES)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    accuracy = (passed / len(TEST_CASES)) * 100

    print(f"Test pass rate: {accuracy:.2f}%")

    print("=" * 65)


if __name__ == "__main__":

    run_evaluation()
