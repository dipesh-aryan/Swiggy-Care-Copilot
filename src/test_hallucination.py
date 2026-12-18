
import pandas as pd

from src.rag import retrieve_policy
from src.llm import answer, MIN_SCORE, NO_POLICY_RESPONSE


# Load supported questions and expected policy IDs
supported_questions = pd.read_csv("data/raw/rag_questions.csv")

# Questions that are outside the policy knowledge base
unsupported_questions = [
    "Can you tell me the capital of France?",
    "I want a free holiday package.",
    "Which luxury car should I buy?"
]

supported_passed = 0
unsupported_passed = 0


print("\n========== SUPPORTED QUESTION TESTS ==========")

for row in supported_questions.itertuples():
    question = row.question
    expected_policy = row.expected_policy_id

    results = retrieve_policy(question, top_k=3)
    response = answer(question, results)

    first_source = (
        response["sources"][0]
        if response["sources"]
        else None
    )

    # Strict check: the first source must be the expected policy
    passed = (
        first_source == expected_policy
        and response["answer"] != NO_POLICY_RESPONSE
    )

    if passed:
        supported_passed += 1

    print("\nQuestion:", question)
    print("Expected policy:", expected_policy)
    print("First source used:", first_source)
    print("All accepted sources:", response["sources"])
    print("Answer:", response["answer"])
    print("Result:", "PASS" if passed else "FAIL")


print("\n========== UNSUPPORTED QUESTION TESTS ==========")

for question in unsupported_questions:

    results = retrieve_policy(question, top_k=3)
    response = answer(question, results)

    passed = response["answer"] == NO_POLICY_RESPONSE

    if passed:
        unsupported_passed += 1

    print("\nQuestion:", question)
    print("Retrieved policies:", [
        chunk["chunk_id"] for chunk in results
    ])
    print("Answer:", response["answer"])
    print("Result:", "PASS" if passed else "FAIL")


total_passed = supported_passed + unsupported_passed
total_tests = len(supported_questions) + len(unsupported_questions)

print("\n========== FINAL TEST SUMMARY ==========")
print(
    f"Supported questions: "
    f"{supported_passed}/{len(supported_questions)} passed"
)
print(
    f"Unsupported questions: "
    f"{unsupported_passed}/{len(unsupported_questions)} passed"
)
print(f"Overall: {total_passed}/{total_tests} passed")
print(f"Overall pass rate: {total_passed / total_tests * 100:.2f}%")
