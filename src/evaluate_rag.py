
import re
import pandas as pd

from src.rag import (
    POLICY_FILE,
    retrieve_policy,
    retrieve_fixed,
    retrieve_keyword
)


# --------------------------------------------------
# 1. FILE CONFIGURATION
# --------------------------------------------------

QUESTIONS_FILE = "data/raw/rag_questions.csv"

OUTPUT_FILE = "data/processed/rag_evaluation.csv"


# --------------------------------------------------
# 2. GET POLICY CHARACTER RANGES
# --------------------------------------------------

def get_policy_ranges():
    """Find the character positions occupied by each policy section."""

    text = POLICY_FILE.read_text(encoding="utf-8")

    pattern = r"(?m)^#{1,6}\s*(P\d{2})\s*[-:]\s*(.*)$"

    matches = list(re.finditer(pattern, text))

    policy_ranges = []

    for i, match in enumerate(matches):

        policy_id = match.group(1)

        start = match.start()

        end = (
            matches[i + 1].start()
            if i + 1 < len(matches)
            else len(text)
        )

        policy_ranges.append({
            "policy_id": policy_id,
            "start": start,
            "end": end
        })

    return policy_ranges


# --------------------------------------------------
# 3. MAP FIXED CHUNKS TO POLICY SECTIONS
# --------------------------------------------------

def get_overlapping_policies(chunk, policy_ranges):
    """Return policy IDs that overlap a fixed-size chunk."""

    overlapping_ids = []

    for policy in policy_ranges:

        overlap = (
            chunk["start"] < policy["end"]
            and chunk["end"] > policy["start"]
        )

        if overlap:
            overlapping_ids.append(policy["policy_id"])

    return overlapping_ids


# --------------------------------------------------
# 4. EVALUATE RETRIEVAL METHODS
# --------------------------------------------------

def evaluate_retrieval():

    questions = pd.read_csv(QUESTIONS_FILE)

    policy_ranges = get_policy_ranges()

    results = []

    for _, row in questions.iterrows():

        question = row["question"]

        expected = row["expected_policy_id"]

        # ------------------------------------------
        # SECTION SEMANTIC RETRIEVAL
        # ------------------------------------------

        semantic_results = retrieve_policy(
            question,
            top_k=3
        )

        semantic_top1 = semantic_results[0]["chunk_id"]

        semantic_top3_ids = [
            item["chunk_id"]
            for item in semantic_results
        ]

        semantic_hit1 = semantic_top1 == expected

        semantic_hit3 = expected in semantic_top3_ids

        # ------------------------------------------
        # FIXED-SIZE SEMANTIC RETRIEVAL
        # ------------------------------------------

        fixed_results = retrieve_fixed(
            question,
            top_k=3
        )

        fixed_top3_ids = []

        for item in fixed_results:

            overlapping_ids = get_overlapping_policies(
                item,
                policy_ranges
            )

            fixed_top3_ids.extend(overlapping_ids)

        fixed_top3_ids = list(dict.fromkeys(fixed_top3_ids))

        fixed_top1_ids = get_overlapping_policies(
            fixed_results[0],
            policy_ranges
        )

        fixed_hit1 = expected in fixed_top1_ids

        fixed_hit3 = expected in fixed_top3_ids

        # ------------------------------------------
        # KEYWORD RETRIEVAL
        # ------------------------------------------

        keyword_results = retrieve_keyword(
            question,
            top_k=3
        )

        keyword_top1 = keyword_results[0]["chunk_id"]

        keyword_top3_ids = [
            item["chunk_id"]
            for item in keyword_results
        ]

        keyword_hit1 = keyword_top1 == expected

        keyword_hit3 = expected in keyword_top3_ids

        # ------------------------------------------
        # STORE RESULTS
        # ------------------------------------------

        results.append({

            "question": question,

            "expected_policy": expected,

            "semantic_top1": semantic_top1,
            "semantic_hit1": semantic_hit1,
            "semantic_hit3": semantic_hit3,

            "fixed_top1": ",".join(fixed_top1_ids),
            "fixed_hit1": fixed_hit1,
            "fixed_hit3": fixed_hit3,

            "keyword_top1": keyword_top1,
            "keyword_hit1": keyword_hit1,
            "keyword_hit3": keyword_hit3
        })

    # ----------------------------------------------
    # CREATE EVALUATION REPORT
    # ----------------------------------------------

    report = pd.DataFrame(results)

    print("\n--- QUESTION-WISE RESULTS ---")

    print(report.to_string(index=False))

    # ----------------------------------------------
    # SUMMARY METRICS
    # ----------------------------------------------

    print("\n--- RETRIEVAL PERFORMANCE SUMMARY ---")

    for method in ["semantic", "fixed", "keyword"]:

        hit1 = report[f"{method}_hit1"].mean()

        hit3 = report[f"{method}_hit3"].mean()

        print(
            f"{method.upper():10s}",
            f"Hit@1: {hit1:.3f}",
            f"Hit@3: {hit3:.3f}"
        )

    # ----------------------------------------------
    # SAVE RESULTS
    # ----------------------------------------------

    report.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nEvaluation results saved to:")
    print(OUTPUT_FILE)


# --------------------------------------------------
# 5. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    evaluate_retrieval()
