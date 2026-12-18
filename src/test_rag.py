
from src.rag import retrieve_policy, retrieve_keyword

questions = [
    "My order was delivered 70 minutes late. How much compensation will I receive?",
    "I paid for my order but it was not confirmed. When will I get my money back?",
    "I received the wrong food item. Can I get a refund?"
]

for question in questions:
    print("\nQUESTION:", question)
    results = retrieve_policy(question, top_k=3)

    for result in results:
        print(
            result["chunk_id"],
            "|",
            round(result["score"], 4),
            "|",
            result["title"]
        )
print("\n--- ALL POLICY SECTIONS ---")

from src.rag import load_section_chunks, embedding_model, cosine_sim

chunks = load_section_chunks()

query = "My order was delivered 70 minutes late. How much compensation will I receive?"

query_embedding = embedding_model.encode([query])[0]

all_results = []

for chunk in chunks:
    score = cosine_sim(query_embedding, chunk["embedding"])
    all_results.append((chunk["chunk_id"], score, chunk["title"]))

all_results.sort(key=lambda x: x[1], reverse=True)

for policy_id, score, title in all_results:
    print(policy_id, round(score, 4), title)

print("\n--- KEYWORD RETRIEVAL TEST ---")

for question in questions:
    print("\nQUESTION:", question)

    results = retrieve_keyword(question, top_k=3)

    for result in results:
        print(
            result["chunk_id"],
            "|",
            round(result["score"], 4),
            "|",
            result["title"]
        )