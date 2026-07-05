import json
import numpy as np
import os
from tqdm import tqdm


# ================= Configuration =================
# Input vector files
TRAIN_VECTOR_FILE = os.getenv("TRAIN_VECTOR_FILE", "./data/train_vectors.json")
TEST_VECTOR_FILE = os.getenv("TEST_VECTOR_FILE", "./data/test_vectors.json")

# Output files with retrieved context
TRAIN_OUTPUT_FILE = os.getenv("TRAIN_OUTPUT_FILE", "./data/train_network.json")
TEST_OUTPUT_FILE = os.getenv("TEST_OUTPUT_FILE", "./data/test_network.json")

# Hyperparameters
ALPHA = 0.3        # Semantic similarity weight
BETA = 0.7         # Syntactic similarity weight
TOP_K = 3          # Number of retrieved examples
MAX_CTX_LEN = 100  # Maximum context length in words


def normalize(matrix):
    """Apply L2 normalization to a matrix."""
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    norm[norm == 0] = 1e-10
    return matrix / norm


def calculate_similarity(query_matrix, index_matrix):
    """
    Compute cosine similarity.

    Query: (M, D)
    Index: (N, D)
    Output: (M, N)
    """
    norm_q = normalize(query_matrix)
    norm_i = normalize(index_matrix)
    return np.dot(norm_q, norm_i.T)


def construct_context_string(indices, pool_items):
    """Construct a textual context from retrieved examples."""
    context_parts = []

    for idx in indices:
        item = pool_items[idx]

        src_snippet = " ".join(item["src"].split()[:MAX_CTX_LEN])
        simp_snippet = " ".join(item["simp"].split()[:MAX_CTX_LEN])

        part = (
            f"### Example Source:\n{src_snippet}...\n"
            f"### Example Target:\n{simp_snippet}"
        )

        context_parts.append(part)

    return "\n\n".join(context_parts)


def main():
    print(f"Loading train vectors from {TRAIN_VECTOR_FILE}...")
    with open(TRAIN_VECTOR_FILE, "r", encoding="utf-8") as f:
        train_data_grouped = json.load(f)

    print(f"Loading test vectors from {TEST_VECTOR_FILE}...")
    with open(TEST_VECTOR_FILE, "r", encoding="utf-8") as f:
        test_data_grouped = json.load(f)

    final_train_data = []
    final_test_data = []

    print("Processing retrieval. The training set is used as the retrieval index.")

    # Iterate over users in the training set.
    # The retrieval pool is built only from training samples.
    # If a user appears only in the test set, personalized context cannot be constructed here.
    users = list(train_data_grouped.keys())

    for user_id in tqdm(users):
        train_items = train_data_grouped[user_id]
        test_items = test_data_grouped.get(user_id, [])

        if len(train_items) == 0:
            continue

        # Build the retrieval index from training samples.
        index_sem = np.array([x["v_sem"] for x in train_items])
        index_syn = np.array([x["v_syn"] for x in train_items])

        # ==========================================
        # Part A: Training set retrieval
        # Leave-one-out retrieval with self-masking
        # ==========================================
        if len(train_items) >= 2:
            sim_sem = calculate_similarity(index_sem, index_sem)
            sim_syn = calculate_similarity(index_syn, index_syn)

            scores = ALPHA * sim_sem + BETA * sim_syn

            # Exclude self-retrieval.
            np.fill_diagonal(scores, -9999.0)

            k_actual = min(TOP_K, len(train_items) - 1)
            topk_indices = np.argsort(scores, axis=1)[:, -k_actual:][:, ::-1]

            for i, item in enumerate(train_items):
                ctx_idxs = topk_indices[i]
                context_str = construct_context_string(ctx_idxs, train_items)

                final_train_data.append({
                    "user_id": user_id,
                    "src": item["src"],
                    "tgt": item["simp"],
                    "context": context_str,
                    "split": "train"
                })

        # ==========================================
        # Part B: Test set retrieval
        # Query test samples against the training index
        # ==========================================
        if len(test_items) > 0:
            query_sem = np.array([x["v_sem"] for x in test_items])
            query_syn = np.array([x["v_syn"] for x in test_items])

            sim_sem_test = calculate_similarity(query_sem, index_sem)
            sim_syn_test = calculate_similarity(query_syn, index_syn)

            scores_test = ALPHA * sim_sem_test + BETA * sim_syn_test

            k_actual_test = min(TOP_K, len(train_items))
            topk_test = np.argsort(scores_test, axis=1)[:, -k_actual_test:][:, ::-1]

            for i, item in enumerate(test_items):
                ctx_idxs = topk_test[i]

                # Context is retrieved from the training pool.
                context_str = construct_context_string(ctx_idxs, train_items)

                final_test_data.append({
                    "user_id": user_id,
                    "src": item["src"],
                    "tgt": item["simp"],
                    "context": context_str,
                    "split": "test"
                })

    train_output_dir = os.path.dirname(TRAIN_OUTPUT_FILE)
    test_output_dir = os.path.dirname(TEST_OUTPUT_FILE)

    if train_output_dir:
        os.makedirs(train_output_dir, exist_ok=True)

    if test_output_dir:
        os.makedirs(test_output_dir, exist_ok=True)

    print(f"\nGenerated {len(final_train_data)} training samples.")
    print(f"Saving to {TRAIN_OUTPUT_FILE}...")
    with open(TRAIN_OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(final_train_data, f, indent=2, ensure_ascii=False)

    print(f"Generated {len(final_test_data)} test samples.")
    print(f"Saving to {TEST_OUTPUT_FILE}...")
    with open(TEST_OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(final_test_data, f, indent=2, ensure_ascii=False)

    print("\nDone. Context construction complete.")


if __name__ == "__main__":
    main()