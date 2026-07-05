import os
import json
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel, BitsAndBytesConfig
from tqdm import tqdm
from rank_bm25 import BM25Okapi
from collections import defaultdict


# ================= Configuration =================
class CONFIG:
    # Relative personalmodel path for anonymous release
    LLM_MODEL_PATH = "./models/llama-3.1-8b"

    # Retriever personalmodel path
    CONTRIEVER_PATH = "facebook/contriever"

    # Training data used as the retrieval knowledge base
    TRAIN_DATA_PATH = "./data/100users/train_network.json"

    # Test data path
    TEST_DATA_PATH = "./data/100users/test_network.json"

    # Retrieval method: "bm25" or "contriever"
    RAG_METHOD = "bm25"
    # RAG_METHOD = "contriever"

    # Output directory
    OUTPUT_BASE_DIR = "./outputs"

    TOP_K = 3
    MAX_NEW_TOKENS = 128
    MAX_PROMPT_LENGTH = 8000
    SAVE_INTERVAL = 10


class RAGRetriever:
    def __init__(self, train_path, method="bm25", device="cuda"):
        print(f"Loading knowledge base from {train_path}...")

        self.method = method
        self.device = device

        with open(train_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        # Group historical examples by user
        self.user_history = defaultdict(list)

        for item in raw_data:
            uid = item.get("user_id", item.get("sew_user"))
            if uid:
                self.user_history[uid].append(item)

        print(f"Loaded history for {len(self.user_history)} users.")

        # Load Contriever and precompute embeddings when needed
        if self.method == "contriever":
            print("Loading Contriever personalmodel...")

            self.tokenizer = AutoTokenizer.from_pretrained(CONFIG.CONTRIEVER_PATH)
            self.model = AutoModel.from_pretrained(CONFIG.CONTRIEVER_PATH).to(self.device)
            self.model.eval()

            self.user_vectors = {}

            print("Precomputing user history embeddings...")
            self._precompute_vectors()

    def _mean_pooling(self, token_embeddings, mask):
        token_embeddings = token_embeddings.masked_fill(~mask[..., None].bool(), 0.0)
        sentence_embeddings = token_embeddings.sum(dim=1) / mask.sum(dim=1)[..., None]
        return sentence_embeddings

    def _get_embeddings(self, texts):
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            embeddings = self._mean_pooling(
                outputs.last_hidden_state,
                inputs["attention_mask"]
            )

        return embeddings

    def _precompute_vectors(self):
        for uid, items in tqdm(self.user_history.items(), desc="Encoding history"):
            srcs = [item["src"] for item in items]

            batch_size = 32
            all_embs = []

            for i in range(0, len(srcs), batch_size):
                batch_srcs = srcs[i: i + batch_size]
                embs = self._get_embeddings(batch_srcs)
                all_embs.append(embs.cpu())

            if all_embs:
                self.user_vectors[uid] = torch.cat(all_embs, dim=0)

    def retrieve(self, user_id, query_src, top_k=3):
        """
        Retrieve top-k historical examples for a given user and query.
        """
        history = self.user_history.get(user_id, [])

        if not history:
            return ""

        indices = []

        if self.method == "bm25":
            corpus = [item["src"] for item in history]
            tokenized_corpus = [doc.split(" ") for doc in corpus]
            bm25 = BM25Okapi(tokenized_corpus)

            tokenized_query = query_src.split(" ")
            scores = bm25.get_scores(tokenized_query)
            indices = np.argsort(scores)[::-1][:top_k]

        elif self.method == "contriever":
            if user_id not in self.user_vectors:
                return ""

            query_emb = self._get_embeddings([query_src]).cpu()
            doc_embs = self.user_vectors[user_id]

            scores = torch.matmul(query_emb, doc_embs.T).squeeze(0)

            k = min(top_k, len(history))
            indices = torch.topk(scores, k).indices.numpy()

        context_parts = []

        for idx in indices:
            item = history[idx]

            # Skip exact source matches to avoid leakage
            if item["src"].strip() == query_src.strip():
                continue

            src_s = " ".join(item["src"].split()[:200])
            tgt_s = " ".join(item["tgt"].split()[:200])

            part = f"### Example Source:\n{src_s}\n### Example Target:\n{tgt_s}"
            context_parts.append(part)

        return "\n\n".join(context_parts)


def main():
    print(f"Initializing retriever with method: {CONFIG.RAG_METHOD}...")

    retriever = RAGRetriever(
        CONFIG.TRAIN_DATA_PATH,
        method=CONFIG.RAG_METHOD
    )

    print("Loading LLM...")

    tokenizer = AutoTokenizer.from_pretrained(CONFIG.LLM_MODEL_PATH)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )

    model = AutoModelForCausalLM.from_pretrained(
        CONFIG.LLM_MODEL_PATH,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16
    )

    model.eval()

    with open(CONFIG.TEST_DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    test_data = [d for d in data if d.get("split") == "test"]

    if not test_data:
        test_data = data

    os.makedirs(CONFIG.OUTPUT_BASE_DIR, exist_ok=True)

    output_file = os.path.join(
        CONFIG.OUTPUT_BASE_DIR,
        f"llmresult_rag_{CONFIG.RAG_METHOD}.json"
    )

    print(f"Results will be saved to: {output_file}")

    results = []
    start_index = 0

    if os.path.exists(output_file):
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                results = json.load(f)

            start_index = len(results)
            print(f"Resuming from index {start_index}.")

        except json.JSONDecodeError:
            results = []
            start_index = 0

    print("Starting inference...")

    for i in tqdm(range(start_index, len(test_data)), initial=start_index, total=len(test_data)):
        item = test_data[i]

        src = item["src"]
        user_id = item["user_id"]

        context_str = retriever.retrieve(
            user_id,
            src,
            top_k=CONFIG.TOP_K
        )

        prompt = (
            "You are a text simplification expert. Simplify the 'Current Source' text.\n"
            "Reference the style from the examples below:\n\n"
            f"{context_str}\n\n"
            "### Current Source:\n"
            f"{src}\n\n"
            "### Current Simplified:\n"
        )

        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        input_len = inputs.input_ids.shape[1]

        # Skip overly long prompts to avoid unstable memory usage
        if input_len > CONFIG.MAX_PROMPT_LENGTH:
            results.append({
                "user_id": user_id,
                "src": src,
                "tgt": item.get("tgt", ""),
                "prediction": "",
                "method": f"RAG-{CONFIG.RAG_METHOD.upper()} (Skipped Long Prompt)",
                "context_used": context_str
            })
            continue

        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=CONFIG.MAX_NEW_TOKENS,
                do_sample=True,
                temperature=0.6,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=[
                    tokenizer.eos_token_id,
                    tokenizer.convert_tokens_to_ids("<|eot_id|>")
                ]
            )

        output_text = tokenizer.decode(
            generated_ids[0][input_len:],
            skip_special_tokens=True
        ).strip()

        if "\n" in output_text:
            output_text = output_text.split("\n")[0]

        results.append({
            "user_id": user_id,
            "src": src,
            "tgt": item.get("tgt", ""),
            "prediction": output_text,
            "method": f"RAG-{CONFIG.RAG_METHOD.upper()}",
            "context_used": context_str
        })

        if len(results) % CONFIG.SAVE_INTERVAL == 0:
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=4, ensure_ascii=False)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print("Done!")


if __name__ == "__main__":
    main()