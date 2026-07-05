import json
import os
import numpy as np
import torch
import torch.nn as nn
import spacy
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm


# ================= Configuration =================
INPUT_DATA_PATH = os.getenv("INPUT_DATA_PATH", "./data/test_data.json")
OUTPUT_DATA_PATH = os.getenv("OUTPUT_DATA_PATH", "./data/test_vectors.json")
LOCAL_MODEL_PATH = os.getenv("LOCAL_MODEL_PATH", "./models/all-mpnet-base-v2")


# ================= Load Models =================
print("Loading SpaCy personalmodel...")
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    from spacy.cli import download
    download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

print(f"Loading SentenceTransformer from: {LOCAL_MODEL_PATH}")
if not os.path.exists(LOCAL_MODEL_PATH):
    print("Local personalmodel not found. Loading from HuggingFace...")
    sem_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
else:
    sem_model = SentenceTransformer(LOCAL_MODEL_PATH)


# ================= Feature Extractor =================
class SyntacticFeatureExtractor:
    def __init__(self):
        self.feature_names = [
            "avg_depth",
            "passive_ratio",
            "clause_density",
            "avg_word_len",
            "entity_density"
        ]

    def extract(self, text):
        if not text:
            return np.zeros(5)

        # Truncate long text to avoid slow SpaCy parsing
        doc = nlp(text[:1500])

        if len(doc) == 0:
            return np.zeros(5)

        depths = [len(list(token.ancestors)) for token in doc]
        avg_depth = np.mean(depths) if depths else 0

        sentences = list(doc.sents)
        sent_count = len(sentences) if len(sentences) > 0 else 1

        passives = len([t for t in doc if t.dep_ == "nsubjpass"])
        passive_ratio = passives / sent_count

        clauses = len([t for t in doc if t.dep_ in ["mark", "advcl", "ccomp", "relcl"]])
        clause_density = clauses / sent_count

        word_lens = [len(t.text) for t in doc if not t.is_punct]
        avg_word_len = np.mean(word_lens) if word_lens else 0

        ent_density = len(doc.ents) / len(doc)

        return np.array([
            avg_depth,
            passive_ratio,
            clause_density,
            avg_word_len,
            ent_density
        ])


class SyntacticProjector(nn.Module):
    def __init__(self, input_dim=5, output_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, output_dim),
            nn.Tanh()
        )

    def forward(self, x):
        return self.net(x)


# ================= Main Processing Pipeline =================
def main():
    print(f"Reading data from {INPUT_DATA_PATH}...")
    with open(INPUT_DATA_PATH, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    all_items = []

    # Support both list-based and user-grouped dictionary formats
    if isinstance(raw_data, list):
        print(f"Detected LIST format with {len(raw_data)} items.")
        for item in raw_data:
            if "user_id" not in item:
                item["user_id"] = item.get("sew_user", "unknown")
            all_items.append(item)

    elif isinstance(raw_data, dict):
        print(f"Detected DICT format with {len(raw_data)} users.")
        for user_id, items in raw_data.items():
            for item in items:
                item["user_id"] = user_id
                all_items.append(item)

    else:
        raise ValueError("Unknown JSON structure. Expected a list or dictionary.")

    print(f"Total items to process: {len(all_items)}")

    extractor = SyntacticFeatureExtractor()
    projector = SyntacticProjector(output_dim=64)
    projector.eval()

    raw_syn_feats = []
    src_texts = []

    print("Step 1/3: Extracting syntactic features...")
    for item in tqdm(all_items):
        src = item.get("src", "")
        src_texts.append(src)
        raw_syn_feats.append(extractor.extract(src))

    print("Step 2/3: Encoding semantic vectors...")
    v_sem_matrix = sem_model.encode(
        src_texts,
        batch_size=128,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    print("Step 3/3: Projecting syntactic vectors...")
    scaler = StandardScaler()
    normalized_feats = scaler.fit_transform(np.array(raw_syn_feats))

    with torch.no_grad():
        tensor_feats = torch.tensor(normalized_feats, dtype=torch.float32)
        v_syn_tensor = projector(tensor_feats)
        v_syn_matrix = v_syn_tensor.numpy()

    print("Assembling results...")

    processed_grouped = {}

    for i, original_item in enumerate(all_items):
        user_id = original_item["user_id"]

        if user_id not in processed_grouped:
            processed_grouped[user_id] = []

        new_item = original_item.copy()

        # Add semantic and syntactic vectors
        new_item["v_sem"] = v_sem_matrix[i].tolist()
        new_item["v_syn"] = v_syn_matrix[i].tolist()

        # Remove intermediate features if present
        if "raw_syn_feats" in new_item:
            del new_item["raw_syn_feats"]

        processed_grouped[user_id].append(new_item)

    output_dir = os.path.dirname(OUTPUT_DATA_PATH)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    print(f"Saving processed data to {OUTPUT_DATA_PATH}...")
    with open(OUTPUT_DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(processed_grouped, f, ensure_ascii=False)

    print("Done. Data processing complete.")


if __name__ == "__main__":
    main()