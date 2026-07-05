import json
import os
import csv
import numpy as np
import torch
import pandas as pd
from collections import defaultdict
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util
from easse.sari import corpus_sari
from sacrebleu.metrics import BLEU
from Levenshtein import distance as lev_distance
import textstat


# ================= Configuration =================
INPUT_FILE = "./data/input.json"
OUTPUT_CSV = "./outputs/eval_results.csv"
LOCAL_MODEL_PATH = "./models/minilmv2-bertscore-distilled"

ALPHA = 0.5
BETA = 0.2
GAMMA = 0.3
TOPK_EMBED = 3
EPS = 1e-6


# ==========================================
# PCS Evaluator
# ==========================================
class PCSEvaluator:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        print(f"Initializing evaluator on {device}")
        self.encoder = SentenceTransformer(LOCAL_MODEL_PATH, device=device)

    def extract_edit_features(self, src, out):
        if not src or not out:
            return np.zeros(4)

        l_src = len(src.split())
        l_out = len(out.split())

        compression = 1.0 - (l_out / max(l_src, 1))
        edit_dist = lev_distance(src, out) / max(len(src), 1)
        split_delta = out.count('.') - src.count('.')

        try:
            fkgl_drop = textstat.flesch_kincaid_grade(src) - \
                        textstat.flesch_kincaid_grade(out)
        except:
            fkgl_drop = 0.0

        return np.array([compression, edit_dist, split_delta, fkgl_drop])

    def calc_p_struct(self, history, src, pred):
        feats = np.array([self.extract_edit_features(h['src'], h['tgt']) for h in history])

        mu = feats.mean(axis=0)
        sigma = feats.std(axis=0) + EPS

        pred_feat = self.extract_edit_features(src, pred)
        z = (pred_feat - mu) / sigma

        return np.exp(-np.linalg.norm(z))

    def calc_p_embed(self, history, pred):
        hist_targets = [h['tgt'] for h in history]

        with torch.no_grad():
            emb_pred = self.encoder.encode(pred, convert_to_tensor=True)
            emb_hist = self.encoder.encode(hist_targets, convert_to_tensor=True)
            sims = util.cos_sim(emb_pred, emb_hist).squeeze(0)

        topk = min(TOPK_EMBED, len(sims))
        return torch.topk(sims, k=topk).values.mean().item()

    def adaptive_weights(self, history):
        feats = np.array([self.extract_edit_features(h['src'], h['tgt']) for h in history])

        struct_var = feats.var()
        embed_var = np.var(feats.mean(axis=1))

        w_struct = 1.0 / (struct_var + EPS)
        w_embed = 1.0 / (embed_var + EPS)

        s = w_struct + w_embed
        return w_struct / s, w_embed / s

    def calc_meaning(self, src, pred):
        with torch.no_grad():
            emb_src = self.encoder.encode(src, convert_to_tensor=True)
            emb_pred = self.encoder.encode(pred, convert_to_tensor=True)
            return util.cos_sim(emb_src, emb_pred).item()

    def calc_simplification(self, src, pred, tgt):
        return corpus_sari([src], [pred], [[tgt]]) / 100.0


# ==========================================
# Additional Metrics
# ==========================================
def calculate_fkgl_alignment(refs, preds):
    diffs = []
    for r, p in zip(refs, preds):
        try:
            diffs.append(abs(
                textstat.flesch_kincaid_grade(r) -
                textstat.flesch_kincaid_grade(p)
            ))
        except:
            continue
    return np.mean(diffs) if diffs else 0.0


def calculate_cr_metrics(srcs, preds, refs):
    pred_crs, ref_crs, delta_crs = [], [], []

    for s, p, r in zip(srcs, preds, refs):
        s_len = len(s.split())
        if s_len == 0:
            continue

        p_cr = len(p.split()) / s_len
        r_cr = len(r.split()) / s_len

        pred_crs.append(p_cr)
        ref_crs.append(r_cr)
        delta_crs.append(abs(p_cr - r_cr))

    return np.mean(pred_crs), np.mean(ref_crs), np.mean(delta_crs)


def calculate_bert_score(preds, refs, model_path):
    model = SentenceTransformer(model_path)
    ref_emb = model.encode(refs, convert_to_tensor=True)
    pred_emb = model.encode(preds, convert_to_tensor=True)
    return util.cos_sim(ref_emb, pred_emb).diagonal().mean().item() * 100


# ==========================================
# Main Evaluation
# ==========================================
def main():
    with open(INPUT_FILE, 'r') as f:
        data = json.load(f)

    evaluator = PCSEvaluator()

    user_groups = defaultdict(list)
    for item in data:
        user_groups[item.get("user_id", "unknown")].append(item)

    pcs_results = []
    srcs, refs, preds = [], [], []

    for uid, items in tqdm(user_groups.items()):
        for i, curr in enumerate(items):
            src = curr['src']
            tgt = curr['tgt']
            pred = curr.get('prediction', '')

            if not pred.strip():
                continue

            history = items[:i] + items[i+1:] if len(items) > 1 else []

            M = evaluator.calc_meaning(src, pred)
            S = evaluator.calc_simplification(src, pred, tgt)

            if not history:
                P = 0.5
                p_struct = 0.5
                p_embed = 0.5
            else:
                p_struct = evaluator.calc_p_struct(history, src, pred)
                p_embed = evaluator.calc_p_embed(history, pred)
                w_struct, w_embed = evaluator.adaptive_weights(history)
                P = w_struct * p_struct + w_embed * p_embed

            PCS = ALPHA * P + BETA * M + GAMMA * S

            pcs_results.append(PCS)

            srcs.append(src)
            refs.append(tgt)
            preds.append(pred)

    # ===== Standard Metrics =====
    bleu = BLEU().corpus_score(preds, [refs]).score
    sari = corpus_sari(srcs, preds, [refs])
    bert_sim = calculate_bert_score(preds, refs, LOCAL_MODEL_PATH)
    delta_fkgl = calculate_fkgl_alignment(refs, preds)
    avg_cr_pred, avg_cr_ref, delta_cr = calculate_cr_metrics(srcs, preds, refs)

    # ===== Summary =====
    results = {
        "PCS": np.mean(pcs_results),
        "SARI": sari,
        "BLEU": bleu,
        "Semantic_Sim": bert_sim,
        "Delta_FKGL": delta_fkgl,
        "Delta_CR": delta_cr,
        "Avg_CR_Pred": avg_cr_pred,
        "Avg_CR_Ref": avg_cr_ref
    }

    print("\n===== FINAL RESULTS =====")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(results.keys())
        writer.writerow(results.values())

    print(f"\nSaved to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()