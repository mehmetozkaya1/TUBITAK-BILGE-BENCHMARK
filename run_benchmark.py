"""
Türkçe retrieval benchmark.

Kullanım:
    python run_benchmark.py # tüm modeller, tüm veri setleri
    python run_benchmark.py --models bilge qwen3-0.6b --limit 100 # hızlı deneme
"""

import argparse
import gc
import os
import time

import models as M
from datasets_tr import DATASETS
from evaluate import evaluate

import pandas as pd
import torch

RESULTS_DIR = os.path.join(M.ROOT, "results")
RESULTS_CSV = os.path.join(RESULTS_DIR, "retrieval.csv")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(M.MODELS))
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    ap.add_argument("--limit", type=int, default=None, help="veri seti başına en fazla N soru")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    # Veri setlerini bir kez yükle
    data = {}
    for name in args.datasets:
        queries, corpus, qrels = DATASETS[name]()
        if args.limit:
            queries, qrels = queries[: args.limit], qrels[: args.limit]
        data[name] = (queries, corpus, qrels)
        print(f"[{name}] {len(queries)} soru, {len(corpus)} pasaj")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []

    # Her model için tüm veri setlerini değerlendir
    for key in args.models:
        print(f"\n=== {key} ===")
        torch.cuda.reset_peak_memory_stats()
        try:
            model = M.load_model(key)
        except Exception as e:
            print(f"  YÜKLENEMEDİ: {e}")
            continue

        for name, (queries, corpus, qrels) in data.items():
            t0 = time.time()
            q_emb = M.encode_queries(model, key, queries, args.batch_size)
            d_emb = M.encode_docs(model, key, corpus, args.batch_size)
            scores = q_emb @ d_emb.T  # normalize edildiği için = kosinüs
            res = evaluate(scores, qrels)

            row = {
                "model": key,
                "params": M.MODELS[key]["params"],
                "dataset": name,
                **res,
                "sec": round(time.time() - t0, 1),
                "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }
            rows.append(row)
            print(f"  {name:12s} nDCG@10={res['nDCG@10']:6.2f}  R@1={res['R@1']:6.2f}  ({row['sec']} sn)")

        del model
        gc.collect()
        torch.cuda.empty_cache()
        pd.DataFrame(rows).to_csv(RESULTS_CSV, index=False) # her modelden sonra kaydet

    # Özet tablo
    if not rows:
        return
    df = pd.DataFrame(rows)
    summary = df.pivot_table(index=["model", "params"], columns="dataset", values="nDCG@10")
    summary["ortalama"] = summary.mean(axis=1)
    summary = summary.sort_values("ortalama", ascending=False).round(2)

    print("\n===== nDCG@10 =====")
    print(summary.to_string())
    print(f"\nDetaylı sonuçlar: {RESULTS_CSV}")


if __name__ == "__main__":
    main()