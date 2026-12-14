"""
Türkçe retrieval benchmark.

Kullanım (proje kökünden):
    python -m scripts.run_benchmark  # tüm modeller, tüm veri setleri
    python -m scripts.run_benchmark --models bilge qwen3-0.6b --limit 100  # hızlı deneme
"""

import argparse
import gc
import os
import time

from bench import models as M
from bench.config import RESULTS_CSV, RESULTS_DIR
from bench.datasets_tr import DATASETS
from bench.metrics import evaluate

import pandas as pd
import torch

METRICS = ["nDCG@10", "MRR@10", "R@1", "R@5", "R@10"]


def save(rows):
    """Yeni satırları CSV'ye yaz; aynı (model, dataset) için eski satırı değiştirir, diğerlerini korur."""
    new = pd.DataFrame(rows)
    if os.path.exists(RESULTS_CSV):
        old = pd.read_csv(RESULTS_CSV)
        keys = set(zip(new["model"], new["dataset"]))
        old = old[[(m, d) not in keys for m, d in zip(old["model"], old["dataset"])]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(RESULTS_CSV, index=False)
    return new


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
            print(f"  {name:12s} " + "  ".join(f"{m}={res[m]:6.2f}" for m in METRICS)
                  + f"  ({row['sec']} sn)")
            del q_emb, d_emb, scores

        del model
        gc.collect()
        torch.cuda.empty_cache()
        save(rows)  # her modelden sonra kaydet

    # Özet tablolar (CSV'deki tüm sonuçlar)
    if not rows:
        return
    df = pd.read_csv(RESULTS_CSV)
    for name, part in df.groupby("dataset", sort=False):
        print(f"\n===== {name} =====")
        table = part.set_index(["model", "params"])[METRICS + ["sec", "vram_gb"]]
        print(table.sort_values("nDCG@10", ascending=False).to_string())

    avg = df.groupby(["model", "params"])[METRICS].mean()
    print("\n===== Ortalama (tüm veri setleri) =====")
    print(avg.sort_values("nDCG@10", ascending=False).round(2).to_string())
    print(f"\nDetaylı sonuçlar: {RESULTS_CSV}")


if __name__ == "__main__":
    main()