""" Retrieval metrikleri: nDCG@10, MRR@10, Recall@1/5/10. """
import numpy as np


def evaluate(scores, qrels, k=10):
    """
    scores : (n_query, n_doc) benzerlik matrisi
    qrels : list[set[int]], her sorgu için doğru doküman indeksleri
    out : {"nDCG@10": .., "MRR@10": .., "R@1": .., "R@5": .., "R@10": ..} (0-100)
    """

    # Her sorgu için en yüksek skorlu k dokümanın indeskleri (büyükten küçüğe)
    top_k = np.argsort(-scores, axis=1)[:, :k]
    discounts = 1.0 / np.log2(np.arange(2, k + 2)) # 1 / log2(sıra + 1)

    results = {"nDCG@10": [], "MRR@10": [], "R@1": [], "R@5": [], "R@10": []}
    for ranked, relevant in zip(top_k, qrels):
        hits = np.array([doc in relevant for doc in ranked], dtype=float)

        dcg = (hits * discounts[: len(hits)]).sum()
        ideal = discounts[: min(len(relevant), k)].sum()
        results["nDCG@10"].append(dcg / ideal)

        first_hit = np.flatnonzero(hits)
        results["MRR@10"].append(1.0 / (first_hit[0] + 1) if len(first_hit) else 0.0)

        for n in (1, 5, 10):
            results[f"R@{n}"].append(hits[:n].sum() / len(relevant))

    return {name: round(100 * float(np.mean(vals)), 2) for name, vals in results.items()}


if __name__ == "__main__":
    # Kontrol: 3 sorgu, 4 doküman
    scores = np.array([
        [0.9, 0.1, 0.2, 0.3], # doğru: 0 -> 1. sırada
        [0.8, 0.1, 0.7, 0.2], # doğru: 2 -> 2. sırada
        [0.9, 0.8, 0.7, 0.1], # doğru: 3 -> 4. sırada
    ])
    qrels = [{0}, {2}, {3}]
    print(evaluate(scores, qrels))
    # Beklenen: R@1=33.33, R@5=100, MRR@10=(1 + 0.5 + 0.25)/3*100=58.33