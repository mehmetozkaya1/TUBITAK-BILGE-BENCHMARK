""" Retrieval metrikleri: nDCG@10, MRR@10, Recall@1/5/10. """
import numpy as np


def _top_k(scores, k, chunk=256):
    """Her satırın en yüksek k skorunun indeksleri (büyükten küçüğe).
    Tam argsort yerine argpartition + parça parça: büyük korpusta (WebFAQ ~145 bin) hızlı ve az bellek."""
    k = min(k, scores.shape[1])
    out = np.empty((scores.shape[0], k), dtype=np.int64)
    for s in range(0, scores.shape[0], chunk):
        part = scores[s : s + chunk]
        idx = np.argpartition(-part, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(part, idx, axis=1), axis=1)
        out[s : s + chunk] = np.take_along_axis(idx, order, axis=1)
    return out


def evaluate(scores, qrels, k=10):
    """
    scores : (n_query, n_doc) benzerlik matrisi
    qrels : list[set[int]], her sorgu için doğru doküman indeksleri
    out : {"nDCG@10": .., "MRR@10": .., "R@1": .., "R@5": .., "R@10": ..} (0-100)
    """

    # Her sorgu için en yüksek skorlu k dokümanın indeskleri (büyükten küçüğe)
    top_k = _top_k(scores, k)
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