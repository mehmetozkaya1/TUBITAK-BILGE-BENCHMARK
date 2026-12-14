"""
Türkçe retrieval veri setleri.

Her yükleyici aynı formatı döndürür:
    * queries : list[str] -> sorular
    * corpus : list[str] -> aranacak pasajlar (tekrarsız)
    * qrels : list[set[int]] -> queries[i]'nin doğru pasajlarının corpus indeksleri
"""
import random
from collections import defaultdict

from . import config  # noqa: F401  (HF ayarları, datasets import'undan önce)

from datasets import load_dataset  # noqa: E402

WEBFAQ_MAX_QUERIES = 2000  # korpusun tamamı (~145 bin) kullanılır, sorular örneklenir
SEED = 42


def _build(questions, passages):
    """ questions[i]'nin doğru pasajı passages[i]. Pasajları tekilleştirip qrels üretir. """
    corpus = []
    index = {}  # pasaj metni -> corpus'taki sırası
    qrels = []

    for passage in passages:
        if passage not in index:
            index[passage] = len(corpus)
            corpus.append(passage)
        qrels.append({index[passage]})
    return list(questions), corpus, qrels


def _load_mteb(repo, prefix="", max_queries=None):
    """MTEB formatı (corpus / queries / qrels ayrı config'ler) -> (queries, corpus, qrels)."""
    corpus_ds = load_dataset(repo, f"{prefix}corpus", split="test")
    queries_ds = load_dataset(repo, f"{prefix}queries", split="test")
    qrels_ds = load_dataset(repo, f"{prefix}qrels", split="test")

    doc_col = "_id" if "_id" in corpus_ds.column_names else "id"
    q_col = "_id" if "_id" in queries_ds.column_names else "id"

    titles = corpus_ds["title"] if "title" in corpus_ds.column_names else [""] * len(corpus_ds)
    corpus = [f"{t} {x}".strip() if t else x for t, x in zip(titles, corpus_ds["text"])]
    doc_index = {str(d): i for i, d in enumerate(corpus_ds[doc_col])}

    relevant = defaultdict(set)
    for q, d, s in zip(qrels_ds["query-id"], qrels_ds["corpus-id"], qrels_ds["score"]):
        if s > 0 and str(d) in doc_index:
            relevant[str(q)].add(doc_index[str(d)])

    pairs = [(text, relevant[str(qid)])
             for qid, text in zip(queries_ds[q_col], queries_ds["text"]) if relevant.get(str(qid))]
    if max_queries and len(pairs) > max_queries:
        pairs = random.Random(SEED).sample(pairs, max_queries)

    return [p[0] for p in pairs], corpus, [p[1] for p in pairs]


def load_xquad():
    ds = load_dataset("google/xquad", "xquad.tr", split="validation")
    return _build(ds["question"], ds["context"])


def load_belebele():
    ds = load_dataset("facebook/belebele", "tur_Latn", split="test")
    return _build(ds["question"], ds["flores_passage"])


def load_turhistquad():
    return _load_mteb("mteb/TurHistQuadRetrieval")


def load_webfaq():
    return _load_mteb("mteb/WebFAQRetrieval", prefix="tur-", max_queries=WEBFAQ_MAX_QUERIES)


DATASETS = {
    "xquad-tr": load_xquad,
    "belebele-tr": load_belebele,
    "turhistquad": load_turhistquad,
    "webfaq-tr": load_webfaq,
}


if __name__ == "__main__":
    for name, loader in DATASETS.items():
        queries, corpus, qrels = loader()
        n_rel = sum(len(r) for r in qrels) / len(qrels)
        print(f"\n=== {name} ===")
        print(f"{len(queries)} soru, {len(corpus)} pasaj, soru başına {n_rel:.2f} doğru pasaj")
        doc_id = next(iter(qrels[0]))
        print(f"Örnek soru : {queries[0]}")
        print(f"Doğru pasaj: {corpus[doc_id][:150]}...")
