"""
Türkçe retrieval veri setleri.

Her yükleyici aynı formatı döndürür:
    * queries : list[str] -> sorular
    * corpus : list[str] -> aranacak pasajlar (tekrarsız)
    * qrels : list[set[int]] -> queries[i]'nin doğru pasajlarının corpus indeksleri
"""
import os
from datasets import load_dataset
import huggingface_hub.file_download as _fd # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ["HF_HOME"] = os.path.join(ROOT, "hf_cache")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

_fd.are_symlinks_supported = lambda *a, **k: False # Windows symlink sorunu


def _build(questions, passages):
    """ questions[i]'nin doğru pasajı passages[i]. Pasajları tekilleştirip qrels üretir. """
    corpus = []
    index = {} # pasaj metni
    qrels = []

    for passage in passages:
        if passage not in index:
            index[passage] = len(corpus)
            corpus.append(passage)
        qrels.append({index[passage]})
    return list(questions), corpus, qrels

def load_xquad():
    ds = load_dataset("google/xquad", "xquad.tr", split="validation")
    return _build(ds["question"], ds["context"])


def load_belebele():
    ds = load_dataset("facebook/belebele", "tur_Latn", split="test")
    return _build(ds["question"], ds["flores_passage"])

DATASETS = {
    "xquad-tr": load_xquad,
    "belebele-tr": load_belebele,
}


if __name__ == "__main__":
    for name, loader in DATASETS.items():
        queries, corpus, qrels = loader()
        print(f"\n=== {name} ===")
        print(f"{len(queries)} soru, {len(corpus)} pasaj")
        doc_id = next(iter(qrels[0]))
        print(f"Örnek soru : {queries[0]}")
        print(f"Doğru pasaj: {corpus[doc_id][:150]}...")