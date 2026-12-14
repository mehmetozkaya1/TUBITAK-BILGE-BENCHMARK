"""Benchmark için modelleri ve veri setlerini proje içindeki hf_cache/ klasörüne indirir.

Kullanım (proje kökünden):
    python -m scripts.download                 # 5 model + veri setleri
    python -m scripts.download --with-4b       # + Qwen3-Embedding-4B (~8 GB)
    python -m scripts.download --skip-verify   # modelleri yükleyerek doğrulamayı atla

Temizlik: hf_cache/ klasörünü silmek yeterli.
"""
import argparse
import os

from bench import config
from bench.config import model_dir

from datasets import load_dataset  # noqa: E402
from huggingface_hub import login, snapshot_download  # noqa: E402

# Model -> sabit revision. gte'nin son sürümü yeni transformers (model_type="gte") gerektiriyor;
# 4.56'da çalışan, ek kodlu (auto_map) son sürüm kullanılıyor.
REVISIONS = {"Alibaba-NLP/gte-multilingual-base": "9bbca17d9273fd0d03d5725c7a4b0f6b45142062"}

MODELS = [
    "BILGEM-AI/Bilge-embedding-1B",
    "Qwen/Qwen3-Embedding-0.6B",
    "intfloat/multilingual-e5-large-instruct",
    "jinaai/jina-embeddings-v3",
    "Alibaba-NLP/gte-multilingual-base",
]
OPTIONAL_MODELS = ["Qwen/Qwen3-Embedding-4B"]

# (ad, config, split)
DATASETS = [
    ("google/xquad", "xquad.tr", "validation"),
    ("facebook/belebele", "tur_Latn", "test"),
    # MTEB formatı: corpus / queries / qrels ayrı config'ler
    ("mteb/TurHistQuadRetrieval", "corpus", "test"),
    ("mteb/TurHistQuadRetrieval", "queries", "test"),
    ("mteb/TurHistQuadRetrieval", "qrels", "test"),
    ("mteb/WebFAQRetrieval", "tur-corpus", "test"),  # ~145 bin doküman, 26 MB
    ("mteb/WebFAQRetrieval", "tur-queries", "test"),
    ("mteb/WebFAQRetrieval", "tur-qrels", "test"),
]

# Kullanmadığımız formatlar (ONNX, OpenVINO, TF, Flax) indirilmez.
IGNORE = ["onnx/*", "*.onnx", "openvino/*", "*.msgpack", "*.h5", "*.ot", "*.tflite"]


def download_models(models, verify):
    failed = []
    for m in models:
        print(f"\n>>> {m}")
        try:
            # local_dir: düz klasöre indir (Windows'ta symlink gerektirmez).
            path = snapshot_download(m, local_dir=model_dir(m), ignore_patterns=IGNORE,
                                     revision=REVISIONS.get(m))
            if verify:
                # CPU'da bir kez yükle: trust_remote_code ile gelen ek kodlar da inmiş olur.
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(path, trust_remote_code=True, device="cpu")
                dim = model.encode(["deneme cümlesi"]).shape[-1]
                print(f"    OK (boyut={dim}, prompts={list((model.prompts or {}).keys())})")
                del model
        except Exception as e:
            print(f"    HATA: {type(e).__name__}: {e}")
            failed.append(m)
    return failed


def download_datasets():
    failed = []
    for name, config, split in DATASETS:
        print(f"\n>>> {name} [{config or '-'} / {split}]")
        try:
            ds = load_dataset(name, config, split=split)
            print(f"    OK ({len(ds)} satır, kolonlar={ds.column_names})")
        except Exception as e:
            print(f"    HATA: {type(e).__name__}: {e}")
            failed.append(name)
    return failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-4b", action="store_true")
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    token = config.hf_token()
    if token:
        login(token)

    print(f"Hedef klasör: {os.environ['HF_HOME']}")
    failed = download_datasets()
    failed += download_models(MODELS + (OPTIONAL_MODELS if args.with_4b else []), not args.skip_verify)

    print("\n" + ("Tümü hazır." if not failed else f"Başarısız: {failed}"))


if __name__ == "__main__":
    main()
