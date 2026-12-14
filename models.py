""" Benchmark modelleri ve her birinin sorgu/doküman encode kuralları """
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ["HF_HOME"] = os.path.join(ROOT, "hf_cache")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import huggingface_hub.file_download as _fd  # noqa: E402

_fd.are_symlinks_supported = lambda *a, **k: False

import logging  # noqa: E402
import warnings  # noqa: E402
import transformers  # noqa: E402

# Uyarıları deaktif etme
transformers.logging.set_verbosity_error()
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("transformers_modules").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

import torch  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

MODELS_DIR = os.path.join(ROOT, "hf_cache", "models")

MODELS = {
    "bilge": dict(
        hf_name="BILGEM-AI/Bilge-embedding-1B", params="1.2B",
        query={"prompt_name": "query"}, doc={"prompt_name": "document"},
    ),
    "qwen3-0.6b": dict(
        hf_name="Qwen/Qwen3-Embedding-0.6B", params="0.6B",
        query={"prompt_name": "query"}, doc={},
    ),
    "jina-v3": dict(
        hf_name="jinaai/jina-embeddings-v3", params="572M",
        query={"task": "retrieval.query"}, doc={"task": "retrieval.passage"},
    ),
    "me5-large-instruct": dict(
        hf_name="intfloat/multilingual-e5-large-instruct", params="560M",
        query={"prefix": "Instruct: Given a question, retrieve passages that answer the question\nQuery: "},
        doc={},
    ),
    "gte-multilingual": dict(
        hf_name="Alibaba-NLP/gte-multilingual-base", params="305M",
        query={}, doc={},
    ),
    "embeddinggemma": dict(
        hf_name="google/embeddinggemma-300m", params="300M",
        query={"prompt_name": "query"}, doc={"prompt_name": "document"},
        dtype=torch.bfloat16,  # fp16'da taşma yapıyor
    ),
}

def model_path(key):
    return os.path.join(MODELS_DIR, MODELS[key]["hf_name"].replace("/", "--"))


def load_model(key, max_seq_length=512):
    cfg = MODELS[key]
    cuda = torch.cuda.is_available()
    dtype = cfg.get("dtype", torch.float16) if cuda else torch.float32

    model = SentenceTransformer(
        model_path(key),
        trust_remote_code=True,
        device="cuda" if cuda else "cpu",
        model_kwargs={"torch_dtype": dtype},
    )

    model.max_seq_length = max_seq_length
    return model


def _encode(model, texts, rule, batch_size):
    kwargs = dict(batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=len(texts) > batch_size)

    if "prefix" in rule:
        texts = [rule["prefix"] + t  for t in texts]
    if "prompt_name" in rule:
        kwargs["prompt_name"] = rule["prompt_name"]
    if "task" in rule:
        kwargs["task"] = rule["task"]
        kwargs["prompt_name"] = rule["task"]

    return model.encode(texts, **kwargs).astype("float32")


def encode_queries(model, key, texts, batch_size=16):
    return _encode(model, texts, MODELS[key]["query"], batch_size)


def encode_docs(model, key, texts, batch_size=16):
    return _encode(model, texts, MODELS[key]["doc"], batch_size)


if __name__ == "__main__":
    # Örnek bir girdi ile encode test ediyoruz.
    docs = [
        "Siparişiniz kargoya verildikten sonra 1-3 iş günü içinde teslim edilir.",
        "Hasarlı gelen ürünleri 14 gün içinde ücretsiz iade edebilirsiniz.",
        "Koltuk takımlarımız 2 yıl garanti kapsamındadır.",
    ]
    query = ["Aldığım ürün kırık çıktı, geri gönderebilir miyim?"]

    for key in MODELS:
        model = load_model(key)
        scores = (encode_queries(model, key, query) @ encode_docs(model, key, docs).T)[0]
        best = int(scores.argmax())
        print(f"{key.capitalize():20s} skorlar={scores.round(3)}  en iyi={best}  {'✅' if best == 1 else '❌'}")
        del model
        torch.cuda.empty_cache()