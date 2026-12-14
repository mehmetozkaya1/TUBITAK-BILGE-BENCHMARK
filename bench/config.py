"""Proje yolları ve Hugging Face ayarları (tek yerde).

Bu modül HF kütüphanelerinden ÖNCE import edilmelidir; `bench` paketi import edildiğinde
otomatik olarak yüklenir.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_FILE = os.path.join(ROOT, ".env")

HF_CACHE = os.path.join(ROOT, "hf_cache")      # indirilen her şey (git'e girmez)
MODELS_DIR = os.path.join(HF_CACHE, "models")  # modeller, düz klasör: <org>--<model>

RESULTS_DIR = os.path.join(ROOT, "results")
RESULTS_CSV = os.path.join(RESULTS_DIR, "retrieval.csv")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
REPORT_DIR = os.path.join(ROOT, "rapor")

os.environ["HF_HOME"] = HF_CACHE
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import huggingface_hub.file_download as _fd  # noqa: E402

# Windows'ta (Developer Mode kapalı) HF symlink desteğini yanlış tespit edip yarım dosya
# bırakabiliyor; trust_remote_code ile çekilen ek kod depoları bozuluyordu. Kopyalama moduna zorla.
_fd.are_symlinks_supported = lambda *a, **k: False


def model_dir(hf_name):
    """Modelin yerel klasörü, ör. BILGEM-AI/Bilge-embedding-1B -> hf_cache/models/BILGEM-AI--Bilge-embedding-1B"""
    return os.path.join(MODELS_DIR, hf_name.replace("/", "--"))


def hf_token():
    from dotenv import get_key
    return get_key(ENV_FILE, "HUGGINGFACE_API_TOKEN") if os.path.exists(ENV_FILE) else None
