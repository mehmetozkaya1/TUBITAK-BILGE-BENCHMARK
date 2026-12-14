# BİLGE Embedding – Türkçe Retrieval Benchmark Planı

## 1. Amaç
TÜBİTAK BİLGEM'in `BILGEM-AI/Bilge-embedding-1B` modelinin Türkçe retrieval başarısını benzer boyuttaki
(0.3B – 1.2B) çok dilli embedding modelleriyle karşılaştırmak.

- **Aşama 1 – Retrieval:** Sorgu verildiğinde model doğru pasajı ilk sıralarda getiriyor mu? (LLM yok, token harcanmaz)
- **Aşama 2 – Uçtan uca RAG (isteğe bağlı):** En iyi pasajlarla LLM (şimdilik Gemini) cevap üretir, cevap doğruluğu ölçülür.

## 2. Veri Setleri (Hugging Face)
| Veri seti | HF adı / alt küme | Boyut | Kullanım |
|---|---|---|---|
| XQuAD-tr | `google/xquad`, config `xquad.tr`, split `validation` | ~1190 soru, ~240 pasaj | soru → pasaj |
| Belebele-tr | `facebook/belebele`, split `tur_Latn` | ~900 soru, ~488 pasaj | soru → pasaj |
| Kendi verimiz | `data/custom.jsonl` (`{"query", "positive"}`) | serbest | alan içi test |
| (Sonra) TR-MTEB | `mteb` kütüphanesi Türkçe görevleri | — | standart sonuçlarla çapraz kontrol |

Ön işleme: pasajlar tekilleştirilip **korpus** oluşturulur; her soru için doğru pasajın indeksi (**qrels**) tutulur.

## 3. Modeller
| Kısa ad | HF adı | Parametre | Sorgu / doküman kuralı |
|---|---|---|---|
| bilge | `BILGEM-AI/Bilge-embedding-1B` | 1.2B | `prompt_name="query"` / `"document"` (modelde tanımlı) |
| qwen3-0.6b | `Qwen/Qwen3-Embedding-0.6B` | 0.6B | `prompt_name="query"` / prompt yok |
| me5-large-instruct | `intfloat/multilingual-e5-large-instruct` | 560M | `"Instruct: ...\nQuery: "` / önek yok |
| jina-v3 | `jinaai/jina-embeddings-v3` | 572M | `task="retrieval.query"` / `"retrieval.passage"` |
| gte-multilingual | `Alibaba-NLP/gte-multilingual-base` | 305M | önek yok (revision `9bbca17d…` sabit, bkz. §4) |
| embeddinggemma | `google/embeddinggemma-300m` | 300M | `prompt_name="query"` / `"document"` (HF'de lisans onayı gerekir) |
| (opsiyonel) qwen3-4b | `Qwen/Qwen3-Embedding-4B` | 4B | üst sınır referansı; 8 GB GPU'da sınırda |

> Her modelin kendi prompt/önek kuralına uyulmazsa karşılaştırma haksız olur.
>
> Çıkarılan: `BAAI/bge-m3` – torch 2.5.1 `.bin` ağırlığını yüklemiyor (torch ≥ 2.6 gerekir); kapsam dışı bırakıldı.

## 4. İndirme ve Temizlik (UYGULANDI – `download.py`)
`python download.py` (4B için `--with-4b`) veri setlerini ve modelleri indirir, her modeli CPU'da yükleyip doğrular.

```
hf_cache/                         # HF_HOME (git'e girmez), ≈ 8.5 GB
  models/<org>--<model>/          # modeller, düz klasör (snapshot_download local_dir)
  hub/                            # veri setleri + trust_remote_code ek kod depoları
  modules/                        # transformers ek kod modülleri
  datasets/                       # datasets arrow önbelleği
```

Benchmark script'inin **en başında** (HF import'larından önce) gerekenler:
```python
import os
os.environ["HF_HOME"] = os.path.abspath("hf_cache")   # mutlak yol olmalı
import huggingface_hub.file_download as _fd
_fd.are_symlinks_supported = lambda *a, **k: False    # Windows symlink sorunu
```
- Modeller Hub adıyla değil, klasör yoluyla yüklenir:
  `SentenceTransformer("hf_cache/models/BILGEM-AI--Bilge-embedding-1B", trust_remote_code=True)`
  (`download.py` içindeki `model_dir("BILGEM-AI/Bilge-embedding-1B")` yolu verir).
- Veri setleri: `load_dataset("google/xquad", "xquad.tr", split="validation")`,
  `load_dataset("facebook/belebele", "tur_Latn", split="test")`.

Karşılaşılan sorunlar ve çözümler:
- **Windows symlink:** Developer Mode kapalı → HF önbelleği yarım dosya bırakıyordu. Modeller `local_dir` ile düz klasöre iniyor; ek kod depoları için symlink kopyalama moduna zorlanıyor.
- **gte-multilingual:** Son sürüm (2026-11) yeni transformers (`model_type="gte"`) istiyor; transformers 4.56 ile çalışan revision `9bbca17d9273fd0d03d5725c7a4b0f6b45142062` sabitlendi.
- **jina-v3:** `einops` paketi gerekti (Python 3.10'a kuruldu: `python -m pip install einops`).
- **Bilge:** sentence-transformers 5.0 ile kaydedilmiş, bizde 3.4.1 → uyarı veriyor ama çalışıyor.

Temizlik: `Remove-Item -Recurse -Force hf_cache` (veya `python cleanup.py`).
Kontrol sırasında `~/.cache/huggingface/hub/datasets--facebook--belebele` altına küçük bir önbellek indi; o da silinebilir.

## 5. Değerlendirme Akışı
1. Veri setini yükle → `(queries, corpus, qrels)`.
2. Her model için:
   - fp16, `max_seq_length = 512`, GPU (RTX 4060 8 GB)
   - sorgular ve korpus `normalize_embeddings=True` ile encode
   - benzerlik = `query_emb @ corpus_emb.T` (kosinüs)
3. Metrikler: **nDCG@10 (ana)**, MRR@10, Recall@1/5/10, süre (sn), tepe VRAM.
4. Model sonrası bellek temizliği: `del model; gc.collect(); torch.cuda.empty_cache()`.
5. Sonuçlar her modelden sonra `results/retrieval.csv`'ye yazılır (çökme olursa kayıp olmaz).
6. Özet: model × veri seti pivot tablosu, ortalamaya göre sıralı.
7. Komut satırı: `--models`, `--datasets`, `--limit` (hızlı deneme için).

## 6. Aşama 2 – Uçtan Uca RAG (opsiyonel)
- 50–100 soruluk alt küme, top-3 pasaj → LLM cevabı.
- Değerlendirme: XQuAD referans cevabına göre exact-match / F1 (LLM-judge gerekmez, token tasarrufu).
- LLM soyut bir `generate(prompt) -> str` fonksiyonunun arkasında; Gemini biterse sağlayıcı değişimi tek yerden.

## 7. Dosya Yapısı
```
data/              # kendi veri setimiz
datasets_tr.py     # yükleyiciler -> (queries, corpus, qrels)
models.py          # model listesi + prompt kuralları
evaluate.py        # encode + metrikler
run_benchmark.py   # CLI giriş noktası
cleanup.py         # hf_cache silme
results/
hf_cache/          # indirilen modeller + veri setleri (git'e girmez)
```

## 8. Disk Kullanımı
| Model | Ağırlık |
|---|---|
| Bilge-embedding-1B | 2.54 GB |
| embeddinggemma-300m | 1.21 GB |
| Qwen3-Embedding-0.6B | 1.19 GB |
| jina-embeddings-v3 | 1.14 GB |
| multilingual-e5-large-instruct | 1.12 GB |
| gte-multilingual-base | 0.61 GB |
| Veri setleri (XQuAD-tr + Belebele-tr) | < 5 MB |
| **`hf_cache/` ölçülen toplam (6 model + veri + ek kodlar)** | **≈ 8.5 GB** |
| + Qwen3-Embedding-4B (opsiyonel, indirilmedi) | + 8.04 GB |

## 9. Yapılacaklar
- [x] `.gitignore`'a `hf_cache/`, `results/` ekle
- [x] Model + veri seti indirme (`download.py`)
- [ ] `download.log`'u `.gitignore`'a ekle, yeni dosyaları commit et
- [ ] Veri yükleyiciler (XQuAD-tr, Belebele-tr)
- [ ] Model listesi + prompt kuralları
- [ ] Metrik fonksiyonları
- [ ] Benchmark CLI + CSV çıktısı
- [ ] İlk deneme: `--models bilge qwen3-0.6b --limit 100`
- [ ] Tam koşu + sonuç yorumu
- [ ] (Ops.) Kendi veri setimiz
- [ ] (Ops.) Aşama 2 – RAG + Gemini
- [ ] `cleanup.py`
