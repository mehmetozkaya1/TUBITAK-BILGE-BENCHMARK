# BİLGE Embedding – Türkçe Retrieval Benchmark Planı

## 1. Amaç
TÜBİTAK BİLGEM'in `BILGEM-AI/Bilge-embedding-1B` modelinin Türkçe retrieval başarısını benzer boyuttaki
(0.3B – 1.2B) çok dilli embedding modelleriyle karşılaştırmak. Sorgu verildiğinde model doğru
pasajı ilk sıralarda getiriyor mu? (LLM yok, token harcanmaz)

## 2. Veri Setleri (Hugging Face)
| Veri seti | HF adı / alt küme | Boyut | Grup |
|---|---|---|---|
| XQuAD-tr | `google/xquad`, config `xquad.tr`, split `validation` | 1190 soru, 240 pasaj | çeviri |
| Belebele-tr | `facebook/belebele`, config `tur_Latn`, split `test` | 900 soru, 488 pasaj | çeviri |
| TurHistQuAD | `mteb/TurHistQuadRetrieval` | 1024 soru, 1213 pasaj | özgün Türkçe |
| WebFAQ-tr | `mteb/WebFAQRetrieval`, `tur-*` | 2000 soru (örneklem), 144.846 pasaj | özgün Türkçe |

Ön işleme: pasajlar tekilleştirilip **korpus** oluşturulur; her soru için doğru pasajın indeksi (**qrels**) tutulur.

## 3. Modeller
| Kısa ad | HF adı | Parametre | Sorgu / doküman kuralı |
|---|---|---|---|
| bilge | `BILGEM-AI/Bilge-embedding-1B` | 1.2B | `prompt_name="query"` / `"document"` (modelde tanımlı) |
| qwen3-0.6b | `Qwen/Qwen3-Embedding-0.6B` | 0.6B | `prompt_name="query"` / prompt yok |
| me5-large-instruct | `intfloat/multilingual-e5-large-instruct` | 560M | `"Instruct: ...\nQuery: "` / önek yok |
| jina-v3 | `jinaai/jina-embeddings-v3` | 572M | `task="retrieval.query"` / `"retrieval.passage"` |
| gte-multilingual | `Alibaba-NLP/gte-multilingual-base` | 305M | önek yok (revision `9bbca17d…` sabit, bkz. §4) |
| (opsiyonel) qwen3-4b | `Qwen/Qwen3-Embedding-4B` | 4B | üst sınır referansı; 8 GB GPU'da sınırda |

> Her modelin kendi prompt/önek kuralına uyulmazsa karşılaştırma haksız olur.
>
> Kapsam dışı: `BAAI/bge-m3` ve `google/embeddinggemma-300m` (ikisi de PyTorch ≥ 2.6 gerektiriyor).

## 4. İndirme ve Temizlik (UYGULANDI – `scripts/download.py`)
`python -m scripts.download` (4B için `--with-4b`) veri setlerini ve modelleri indirir, her modeli CPU'da yükleyip doğrular.

```
hf_cache/                         # HF_HOME (git'e girmez), ≈ 7.4 GB
  models/<org>--<model>/          # modeller, düz klasör (snapshot_download local_dir)
  hub/                            # veri setleri + trust_remote_code ek kod depoları
  modules/                        # transformers ek kod modülleri
  datasets/                       # datasets arrow önbelleği
```

HF ayarları (`HF_HOME`, Windows symlink düzeltmesi) `bench/config.py` içinde tek yerde yapılır;
`bench` paketi import edildiğinde otomatik uygulanır.
- Modeller Hub adıyla değil, klasör yoluyla yüklenir: `bench.config.model_dir("BILGEM-AI/Bilge-embedding-1B")`.
- Veri setleri `bench/datasets_tr.py` içindeki yükleyicilerle okunur.

Karşılaşılan sorunlar ve çözümler:
- **Windows symlink:** Developer Mode kapalı → HF önbelleği yarım dosya bırakıyordu. Modeller `local_dir` ile düz klasöre iniyor; ek kod depoları için symlink kopyalama moduna zorlanıyor.
- **gte-multilingual:** Son sürüm (2026-11) yeni transformers (`model_type="gte"`) istiyor; transformers 4.56 ile çalışan revision `9bbca17d9273fd0d03d5725c7a4b0f6b45142062` sabitlendi.
- **jina-v3:** `einops` paketi gerekti (Python 3.10'a kuruldu: `python -m pip install einops`).
- **Bilge:** sentence-transformers 5.0 ile kaydedilmiş, bizde 3.4.1 → uyarı veriyor ama çalışıyor.

Temizlik: `Remove-Item -Recurse -Force hf_cache`.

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

## 6. Dosya Yapısı
```
bench/                 # kütüphane
  config.py            # yollar + HF ayarları (tek yer)
  datasets_tr.py       # yükleyiciler -> (queries, corpus, qrels)
  models.py            # model listesi + prompt kuralları + encode
  metrics.py           # nDCG@10, MRR@10, Recall@1/5/10
scripts/               # çalıştırılabilir (python -m scripts.<ad>)
  download.py          # model + veri seti indirme
  run_benchmark.py     # benchmark -> results/retrieval.csv
  plot_results.py      # grafikler -> results/figures/
  make_report.py       # PDF rapor -> rapor/
results/               # retrieval.csv + figures/
rapor/                 # PDF rapor
docs/PLAN.md
hf_cache/              # indirilen modeller + veri setleri (git'e girmez)
```

## 7. Disk Kullanımı
| Model | Ağırlık |
|---|---|
| Bilge-embedding-1B | 2.54 GB |
| Qwen3-Embedding-0.6B | 1.19 GB |
| jina-embeddings-v3 | 1.14 GB |
| multilingual-e5-large-instruct | 1.12 GB |
| gte-multilingual-base | 0.61 GB |
| Veri setleri (4 adet, WebFAQ-tr dahil) | ≈ 30 MB |
| **`hf_cache/` ölçülen toplam (5 model + veri + ek kodlar)** | **≈ 7.4 GB** |
| + Qwen3-Embedding-4B (opsiyonel, indirilmedi) | + 8.04 GB |

## 8. Durum
- [x] Model + veri seti indirme
- [x] Veri yükleyiciler (XQuAD-tr, Belebele-tr, TurHistQuAD, WebFAQ-tr)
- [x] Model listesi + prompt kuralları
- [x] Metrik fonksiyonları
- [x] Benchmark CLI + CSV çıktısı
- [x] Tam koşu (5 model × 4 veri seti)
- [x] Grafikler + PDF rapor
