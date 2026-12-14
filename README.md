# BİLGE Embedding – Türkçe Retrieval Benchmark

TÜBİTAK BİLGEM'in `BILGEM-AI/Bilge-embedding-1B` modelini benzer boyuttaki çok dilli embedding
modelleriyle dört Türkçe veri seti üzerinde karşılaştırır.

**Rapor:** [rapor/BILGE_Turkce_Retrieval_Raporu.pdf](rapor/BILGE_Turkce_Retrieval_Raporu.pdf)

| Model | Parametre | Ortalama nDCG@10 |
|---|---|---|
| **BİLGE** | 1.2B | **77.0** |
| jina-v3 | 572M | 76.0 |
| multilingual-e5-large-instruct | 560M | 75.4 |
| gte-multilingual-base | 305M | 70.6 |
| Qwen3-Embedding-0.6B | 0.6B | 69.1 |

Veri setleri: XQuAD-tr, Belebele-tr (çeviri) · TurHistQuAD, WebFAQ-tr (özgün Türkçe).

## Klasör yapısı

```
bench/      kütüphane: yollar ve HF ayarları (config), veri yükleyiciler, modeller, metrikler
scripts/    çalıştırılabilir adımlar: indirme, benchmark, grafikler, rapor
results/    retrieval.csv + figures/
rapor/      PDF rapor
docs/       çalışma planı ve kurulum notları
hf_cache/   indirilen modeller ve veri setleri (git'e girmez)
```

## Kullanım

Tüm komutlar proje kökünden çalıştırılır. `.env` içinde `HUGGINGFACE_API_TOKEN` bulunmalıdır.

```bash
python -m scripts.download          # modeller + veri setleri -> hf_cache/ (~7.4 GB)
python -m scripts.run_benchmark     # -> results/retrieval.csv
python -m scripts.plot_results      # -> results/figures/
python -m scripts.make_report       # -> rapor/BILGE_Turkce_Retrieval_Raporu.pdf
```

Hızlı deneme: `python -m scripts.run_benchmark --models bilge qwen3-0.6b --limit 100`

Kurulum (Python 3.10):

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121   # CUDA destekli PyTorch
pip install -r requirements.txt
```

Sürümler sabitlenmiştir: gte-multilingual, transformers 4.57.1 ile uyumlu bir revizyona sabitli;
PyTorch'u 2.6+'ya yükseltmek bazı modellerin davranışını değiştirebilir.

Temizlik: `hf_cache/` klasörünü silmek yeterli.
