"""results/retrieval.csv + results/figures/*.png -> rapor/BILGE_Turkce_Retrieval_Raporu.pdf"""
import os
from datetime import date

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

from bench.config import FIGURES_DIR as FIG
from bench.config import REPORT_DIR as OUT_DIR
from bench.config import RESULTS_CSV as CSV

OUT = os.path.join(OUT_DIR, "BILGE_Turkce_Retrieval_Raporu.pdf")

METRICS = ["nDCG@10", "MRR@10", "R@1", "R@5", "R@10"]
NATIVE = ["turhistquad", "webfaq-tr"]
TRANSLATED = ["xquad-tr", "belebele-tr"]
DATASET_NAMES = {"xquad-tr": "XQuAD-tr", "belebele-tr": "Belebele-tr",
                 "turhistquad": "TurHistQuAD", "webfaq-tr": "WebFAQ-tr"}
MODEL_NAMES = {"bilge": "BİLGE", "jina-v3": "jina-v3", "me5-large-instruct": "me5-large-instruct",
               "gte-multilingual": "gte-multilingual", "qwen3-0.6b": "Qwen3-0.6B"}
HIGHLIGHT = "bilge"

INK = colors.HexColor("#191919")
INK_2 = colors.HexColor("#666666")
BLUE = colors.HexColor("#257de0")
NAVY = colors.HexColor("#0e3d7e")
BAND = colors.HexColor("#eef5fe")
RULE = colors.HexColor("#e6e6e6")
HEAD = colors.HexColor("#f4f4f4")
WHITE = colors.white

FONT_DIR = r"C:\Windows\Fonts"
pdfmetrics.registerFont(TTFont("Segoe", os.path.join(FONT_DIR, "segoeui.ttf")))
pdfmetrics.registerFont(TTFont("Segoe-Bold", os.path.join(FONT_DIR, "segoeuib.ttf")))
pdfmetrics.registerFont(TTFont("Segoe-Italic", os.path.join(FONT_DIR, "segoeuii.ttf")))
pdfmetrics.registerFont(TTFont("Segoe-Light", os.path.join(FONT_DIR, "segoeuil.ttf")))
pdfmetrics.registerFontFamily("Segoe", normal="Segoe", bold="Segoe-Bold", italic="Segoe-Italic")

PAGE_W, PAGE_H = A4
MARGIN = 18 * mm
CONTENT_W = PAGE_W - 2 * MARGIN
COVER_BAND = 62 * mm

S = {
    "h1": ParagraphStyle("h1", fontName="Segoe-Bold", fontSize=15, leading=20, textColor=NAVY,
                         spaceBefore=4, spaceAfter=6),
    "h2": ParagraphStyle("h2", fontName="Segoe-Bold", fontSize=11.5, leading=15, textColor=INK,
                         spaceBefore=4, spaceAfter=4),
    "body": ParagraphStyle("body", fontName="Segoe", fontSize=10, leading=15, textColor=INK, spaceAfter=6),
    "lead": ParagraphStyle("lead", fontName="Segoe", fontSize=11, leading=16.5, textColor=INK, spaceAfter=8),
    "bullet": ParagraphStyle("bullet", fontName="Segoe", fontSize=10, leading=15, textColor=INK,
                             leftIndent=13, bulletIndent=2, spaceAfter=4),
    "caption": ParagraphStyle("caption", fontName="Segoe", fontSize=8.5, leading=12,
                              textColor=INK_2, spaceBefore=3, spaceAfter=4),
    "cell": ParagraphStyle("cell", fontName="Segoe", fontSize=8.8, leading=11.5, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="Segoe-Bold", fontSize=8.8, leading=11.5, textColor=INK),
    "tile_value": ParagraphStyle("tv", fontName="Segoe-Bold", fontSize=22, leading=26, textColor=NAVY),
    "tile_label": ParagraphStyle("tl", fontName="Segoe", fontSize=8.8, leading=12, textColor=INK_2),
}


def num(v, digits=1):
    return f"{v:.{digits}f}".replace(".", ",")


def p(text, style="body"):
    return Paragraph(text, S[style])


def bullets(items):
    return [Paragraph(t, S["bullet"], bulletText="•") for t in items]


def image(name, width=CONTENT_W):
    path = os.path.join(FIG, name)
    w, h = PILImage.open(path).size
    return Image(path, width=width, height=width * h / w)


def figure(name, caption, width=CONTENT_W):
    return [image(name, width), p(caption, "caption")]


def section(*parts):
    flat = []
    for part in parts:
        flat.extend(part if isinstance(part, list) else [part])
    return KeepTogether(flat)


def table(rows, col_widths, highlight_rows=()):
    data = [[Paragraph(str(c), S["cellb" if r == 0 or r in highlight_rows else "cell"])
             for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=col_widths, hAlign="LEFT")
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), HEAD),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK_2),
        ("LINEBELOW", (0, 1), (-1, -1), 0.4, RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    for r in highlight_rows:
        style.append(("BACKGROUND", (0, r), (-1, r), BAND))
    t.setStyle(TableStyle(style))
    return t


def tiles(items):
    cells = [[Paragraph(v, S["tile_value"]), Paragraph(lbl, S["tile_label"])] for v, lbl in items]
    w = CONTENT_W / len(items)
    t = Table([[c[0] for c in cells], [c[1] for c in cells]], colWidths=[w] * len(items))
    style = [
        ("BACKGROUND", (0, 0), (-1, -1), BAND),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, 0), 9),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 10),
    ]
    for i in range(1, len(items)):
        style.append(("LINEBEFORE", (i, 0), (i, -1), 2, WHITE))
    t.setStyle(TableStyle(style))
    return t


def callout(text):
    t = Table([[Paragraph(text, S["lead"])]], colWidths=[CONTENT_W])
    t.setStyle(TableStyle([
        ("LINEBEFORE", (0, 0), (0, -1), 3, BLUE),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    return t


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.line(MARGIN, 13 * mm, PAGE_W - MARGIN, 13 * mm)
    canvas.setFont("Segoe", 8)
    canvas.setFillColor(INK_2)
    canvas.drawString(MARGIN, 9.5 * mm, "BİLGE Embedding Modeli · Türkçe Bilgi Erişimi Karşılaştırması")
    canvas.drawRightString(PAGE_W - MARGIN, 9.5 * mm, str(doc.page))
    canvas.restoreState()


def cover(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(NAVY)
    canvas.rect(0, PAGE_H - COVER_BAND, PAGE_W, COVER_BAND, stroke=0, fill=1)
    canvas.setFillColor(BLUE)
    canvas.rect(0, PAGE_H - COVER_BAND, PAGE_W, 2.2 * mm, stroke=0, fill=1)
    canvas.setFillColor(colors.HexColor("#9dc8f7"))
    canvas.setFont("Segoe-Bold", 9)
    canvas.drawString(MARGIN, PAGE_H - 17 * mm, "KARŞILAŞTIRMALI DEĞERLENDİRME RAPORU")
    canvas.setFillColor(WHITE)
    canvas.setFont("Segoe-Bold", 23)
    canvas.drawString(MARGIN, PAGE_H - 30 * mm, "BİLGE Embedding Modelinin")
    canvas.drawString(MARGIN, PAGE_H - 40 * mm, "Türkçe Bilgi Erişimi Performansı")
    canvas.setFont("Segoe", 10)
    canvas.setFillColor(colors.HexColor("#cce3fd"))
    canvas.drawString(MARGIN, PAGE_H - 51 * mm,
                      f"BILGEM-AI/Bilge-embedding-1B · 5 model · 4 veri seti · "
                      f"{date.today().strftime('%d.%m.%Y')}")
    canvas.restoreState()
    footer(canvas, doc)


def build():
    df = pd.read_csv(CSV)
    params = df.drop_duplicates("model").set_index("model")["params"].str.replace(".", ",", regex=False)
    avg = df.groupby("model")[METRICS].mean().sort_values("nDCG@10", ascending=False)
    order = list(avg.index)
    native = df[df.dataset.isin(NATIVE)].groupby("model")[METRICS].mean()
    trans = df[df.dataset.isin(TRANSLATED)].groupby("model")[METRICS].mean()
    sec = df.groupby("model")["sec"].sum()
    vram = df.groupby("model")["vram_gb"].max()

    def v(model, dataset, metric="nDCG@10"):
        return df[(df.model == model) & (df.dataset == dataset)][metric].iloc[0]

    def name(m):
        return MODEL_NAMES.get(m, m)

    second = order[1]
    native_order = list(native["nDCG@10"].sort_values(ascending=False).index)
    trans_order = list(trans["nDCG@10"].sort_values(ascending=False).index)
    hl = order.index(HIGHLIGHT) + 1

    story = [Spacer(1, COVER_BAND - 14 * mm)]

    story.append(section(
        p("Özet", "h1"),
        callout(
            f"Dört Türkçe veri seti üzerinde yapılan karşılaştırmada <b>BİLGE, ortalama başarıda ilk sırada</b> "
            f"yer aldı. Üstünlüğü özellikle gerçek Türkçe metinlerden oluşan veri setlerinde belirginleşiyor; "
            f"İngilizceden çevrilmiş veri setlerinde ise modeller arasındaki fark oldukça küçük."),
        Spacer(1, 8),
        tiles([
            (num(avg.loc["bilge", "nDCG@10"]), f"BİLGE'nin dört veri setindeki ortalama nDCG@10 puanı "
                                              f"(ikinci sıradaki {name(second)}: {num(avg.loc[second, 'nDCG@10'])})"),
            (num(native.loc["bilge", "nDCG@10"]), "Özgün Türkçe veri setlerinde ortalama nDCG@10 "
                                                  f"(en yakın rakip: {num(native['nDCG@10'].drop('bilge').max())})"),
            (num(v("bilge", "webfaq-tr")), "Gerçek web sorularından oluşan WebFAQ-tr'de nDCG@10; "
                                           f"me5-large-instruct'tan {num(v('bilge', 'webfaq-tr') - v('me5-large-instruct', 'webfaq-tr'))} puan yüksek"),
        ]),
        Spacer(1, 10),
    ))
    story += bullets([
        f"<b>Gerçek Türkçe metinlerde öne çıkıyor.</b> Özgün Türkçe veri setlerinde BİLGE "
        f"{num(native.loc['bilge', 'nDCG@10'])} puanla birinci; en düşük puan {num(native['nDCG@10'].min())}.",
        f"<b>Çeviri veri setleri modelleri ayırt etmiyor.</b> XQuAD-tr ve Belebele-tr'de tüm modeller "
        f"{num(trans['nDCG@10'].min())}–{num(trans['nDCG@10'].max())} aralığında; burada "
        f"{name(trans_order[0])} çok az farkla önde.",
        f"<b>Daha yüksek doğruluk, daha yüksek maliyetle geliyor.</b> 1,2 milyar parametreli BİLGE, "
        f"me5-large-instruct'a göre yaklaşık {num(sec['bilge'] / sec['me5-large-instruct'])} kat daha uzun "
        f"sürede çalışıyor ve {num(vram['bilge'] / vram['me5-large-instruct'])} kat daha fazla GPU belleği kullanıyor.",
    ])
    story.append(section(Spacer(1, 4), figure(
        "0_genel_performans.png",
        "Şekil 1. Genel performans. Solda dört veri setinin, sağda yalnızca özgün Türkçe veri setlerinin "
        "ortalama nDCG@10 puanı. Parantez içindeki değerler birinci modele olan farkı gösterir.")))

    story.append(PageBreak())
    story.append(section(
        p("1. Çalışmanın amacı", "h1"),
        p("Bu çalışmada, TÜBİTAK BİLGEM tarafından yayımlanan <b>Bilge-embedding-1B</b> modelinin Türkçe "
          "metinlerdeki <b>bilgi erişimi</b> (retrieval) başarısı ölçülmüş ve benzer büyüklükteki (0,3–1,2 "
          "milyar parametre) yaygın çok dilli embedding modelleriyle karşılaştırılmıştır."),
        p("Bilgi erişiminde amaç, kullanıcının sorusuna en uygun metni büyük bir doküman havuzu içinden "
          "bulmaktır. Embedding modeli hem soruyu hem de dokümanları sayısal vektörlere dönüştürür; "
          "soruya en yakın vektörlere sahip dokümanlar sonuç olarak getirilir. Bu adım, arama motorlarının ve "
          "soru-cevap sistemlerinin temelini oluşturur: doğru doküman bulunamazsa sistemin doğru cevabı "
          "üretme şansı da kalmaz."),
    ))

    story.append(section(
        p("2. Yöntem", "h1"),
        p("2.1 Karşılaştırılan modeller", "h2"),
        table([["Model", "Hugging Face adı", "Parametre", "Vektör boyutu"]] + [
            [name(m), hf, params[m], dim] for m, (hf, dim) in [
                (m, {"bilge": ("BILGEM-AI/Bilge-embedding-1B", "2048"),
                     "jina-v3": ("jinaai/jina-embeddings-v3", "1024"),
                     "me5-large-instruct": ("intfloat/multilingual-e5-large-instruct", "1024"),
                     "gte-multilingual": ("Alibaba-NLP/gte-multilingual-base", "768"),
                     "qwen3-0.6b": ("Qwen/Qwen3-Embedding-0.6B", "1024")}[m]) for m in order]],
            [34 * mm, 80 * mm, 28 * mm, 32 * mm], highlight_rows=[hl]),
        p("Her model, geliştiricisinin önerdiği biçimde kullanılmıştır: soru ve dokümanlar, modelin "
          "beklediği talimat (prompt) veya önek ile kodlanmıştır. Örneğin BİLGE için modelle birlikte gelen "
          "Türkçe sorgu talimatı kullanılmıştır.", "caption"),
        Spacer(1, 6),
    ))

    story.append(section(
        p("2.2 Veri setleri", "h2"),
        p("Veri setleri kaynaklarına göre iki gruba ayrılmıştır. <b>Özgün Türkçe</b> veri setleri doğrudan "
          "Türkçe yazılmış metinlerden, <b>çeviri</b> veri setleri ise İngilizce kaynaklardan Türkçeye "
          "aktarılmış metinlerden oluşur."),
        table([
            ["Grup", "Veri seti", "İçerik", "Soru", "Doküman havuzu"],
            ["Özgün Türkçe", "WebFAQ-tr", "Türkçe web sitelerindeki sıkça sorulan sorular", "2.000*", "144.846"],
            ["Özgün Türkçe", "TurHistQuAD", "Türk tarihi ve teknolojisi üzerine soru-cevap", "1.024", "1.213"],
            ["Çeviri", "XQuAD-tr", "Wikipedia paragrafları üzerine sorular", "1.190", "240"],
            ["Çeviri", "Belebele-tr", "Okuma-anlama metinleri üzerine sorular", "900", "488"],
        ], [28 * mm, 26 * mm, 76 * mm, 18 * mm, 26 * mm]),
        p("* WebFAQ-tr'deki 10.000 sorudan 2.000'i rastgele (sabit tohum ile) seçilmiş, doküman havuzunun "
          "tamamı kullanılmıştır. TurHistQuAD'da her sorunun iki doğru dokümanı vardır.", "caption"),
        Spacer(1, 6),
    ))

    story.append(section(
        p("2.3 Değerlendirme ölçütleri", "h2"),
        p("Her soru için model, havuzdaki tüm dokümanları soruya benzerliklerine göre sıralar. Ölçütler, "
          "doğru dokümanın bu sıralamada ne kadar üstte yer aldığını gösterir. Tüm değerler 0–100 "
          "aralığındadır ve yüksek değer daha iyidir."),
        table([
            ["Ölçüt", "Ne ölçer?"],
            ["nDCG@10", "İlk 10 sonucun sıralama kalitesi; üst sıralardaki isabetlere daha fazla ağırlık verir. "
                        "<b>Ana ölçüttür.</b>"],
            ["MRR@10", "Doğru dokümanın ortalama sırası. 1. sırada bulunursa 1, 2. sırada 0,5 puan alır."],
            ["R@1", "Doğru doküman ilk sırada mı?"],
            ["R@5 / R@10", "Doğru doküman ilk 5 / ilk 10 sonuç içinde mi?"],
        ], [28 * mm, 146 * mm]),
        Spacer(1, 6),
        p("2.4 Çalışma ortamı", "h2"),
        p("Tüm modeller aynı koşullarda çalıştırılmıştır: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), "
          "yarı hassasiyet (fp16), en fazla 512 token uzunluk ve kosinüs benzerliğiyle tam arama."),
    ))

    story.append(Spacer(1, 10))
    rows = [["Model", "Param."] + METRICS + ["Süre (sn)", "Bellek (GB)"]]
    for m in order:
        rows.append([name(m), params[m]] + [num(avg.loc[m, k]) for k in METRICS]
                    + [f"{sec[m]:.0f}", num(vram[m])])
    story.append(section(
        p("3. Genel sonuçlar", "h1"),
        p(f"Dört veri setinin ortalamasında BİLGE {num(avg.loc['bilge', 'nDCG@10'])} puanla birinci "
          f"sırada yer aldı. {name(order[1])} ({num(avg.loc[order[1], 'nDCG@10'])}) ve "
          f"{name(order[2])} ({num(avg.loc[order[2], 'nDCG@10'])}) birbirine ve BİLGE'ye yakın bir grup "
          f"oluştururken, {name(order[3])} ve {name(order[4])} belirgin biçimde geride kaldı."),
        table(rows, [30 * mm, 14 * mm] + [18.4 * mm] * 5 + [17 * mm, 21 * mm], highlight_rows=[hl]),
        p("Dört veri setinin ortalaması. Süre: dört veri setinde soruların ve dokümanların kodlanması için "
          "geçen toplam süre. Bellek: en yüksek GPU bellek kullanımı.", "caption"),
        Spacer(1, 8),
    ))
    story.append(section(figure(
        "3_veri_seti_zorlugu.png",
        "Şekil 2. Veri setlerine göre nDCG@10. Çeviri veri setlerinde çizgiler üst üste binerken, özgün "
        "Türkçe veri setlerinde modeller arasındaki fark açılıyor.", width=CONTENT_W * 0.88)))

    story.append(Spacer(1, 10))
    rows = [["Model", "TurHistQuAD", "WebFAQ-tr", "Ortalama", "R@1 (ort.)", "R@10 (ort.)"]]
    for m in native_order:
        rows.append([name(m), num(v(m, "turhistquad")), num(v(m, "webfaq-tr")),
                     num(native.loc[m, "nDCG@10"]), num(native.loc[m, "R@1"]), num(native.loc[m, "R@10"])])
    story.append(section(
        p("4. Özgün Türkçe veri setleri", "h1"),
        p("Bu veri setleri doğrudan Türkçe yazılmış metinlerden oluşur ve modellerin gerçek Türkçe "
          "kullanımdaki başarısını daha iyi yansıtır. Puanların çeviri veri setlerine göre çok daha düşük "
          "olması, bu setlerin belirgin biçimde daha zor olduğunu gösterir."),
        table(rows, [40 * mm, 27 * mm, 27 * mm, 27 * mm, 26.5 * mm, 26.5 * mm],
              highlight_rows=[native_order.index(HIGHLIGHT) + 1]),
        p("İlk üç sütun nDCG@10 puanıdır; son iki sütun iki veri setinin ortalamasıdır.", "caption"),
        Spacer(1, 6),
    ))
    story.append(section(
        figure("5_ozgun_turkce.png", "Şekil 3. Özgün Türkçe veri setlerinde tüm ölçütler."),
        Spacer(1, 4),
        p("Değerlendirme", "h2"),
        bullets([
            f"<b>WebFAQ-tr</b>, Türkçe web sitelerindeki gerçek kullanıcı sorularını ve yaklaşık 145 bin "
            f"dokümanlık geniş bir havuzu içerir; pratikteki bir arama sistemine en çok benzeyen senaryodur. "
            f"Burada BİLGE {num(v('bilge', 'webfaq-tr'))} puanla birinci, jina-v3 "
            f"{num(v('jina-v3', 'webfaq-tr'))} puanla çok yakın ikinci. me5-large-instruct ise "
            f"{num(v('me5-large-instruct', 'webfaq-tr'))} puanda kalarak BİLGE'nin "
            f"{num(v('bilge', 'webfaq-tr') - v('me5-large-instruct', 'webfaq-tr'))} puan gerisine düşüyor.",
            f"<b>TurHistQuAD</b> tüm modeller için en zor veri seti (en yüksek puan "
            f"{num(df[df.dataset == 'turhistquad']['nDCG@10'].max())}). BİLGE nDCG@10 ve R@10'da önde "
            f"({num(v('bilge', 'turhistquad', 'R@10'))}); ancak doğru dokümanı tam ilk sıraya yerleştirmede "
            f"(R@1, MRR@10) jina-v3 ve me5-large-instruct daha başarılı. BİLGE'nin üstünlüğü, sorunun iki "
            f"doğru dokümanını birlikte ilk 10 sonuca taşıyabilmesinden geliyor.",
            f"Bu grupta BİLGE ile en zayıf model arasındaki fark yaklaşık "
            f"{num(native.loc['bilge', 'nDCG@10'] - native['nDCG@10'].min(), 0)} puan; çeviri veri setlerinde "
            f"bu fark {num(trans['nDCG@10'].max() - trans['nDCG@10'].min(), 0)} puanı geçmiyor.",
        ]),
    ))

    story.append(Spacer(1, 10))
    rows = [["Model", "XQuAD-tr", "Belebele-tr", "Ortalama", "R@1 (ort.)", "R@10 (ort.)"]]
    for m in trans_order:
        rows.append([name(m), num(v(m, "xquad-tr")), num(v(m, "belebele-tr")),
                     num(trans.loc[m, "nDCG@10"]), num(trans.loc[m, "R@1"]), num(trans.loc[m, "R@10"])])
    story.append(section(
        p("5. Çeviri veri setleri", "h1"),
        p("Bu veri setleri İngilizce kaynaklardan Türkçeye çevrilmiştir ve doküman havuzları küçüktür "
          "(240 ve 488 doküman). Çok dilli modellerin karşılaştırılmasında yaygın olarak kullanılırlar."),
        table(rows, [40 * mm, 27 * mm, 27 * mm, 27 * mm, 26.5 * mm, 26.5 * mm],
              highlight_rows=[trans_order.index(HIGHLIGHT) + 1]),
        p("İlk üç sütun nDCG@10 puanıdır; son iki sütun iki veri setinin ortalamasıdır.", "caption"),
        Spacer(1, 6),
    ))
    story.append(section(
        figure("6_ceviri.png", "Şekil 4. Çeviri veri setlerinde tüm ölçütler."),
        Spacer(1, 4),
        p("Değerlendirme", "h2"),
        bullets([
            f"Tüm modeller yüksek puan alıyor: nDCG@10 değerleri {num(trans['nDCG@10'].min())} ile "
            f"{num(trans['nDCG@10'].max())} arasında, R@10 değerleri ise "
            f"{num(df[df.dataset.isin(TRANSLATED)]['R@10'].min())} ile "
            f"{num(df[df.dataset.isin(TRANSLATED)]['R@10'].max())} arasında.",
            f"XQuAD-tr'de me5-large-instruct ({num(v('me5-large-instruct', 'xquad-tr'))}) BİLGE'nin "
            f"({num(v('bilge', 'xquad-tr'))}) önünde; Belebele-tr'de iki model neredeyse eşit "
            f"({num(v('bilge', 'belebele-tr'))} ve {num(v('me5-large-instruct', 'belebele-tr'))}).",
            "Puanların bu kadar yüksek ve birbirine yakın olması, bu veri setlerinin modelleri ayırt etmekte "
            "yetersiz kaldığını gösteriyor. Türkçe için model seçerken yalnızca çeviri veri setlerine "
            "dayanmak yanıltıcı olabilir.",
        ]),
    ))

    story.append(Spacer(1, 10))
    story.append(section(
        p("6. Doğruluk ve maliyet", "h1"),
        p(f"Doğruluk kadar hız ve donanım ihtiyacı da model seçiminde belirleyicidir. BİLGE en yüksek "
          f"ortalama puanı {sec['bilge']:.0f} saniyede ve {num(vram['bilge'])} GB GPU belleğiyle elde etti. "
          f"me5-large-instruct ise {num(avg.loc['bilge', 'nDCG@10'] - avg.loc['me5-large-instruct', 'nDCG@10'])} "
          f"puan geride kalmasına karşın yaklaşık iki kat hızlı ({sec['me5-large-instruct']:.0f} sn) ve "
          f"{num(vram['me5-large-instruct'])} GB bellekle çalıştı. jina-v3 doğrulukta BİLGE'ye yakın olsa da "
          f"bu ortamda en yavaş model oldu ({sec['jina-v3']:.0f} sn)."),
        figure("4_kalite_hiz.png",
               "Şekil 5. Ortalama nDCG@10 ve toplam kodlama süresi. Nokta büyüklüğü GPU bellek kullanımını "
               "gösterir; sol üst köşe hem hızlı hem doğru modelleri temsil eder.", width=CONTENT_W * 0.88),
        Spacer(1, 10),
    ))

    story.append(section(
        p("7. Sonuç", "h1"),
        bullets([
            "<b>BİLGE, Türkçe bilgi erişiminde karşılaştırılan modeller arasında en iyi genel sonucu "
            "veriyor.</b> Fark çeviri veri setlerinde küçük, gerçek Türkçe metinlerde ise belirgin.",
            "<b>Gerçek kullanıcı sorularına dayalı senaryolarda</b> (WebFAQ-tr) BİLGE ve jina-v3 öne çıkıyor; "
            "yaygın olarak tercih edilen me5-large-instruct bu senaryoda geride kalıyor.",
            "<b>Donanım ve hız önceliklendiriliyorsa</b> me5-large-instruct, daha düşük maliyetle güçlü bir "
            "alternatif olmaya devam ediyor.",
            "<b>Model büyüklüğü tek başına belirleyici değil:</b> Qwen3-0.6B, kendisinden yarı yarıya küçük "
            "gte-multilingual'in de gerisinde kaldı. Modelin eğitiminde Türkçeye verilen ağırlık, parametre "
            "sayısından daha etkili görünüyor.",
        ]),
    ))

    os.makedirs(OUT_DIR, exist_ok=True)
    doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=16 * mm, bottomMargin=18 * mm,
                            title="BİLGE Embedding Modelinin Türkçe Bilgi Erişimi Performansı",
                            subject="Türkçe embedding modellerinin karşılaştırmalı değerlendirmesi")
    doc.build(story, onFirstPage=cover, onLaterPages=footer)
    print(f"Rapor oluşturuldu: {OUT}")


if __name__ == "__main__":
    build()
