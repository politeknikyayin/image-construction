# Görüntü Yeniden Üretme Probleminde Metasezgisel Algoritmaların Karşılaştırılması

Bu depo, çalışmada kullanılan deney ve analiz kodlarını içerir. Hedef bir gri tonlamalı görüntü, SSIM tabanlı uygunluk fonksiyonu ile sınırlı sayıda ton kullanılarak yeniden üretilir ve sekiz metasezgisel algoritma (GA, DE, PSO, WOA, MFO, SMA, DE-H, EA) karşılaştırılır.

## İçerik

| Dosya | Açıklama |
|---|---|
| `deney.py` | Ana deney ve analiz betiği (16×16, 32×32, 64×64; Pop = 50/100; T = 500/1000/5000; 30 çalıştırma) |
| `ek_deney.py` | Ek deneyler ve analizler (sıralı kodlama, gerçek görüntüler, 5 tonlu palet, tanılama kayıtları, süre ölçümü). `deney.py` değiştirilmeden kullanılır |
| `images/` | Hedef görüntüler (`goruntu1.png`, `goruntu2.png`, `goruntu3.png`) |
| `requirements.txt` | Python bağımlılıkları |

## Kurulum

Python 3.10 veya üstü gerekir.

```
pip install -r requirements.txt
```

## Ana deney

```
python deney.py selftest                                   # SSIM doğrulaması ve algoritma testleri (~1 dk)
python deney.py quick --images images/goruntu1.png images/goruntu2.png images/goruntu3.png
python deney.py all   --images images/goruntu1.png images/goruntu2.png images/goruntu3.png
```

Sonuçlar varsayılan olarak `sonuclar/` klasörüne yazılır. Yarıda kesilen çalıştırma aynı komutla kaldığı yerden devam eder.

## Ek deneyler

Ek deneyler, ana deneyin sonuçlarına (`sonuclar/`) ihtiyaç duyar.

```
python ek_deney.py selftest --ana sonuclar     # ana deneyi birebir tekrar ettiğini doğrular
python ek_deney.py all      --ana sonuclar     # selftest + süre ölçümü + ek deneyler + analiz
```

| Grup | İçerik |
|---|---|
| `kodlama` | Görüntü 1–3, sabit (sıralı) ton kodlaması |
| `gercek` | `camera` ve `cell` (scikit-image, CC0), 3 ton |
| `palet5` | Görüntü 1, `camera`, `cell`, 5 ton |
| `tani` | Ana deneyin tekrarı, popülasyon çeşitliliği ve değişen piksel kayıtları |
| `zaman` | Tek çekirdekte süre ölçümü |

Süre ölçümü sırasında bilgisayarı başka işle meşgul etmeyin. Çıktılar `sonuclar_ek/` altında toplanır: `raw/` (ham veri), `revizyon_ciktilari/cizelgeler/` (CSV, Markdown, XLSX) ve `revizyon_ciktilari/sekiller/` (PNG, PDF, SVG). Yalnızca analizi yenilemek için `python ek_deney.py analyze --ana sonuclar` çalıştırılır.

## Tekrarlanabilirlik

Tüm çalıştırmalar sabit ana tohumdan (`20261022`) türetilir. Aynı sürümlerle aynı sonuçlar elde edilir; sürüm bilgisi her çalıştırmada `run_info.json` dosyasına kaydedilir.

## Atıf

Çalışmanın künye bilgisi yayımlandığında buraya eklenecektir.
