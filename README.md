<!--
GitHub özel CSS/font gömme izin vermez; stil için Markdown+HTML (badges, details) kullanıldı.
Bu dosyayı README.md olarak kaydedebilirsin.
-->

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white" />
  <a href="https://www.kaggle.com/code/yckale/deeplearning-trafficsign-cnnmodel?scriptVersionId=264158865">
    <img src="https://img.shields.io/badge/Kaggle-Notebook-20BEFF?logo=kaggle&logoColor=white" />
  </a>
  <img src="https://img.shields.io/badge/License-Choose%20One-lightgrey" />
</p>

<h1 align="center">DeepLearning Traffic Sign CNN Model (GTSRB)</h1>

<p align="center">
Bireysel yetkinlik geliştirme odaklı, yeniden üretilebilir ve okunaklı bir <b>trafik işareti sınıflandırma</b> pipeline’ı.<br/>
<sub>MobileNetV2 tabanlı transfer learning · mixed precision (FP16) · tf.data · AdamW + Cosine Warmup · MixUp/CutMix (güvenli) · Grad-CAM</sub>
</p>

---

## 🔎 Amaç

Bu çalışma, **kurumsal bir dille** bireysel öğrenimi geliştirmeye yöneliktir. Herhangi bir performans kanıtı/karşılaştırma iddiası taşımadan; veri hazırlama, modelleme, düzenlileştirme (regularization) ve açıklanabilirlik (explainability) adımlarını **yeniden üretilebilir** bir düzen içinde uygulamayı hedefler.

- **Notebook (Kaggle):** <https://www.kaggle.com/code/yckale/deeplearning-trafficsign-cnnmodel?scriptVersionId=264158865>
- **Ekosistem:** Python, TensorFlow/Keras, NumPy/Pandas, Matplotlib
- **Hızlandırma:** mixed precision (float16), tf.data prefetch, GPU memory growth

---

## 🧩 Giriş

Bu çalışmada aşağıdaki adımlar gerçekleştirilmiştir:

- **Veri Yükleme & Keşif:** Örnek grid görseller ve sınıf dağılım grafikleri ile veri incelendi.
- **Güvenli Augmentasyon + MixUp/CutMix:** Mask boyutları ≥ **1 px** garanti edilerek `pad_to_bounding_box` güvenli hale getirildi.
- **Transfer Learning (MobileNetV2):**
  - Önce **frozen training**
  - Ardından kademeli **fine-tune**
- **Model Değerlendirme:** `classification report`, `confusion matrix`, **per-class** metrikler ve **yanlış sınıflamalar** analizi.
- **Model Karar Görselleştirme:** **Grad-CAM** ile görselleştirme.
- **Inference Latency:** Model gecikmesi ölçüldü.

---

## ⚙️ Kullanılan Teknolojiler

- **Framework:** TensorFlow/Keras  
- **mixed precision:** FP16  
- **Pipeline:** `tf.data`  
- **Yardımcı Kütüphaneler:** NumPy, Pandas, Matplotlib

**Eğitim Stratejileri**
- **Optimizer:** AdamW (weight decay)
- **Learning Rate:** Cosine Warmup
- **Callback’ler:** EarlyStopping, ReduceLROnPlateau

---

## 📈 Test Metrikleri

| Metric          | Değer (Örnek Koşu) |
|-----------------|--------------------:|
| Accuracy        | ~0.58               |
| Macro-F1        | ~0.54               |
| Micro-F1        | ~0.58               |
| Top-5 Accuracy  | ~0.94               |

**Yorum:** Top-5 skorunun yüksek olması, doğru sınıfın çoğunlukla ilk 5 tahmin arasında yer aldığını; ancak **Top-1** belirsizliğinin önemli olduğunu gösterir.  
**Dikkat edilmesi önerilen sınıflar:**
- 🔻 **Recall’ı düşük sınıflar:** `0, 1, 3, 27, 37`
- 🔄 **Karışan (çekim yapan) sınıflar:** `2, 21, 25, 39`

Fine-tuning sonrası **train/val accuracy** birlikte artış göstermelidir. Aradaki fark büyürse, **augmentation** ve **regularization** güçlendirilebilir.

---

## 🧪 Eğitim & Model Detayları

### 🔁 Data Pipeline
- Güvenli **MixUp/CutMix**
- `tf.image.pad_to_bounding_box`
- **one-hot** etiketleme
- `prefetch` ile hız optimizasyonu

### 🧠 Model Mimarisi
- **MobileNetV2 (no-top)**
- `Rescaling(1/255)` → `GlobalAveragePooling` → `Dropout` → `Dense(Softmax)`

### 🛠️ Eğitim Süreci
- **Frozen Aşama:** AdamW + **Cosine Warmup**
- **Fine-tune Aşama:** AdamW (`clipnorm=1.0`)
- **Opsiyonel:** class weight, label smoothing

---

## 📸 Görselleştirme & Çıktılar

| Çıktı Türü                 | Dosya Yolu / Örnek                                                                          |
|---------------------------|-----------------------------------------------------------------------------------------------|
| 📉 Eğitim Eğrileri        | `outputs/MNv2_Frozen_acc.png`, `outputs/MNv2_Frozen_loss.png`, `outputs/MNv2_FT_*.png`       |
| 🔀 Karışıklık Matrisleri  | `outputs/cm_MNv2_FT.png`, `outputs/cm_norm_MNv2_FT.png`                                      |
| 📊 Per-Class Metrikler    | `outputs/per_class_metrics.csv`                                                              |
| ❌ Yanlış Sınıflamalar     | `outputs/miscls_MNv2/...`, `outputs/miscls_grid.png`                                         |
| 🔍 Grad-CAM Örnekleri     | `outputs/gradcam_samples/...`, `outputs/gradcam_grid.png`                                    |
| ⏱️ Latency Raporu         | `outputs/README_STABLE.md` içinde özet                                                       |
| 🏆 En İyi Model           | `outputs/mnv2_ft_best.keras`                                                                 |
| 📄 Kısa Özet              | `outputs/README_STABLE.md`, `outputs/model_compare.csv`                                      |

---

## 🚀 Sonuç & Gelecek Çalışmalar

Bu pipeline, **bootcamp** gereksinimlerine uygun kapsamlı **grafik**, **tablo** ve **görselleştirmeleri** üretir (eğri grafikleri, CM, per-class tablo, misclass örnekleri, Grad-CAM, latency).

### 🔧 Olası İyileştirmeler

**Regularization / Augment**
- **MixUp/CutMix** yoğunluğu azaltılabilir
- **Label smoothing** 0.03 → 0.01 veya tamamen kaldırılabilir
- **CB-Focal Loss** denenebilir

**Girdi Çözünürlüğü**
- `IMG_SIZE` 192 / 224 olarak artırılabilir  
  (özellikle benzer piktogram ve rakam ayrımı için)

**Mimari Alternatifleri**
- EfficientNetV2-S, ResNet50, ConvNeXt-T

**Eğitim Stratejisi**
- Daha uzun **cosine decay** eğitimi
- **Patience** ayarlarının yeniden düzenlenmesi
- **Balanced sampling** ile veri dengesizliğinin azaltılması

**Dağıtım**
- **TFLite**, **ONNX** export
- **Quantization**
- Hedef cihazda **latency** karşılaştırmaları

---

## 🔗 Linkler

- 📓 **Kaggle Notebook:**  
  https://www.kaggle.com/code/yckale/deeplearning-trafficsign-cnnmodel?scriptVersionId=264158865





