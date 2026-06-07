# 🏦 Kredi Riski Sınıflandırması

### Karar Ağacı · German Credit Data · BLM0463 Veri Madenciliği

---

```
Accuracy   ████████████░░░░░░░░  61.5%
Sensitivity █████████████████░░░  85.0%
Specificity ██████████░░░░░░░░░░  51.4%
F1-Score   ███████████░░░░░░░░░  56.9%
```

---

## 📌 Proje Hakkında

Bu projede **Statlog (German Credit Data)** veri seti üzerinde **Karar Ağacı (Decision Tree)** algoritması kullanılarak kredi riski sınıflandırması yapılmıştır. Amaç; bir bankanın müşteri bilgilerine bakarak o müşterinin **iyi mi yoksa kötü bir kredi riski mi** olduğunu tahmin etmektir.

> 🎯 **Temel hedef:** Kötü kredi riskli müşterileri mümkün olduğunca kaçırmamak (yüksek Sensitivity).

---

## 🗂️ Veri Seti

| Özellik        | Değer                                                                                   |
| -------------- | --------------------------------------------------------------------------------------- |
| Kaynak         | [UCI ML Repository](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) |
| Toplam Örnek   | 1.000                                                                                   |
| Nitelik Sayısı | 20 (7 sayısal + 13 kategorik)                                                           |
| İyi Kredi      | 700 örnek (%70)                                                                         |
| Kötü Kredi     | 300 örnek (%30)                                                                         |
| Eğitim / Test  | %80 / %20 (stratified)                                                                  |

---

## ⚙️ Kullanılan Teknolojiler

![Python](https://img.shields.io/badge/Python-3.x-blue?style=flat-square&logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?style=flat-square&logo=scikit-learn)
![pandas](https://img.shields.io/badge/pandas-veri-150458?style=flat-square&logo=pandas)
![matplotlib](https://img.shields.io/badge/matplotlib-görsel-11557c?style=flat-square)
![seaborn](https://img.shields.io/badge/seaborn-görsel-4c72b0?style=flat-square)

---

## 🚀 Nasıl Çalıştırılır?

```bash
# 1. Gerekli kütüphaneleri yükle
pip install pandas scikit-learn matplotlib seaborn

# 2. Veri ön işleme — CSV dosyalarını oluşturur
python data_preprocessing.py

# 3. Modeli eğit ve sonuçları gör
python train_model.py
```

---

## 🔧 Model Detayları

Sınıf dengesizliğini çözmek için `class_weight='balanced'` kullanılmış; en iyi hiperparametreler **5 katlı GridSearchCV** ile bulunmuştur.

```python
param_grid = {
    "max_depth":          [3, 5, 7, 10, None],
    "min_samples_split":  [2, 5, 10],
    "criterion":          ["gini", "entropy"]
}
# Seçilen: max_depth=5 · min_samples_split=10 · criterion=entropy
```

> ⚠️ GridSearchCV skoru `make_scorer(f1_score, pos_label=0)` ile tanımlanmıştır.  
> Bu sayede model seçim kriteri ile raporlama metrikleri **tutarlı** hale getirilmiştir.

---

## 📊 Sonuçlar

### Performans Metrikleri

| Metrik          | Değer  | Açıklama                           |
| --------------- | ------ | ---------------------------------- |
| **Accuracy**    | 0.6150 | Genel doğruluk oranı               |
| **Sensitivity** | 0.8500 | Kötü müşterileri yakalama oranı ✅ |
| **Specificity** | 0.5143 | İyi müşterileri doğru tanıma oranı |
| **F1-Score**    | 0.5698 | Kötü sınıf için harmonik ortalama  |
| **CV F1-Score** | 0.5814 | 5-fold çapraz doğrulama skoru      |

### Classification Report

```
              precision    recall  f1-score   support

    kötü (0)       0.43      0.85      0.57        60
     iyi (1)       0.89      0.51      0.65       140

    accuracy                           0.62       200
   macro avg       0.66      0.68      0.61       200
weighted avg       0.75      0.62      0.63       200
```

### Confusion Matrix

```
                 Tahmin: Kötü   Tahmin: İyi
Gerçek: Kötü  [     51      |      9     ]   ← 51 doğru yakalandı
Gerçek: İyi   [     68      |     72     ]   ← 68 hatalı alarm
```

---

## 📈 Görseller

|                Confusion Matrix                 |                   Karar Ağacı                   |
| :---------------------------------------------: | :---------------------------------------------: |
| ![Confusion Matrix](plots/confusion_matrix.png) | ![Decision Tree](plots/decision_tree_graph.png) |

---

## 📁 Dosya Yapısı

```
📦 proje/
 ├── 📄 data_preprocessing.py   # Veri indirme, encoding, train-test split
 ├── 📄 train_model.py          # Model eğitimi, GridSearchCV, metrikler
 ├── 📄 X_train.csv             # Eğitim özellikleri
 ├── 📄 X_test.csv              # Test özellikleri
 ├── 📄 y_train.csv             # Eğitim etiketleri
 ├── 📄 y_test.csv              # Test etiketleri
 └── 📂 plots/
      ├── 🖼️ confusion_matrix.png
      └── 🖼️ decision_tree_graph.png
```

---

## 📖 Kaynaklar

- Hofmann, H. (1994). Statlog (German Credit Data). UCI ML Repository.

---

_BLM0463 Veri Madenciliğine Giriş — Dönem Projesi_
