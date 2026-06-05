import io
import os
import zipfile
from urllib.request import urlopen
import pandas as pd
from sklearn.model_selection import train_test_split

dataset_url = "https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip"
fallback_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"

column_names = [
    "checking_account_status", "duration", "credit_history", "purpose", "credit_amount",
    "savings_account", "employment_status", "installment_rate", "personal_status_sex",
    "other_debtors", "present_residence", "property", "age", "other_installment_plans",
    "housing", "number_of_existing_credits", "job", "dependents", "telephone",
    "foreign_worker", "credit_risk",
]

categorical_cols = [
    "checking_account_status", "credit_history", "purpose", "savings_account",
    "employment_status", "personal_status_sex", "other_debtors", "property",
    "other_installment_plans", "housing", "job", "telephone", "foreign_worker",
]

print("Veri seti internetten indiriliyor...")

# Veriyi çekme adımı
try:
    with urlopen(dataset_url, timeout=60) as response:
        content = response.read()
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        with zf.open("german.data") as f:
            df = pd.read_csv(f, sep=r"\s+", header=None, names=column_names)
except (OSError, KeyError, zipfile.BadZipFile):
    print("Ana URL calismadi, fallback URL deneniyor...")
    with urlopen(fallback_url, timeout=60) as response:
        text = response.read().decode("utf-8")
    df = pd.read_csv(io.StringIO(text), sep=r"\s+", header=None, names=column_names)

print(f"Toplam kayıt sayısı: {len(df)}")

# Hedef değişken dönüşümü: 1 -> 1 (iyi), 2 -> 0 (kötü)
# Orjinal veri setinde 1 iyi, 2 kötü olarak verilmiş biz  1 ve 0 yapıyoruz.
y = (df["credit_risk"] == 1).astype(int)
X = df.drop(columns=["credit_risk"])

# Kategorik değişkenleri One-Hot Encoding ile dönüştürme
X = pd.get_dummies(X, columns=categorical_cols, drop_first=False, dtype=int)

# Veri setini %80 eğitim, %20 test olarak bölüyoruz
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Oluşan verileri ana dizine csv olarak kaydetme
X_train.to_csv("X_train.csv", index=False)
X_test.to_csv("X_test.csv", index=False)
y_train.to_csv("y_train.csv", index=False, header=["credit_risk"])
y_test.to_csv("y_test.csv", index=False, header=["credit_risk"])

print(f"Eğitim Seti: {len(X_train)} | Test Seti: {len(X_test)}")
print("Veri ön işleme tamamlandı ve CSV dosyaları kaydedildi.")