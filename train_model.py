import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    recall_score,
    f1_score,
    make_scorer,
    classification_report,
)

# Grafiklerin kaydedileceği klasör kontrolü
if not os.path.exists("plots"):
    os.makedirs("plots")

print("Eğitim ve test veri setleri yükleniyor...")
X_train = pd.read_csv("X_train.csv")
X_test = pd.read_csv("X_test.csv")
y_train = pd.read_csv("y_train.csv").values.ravel()
y_test = pd.read_csv("y_test.csv").values.ravel()


f1_bad_scorer = make_scorer(f1_score, pos_label=0)

# Hiperparametre alanının tanımlanması
param_grid = {
    "max_depth": [3, 5, 7, 10, None],
    "min_samples_split": [2, 5, 10],
    "criterion": ["gini", "entropy"],
}

# Veri dengesizliği çözümü için class_weight='balanced' 
model = DecisionTreeClassifier(random_state=42, class_weight="balanced")

grid_search = GridSearchCV(model, param_grid, cv=5, scoring=f1_bad_scorer, n_jobs=-1)
grid_search.fit(X_train, y_train)

print("\n--- EN İYİ MODEL PARAMETRELERİ ---")
print(grid_search.best_params_)
print(f"Cross-Validation F1 Skoru (kötü sınıfı için): {grid_search.best_score_:.4f}")

# En iyi modeli seçip test seti üzerinde tahminleme
best_model = grid_search.best_estimator_
predictions = best_model.predict(X_test)


accuracy = accuracy_score(y_test, predictions)


sensitivity = recall_score(y_test, predictions, pos_label=0)

f1_val = f1_score(y_test, predictions, pos_label=0)

cm = confusion_matrix(y_test, predictions, labels=[0, 1])

tp = cm[0, 0]  # Gerçekte kötü — Tahminde kötü
fn = cm[0, 1]  # Gerçekte kötü — Tahminde iyi
fp = cm[1, 0]  # Gerçekte iyi  — Tahminde kötü
tn = cm[1, 1]  # Gerçekte iyi  — Tahminde iyi

specificity = tn / (tn + fp)  # İyi müşteriyi doğru tanıma oranı

print("\n--- TEST SETİ PERFORMANS SONUÇLARI ---")
print(f"Accuracy    : {accuracy:.4f}")
print(f"Sensitivity : {sensitivity:.4f}  ")
print(f"Specificity : {specificity:.4f} ")
print(f"F1-Score    : {f1_val:.4f} ")

# Tüm sınıflar için özet rapor
print("\n--- CLASSIFICATION REPORT ---")
print(classification_report(y_test, predictions, target_names=["kötü (0)", "iyi (1)"]))


# 1. Grafik: Confusion Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["kötü (0)", "iyi (1)"],
    yticklabels=["kötü (0)", "iyi (1)"],
)
plt.xlabel("Tahmin Edilen Durum")
plt.ylabel("Gerçek Durum")
plt.title("Confusion Matrix (Karmaşıklık Matrisi)")
plt.tight_layout()
plt.savefig("plots/confusion_matrix.png", dpi=150)
plt.close()


# 2. Grafik: Karar Ağacı Şeması
plt.figure(figsize=(40, 20))
plot_tree(
    best_model,
    feature_names=X_train.columns.tolist(),
    class_names=["kötü (0)", "iyi (1)"],
    filled=True,
    rounded=True,
    fontsize=8,
)
plt.title("Eğitilen Karar Ağacı Modeli Yapısı")
plt.tight_layout()
plt.savefig("plots/decision_tree_graph.png", dpi=150, bbox_inches="tight")
plt.close()

print("\nPerformans grafikleri 'plots/' klasörüne başarıyla kaydedildi.")



