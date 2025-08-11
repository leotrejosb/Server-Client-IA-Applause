import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Sequential, Input
from tensorflow.keras.layers import Dense, Dropout, Conv1D, MaxPooling1D, GlobalAveragePooling1D
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_curve, auc, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================================
# 1. Procesamiento de imágenes y normalización
# ==============================================
clap_folder = "espCom/Clap"
no_clap_folder = "espCom/NoClap"

data = []
labels = []

def process_image(file_path, label, img_size=(128, 128)):
    img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error cargando: {file_path}")
        return None
    img = cv2.resize(img, img_size)
    return img.flatten() / 255.0, label  # Normalización incluida

# Procesar todas las imágenes
for folder, label in [(clap_folder, 1), (no_clap_folder, 0)]:
    for file in os.listdir(folder):
        if file.lower().endswith(".png"):
            result = process_image(os.path.join(folder, file), label)
            if result is not None:
                features, lbl = result
                data.append(features)
                labels.append(lbl)

# Crear DataFrame
df = pd.DataFrame(data)
df["label"] = labels
df.to_csv("espCom_dataset.csv", index=False)  # Nombre unificado

# ==============================================
# 2. Preparación de datos para el modelo
# ==============================================
df = pd.read_csv("espCom_dataset.csv")
X = df.drop("label", axis=1).values
y = df["label"].values

# Redimensionar correctamente (samples, 16384, 1)
X = X.reshape(X.shape[0], 128*128, 1)  # 128x128 = 16384

# ==============================================
# 3. Modelo CNN ajustado para espectrogramas
# ==============================================
model = Sequential([
    Input(shape=(16384, 1)),
    Conv1D(64, 3, activation='relu', padding='same'),
    MaxPooling1D(2),
    Conv1D(128, 3, activation='relu', padding='same'),
    GlobalAveragePooling1D(),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

# ==============================================
# 4. Entrenamiento con manejo de desbalanceo
# ==============================================
class_weight = {0: 1.5, 1: 1}  # Ajuste para clase minoritaria

history = model.fit(
    X,
    y,
    epochs=30,
    batch_size=10,
    validation_split=0.2,
    class_weight=class_weight,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(patience=7, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3)
    ]
)

model.save("clap_Com.keras")
print("Modelo guardado correctamente.")

# ==============================================
# 5. VALIDACIÓN EN CONJUNTO DE PRUEBA
# ==============================================
# Cargar dataset completo
df = pd.read_csv("espCom_dataset.csv")
X = df.drop("label", axis=1).values.reshape(-1, 16384, 1)
y = df["label"].values

# Dividir en entrenamiento (60%), validación (20%) y prueba (20%)
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    stratify=y,  # Mantener proporción de clases
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=0.25,  # 0.25 * 0.8 = 0.2
    stratify=y_temp,
    random_state=42
)

# Reentrenar modelo con conjuntos específicos
model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=32,
    validation_data=(X_val, y_val),  # Usar datos de validación explícitos
    class_weight=class_weight,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(patience=7, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3)
    ]
)

# ==============================================
# 6. EVALUACIÓN FINAL EN CONJUNTO DE PRUEBA
# ==============================================
# Evaluación cuantitativa
y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int)

print("\nReporte de Clasificación:")
print(classification_report(y_test, y_pred, target_names=["No Clap", "Clap"]))

# Curva ROC
fpr, tpr, thresholds = roc_curve(y_test, y_pred_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'Curva ROC (área = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('Tasa de Falsos Positivos')
plt.ylabel('Tasa de Verdaderos Positivos')
plt.title('Curva ROC - Detección de Aplausos')
plt.legend(loc="lower right")
plt.show()

# Matriz de Confusión Detallada
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
            xticklabels=["No Clap", "Clap"], 
            yticklabels=["No Clap", "Clap"])
plt.title("Matriz de Confusión - Conjunto de Prueba")
plt.xlabel("Predicciones")
plt.ylabel("Valores Reales")
plt.show()

# Guardar métricas de evaluación
eval_metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred),
    "recall": recall_score(y_test, y_pred),
    "f1": f1_score(y_test, y_pred),
    "auc": roc_auc
}

print("\nMétricas Clave:")
for metric, value in eval_metrics.items():
    print(f"{metric.capitalize()}: {value:.4f}")
