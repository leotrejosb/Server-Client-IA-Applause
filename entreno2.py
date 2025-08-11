import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Sequential, Input
from tensorflow.keras.layers import Dense, Dropout, Conv1D, MaxPooling1D, GlobalAveragePooling1D

# ==============================================
# 1. Procesamiento de imágenes y normalización
# ==============================================
clap_folder = "espectrogramas/Clap"
no_clap_folder = "espectrogramas/NoClap"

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
            features, lbl = process_image(os.path.join(folder, file), label)
            if features is not None:
                data.append(features)
                labels.append(lbl)

# Crear DataFrame
df = pd.DataFrame(data)
df["label"] = labels
df.to_csv("spectrogram_dataset.csv", index=False)  # Nombre unificado

# ==============================================
# 2. Preparación de datos para el modelo
# ==============================================
df = pd.read_csv("spectrogram_dataset.csv")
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
    Dropout(0.3),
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
    epochs=20,
    batch_size=16,
    validation_split=0.2,
    class_weight=class_weight,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(patience=7, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3)
    ]
)

model.save("clap_detection_model.keras")
print("fin")

import matplotlib.pyplot as plt


plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss', linestyle='dashed')
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Loss Over Epochs")
plt.legend()

# Plot Accuracy
plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linestyle='dashed')
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Accuracy Over Epochs")
plt.legend()

plt.show()

import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix

# Make predictions
y_pred = model.predict(X)
y_pred = (y_pred > 0.5).astype(int)  # Convert probabilities to 0 or 1

# Compute confusion matrix
cm = confusion_matrix(y, y_pred)

# Plot confusion matrix
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=["No Clap", "Clap"], yticklabels=["No Clap", "Clap"])
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.show()