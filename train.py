import os, json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

DATA = "dataset"
MODEL_DIR = "model"
OUT = "outputs"
IMG_SIZE = 128
BATCH = 32
EPOCHS = 30
CLASSES = ["MildDemented", "ModerateDemented", "NonDemented", "VeryMildDemented"]

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

train_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATA, "train"), image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH, class_names=CLASSES, label_mode="int",
    validation_split=0.2, subset="training", seed=42)
val_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATA, "train"), image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH, class_names=CLASSES, label_mode="int",
    validation_split=0.2, subset="validation", seed=42)
test_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATA, "test"), image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH, class_names=CLASSES, label_mode="int", shuffle=False)

train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

y_train = np.concatenate([y.numpy() for _, y in train_ds])
weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
class_weights = {int(k): float(v) for k, v in zip(np.unique(y_train), weights)}

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    tf.keras.layers.Rescaling(1./255),
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.05),
    tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(4, activation="softmax")
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint("model/dementia_model.keras", monitor="val_loss", save_best_only=True)
]
history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, class_weight=class_weights)
model = tf.keras.models.load_model("model/dementia_model.keras")
with open("model/class_names.json", "w") as f:
    json.dump(CLASSES, f)

y_true = np.concatenate([y.numpy() for _, y in test_ds])
probs = model.predict(test_ds)
y_pred = probs.argmax(axis=1)
print("Test accuracy:", accuracy_score(y_true, y_pred))
report = classification_report(y_true, y_pred, target_names=CLASSES, zero_division=0)
print(report)
with open("outputs/classification_report.txt", "w") as f:
    f.write(report)

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=CLASSES, yticklabels=CLASSES)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png")
plt.close()

plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(history.history["accuracy"], label="Train")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.title("Accuracy"); plt.xlabel("Epoch"); plt.legend()
plt.subplot(1,2,2)
plt.plot(history.history["loss"], label="Train")
plt.plot(history.history["val_loss"], label="Validation")
plt.title("Loss"); plt.xlabel("Epoch"); plt.legend()
plt.tight_layout(); plt.savefig("outputs/training_curves.png"); plt.close()
print("Training finished. Model and evaluation files saved.")
