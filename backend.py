import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Dense, Dropout, GlobalAveragePooling2D, BatchNormalization)
from tensorflow.keras.callbacks import (EarlyStopping, ModelCheckpoint, ReduceLROnPlateau)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

print("TF version:", tf.__version__)

# ============================================================
# STEP 3: Paths & Config
# ============================================================
DATASET_PATH = r"C:\Users\HP\OneDrive\Desktop\MAJOR\archive (5)"
TRAIN_PATH = os.path.join(DATASET_PATH, "Training")
TEST_PATH = os.path.join(DATASET_PATH, "Testing")
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS_FROZEN = 20
EPOCHS_FINETUNE = 50

# ============================================================
# STEP 4: Data Generators (flow_from_directory)
# ============================================================
# Training generator WITH augmentation
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)

# Test generator — NO augmentation, only preprocessing
test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train_generator = train_datagen.flow_from_directory(
    TRAIN_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)

test_generator = test_datagen.flow_from_directory(
    TEST_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False # Important: keep order for evaluation
)

print("Classes:", train_generator.class_indices)
print("Training samples:", train_generator.samples)
print("Testing samples :", test_generator.samples)

# ============================================================
# STEP 5: Class Weights (handles imbalance)
# ============================================================
from sklearn.utils.class_weight import compute_class_weight
labels = train_generator.classes
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(labels),
    y=labels
)
class_weight_dict = dict(enumerate(class_weights))
print("Class weights:", class_weight_dict)

# ============================================================
# STEP 6: Build Model
# ============================================================
base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)
base_model.trainable = False # Freeze for Phase 1

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(512, activation='relu')(x)
x = Dropout(0.4)(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.3)(x)
output = Dense(4, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)
model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

# ============================================================
# STEP 7: Phase 1 — Train Head Only
# ============================================================
callbacks_phase1 = [
    EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True, verbose=1),
    ModelCheckpoint('./best_model.keras', monitor='val_accuracy', save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7, verbose=1)
]

print("\n🔥 PHASE 1: Training classification head...")
history1 = model.fit(
    train_generator,
    validation_data=test_generator,
    epochs=EPOCHS_FROZEN,
    class_weight=class_weight_dict,
    callbacks=callbacks_phase1,
    verbose=1
)
print("Phase 1 Best Val Accuracy:", round(max(history1.history['val_accuracy']) * 100, 2), "%")

# ============================================================
# STEP 8: Phase 2 — Fine-Tune Top Layers
# ============================================================
print("\n🔥 PHASE 2: Fine-tuning top layers...")
base_model.trainable = True
for layer in base_model.layers[:-20]:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

callbacks_phase2 = [
    EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True, verbose=1),
    ModelCheckpoint('./best_model_finetuned.keras', monitor='val_accuracy', save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=4, min_lr=1e-8, verbose=1)
]

history2 = model.fit(
    train_generator,
    validation_data=test_generator,
    epochs=EPOCHS_FINETUNE,
    class_weight=class_weight_dict,
    callbacks=callbacks_phase2,
    verbose=1
)
print("\n✅ Phase 2 Best Val Accuracy:", round(max(history2.history['val_accuracy']) * 100, 2), "%")

# ============================================================
# STEP 9: Final Evaluation
# ============================================================
test_generator.reset()
loss, accuracy = model.evaluate(test_generator, verbose=0)
print(f"\n🎯 FINAL TEST ACCURACY: {round(accuracy * 100, 2)}%")

# ============================================================
# STEP 10: Plot Accuracy Curves
# ============================================================
acc = history1.history['val_accuracy'] + history2.history['val_accuracy']
tr_acc = history1.history['accuracy'] + history2.history['accuracy']

plt.figure(figsize=(10, 4))
plt.plot(tr_acc, label='Train Accuracy')
plt.plot(acc, label='Val Accuracy')
plt.axvline(x=len(history1.history['val_accuracy']), color='red', linestyle='--', label='Fine-tune starts')
plt.title('Accuracy over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()

from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score)

# Get predictions
test_generator.reset()
y_pred_probs = model.predict(test_generator, verbose=1)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = test_generator.classes
class_names = list(test_generator.class_indices.keys())

# 1. Classification Report (Precision, Recall, F1)
print("\n📊 CLASSIFICATION REPORT:")
print(classification_report(y_true, y_pred, target_names=class_names))

# 2. Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
fig, ax = plt.subplots(figsize=(8, 6))
disp.plot(ax=ax, cmap='Blues')
plt.title('Confusion Matrix — EfficientNetB0')
plt.tight_layout()
plt.savefig('./confusion_matrix.png', dpi=150)
plt.show()

# 3. Accuracy & Loss Curves
acc = history1.history['accuracy'] + history2.history['accuracy']
val_acc= history1.history['val_accuracy'] + history2.history['val_accuracy']
loss = history1.history['loss'] + history2.history['loss']
val_loss=history1.history['val_loss'] + history2.history['val_loss']

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.plot(acc, label='Train Accuracy')
ax1.plot(val_acc, label='Val Accuracy')
ax1.axvline(x=len(history1.history['accuracy']), color='red', linestyle='--', label='Fine-tune starts')
ax1.set_title('Accuracy over Epochs')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Accuracy')
ax1.legend(); ax1.grid(True)

ax2.plot(loss, label='Train Loss')
ax2.plot(val_loss, label='Val Loss')
ax2.axvline(x=len(history1.history['loss']), color='red', linestyle='--', label='Fine-tune starts')
ax2.set_title('Loss over Epochs')
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Loss')
ax2.legend(); ax2.grid(True)

plt.tight_layout()
plt.savefig('./accuracy_loss_curves.png', dpi=150)
plt.show()

# ============================================================
# STEP 11: Single Image Prediction
# ============================================================
import cv2
img_path = r"C:\Users\HP\OneDrive\Desktop\MAJOR\archive (5)"
img = cv2.imread(img_path)
if img is not None:
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = preprocess_input(img.astype(np.float32))
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img)
    print("\n🧠 Predicted Class:", class_names[np.argmax(pred)])
    print("Confidence :", round(np.max(pred) * 100, 2), "%")
else:
    print(f"Failed to load image at {img_path}")

from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

# Binarize true labels
y_true_bin = label_binarize(y_true, classes=[0,1,2,3])
plt.figure(figsize=(8, 6))
colors = ['blue', 'red', 'green', 'orange']

for i, (cls_name, color) in enumerate(zip(class_names, colors)):
    fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_probs[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color=color, label=f'{cls_name} (AUC = {roc_auc:.3f})')

plt.plot([0,1],[0,1],'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve — EfficientNetB0')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('./roc_curve.png', dpi=150)
plt.show()
