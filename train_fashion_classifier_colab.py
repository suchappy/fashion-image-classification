
import os
import gc
import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from google.colab import drive, files
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight


#Подключение Google Drive и загрузка kaggle.json

drive.mount("/content/drive")

print("Загрузите kaggle.json")
uploaded = files.upload()

if "kaggle.json" not in uploaded:
    raise FileNotFoundError("Файл kaggle.json не загружен")

os.makedirs("/root/.kaggle", exist_ok=True)
shutil.copy("kaggle.json", "/root/.kaggle/kaggle.json")
os.chmod("/root/.kaggle/kaggle.json", 0o600)


#Пути и настройки

RAW_DIR = "/content/kaggle_fashion_raw"
DATASET_DIR = "/content/fashion_domain_dataset"

OUTPUT_DIR = "/content/drive/MyDrive/smart_wardrobe_model"

os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_SIZE = 224
BATCH_SIZE = 8
SEED = 42

HEAD_EPOCHS = 10
FINE_TUNE_EPOCHS = 20

MAX_PER_CLASS = 1200

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

MODEL_NAME = "clothing_general_efficientnetv2b0"

MODEL_PATH = os.path.join(OUTPUT_DIR, f"{MODEL_NAME}.keras")
TFLITE_PATH = os.path.join(OUTPUT_DIR, f"{MODEL_NAME}_float16.tflite")
LABELS_PATH = os.path.join(OUTPUT_DIR, f"{MODEL_NAME}_labels.txt")
HISTORY_PATH = os.path.join(OUTPUT_DIR, f"{MODEL_NAME}_history.json")

CLASSES = [
    "tshirt",
    "shirt",
    "sweater",
    "jacket",
    "dress",
    "jeans",
    "trousers",
    "shorts",
    "skirt",
    "shoes",
    "bag",
    "accessory",
]

ARTICLE_TO_CLASS = {
    "Tshirts": "tshirt",
    "Tops": "tshirt",
    "Shirts": "shirt",
    "Sweaters": "sweater",
    "Sweatshirts": "sweater",
    "Jackets": "jacket",
    "Blazers": "jacket",
    "Rain Jacket": "jacket",
    "Dresses": "dress",
    "Jeans": "jeans",
    "Trousers": "trousers",
    "Track Pants": "trousers",
    "Capris": "trousers",
    "Lounge Pants": "trousers",
    "Shorts": "shorts",
    "Skirts": "skirt",
    "Casual Shoes": "shoes",
    "Sports Shoes": "shoes",
    "Formal Shoes": "shoes",
    "Flats": "shoes",
    "Heels": "shoes",
    "Sandals": "shoes",
    "Flip Flops": "shoes",
    "Boots": "shoes",
    "Handbags": "bag",
    "Backpacks": "bag",
    "Clutches": "bag",
    "Duffel Bag": "bag",
    "Laptop Bag": "bag",
    "Messenger Bag": "bag",
    "Wallets": "bag",
    "Scarves": "accessory",
    "Caps": "accessory",
    "Hats": "accessory",
    "Belts": "accessory",
}

np.random.seed(SEED)
tf.random.set_seed(SEED)


#GPU / mixed precision


try:
    gpus = tf.config.list_physical_devices("GPU")

    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    if gpus:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        print("Mixed precision enabled")
    else:
        tf.keras.mixed_precision.set_global_policy("float32")

except Exception as e:
    print("GPU setup skipped:", e)

print("TensorFlow:", tf.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))


#Скачивание и подготовка датасета


print("\nОчистка старых папок")
shutil.rmtree(RAW_DIR, ignore_errors=True)
shutil.rmtree(DATASET_DIR, ignore_errors=True)

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(DATASET_DIR, exist_ok=True)

for class_name in CLASSES:
    os.makedirs(os.path.join(DATASET_DIR, class_name), exist_ok=True)

print("\nСкачивание датасета с Kaggle")

subprocess.run(
    [
        "kaggle",
        "datasets",
        "download",
        "-d",
        "paramaggarwal/fashion-product-images-small",
        "-p",
        RAW_DIR,
        "--unzip",
    ],
    check=True
)

styles_path = None
images_dir = None

for root, dirs, files_list in os.walk(RAW_DIR):
    if "styles.csv" in files_list:
        styles_path = os.path.join(root, "styles.csv")

    if os.path.basename(root) == "images":
        images_dir = root

print("styles.csv:", styles_path)
print("images:", images_dir)

if styles_path is None:
    raise FileNotFoundError("styles.csv не найден")

if images_dir is None:
    raise FileNotFoundError("Папка images не найдена")

df = pd.read_csv(styles_path, on_bad_lines="skip")

counts = {class_name: 0 for class_name in CLASSES}

for _, row in df.iterrows():
    article_type = row.get("articleType")
    item_id = row.get("id")

    if article_type not in ARTICLE_TO_CLASS:
        continue

    target_class = ARTICLE_TO_CLASS[article_type]

    if counts[target_class] >= MAX_PER_CLASS:
        continue

    try:
        item_id = str(int(item_id))
    except Exception:
        item_id = str(item_id)

    source_path = os.path.join(images_dir, f"{item_id}.jpg")

    if not os.path.exists(source_path):
        continue

    target_path = os.path.join(DATASET_DIR, target_class, f"{item_id}.jpg")
    shutil.copy2(source_path, target_path)

    counts[target_class] += 1

print("\nДатасет подготовлен:")
print(DATASET_DIR)

print("\nКоличество изображений по классам:")

for class_name, count in counts.items():
    print(f"{class_name:12s}: {count}")


#Проверка датасета


def count_images(dataset_dir, class_name):
    folder = os.path.join(dataset_dir, class_name)

    if not os.path.isdir(folder):
        return 0

    return len([
        file_name for file_name in os.listdir(folder)
        if file_name.lower().endswith(VALID_EXTENSIONS)
    ])

print("\nDataset check:")

class_counts = {}

for class_name in CLASSES:
    count = count_images(DATASET_DIR, class_name)
    class_counts[class_name] = count

    warning = "  <-- мало фото" if count < 80 else ""
    print(f"{class_name:12s}: {count}{warning}")

missing_classes = [
    class_name
    for class_name, count in class_counts.items()
    if count == 0
]

if missing_classes:
    print("\nВнимание: эти классы пустые:")
    print(missing_classes)


#Train / validation split


def make_file_dataset(dataset_dir, classes, validation_split=0.2):
    train_paths = []
    train_labels = []

    val_paths = []
    val_labels = []

    rng = np.random.default_rng(SEED)

    for class_index, class_name in enumerate(classes):
        folder = os.path.join(dataset_dir, class_name)

        if not os.path.isdir(folder):
            print("Нет папки:", folder)
            continue

        image_files = [
            os.path.join(folder, file_name)
            for file_name in os.listdir(folder)
            if file_name.lower().endswith(VALID_EXTENSIONS)
        ]

        image_files = np.array(image_files)
        rng.shuffle(image_files)

        if len(image_files) >= 5:
            val_count = max(1, int(len(image_files) * validation_split))
        else:
            val_count = 0

        val_files = image_files[:val_count]
        train_files = image_files[val_count:]

        train_paths.extend(train_files)
        train_labels.extend([class_index] * len(train_files))

        val_paths.extend(val_files)
        val_labels.extend([class_index] * len(val_files))

    train_paths = np.array(train_paths)
    train_labels = np.array(train_labels)

    val_paths = np.array(val_paths)
    val_labels = np.array(val_labels)

    train_indices = np.arange(len(train_paths))
    val_indices = np.arange(len(val_paths))

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)

    return (
        train_paths[train_indices],
        train_labels[train_indices],
        val_paths[val_indices],
        val_labels[val_indices],
    )


#tf.data pipeline


def decode_image(path, label, training=False):
    image_bytes = tf.io.read_file(path)

    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32)

    if training:
        image = tf.image.random_flip_left_right(image)
        image = tf.image.random_brightness(image, 0.08)
        image = tf.image.random_contrast(image, 0.90, 1.12)
        image = tf.image.random_saturation(image, 0.90, 1.10)

    image = tf.clip_by_value(image, 0.0, 255.0)

    return image, label

def make_tf_dataset(paths, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        ds = ds.shuffle(
            buffer_size=min(len(paths), 2000),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    ds = ds.map(
        lambda path, label: decode_image(path, label, training),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    ds = ds.apply(tf.data.experimental.ignore_errors())
    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds

def get_class_weights(labels):
    unique_classes = np.unique(labels)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=unique_classes,
        y=labels
    )

    class_weights = {
        int(class_id): float(weight)
        for class_id, weight in zip(unique_classes, weights)
    }

    class_weights = {
        class_id: min(weight, 4.0)
        for class_id, weight in class_weights.items()
    }

    return class_weights


#Модель EfficientNetV2B0


def build_model(num_classes):
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    base_model = tf.keras.applications.EfficientNetV2B0(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_preprocessing=True,
    )

    base_model.trainable = False

    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)

    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        dtype="float32"
    )(x)

    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.SparseTopKCategoricalAccuracy(
                k=3,
                name="top3_accuracy"
            )
        ]
    )

    return model, base_model


#Оценка


def evaluate_model(model, val_ds, class_names):
    y_true = []
    y_pred = []

    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)

        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))

    all_label_ids = list(range(len(class_names)))

    print("\nClassification report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=all_label_ids,
            target_names=class_names,
            zero_division=0
        )
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=all_label_ids
    )

    plt.figure(figsize=(14, 12))
    plt.imshow(cm, cmap="Blues")
    plt.title("EfficientNetV2B0 clothing classification")
    plt.colorbar()

    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=60, ha="right")
    plt.yticks(ticks, class_names)

    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.show()


#Экспорт в TFLite float16


def export_tflite(model_path, tflite_path):
    tf.keras.backend.clear_session()

    try:
        tf.keras.mixed_precision.set_global_policy("float32")
    except Exception as e:
        print("Mixed precision policy skipped:", e)

    model = tf.keras.models.load_model(model_path, compile=False)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]

    try:
        tflite_model = converter.convert()

    except Exception as first_error:
        print("Обычная конвертация не сработала.")
        print("Пробую конвертацию с SELECT_TF_OPS.")
        print("Ошибка:", first_error)

        converter = tf.lite.TFLiteConverter.from_keras_model(model)

        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]

        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS,
        ]

        converter.experimental_enable_resource_variables = True

        tflite_model = converter.convert()

    with open(tflite_path, "wb") as file:
        file.write(tflite_model)

    size_mb = os.path.getsize(tflite_path) / 1024 / 1024

    print("\nTFLite saved:")
    print(tflite_path)
    print(f"Size: {size_mb:.2f} MB")

    del model
    gc.collect()
    tf.keras.backend.clear_session()


#Обучение


train_paths, train_labels, val_paths, val_labels = make_file_dataset(
    DATASET_DIR,
    CLASSES
)

print("\nTrain images:", len(train_paths))
print("Validation images:", len(val_paths))

if len(train_paths) == 0 or len(val_paths) == 0:
    raise ValueError("Недостаточно изображений для обучения или валидации")

train_ds = make_tf_dataset(train_paths, train_labels, training=True)
val_ds = make_tf_dataset(val_paths, val_labels, training=False)

class_weights = get_class_weights(train_labels)

with open(LABELS_PATH, "w", encoding="utf-8") as file:
    for class_name in CLASSES:
        file.write(class_name + "\n")

model, base_model = build_model(len(CLASSES))

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=6,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.35,
        patience=3,
        min_lr=1e-7,
        verbose=1
    )
]

history_all = {
    "classes": CLASSES,
    "class_counts": class_counts,
    "settings": {
        "img_size": IMG_SIZE,
        "batch_size": BATCH_SIZE,
        "head_epochs": HEAD_EPOCHS,
        "fine_tune_epochs": FINE_TUNE_EPOCHS,
        "max_per_class": MAX_PER_CLASS,
        "model": "EfficientNetV2B0"
    }
}

print("\nStage 1: training classifier head")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=HEAD_EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

history_all["head"] = history.history

print("\nStage 2: fine-tuning EfficientNetV2B0")

base_model.trainable = True

for layer in base_model.layers[:-45]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.SparseTopKCategoricalAccuracy(
            k=3,
            name="top3_accuracy"
        )
    ]
)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=FINE_TUNE_EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

history_all["fine_tuning"] = history.history

best_model = tf.keras.models.load_model(MODEL_PATH)

print("\nFinal validation:")
evaluate_model(best_model, val_ds, CLASSES)

with open(HISTORY_PATH, "w", encoding="utf-8") as file:
    json.dump(history_all, file, ensure_ascii=False, indent=2)

export_tflite(MODEL_PATH, TFLITE_PATH)

print("\nГотово. Файлы сохранены:")
print(MODEL_PATH)
print(TFLITE_PATH)
print(LABELS_PATH)
print(HISTORY_PATH)