import os
import shutil
from sklearn.model_selection import train_test_split
from ultralytics import YOLO

# =========================================================
# DATASET PATH
# =========================================================

DATASET_PATH = "server_dataset"
OUTPUT_PATH = "server_dataset_split"

# =========================================================
# TRAINING CONFIG
# =========================================================

TRAIN_RATIO = 0.8
MODEL_NAME = "yolov8n-cls.pt"
EPOCHS = 10
IMAGE_SIZE = 224
BATCH_SIZE = 16
FINAL_MODEL_NAME = "best_server.pt"

# =========================================================
# SPLIT DATASET
# =========================================================

if os.path.exists(OUTPUT_PATH):
    shutil.rmtree(OUTPUT_PATH)
os.makedirs(OUTPUT_PATH, exist_ok=True)

# =========================================================
# DETECT CLASSES
# =========================================================

print("\nDETECTING CLASSES...\n")
classes = sorted(
    [
        folder
        for folder in os.listdir(DATASET_PATH)
        if os.path.isdir(
            os.path.join(DATASET_PATH, folder)
        )
    ]
)

print("CLASSES FOUND:\n")
for idx, cls in enumerate(classes):
    print(f"{idx} = {cls}")
print("\n")

# =========================================================
# CREATE TRAIN / VAL SPLIT
# =========================================================

for class_name in classes:
    print(
        f"PROCESSING: {class_name}"
    )
    class_path = os.path.join(
        DATASET_PATH,
        class_name
    )
    images = [
        img
        for img in os.listdir(class_path)
        if img.lower().endswith(
            (
                ".jpg",
                ".jpeg",
                ".png"
            )
        )
    ]

    # SPLIT DATASET

    train_imgs, val_imgs = train_test_split(
        images,
        train_size=TRAIN_RATIO,
        random_state=42
    )

    # CREATE OUTPUT FOLDERS

    train_dir = os.path.join(
        OUTPUT_PATH,
        "train",
        class_name
    )

    val_dir = os.path.join(
        OUTPUT_PATH,
        "val",
        class_name
    )

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    # COPY TRAIN IMAGES

    for img in train_imgs:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(train_dir, img)
        )

    # COPY VALIDATION IMAGES

    for img in val_imgs:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(val_dir, img)
        )

    print(
        f"Train images: {len(train_imgs)}"
    )

    print(
        f"Validation images: {len(val_imgs)}\n"
    )

# =========================================================
# LOAD YOLO MODEL
# =========================================================

print("\nLOADING YOLO MODEL...\n")
model = YOLO(MODEL_NAME)

# =========================================================
# TRAIN MODEL
# =========================================================

print("\nSTARTING TRAINING...\n")
model.train(
    data=OUTPUT_PATH,
    epochs=EPOCHS,
    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE
)

# =========================================================
# LOAD BEST.PT
# =========================================================

print("\nLOADING BEST MODEL...\n")
trained_model = YOLO(
    "runs/classify/train/weights/best.pt"
)

# =========================================================
# SAVE MODEL
# =========================================================

trained_model.save(
    FINAL_MODEL_NAME
)

print(
    f"\nMODEL SAVED:"
    f" {FINAL_MODEL_NAME}\n"
)

# =========================================================
# FINAL CLASS MAPPING
# =========================================================

print("FINAL CLASS INDEX:\n")
for idx, cls in enumerate(classes):
    print(f"{idx} = {cls}")
print("\n")
print(
    "\nINITIAL SERVER MODEL TRAINING COMPLETE\n"
)