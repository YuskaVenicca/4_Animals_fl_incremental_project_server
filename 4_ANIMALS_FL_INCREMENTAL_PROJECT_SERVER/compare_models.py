from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt


# =========================================================
# TEST IMAGE
# =========================================================

IMAGE_PATH = "test_zebra.jpg"


# =========================================================
# LOAD MODELS
# =========================================================

print("\nLOADING MODELS...\n")

model_before = YOLO("best_server.pt")

model_after = YOLO("global_model.pt")

# =========================================================
# PREDICT USING OLD MODEL
# =========================================================

print("\nTESTING OLD MODEL...\n")

results_before = model_before.predict(
    IMAGE_PATH
)

pred_before = results_before[0].names[
    results_before[0].probs.top1
]

conf_before = float(
    results_before[0].probs.top1conf
)


# =========================================================
# PREDICT USING UPDATED MODEL
# =========================================================

print("\nTESTING UPDATED MODEL...\n")

results_after = model_after.predict(
    IMAGE_PATH
)

pred_after = results_after[0].names[
    results_after[0].probs.top1
]

conf_after = float(
    results_after[0].probs.top1conf
)


# =========================================================
# LOAD IMAGE
# =========================================================

img = cv2.imread(IMAGE_PATH)

img = cv2.cvtColor(
    img,
    cv2.COLOR_BGR2RGB
)


# =========================================================
# SHOW COMPARISON
# =========================================================

plt.figure(figsize=(12, 6))


# ---------------------------------------------------------
# OLD MODEL
# ---------------------------------------------------------

plt.subplot(1, 2, 1)

plt.imshow(img)

plt.title(
    f"Before FL\n"
    f"{pred_before}\n"
    f"Conf: {conf_before:.2f}"
)

plt.axis("off")


# ---------------------------------------------------------
# UPDATED MODEL
# ---------------------------------------------------------

plt.subplot(1, 2, 2)

plt.imshow(img)

plt.title(
    f"After FL\n"
    f"{pred_after}\n"
    f"Conf: {conf_after:.2f}"
)

plt.axis("off")


# =========================================================
# SHOW RESULT
# =========================================================

plt.tight_layout()

plt.show()


# =========================================================
# PRINT RESULTS
# =========================================================

print("\n==============================")

print("OLD MODEL PREDICTION:")

print(pred_before)

print(conf_before)

print("\nUPDATED MODEL PREDICTION:")

print(pred_after)

print(conf_after)

print("\n==============================")