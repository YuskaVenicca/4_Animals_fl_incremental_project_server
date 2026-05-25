import os
import time
import flwr as fl
import torch
from ultralytics import YOLO

# =========================================================
# CONFIG
# =========================================================

DATASET_PATH = "client_dataset"
MODEL_PATH = "global_model.pt"

# =========================================================
# DETECT CLIENT CLASS
# =========================================================

def get_active_class(dataset_path):
    for c in os.listdir(dataset_path):
        cpath = os.path.join(dataset_path, c)
        if not os.path.isdir(cpath):
            continue
        if any(f.lower().endswith((".jpg", ".jpeg", ".png")) for f in os.listdir(cpath)):
            return c
    return None

client_class_name = get_active_class(DATASET_PATH)
print(f"\nCLIENT CLASS: {client_class_name}\n")

# =========================================================
# FLOWER CLIENT
# =========================================================

class FlowerClient(fl.client.NumPyClient):

    def __init__(self):
        print("\nLOADING MODEL...\n")
        self.model = YOLO(MODEL_PATH)

    # =====================================================
    # GET PARAMETERS
    # =====================================================

    def get_parameters(self, config):
        return [
            val.detach().cpu().numpy()
            for _, val in self.model.model.state_dict().items()
        ]

    # =====================================================
    # SET PARAMETERS
    # =====================================================

    def set_parameters(self, parameters):
        state_dict = self.model.model.state_dict()
        for key, param in zip(state_dict.keys(), parameters):
            state_dict[key] = torch.tensor(param)
        self.model.model.load_state_dict(state_dict)

    # =====================================================
    # TRAIN
    # =====================================================

    def fit(self, parameters, config):

        print("\nCLIENT TRAINING STARTED\n")

        start_time = time.time()

        # Load global weights
        self.set_parameters(parameters)

        # Fix YOLO config
        self.model.overrides["model"] = MODEL_PATH

        # Train
        self.model.train(
            data=DATASET_PATH,
            epochs=1,
            imgsz=224,
            batch=16,
            verbose=False
        )

        end_time = time.time()
        training_time = end_time - start_time

        print(f"\nTRAINING TIME: {training_time:.2f} seconds\n")

        # =====================================================
        # ACCURACY EVALUATION (LOCAL)
        # =====================================================

        correct = 0
        total = 0

        for class_name in os.listdir(DATASET_PATH):

            class_path = os.path.join(DATASET_PATH, class_name)

            if not os.path.isdir(class_path):
                continue

            for img_name in os.listdir(class_path):

                if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue

                img_path = os.path.join(class_path, img_name)

                results = self.model.predict(img_path, verbose=False)

                pred_class = results[0].names[
                    results[0].probs.top1
                ]

                if pred_class == class_name:
                    correct += 1

                total += 1

        accuracy = correct / total if total > 0 else 0

        print(f"ACCURACY: {accuracy:.4f}")

        return (
            self.get_parameters(config),
            total,
            {
                "training_time": training_time,
                "accuracy": accuracy,
                "class_name": client_class_name
            }
        )

# =========================================================
# START CLIENT
# =========================================================

print("\nCONNECTING TO SERVER...\n")

fl.client.start_numpy_client(
    server_address="192.168.68.1:8080",  # change if needed
    client=FlowerClient()
)