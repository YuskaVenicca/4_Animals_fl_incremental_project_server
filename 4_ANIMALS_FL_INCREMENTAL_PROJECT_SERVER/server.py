import flwr as fl
import torch
from ultralytics import YOLO

# =========================================================
# CONFIG
# =========================================================

INITIAL_MODEL_PATH = "best_server.pt"
GLOBAL_MODEL_PATH = "global_model.pt"
SERVER_ADDRESS = "0.0.0.0:8080"
NUM_ROUNDS = 3

# =========================================================
# LOAD INITIAL MODEL
# =========================================================

print("\nLOADING INITIAL MODEL...\n")

model = YOLO(INITIAL_MODEL_PATH)
model.save(GLOBAL_MODEL_PATH)

print("\nINITIAL MODEL LOADED\n")

# =========================================================
# KNOWN CLASSES
# =========================================================

known_classes = ["Buffalo", "Elephant", "Rhino"]

# =========================================================
# EXPAND MODEL
# =========================================================

def expand_model(current_model, new_total_classes, new_class_name=None):

    global known_classes

    old_linear = current_model.model.model[9].linear
    old_outputs = old_linear.out_features
    in_features = old_linear.in_features

    print(f"\nEXPANDING MODEL {old_outputs} → {new_total_classes}\n")

    new_linear = torch.nn.Linear(in_features, new_total_classes)

    with torch.no_grad():
        new_linear.weight[:old_outputs] = old_linear.weight
        new_linear.bias[:old_outputs] = old_linear.bias

    current_model.model.model[9].linear = new_linear

    # ADD NEW CLASS NAME FROM CLIENT
    while len(known_classes) < new_total_classes:
        if new_class_name and new_class_name not in known_classes:
            known_classes.append(new_class_name)
        else:
            known_classes.append(f"New_Class_{len(known_classes)}")

    current_model.model.names = {
        i: cls for i, cls in enumerate(known_classes)
    }

    current_model.save(GLOBAL_MODEL_PATH)

    print("\nMODEL EXPANDED SUCCESSFULLY\n")

    for i, cls in enumerate(known_classes):
        print(f"{i} = {cls}")

    print()

    return YOLO(GLOBAL_MODEL_PATH)

# =========================================================
# STRATEGY
# =========================================================

class CustomStrategy(fl.server.strategy.FedAvg):

    def aggregate_fit(self, server_round, results, failures):

        global model

        print(f"\n========== ROUND {server_round} ==========\n")

        received_class_name = None

        # =================================================
        # PRINT CLIENT METRICS
        # =================================================

        for _, fit_res in results:

            print("\n--- CLIENT METRICS ---")

            if "training_time" in fit_res.metrics:
                print(f"Training Time: {fit_res.metrics['training_time']:.2f} sec")

            if "accuracy" in fit_res.metrics:
                print(f"Accuracy: {fit_res.metrics['accuracy']:.4f}")

            if "class_name" in fit_res.metrics:
                received_class_name = fit_res.metrics["class_name"]
                print(f"Class Name: {received_class_name}")

            print("----------------------\n")

        # =================================================
        # DETECT CLASS EXPANSION
        # =================================================

        for _, fit_res in results:

            params = fl.common.parameters_to_ndarrays(fit_res.parameters)

            client_classifier_weight = params[-2]
            client_classes = client_classifier_weight.shape[0]

            server_classes = model.model.model[9].linear.out_features

            if client_classes > server_classes:
                model = expand_model(
                    model,
                    client_classes,
                    new_class_name=received_class_name
                )

        # =================================================
        # AGGREGATION
        # =================================================

        aggregated_parameters, _ = super().aggregate_fit(
            server_round, results, failures
        )

        if aggregated_parameters is not None:

            print("\nUPDATING GLOBAL MODEL...\n")

            params = fl.common.parameters_to_ndarrays(aggregated_parameters)
            state_dict = model.model.state_dict()
            keys = list(state_dict.keys())

            for key, param in zip(keys, params):

                tensor_param = torch.tensor(param)

                if state_dict[key].shape != tensor_param.shape:
                    print(f"SKIPPING {key} shape mismatch")
                    continue

                state_dict[key].copy_(tensor_param)

            model.save(GLOBAL_MODEL_PATH)

            print("\nGLOBAL MODEL UPDATED\n")

        return aggregated_parameters, {}

# =========================================================
# START SERVER
# =========================================================

strategy = CustomStrategy(
    min_fit_clients=1,
    min_available_clients=1,
    min_evaluate_clients=0,
    fraction_fit=1.0
)

print("\nSTARTING FEDERATED SERVER...\n")

fl.server.start_server(
    server_address=SERVER_ADDRESS,
    config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
    strategy=strategy
)