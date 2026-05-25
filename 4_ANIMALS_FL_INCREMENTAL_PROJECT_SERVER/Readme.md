## Federated Incremental Animal Classification by Yusuf Athallah Adriyansyah (YOLOv8 + Flower)
## Yusuf Athallah Adriyansyah

## Overview

This project implements an Animal Image Classification system using YOLOv8 and extends it with Federated Learning (FL) using the Flower framework.

The system demonstrates Federated Incremental Learning, where the main server initially learns only three animal classes:

1. Buffalo
2. Elephant
3. Rhino

Then, a client device introduces a new unseen class:

4. Zebra

The server dynamically expands the classification model and learns the new class through federated aggregation without retraining the entire dataset centrally.

The workflow consists of:

1. Centralized Training (Initial Global Model)
2. Federated Learning with Dynamic Class Expansion
3. Multi-Client Training
4. Model Evaluation (Before vs After FL)

Note:

Make sure all devices (Server PC, Laptop, Virtual Machine, etc.) are connected to the same network; otherwise, the server and clients cannot communicate.

-------------------------------------------------------------------------------------------------------------------------------

## Below are the steps to start the program

## 1. Create Virtual Environment and Activate It

Open terminal and type:

```bash
python -m venv venv
```

Activate virtual environment:

Windows:

```bash
venv\Scripts\activate
```

-------------------------------------------------------------------------------------------------------------------------------

## 2. Install Dependencies

Install all required libraries:

```bash
pip install ultralytics
pip install flwr
pip install torch torchvision
pip install opencv-python matplotlib pandas scikit-learn
```

-------------------------------------------------------------------------------------------------------------------------------

## 3. Dataset Structure

### 3.1 Server Dataset

The server dataset only contains the initial known classes.

server_dataset/
├── Buffalo/
├── Elephant/
└── Rhino/

### 3.2 Client Dataset

The client dataset contains only the new class images.

Keep the other folders empty to preserve the class structure.

client_dataset/
├── Buffalo/      (empty)
├── Elephant/     (empty)
├── Rhino/        (empty)
└── Zebra/

### 3.3 Test Dataset

Use a separate dataset for evaluation.

test_dataset/
├── Buffalo/
├── Elephant/
├── Rhino/
└── Zebra/

-------------------------------------------------------------------------------------------------------------------------------

## 4. Centralized Training (Initial Global Model)

Train the initial model using the server dataset.

Run:

python train.py

Wait until training finishes.

After training is completed, the program will create:

best_server.pt

This model initially recognizes:

- Buffalo
- Elephant
- Rhino

The model does not know Zebra at this stage.

-------------------------------------------------------------------------------------------------------------------------------

## 5. Federated Learning Setup

### 5.1 Starting the Server

Run:

```bash
python server.py
```

The server will:

1. Load `best_server.pt`
2. Create `global_model.pt`
3. Wait for client connections
4. Receive updated parameters from clients
5. Dynamically expand the classifier when a new class is detected

-------------------------------------------------------------------------------------------------------------------------------

### 5.2 Run Client (Open new project "4_Animals_fl_incremental_project_client" and run it on other device)

Open `client.py`.

Find this line:

```python
server_address="192.168.xxx.xxx:8080"
```

Replace the IP address with your server PC IP address.

Then run:

```bash
python client.py
```

The client will:

1. Load `global_model.pt`
2. Train locally using Zebra images
3. Send updated parameters to the server
4. Send the new class name to the server
5. Participate in federated aggregation

-------------------------------------------------------------------------------------------------------------------------------

## 6. Multi-Client Experiment

To simulate heterogeneous devices, multiple clients can be used.

Example setup:

| Device | Role |
|----------|------|
| Server PC | Server + Client |
| Laptop | Client |

Run `client.py` on all devices.

The server will aggregate updates from multiple clients and compare performance across different hardware specifications.

Example metrics:

- Training Time
- Accuracy
- Aggregation Performance

-------------------------------------------------------------------------------------------------------------------------------

## 7. Dynamic Incremental Learning

### Before Federated Learning

The server model only recognizes:

- Buffalo
- Elephant
- Rhino

Prediction on Zebra image:

Incorrect prediction

### After Federated Learning

The global model dynamically expands and learns:

- Buffalo
- Elephant
- Rhino
- Zebra

Prediction on Zebra image:

Correct prediction: Zebra

-------------------------------------------------------------------------------------------------------------------------------

## 8. Model Evaluation

### 8.1 Visual Prediction Test

Run:

```bash
python compare_models.py
```

This will display:

- Predicted animal class
- Confidence score
- Model prediction comparison

-------------------------------------------------------------------------------------------------------------------------------

## Example Result

| Model | Zebra Prediction |
|--------|------------------|
| best_server.pt | Incorrect |
| global_model.pt | Correct |

Federated Learning successfully transfers new knowledge from client devices to the global model.

-------------------------------------------------------------------------------------------------------------------------------

## System Flow

```text
train.py
    ↓
best_server.pt
    ↓
server.py
    ↓
global_model.pt
    ↓
client.py
    ↓
Local Zebra Training
    ↓
Send Parameters + Class Name
    ↓
Server Aggregation
    ↓
Dynamic Model Expansion
    ↓
Updated global_model.pt
```

-------------------------------------------------------------------------------------------------------------------------------

## Research Contribution

This project demonstrates:

- Federated Learning
- Incremental Class Learning
- Dynamic Neural Expansion
- Multi-Client Distributed Training
- Heterogeneous Device Experimentation

The system enables the server to learn new classes from distributed clients without requiring centralized retraining of the entire dataset.