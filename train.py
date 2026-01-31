from data_loader import load_emnist
from nn import nn
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# Config
# -------------------------------
EPOCHS = 5
LEARNING_RATE = 0.01
MODEL_PATH = "mnist_model.npz"

GREEN = "\033[92m"
RED   = "\033[91m"
RESET = "\033[0m"

# -------------------------------
# Utilities
# -------------------------------
def percent_progress(current, total, prefix=""):
    percent = int((current / total) * 100)
    filled = percent // 5
    bar = "█" * filled + "░" * (20 - filled)
    print(f"\r{prefix} [{bar}] {percent}%", end="")

def cross_entropy(output, label):
    eps = 1e-9
    return -np.log(output[0, label] + eps)

# -------------------------------
# Load Dataset
# -------------------------------
print("Loading EMNIST dataset...")
train_dataset, test_dataset = load_emnist()
print(f"Training samples: {len(train_dataset)}")
print(f"Test samples: {len(test_dataset)}")

# -------------------------------
# Initialize Model
# -------------------------------
model = nn()
train_accuracies = []
train_losses = []
best_accuracy = 0

# -------------------------------
# Training
# -------------------------------
print("\nStarting training...\n")

for epoch in range(1, EPOCHS + 1):
    correct = 0
    total_loss = 0
    total_samples = len(train_dataset)
    next_update = 1

    for i, (image, label) in enumerate(train_dataset, start=1):
        X = image.numpy().reshape(1, 784)
        y = label

        output = model.forward(X)
        prediction = np.argmax(output)

        if prediction == y:
            correct += 1

        total_loss += cross_entropy(output, y)
        model.backward(X, y, LEARNING_RATE)

        percent_done = int((i / total_samples) * 100)
        if percent_done >= next_update:
            percent_progress(i, total_samples, prefix=f"Epoch {epoch}/{EPOCHS}")
            next_update += 1

    accuracy = (correct / total_samples) * 100
    avg_loss = total_loss / total_samples

    train_accuracies.append(accuracy)
    train_losses.append(avg_loss)

    color = GREEN if accuracy >= best_accuracy else RED
    print(f"\nEpoch {epoch}/{EPOCHS} - Accuracy: {color}{accuracy:.2f}%{RESET} | Loss: {avg_loss:.4f}")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        model.save(MODEL_PATH)
        print("✓ Best model saved")

print("\nTraining completed ✔\n")

# -------------------------------
# Testing
# -------------------------------
print("Loading best model for testing...\n")
model.load(MODEL_PATH)

correct = 0
total_samples = len(test_dataset)
next_update = 1

for i, (image, label) in enumerate(test_dataset, start=1):
    X = image.numpy().reshape(1, 784)
    output = model.forward(X)
    prediction = np.argmax(output)

    if prediction == label:
        correct += 1

    percent_done = int((i / total_samples) * 100)
    if percent_done >= next_update:
        percent_progress(i, total_samples, prefix="Testing")
        next_update += 1

test_accuracy = (correct / total_samples) * 100
print(f"\nTest Accuracy: {test_accuracy:.2f}%")

# -------------------------------
# Graphs
# -------------------------------
epochs = range(1, EPOCHS + 1)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(epochs, train_accuracies, marker='o')
plt.title("Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(epochs, train_losses, marker='o')
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)

plt.tight_layout()
plt.show()
