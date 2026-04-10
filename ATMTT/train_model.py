import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset

import numpy as np

from preprocess import load_dataset_pipeline
from autoencoder import AutoEncoder


# ==========================================
# Device configuration
# ==========================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)


# ==========================================
# Load dataset
# ==========================================

print("Loading processed dataset...")

X_train = np.load("/media/data/students/nguyenquangkhai/ATMTT/X_train_pca.npy")
X_test = np.load("/media/data/students/nguyenquangkhai/ATMTT/X_test_pca.npy")
y_train = np.load("/media/data/students/nguyenquangkhai/ATMTT/y_train.npy")
y_test = np.load("/media/data/students/nguyenquangkhai/ATMTT/y_test.npy")

X_train = X_train[y_train == 0]

# Convert numpy → tensor
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)


# ==========================================
# Create DataLoader
# ==========================================

batch_size = 256

train_dataset = TensorDataset(X_train)

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)


# ==========================================
# Model initialization
# ==========================================

input_dim = X_train.shape[1]

model = AutoEncoder(input_dim).to(device)

print(model)


# ==========================================
# Loss function
# ==========================================

criterion = nn.MSELoss()


# ==========================================
# Optimizer
# ==========================================

learning_rate = 0.001

optimizer = optim.Adam(
    model.parameters(),
    lr=learning_rate
)


# ==========================================
# Training parameters
# ==========================================

epochs = 100


# ==========================================
# Training loop
# ==========================================

train_losses = []

for epoch in range(epochs):

    model.train()

    epoch_loss = 0

    for batch in train_loader:

        inputs = batch[0].to(device)

        # Forward
        outputs = model(inputs)

        loss = criterion(outputs, inputs)

        # Backprop
        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        epoch_loss += loss.item()


    avg_loss = epoch_loss / len(train_loader)

    train_losses.append(avg_loss)

    print(f"Epoch [{epoch+1}/{epochs}]  Loss: {avg_loss:.6f}")


# ==========================================
# Save model
# ==========================================

torch.save(model.state_dict(), "/media/data/students/nguyenquangkhai/ATMTT/autoencoder_model.pth")

print("Model saved: autoencoder_model.pth")


# ==========================================
# Save training loss
# ==========================================

np.save("/media/data/students/nguyenquangkhai/ATMTT/train_loss.npy", np.array(train_losses))

print("Training finished")