import torch
import numpy as np

from preprocess import load_dataset_pipeline
from autoencoder import AutoEncoder


# ===================================
# Device
# ===================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)


# ===================================
# Load dataset
# ===================================

print("Loading dataset...")

X_train = np.load("/media/data/students/nguyenquangkhai/ATMTT/X_train_pca.npy")
X_test = np.load("/media/data/students/nguyenquangkhai/ATMTT/X_test_pca.npy")
y_train = np.load("/media/data/students/nguyenquangkhai/ATMTT/y_train.npy")
y_test = np.load("/media/data/students/nguyenquangkhai/ATMTT/y_test.npy")

X_train = X_train[y_train == 0]
# convert to tensor

X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
X_test = torch.tensor(X_test, dtype=torch.float32).to(device)


# ===================================
# Load model
# ===================================

input_dim = X_train.shape[1]

model = AutoEncoder(input_dim).to(device)

model.load_state_dict(torch.load("/media/data/students/nguyenquangkhai/ATMTT/autoencoder_model.pth"))

model.eval()

print("Model loaded")


# ===================================
# Reconstruction error
# ===================================

def reconstruction_error(data):

    with torch.no_grad():

        reconstructed = model(data)

        loss = torch.mean((data - reconstructed) ** 2, dim=1)

    return loss.cpu().numpy()


print("Calculating reconstruction error...")

train_error = reconstruction_error(X_train)

test_error = reconstruction_error(X_test)


# ===================================
# Threshold selection
# ===================================

threshold = np.percentile(train_error, 95)

print("Anomaly threshold:", threshold)


# ===================================
# Prediction
# ===================================

predictions = (test_error > threshold).astype(int)


# ===================================
# Show results
# ===================================

print("Sample predictions:")
print(predictions[:20])

print("Sample error values:")
print(test_error[:20])


# ===================================
# Save results
# ===================================

np.save("/media/data/students/nguyenquangkhai/ATMTT/test_error.npy", test_error)

np.save("/media/data/students/nguyenquangkhai/ATMTT/predictions.npy", predictions)

print("Detection finished")