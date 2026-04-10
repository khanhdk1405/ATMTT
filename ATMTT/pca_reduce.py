import numpy as np

from sklearn.decomposition import PCA

from preprocess import load_dataset_pipeline


print("Loading dataset...")

X_train, X_test, y_train, y_test, scaler, encoders = load_dataset_pipeline()


# ==================================
# PCA
# ==================================

n_components = 20

pca = PCA(n_components=n_components)


print("Applying PCA...")

X_train_pca = pca.fit_transform(X_train)

X_test_pca = pca.transform(X_test)


print("Before PCA:", X_train.shape)

print("After PCA:", X_train_pca.shape)


# ==================================
# Save PCA dataset
# ==================================

np.save("/media/data/students/nguyenquangkhai/ATMTT/X_train_pca.npy", X_train_pca)

np.save("/media/data/students/nguyenquangkhai/ATMTT/X_test_pca.npy", X_test_pca)

np.save("/media/data/students/nguyenquangkhai/ATMTT/y_train.npy", y_train)

np.save("/media/data/students/nguyenquangkhai/ATMTT/y_test.npy", y_test)

print("PCA dataset saved!")