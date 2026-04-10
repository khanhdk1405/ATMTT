import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import roc_curve


# ====================================
# Load PCA dataset
# ====================================

print("Loading PCA dataset...")

y_test = np.load("/media/data/students/nguyenquangkhai/ATMTT/y_test.npy")


# convert to binary anomaly detection
y_test = (y_test != 0).astype(int)


# ====================================
# Load predictions
# ====================================

predictions = np.load("/media/data/students/nguyenquangkhai/ATMTT/predictions.npy")

test_error = np.load("/media/data/students/nguyenquangkhai/ATMTT/test_error.npy")


# ====================================
# Metrics
# ====================================

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(y_test, predictions, zero_division=0)

recall = recall_score(y_test, predictions, zero_division=0)

f1 = f1_score(y_test, predictions, zero_division=0)

roc_auc = roc_auc_score(y_test, test_error)


print("\n===== Evaluation Results =====")

print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)
print("ROC AUC  :", roc_auc)


# ====================================
# Classification report
# ====================================

print("\nClassification Report:")

print(classification_report(y_test, predictions))


# ====================================
# Confusion Matrix
# ====================================

cm = confusion_matrix(y_test, predictions)

print("\nConfusion Matrix:")
print(cm)


# ====================================
# ROC Curve
# ====================================

fpr, tpr, thresholds = roc_curve(y_test, test_error)

plt.figure()

plt.plot(fpr, tpr)
plt.plot([0,1],[0,1],'--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")

plt.savefig("roc_curve.png", dpi=300)

print("ROC curve saved")


# ====================================
# Confusion Matrix Image
# ====================================

plt.figure()

plt.imshow(cm)

plt.title("Confusion Matrix")

plt.colorbar()

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("confusion_matrix.png", dpi=300)

print("Confusion matrix saved")