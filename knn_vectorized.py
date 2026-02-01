import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from collections import Counter
import matplotlib.pyplot as plt

def knn_classification_vectorized(X_train, y_train, test_point, k):
    """
    X_train : shape (n_samples, n_features)
    y_train : shape (n_samples,)
    test_point : shape (n_features,)
    k : number of neighbors
    """

    # 1. Compute Euclidean distance to ALL training points (vectorized)
    distances = np.linalg.norm(X_train - test_point, axis=1)

    # 2. Get indices of k smallest distances
    k_nearest_indices = np.argsort(distances)[:k]

    # 3. Extract labels of k nearest neighbors
    k_nearest_labels = y_train[k_nearest_indices]

    # 4. Majority voting
    predicted_label = Counter(k_nearest_labels).most_common(1)[0][0]

    return predicted_label




X,y = make_blobs(n_samples=900, n_features=2, centers=3, cluster_std=7.0, random_state=42)
y = y.reshape(-1,1)

def normalize_data(X):
    X_min = X.min(axis=0)
    X_max = X.max(axis=0)
    X_norm = (X - X_min) / (X_max - X_min)
    return X_norm

X_norm = normalize_data(X)
data = np.hstack((X_norm, y))
df = pd.DataFrame(data, columns=['Feature1', 'Feature2','Label'])

train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

X_train = train_df[['Feature1', 'Feature2']].values
y_train = train_df['Label'].values

X_test = test_df[['Feature1', 'Feature2']].values
y_test = test_df['Label'].values

k = 5  # Example k value

predictions = []
for test_point in X_test:
    pred = knn_classification_vectorized(X_train, y_train, test_point, k)
    predictions.append(pred)

accuracy = np.mean(predictions == y_test)
print(f"Accuracy with k={k}: {accuracy * 100:.2f}%")