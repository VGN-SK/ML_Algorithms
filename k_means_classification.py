import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

def normalize_data(X):
    X_min = X.min(axis=0)
    X_max = X.max(axis=0)
    X_norm = (X - X_min) / (X_max - X_min)
    return X_norm


def assign_clusters(X, means):
    means_dict = { tuple(mean) : [] for mean in means }
    for point in X:
        distances = np.linalg.norm(means - point, axis=1)
        closest_mean = means[np.argmin(distances)]
        means_dict[tuple(closest_mean)].append(point)

    return means_dict
    
def update_means(means_dict):
    new_means  = []
    for mean in means_dict :
        new_means.append( np.mean(means_dict[tuple(mean)], axis=0) )
    
    return np.array(new_means)

np.random.seed(42)

k = int(input("Enter the number of clusters (k): ") or 3)

X,y = make_blobs(n_samples=900, n_features=2, centers=3, cluster_std=3.0, random_state=42)
X_norm = normalize_data(X)

means = np.random.rand(k, X.shape[1])

count = 0
iterations = 50
condition = True
prev_means = None
while condition:
    means_dict = assign_clusters(X_norm, means)
    means = update_means(means_dict)
    print(f"Iteration {count+1}: Updated Means:\n{means}\n")
    if prev_means is not None and np.allclose(means, prev_means):
        condition = False
    prev_means = means.copy()
    iterations -= 1
    count += 1
    if iterations <= 0:
        condition = False

final_cluster = assign_clusters(X_norm, means)
for mean in final_cluster:
    points = np.array(final_cluster[mean])
    print(f"Cluster centered at {mean} has {len(points)} points.")

plt.figure(figsize=(8,6))
for mean in final_cluster:
    points = np.array(final_cluster[mean])
    plt.scatter(points[:,0], points[:,1], label=f'Cluster centered at {mean}')
    plt.scatter(mean[0], mean[1], color='black', marker='x', s=100)  # Mark the mean

plt.title(f'K-Means Clustering with k={k}')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend()
plt.show()