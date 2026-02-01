import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from collections import Counter
import matplotlib.pyplot as plt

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

def visualize_data(df):
    plt.figure(figsize=(8, 6))
    for label in df['Label'].unique():
        subset = df[df['Label'] == label]
        plt.scatter(subset['Feature1'], subset['Feature2'], label=f'Class {label}')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('Data Visualization')
    plt.legend()
    plt.grid(True)
    plt.show()

def euclidean_distance(point1, point2):
    return np.sqrt(np.sum((point1 - point2) ** 2))

def knn_classification(train_data, test_point, k):
    distances = []
    count = 0
    for index, row in train_data.iterrows():
        dist = euclidean_distance(row[['Feature1', 'Feature2']].values, test_point)
        if count < k:
            count += 1
            distances.append((dist, row['Label']))
        else:
            max_dist_index = max(range(len(distances)), key=lambda i: distances[i][0])
            if dist < distances[max_dist_index][0]:
                distances[max_dist_index] = (dist, row['Label'])
    neighbors = distances
    labels = [label for _, label in neighbors]
    predicted_label = Counter(labels).most_common(1)[0][0]
    return predicted_label

if __name__ == "__main__":

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    no_of_k = 20
    accuracy_list = []
    for k in range(1,no_of_k +1):
        predictions = []
        for index, row in test_df.iterrows():
            test_point = row[['Feature1', 'Feature2']].values
            predicted_label = knn_classification(train_df, test_point, k)
            predictions.append(predicted_label)
        accuracy = np.sum(test_df['Label'].values == predictions) / len(test_df)
        print(f'Accuracy for k = {k}: {accuracy * 100:.2f}%')
        accuracy_list.append(accuracy*100)

visualize_data(test_df)
plt.figure(figsize=(10, 6))
plt.plot(range(1, no_of_k + 1), accuracy_list, marker='o')
plt.title('KNN Classifier Accuracy vs K Value')
plt.xlabel('K Value')
plt.ylabel('Accuracy')
plt.xticks(range(1, no_of_k + 1))
plt.grid(True)
plt.show()