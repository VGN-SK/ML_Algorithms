import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from sklearn.metrics import accuracy_score


class LogisticRegression:

    def __init__(self, no_of_features, bias=True):
        self.bias = bias
        self.weights = np.zeros(no_of_features + 1 if bias else no_of_features)

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def grad_step(self, batch):
        grad_sum = np.zeros_like(self.weights)

        for row in batch:
            X, y = row[:-1], row[-1]

            if self.bias:
                X = np.concatenate(([1], X))

            y_hat = self.sigmoid(np.dot(self.weights, X))
            grad_sum += (y_hat - y) * X

        return grad_sum / len(batch)

    def fit(self, X, y, lr=0.01, epochs=1000, batch_size=32):
        data = np.c_[X, y]

        for _ in range(epochs):
            np.random.shuffle(data)
            for i in range(0, len(data), batch_size):
                batch = data[i:i+batch_size]
                self.weights -= lr*self.grad_step(batch)

    def predict(self, X):
        if self.bias:
            X = np.concatenate(([1], X))
        return int(self.sigmoid(np.dot(self.weights, X)) >= 0.5)

    

if __name__ == '__main__' :

    X, y = make_classification(
    n_samples=1000,      # number of data points
    n_features=5,        # total features
    n_informative=5,     # features that actually affect class
    n_redundant=0,       # no useless linear combinations
    n_classes=2,         # binary classification
    random_state=31
    )

    X_mean = np.mean(X, axis=0)
    X_std = np.std(X, axis=0)
    #Normalize features
    X = (X - X_mean) / X_std

    X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LogisticRegression(no_of_features=5, bias=True)
    model.fit(X_train,Y_train, lr=0.01, epochs=1000, batch_size=32)

    Y_pred = np.array([model.predict(row) for row in X_test])

    error = np.abs(Y_test - Y_pred).sum()
    accuracy = error/len(Y_test)
    print(f"My Accuracy: {1 - accuracy}")

    clf = SklearnLogisticRegression()
    clf.fit(X_train, Y_train)

    y_pred_sklearn = clf.predict(X_test)
    print("Sklearn accuracy:", accuracy_score(Y_test, y_pred_sklearn))  # Here my model accuracy exactly matches sklearn accuracy :)