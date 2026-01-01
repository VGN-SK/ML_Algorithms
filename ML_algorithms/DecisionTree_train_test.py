import DecisionTreeClassifier as dtc
import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


if __name__ == "__main__" :

    iris = datasets.load_iris()
    X = iris.data
    Y = iris.target

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.2, random_state = 123)

    classifier = dtc.DecisionTreeClassifier(max_depth = 3)
    classifier.fit(X_train, Y_train)

    Y_pred = classifier.predict(X_test)

    print("Accuracy :", accuracy_score(Y_test, Y_pred))