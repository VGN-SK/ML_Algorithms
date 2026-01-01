import numpy as np
import pandas as pd

class LinearRegression:

    def __init__(self,no_of_features = 1, bias = True) :
        self.no_of_features = no_of_features
        self.bias = bias
        if self.bias:
            self.weights = np.zeros(self.no_of_features + 1)
        else:
            self.weights = np.zeros(self.no_of_features)
        self.feature_vector = None

    def grad_step(self,batch) :
        batch_len = len(batch)
        sum_errors = np.zeros_like(self.weights)
        for row in batch :
            X,Y = row[:-1] , row[-1]
            y_pred = np.dot(self.weights,X)
            error = y_pred - Y
            sum_errors += error * X
        gradient = 2*sum_errors / batch_len

        return gradient
    
    def fit(self,X,Y, learning_rate = 0.01, epochs = 1000, batch_size = None) :
        #count = 1
        #learning_rate = 1
        if self.bias :
            X = np.c_[np.ones(X.shape[0]),X]
        data = np.c_[X,Y]
        n_samples = X.shape[0]
        if batch_size is None :
            batch_size = n_samples
        for epoch in range(epochs) :
            np.random.shuffle(data)
            for start in range(0, n_samples, batch_size) :
                end = start + batch_size
                batch = data[start:end]
                gradient = self.grad_step(batch)
                self.weights -= learning_rate * gradient

            #count += 1
            #learning_rate = 1 / np.sqrt(count)

    def predict(self,X) :
        if self.bias :
            X = np.c_[np.ones(X.shape[0]),X]
        y_pred = np.dot(X,self.weights)
        return y_pred
    
    def get_weights(self) :
        return self.weights
    
    def set_weights(self, weights) :
        self.weights = weights

        
    
if __name__ == "__main__" :
    # Example usage
    from sklearn.model_selection import train_test_split
    from sklearn.datasets import make_regression
    from sklearn.metrics import mean_squared_error

    # Generate a sample regression dataset
    X, Y = make_regression(n_samples=1000, n_features=5, noise=10.0, random_state=42)

    X_mean = np.mean(X, axis=0)
    X_std = np.std(X, axis=0)
    #Normalize features
    X = (X - X_mean) / X_std

    
    # Split the dataset into training and testing sets
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

    # Create and train the Linear Regression model
    model = LinearRegression(no_of_features=X.shape[1], bias=True)
    model.fit(X_train, Y_train, learning_rate=0.01, epochs=1000, batch_size=32)

    # Make predictions on the test set
    Y_pred = model.predict(X_test)

    # Evaluate the model
    mse = mean_squared_error(Y_test, Y_pred)
    print(f"Mean Squared Error: {mse}")  #Here im getting MSE around 110 which is acceptable for this dataset bacause of the noise 10( standard deviation) in data .. MSE will never be less than variance of data.
    print(f"Weights: {model.get_weights()}")