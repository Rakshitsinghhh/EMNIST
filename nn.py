import numpy as np

class nn:
    def __init__(self):
        self.w1 = np.random.randn(784, 512) * 0.01
        self.w2 = np.random.randn(512, 256) * 0.01
        self.w3 = np.random.randn(256, 62) * 0.01

        self.b1 = np.zeros((1, 512))
        self.b2 = np.zeros((1, 256))
        self.b3 = np.zeros((1, 62))

    # Activation
    def relu(self, x):
        return np.maximum(0, x)

    def relu_derivative(self, x):
        return (x > 0).astype(float)

    def softmax(self, x):
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    # Forward pass
    def forward(self, X):
        self.z1 = X @ self.w1 + self.b1
        self.a1 = self.relu(self.z1)

        self.z2 = self.a1 @ self.w2 + self.b2
        self.a2 = self.relu(self.z2)

        self.z3 = self.a2 @ self.w3 + self.b3
        self.a3 = self.softmax(self.z3)

        return self.a3

    # Backward pass
    def backward(self, X, y, lr):
        y_onehot = np.zeros((1, 62))
        y_onehot[0, y] = 1

        # Output layer (Softmax + Cross-Entropy)
        d3 = self.a3 - y_onehot
        dw3 = self.a2.T @ d3
        db3 = np.sum(d3, axis=0, keepdims=True)

        # Hidden layer 2
        d2 = (d3 @ self.w3.T) * self.relu_derivative(self.z2)
        dw2 = self.a1.T @ d2          # FIX: was X.T @ d2 (wrong shape)
        db2 = np.sum(d2, axis=0, keepdims=True)

        # Hidden layer 1
        d1 = (d2 @ self.w2.T) * self.relu_derivative(self.z1)
        dw1 = X.T @ d1
        db1 = np.sum(d1, axis=0, keepdims=True)

        # Update weights
        self.w3 -= lr * dw3
        self.b3 -= lr * db3
        self.w2 -= lr * dw2
        self.b2 -= lr * db2
        self.w1 -= lr * dw1
        self.b1 -= lr * db1

    # Save model
    def save(self, path="mnist_model.npz"):
        np.savez(
            path,
            w1=self.w1, b1=self.b1,
            w2=self.w2, b2=self.b2,
            w3=self.w3, b3=self.b3   # FIX: added w3, b3
        )

    # Load model
    def load(self, path="mnist_model.npz"):
        data = np.load(path)
        self.w1 = data["w1"]
        self.b1 = data["b1"]
        self.w2 = data["w2"]
        self.b2 = data["b2"]
        self.w3 = data["w3"]        # FIX: removed w4 (does not exist)
        self.b3 = data["b3"]        # FIX: removed b4 (does not exist)
