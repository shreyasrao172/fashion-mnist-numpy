import numpy as np
import urllib.request
import gzip
import os

# ==========================================
# 1. Dataset Loading (Fashion-MNIST)
# ==========================================
def load_fashion_mnist(path='.'):
    """Downloads and loads Fashion-MNIST dataset."""
    base_url = 'http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/'
    files = [
        ('train-images-idx3-ubyte.gz', 'train_images'),
        ('train-labels-idx1-ubyte.gz', 'train_labels'),
        ('t10k-images-idx3-ubyte.gz', 'test_images'),
        ('t10k-labels-idx1-ubyte.gz', 'test_labels')
    ]
    
    data = {}
    for filename, key in files:
        filepath = os.path.join(path, filename)
        if not os.path.exists(filepath):
            print(f"Downloading {filename}...")
            urllib.request.urlretrieve(base_url + filename, filepath)
        
        with gzip.open(filepath, 'rb') as f:
            if 'images' in key:
                data[key] = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28 * 28) / 255.0
            else:
                data[key] = np.frombuffer(f.read(), np.uint8, offset=8)
                
    return data['train_images'], data['train_labels'], data['test_images'], data['test_labels']

# ==========================================
# 2. Activations & Losses
# ==========================================
def relu(x):
    return np.maximum(0, x)

def relu_deriv(x):
    return (x > 0).astype(float)

def sigmoid(x):
    # Clip to prevent overflow
    x = np.clip(x, -500, 500)
    return 1.0 / (1.0 + np.exp(-x))

def sigmoid_deriv(x):
    s = sigmoid(x)
    return s * (1 - s)

def softmax(x):
    exps = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exps / np.sum(exps, axis=1, keepdims=True)

def cross_entropy_loss(y_pred, y_true):
    m = y_true.shape[0]
    p = y_pred[np.arange(m), y_true]
    return -np.sum(np.log(p + 1e-9)) / m

def mse_loss(y_pred, y_true):
    return np.mean((y_pred - y_true) ** 2)

# ==========================================
# 3. Task A: Multi-Layer Perceptron (MLP)
# ==========================================
class TwoLayerMLP:
    def __init__(self, input_size, hidden_size, output_size):
        # Initialization using He normal
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2. / input_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2. / hidden_size)
        self.b2 = np.zeros((1, output_size))
        
    def forward(self, X):
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = relu(self.Z1)
        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = softmax(self.Z2)
        return self.A2
        
    def backward(self, X, y, learning_rate):
        m = X.shape[0]
        
        # Output layer gradients (Softmax + Cross Entropy simplification)
        dZ2 = self.A2.copy()
        dZ2[np.arange(m), y] -= 1
        dZ2 /= m
        
        dW2 = np.dot(self.A1.T, dZ2)
        db2 = np.sum(dZ2, axis=0, keepdims=True)
        
        # Hidden layer gradients
        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * relu_deriv(self.Z1)
        
        dW1 = np.dot(X.T, dZ1)
        db1 = np.sum(dZ1, axis=0, keepdims=True)
        
        # SGD Update
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1

    def train(self, X_train, y_train, epochs=10, batch_size=64, lr=0.1):
        for epoch in range(epochs):
            indices = np.random.permutation(X_train.shape[0])
            X_shuffled, y_shuffled = X_train[indices], y_train[indices]
            
            for i in range(0, X_train.shape[0], batch_size):
                X_batch = X_shuffled[i:i+batch_size]
                y_batch = y_shuffled[i:i+batch_size]
                
                self.forward(X_batch)
                self.backward(X_batch, y_batch, lr)
                
            # Evaluate at end of epoch
            preds = np.argmax(self.forward(X_train), axis=1)
            acc = np.mean(preds == y_train)
            loss = cross_entropy_loss(self.forward(X_train), y_train)
            print(f"Epoch {epoch+1}/{epochs} - Loss: {loss:.4f}, Accuracy: {acc:.4f}")

# ==========================================
# 4. Task B: Autoencoder (Undercomplete & Sparse)
# ==========================================
class Autoencoder:
    def __init__(self, input_size, hidden_size, sparsity_penalty=0.0):
        self.W1 = np.random.randn(input_size, hidden_size) * 0.1
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, input_size) * 0.1
        self.b2 = np.zeros((1, input_size))
        self.l1_lambda = sparsity_penalty
        
    def forward(self, X):
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = sigmoid(self.Z1) # Latent representation
        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = sigmoid(self.Z2) # Reconstructed output
        return self.A2
        
    def backward(self, X, learning_rate):
        m = X.shape[0]
        
        # Output layer gradients (MSE)
        dZ2 = (self.A2 - X) * sigmoid_deriv(self.Z2) / m
        dW2 = np.dot(self.A1.T, dZ2)
        db2 = np.sum(dZ2, axis=0, keepdims=True)
        
        # Hidden layer gradients with L1 Sparsity penalty
        dA1 = np.dot(dZ2, self.W2.T)
        
        # L1 derivative is the sign of the activation
        if self.l1_lambda > 0:
            dA1 += self.l1_lambda * np.sign(self.A1) / m
            
        dZ1 = dA1 * sigmoid_deriv(self.Z1)
        dW1 = np.dot(X.T, dZ1)
        db1 = np.sum(dZ1, axis=0, keepdims=True)
        
        # SGD Update
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1

    def train(self, X_train, epochs=10, batch_size=64, lr=0.1):
        for epoch in range(epochs):
            indices = np.random.permutation(X_train.shape[0])
            X_shuffled = X_train[indices]
            
            for i in range(0, X_train.shape[0], batch_size):
                X_batch = X_shuffled[i:i+batch_size]
                self.forward(X_batch)
                self.backward(X_batch, lr)
                
            loss = mse_loss(self.forward(X_train), X_train)
            print(f"AE Epoch {epoch+1}/{epochs} - Reconstruction MSE: {loss:.4f}")

    def detect_outliers(self, X, threshold):
        """Returns boolean mask of outliers based on MSE threshold."""
        reconstructions = self.forward(X)
        mses = np.mean((reconstructions - X)**2, axis=1)
        return mses > threshold

# ==========================================
# 5. Execution Runner
# ==========================================
if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_fashion_mnist()
    
    print("--- Training MLP ---")
    mlp = TwoLayerMLP(input_size=784, hidden_size=128, output_size=10)
    # Hyperparameter tuning representation (using specific chosen values)
    mlp.train(X_train, y_train, epochs=10, batch_size=128, lr=0.5)
    
    print("\n--- Training Autoencoder ---")
    # Using L1 sparsity penalty for the sparse requirement
    ae = Autoencoder(input_size=784, hidden_size=64, sparsity_penalty=0.01)
    ae.train(X_train, epochs=10, batch_size=128, lr=0.5)
    
    print("\n--- Outlier Detection ---")
    # Simulating outliers with random noise
    X_noisy = X_test[:100] + np.random.normal(0, 0.5, X_test[:100].shape)
    X_noisy = np.clip(X_noisy, 0, 1)
    
    # Evaluate threshold (e.g., 95th percentile of normal validation errors)
    normal_errors = np.mean((ae.forward(X_test) - X_test)**2, axis=1)
    threshold = np.percentile(normal_errors, 95)
    
    outliers = ae.detect_outliers(X_noisy, threshold)
    print(f"Detected {np.sum(outliers)} outliers out of 100 noisy images using threshold {threshold:.4f}.")