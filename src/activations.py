import numpy as np

def sigmoid(z):
    """Funzione Sigmoide per l'output (probabilità)"""
    # Clip per evitare overflow numerico con exp
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(z):
    """Derivata della sigmoide per la backprop"""
    s = sigmoid(z)
    return s * (1 - s)

def relu(z):
    """ReLU per gli strati nascosti"""
    return np.maximum(0, z)

def relu_derivative(z):
    """Derivata della ReLU"""
    return (z > 0).astype(float)