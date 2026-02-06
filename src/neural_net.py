import numpy as np
from src.activations import sigmoid, sigmoid_derivative, relu, relu_derivative

class NeuralNetwork:
    def __init__(self, layer_dims, learning_rate=0.01):
        """
        layer_dims: Lista con il numero di neuroni per strato. Es: [input, hidden1, hidden2, output]
        learning_rate: Tasso di apprendimento per l'aggiornamento dei pesi
        """
        self.layer_dims = layer_dims
        self.learning_rate = learning_rate
        self.parameters = {}
        self.L = len(layer_dims) - 1  # Numero di strati (escluso input)

        # Inizializzazione dei pesi 
        # Usiamo He Initialization per ReLU per convergere meglio
        np.random.seed(42)
        for l in range(1, self.L + 1):
            # Wl dimensione (n_l, n_{l-1})
            self.parameters['W' + str(l)] = np.random.randn(layer_dims[l], layer_dims[l-1]) * np.sqrt(2/layer_dims[l-1])
            # bl dimensione (n_l, 1)
            self.parameters['b' + str(l)] = np.zeros((layer_dims[l], 1))

    def forward_propagation(self, X):
        """
        Calcolo di phi (Forward Propagation)
        X: Input dataset trasposto (features x samples)
        """
        caches = {}
        A = X
        L = self.L
        
        # Per ogni strato nascosto 
        for l in range(1, L):
            A_prev = A 
            W = self.parameters['W' + str(l)]
            b = self.parameters['b' + str(l)]
            
            # Calcola z = W a + b 
            Z = np.dot(W, A_prev) + b
            # Calcola a = g(z) usando ReLU 
            A = relu(Z)
            
            # Salviamo i valori per la backprop
            caches['A' + str(l-1)] = A_prev
            caches['Z' + str(l)] = Z

        # Ultimo strato 
        W = self.parameters['W' + str(L)]
        b = self.parameters['b' + str(L)]
        Z = np.dot(W, A) + b
        AL = sigmoid(Z) # Sigmoide per classificazione binaria
        
        caches['A' + str(L-1)] = A
        caches['Z' + str(L)] = Z
        
        return AL, caches

    def compute_loss(self, AL, Y):
        """
        Loss Function (Cross-Entropy)
        """
        m = Y.shape[1]
        # Aggiungiamo un epsilon per evitare log(0)
        epsilon = 1e-15
        cost = - (1/m) * np.sum(Y * np.log(AL + epsilon) + (1-Y) * np.log(1-AL + epsilon))
        return np.squeeze(cost)

    def backward_propagation(self, AL, Y, caches):
        """
        Calcolo di Gradiente E (Backpropagation)
        """
        grads = {}
        L = self.L
        m = AL.shape[1]
        Y = Y.reshape(AL.shape)
        
        # INIZIALIZZAZIONE BACKPROP (SCaso l = L+1)
        # La derivata della Loss rispetto a Z dell'ultimo strato per Cross-Entropy + Sigmoid
        # si semplifica in (AL - Y) -> (phi - y) 
        dZ = AL - Y
        
        # Calcolo gradienti ultimo strato
        A_prev = caches['A' + str(L-1)]
        grads["dW" + str(L)] = (1/m) * np.dot(dZ, A_prev.T)
        grads["db" + str(L)] = (1/m) * np.sum(dZ, axis=1, keepdims=True)
        
        # Loop all'indietro 
        for l in reversed(range(1, L)):
            # Recuperiamo i valori
            Z = caches['Z' + str(l)]
            A_prev = caches['A' + str(l-1)]
            W_next = self.parameters['W' + str(l+1)]
            
            # Calcolo dA (errore propagato dallo strato successivo)
            dA = np.dot(W_next.T, dZ)
            
            # Calcolo dZ per lo strato corrente (dE/dz = g'(z) * somma...)
            # g'(z) per ReLU è relu_derivative(Z)
            dZ = dA * relu_derivative(Z)
            
            # Calcolo gradienti 
            grads["dW" + str(l)] = (1/m) * np.dot(dZ, A_prev.T)
            grads["db" + str(l)] = (1/m) * np.sum(dZ, axis=1, keepdims=True)

        return grads

    def update_parameters(self, grads):
        """
        Metodo del gradiente stocastico (Update)
        wk+1 = wk - alpha * Gradiente
        """
        for l in range(1, self.L + 1):
            self.parameters["W" + str(l)] = self.parameters["W" + str(l)] - self.learning_rate * grads["dW" + str(l)]
            self.parameters["b" + str(l)] = self.parameters["b" + str(l)] - self.learning_rate * grads["db" + str(l)]

    def predict(self, X):
        AL, _ = self.forward_propagation(X)
        return (AL > 0.5).astype(int)