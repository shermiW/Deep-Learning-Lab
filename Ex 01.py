from IPython.display import Image
Image("image.png") 

import numpy as np
np.set_printoptions(precision=4)

def initialize():
    X = np.array([[0.05, 0.10]])      # Inputs
    W1 = np.array([[0.15,0.20], [0.25,0.30]])      # Weights to calculate outputs for hidden layer 1
    b1 = 0.35      # Bias for hidden layer 1
    W2 = np.array([[0.40,0.45], [0.50,0.55]])     # Weights to calculate outputs for output layer
    b2 = 0.60      # Bias for output layer
    Y = np.array([[0.01, 0.99]])      # Desired output
    learning_rate = 0.5
    # Increased the number of iterations (epochs) from 100 to 5000
    no_of_iter = int(5000)
    return (X, W1, b1, W2, b2, Y, learning_rate, no_of_iter)

def forward_pass (X, W1, b1, W2, b2, Y):
    Z1 = np.dot(X,W1.T) + b1      # WtX + b
    A1 = 1/(1 + np.exp(-Z1))       # Sigmoid(z)
    Z2 = np.dot(A1,W2.T) + b2      # WtX + b
    A2 = 1/(1 + np.exp(-Z2))       # Sigmoid(z)
    E = np.sum(1/2*np.square(Y - A2))      # squared error
    return (A1, A2, E)

def back_propagation(X, W1, W2, Y, A1, A2, learning_rate):
    # Adjust W2
    dEdA2 = A2 - Y
    dA2dZ2 = np.multiply(A2, 1 - A2)
    dZ2dW2 = A1
    dEdW2 = dEdA2 * dA2dZ2 * dZ2dW2
    W2_adj = W2 - learning_rate * dEdW2.T

    # Adjust W1
    dZ2dA1 = W2.T
    dA1dZ1 = np.multiply(A1, 1 - A1)
    dZ1dW1 = X
    dEdW1 = dEdA2 * dA2dZ2 * dZ2dA1 * dA1dZ1 * dZ1dW1
    W1_adj = W1 - learning_rate * dEdW1.T

    return (W1_adj, W2_adj)

def main():
    (X, W1, b1, W2, b2, Y, learning_rate, no_of_iter) = initialize()
    initial_A2 = None
    initial_E = None

    errors = []
    for iteration in range(0, no_of_iter):
        (A1, A2, E) = forward_pass(X, W1, b1, W2, b2, Y)
        if iteration == 0:
            initial_A2 = A2
            initial_E = E
        (W1, W2) = back_propagation(X, W1, W2, Y, A1, A2, learning_rate)
        errors.append(E)

    print("=== Backpropagation Results ===")
    print(f"Iterations (epochs): {no_of_iter}")
    print(f"Initial Predicted Output: {initial_A2}")
    print(f"Initial Squared Error  : {initial_E:.8f}\n")
    print(f"Final Predicted Output  : {A2}")
    print(f"Desired Output Target   : {Y}")
    print(f"Final Squared Error    : {E:.8f}")
    print(f"Final Weights W1:\n{W1}\nFinal Weights W2:\n{W2}")

    # Plot standard error decay to show accuracy improvements
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 4.5))
    plt.plot(errors, color='blue', linewidth=2)
    plt.title('Error Decay Over Epochs / Iterations')
    plt.xlabel('Epoch')
    plt.ylabel('Squared Error (Loss)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

main()




