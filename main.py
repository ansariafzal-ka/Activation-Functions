import matplotlib.pyplot as plt
import numpy as np

class ActivationFunctions:
    def __init__(self):
        pass

    def step_function(self, z):
        return np.where(z >= 0, 1, 0)
    
    def sigmoid_function(self, z):
        return 1 / (1 + np.exp(-z))
    
    def relu_function(self, z):
        return np.maximum(0, z)
    
    def tanH_function(self, z):
        # return ((np.exp(z) - np.exp(-z)) / (np.exp(z) + np.exp(-z))) # for understanding
        return np.tanh(z)
    
    def softmax_function(self, z):
        exp_z = np.exp(z)
        return exp_z / np.sum(exp_z)

act_func = ActivationFunctions()
Zs = np.random.uniform(-5, 5, 100)
activations = act_func.softmax_function(Zs)

plt.figure(figsize=(6, 3))
plt.scatter(Zs, activations)
plt.axvline(x=0, color='red', linestyle='--')
plt.grid(True, alpha=0.3)
plt.show()