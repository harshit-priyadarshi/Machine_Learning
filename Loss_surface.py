import numpy as np
import matplotlib.pyplot as plt

x = np.array([3.5, 3.69, 3.44, 3.43, 4.34, 4.42, 2.37])
y = np.array([18, 15, 18, 16, 15, 14, 24])

weights = np.linspace(-10, 2, 100)
biases = np.linspace(20, 50, 100)

W, B = np.meshgrid(weights, biases)

Loss = np.zeros(W.shape)

for i in range(W.shape[0]):
    for j in range(W.shape[1]):

        y_pred = W[i, j] * x + B[i, j]

        Loss[i, j] = np.mean((y - y_pred) ** 2)

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

surface = ax.plot_surface(W, B, Loss)

ax.set_xlabel("Weight (Slope m)")
ax.set_ylabel("Bias (Intercept b)")
ax.set_zlabel("Loss (MSE)")

ax.set_title("Loss Surface for Linear Regression")

plt.show()