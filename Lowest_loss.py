import numpy as np
import matplotlib.pyplot as plt

x = np.array([3.5, 3.69, 3.44, 3.43, 4.34, 4.42, 2.37])
y = np.array([18, 15, 18, 16, 15, 14, 24])

best_weight = -5.44
best_bias = 35.94

weights = np.linspace(-10, 3, 100)
biases = np.linspace(20, 50, 100)

W, B = np.meshgrid(weights, biases)

Loss = np.zeros_like(W)

for i in range(W.shape[0]):
    for j in range(W.shape[1]):

        y_pred = W[i, j] * x + B[i, j]

        Loss[i, j] = np.mean((y - y_pred) ** 2)

best_predictions = best_weight * x + best_bias
best_loss = np.mean((y - best_predictions) ** 2)

fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

ax.plot_surface(W, B, Loss, alpha=0.8)

ax.scatter(
    best_weight,
    best_bias,
    best_loss,
    s=100,
    label='Minimum Loss Point'
)
ax.plot(
    [best_weight, best_weight],
    [best_bias, best_bias],
    [0, best_loss],
    color='black',
    linewidth=3
)
ax.plot(
    [weights.min(), best_weight],
    [best_bias, best_bias],
    [0, 0],
    color='black',
    linewidth=3
)
ax.plot(
    [best_weight, best_weight],
    [best_bias, biases.max()],
    [0, 0],
    color='black',
    linewidth=3
)

ax.set_xlabel("Weight (Slope m)")
ax.set_ylabel("Bias (Intercept b)")
ax.set_zlabel("Loss (MSE)")

ax.set_title(
    "Loss Surface with Minimum Loss Point\n"
    f"(Weight = {best_weight}, Bias = {best_bias}, Loss = {best_loss:.2f})"
)

ax.view_init(elev=18, azim=-125)

ax.legend()

plt.show()