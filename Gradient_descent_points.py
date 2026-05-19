import numpy as np
import matplotlib.pyplot as plt

x = np.array([3.5, 3.69, 3.44, 3.43, 4.34, 4.42, 2.37])
y = np.array([18, 15, 18, 16, 15, 14, 24])

def compute_loss(m, b):
    y_pred = m * x + b
    return np.mean((y - y_pred) ** 2)

m = 0
b = 0

learning_rate = 0.01
epochs = 50

m_history = []
b_history = []
loss_history = []

n = len(x)

for epoch in range(epochs):

    y_pred = m * x + b

    dm = (-2/n) * np.sum(x * (y - y_pred))
    db = (-2/n) * np.sum(y - y_pred)

    m = m - learning_rate * dm
    b = b - learning_rate * db

    loss = compute_loss(m, b)

    m_history.append(m)
    b_history.append(b)
    loss_history.append(loss)

weights = np.linspace(-10, 2, 100)
biases = np.linspace(0, 50, 100)

W, B = np.meshgrid(weights, biases)

Loss = np.zeros(W.shape)

for i in range(W.shape[0]):
    for j in range(W.shape[1]):

        Loss[i, j] = compute_loss(W[i, j], B[i, j])

fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

ax.plot_surface(W, B, Loss, alpha=0.7)

ax.plot(
    m_history,
    b_history,
    loss_history,
    color='red',
    marker='o',
    linewidth=2,
    markersize=4,
    label='Gradient Descent Path'
)
ax.scatter(
    m_history[-1],
    b_history[-1],
    loss_history[-1],
    s=120,
    label='Minimum Point'
)
ax.set_xlabel("Weight (Slope m)")
ax.set_ylabel("Bias (Intercept b)")
ax.set_zlabel("Loss (MSE)")

ax.set_title("Gradient Descent on Loss Surface")

ax.view_init(elev=25, azim=-130)

ax.legend()

plt.show()

print(f"Final Weight (m): {m_history[-1]:.4f}")
print(f"Final Bias (b): {b_history[-1]:.4f}")
print(f"Final Loss: {loss_history[-1]:.4f}")