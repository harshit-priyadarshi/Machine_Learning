import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

x = np.array([3.5, 3.69, 3.44, 3.43, 4.34, 4.42, 2.37])
y = np.array([18, 15, 18, 16, 15, 14, 24])

m, b = np.polyfit(x, y, 1)

y_pred = m * x + b

x_line = np.linspace(0, 5.0, 100)
y_line = m * x_line + b

errors = y - y_pred

l1_loss = np.sum(np.abs(errors))
l2_loss = np.sum(errors ** 2)

mae = mean_absolute_error(y, y_pred)
mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)

print(f"Slope (m): {m:.4f}")
print(f"Intercept (b): {b:.4f}")

print("\nPredicted Values:")
print(y_pred)

print("\nErrors:")
print(errors)

print("\nLoss Metrics:")
print(f"L1 Loss  : {l1_loss:.4f}")
print(f"L2 Loss  : {l2_loss:.4f}")
print(f"MAE      : {mae:.4f}")
print(f"MSE      : {mse:.4f}")
print(f"RMSE     : {rmse:.4f}")

plt.figure(figsize=(8, 6))

plt.scatter(x, y, label="Data Points")

plt.plot(x_line, y_line, label="Best Fit Line")

plt.xlabel("Weight (1000s of pounds)")
plt.ylabel("Miles Per Gallon (MPG)")
plt.title("Scatter Plot with Best Fit Line")

plt.xlim(0, 5.0)
plt.ylim(0, 35)

plt.grid(True)
plt.legend()

plt.show()