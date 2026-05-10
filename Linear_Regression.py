import matplotlib.pyplot as plt
import numpy as np

x = np.array([3.5, 3.69, 3.44, 3.43, 4.34, 4.42, 2.37])
y = np.array([18, 15, 18, 16, 15, 14, 24])

plt.scatter(x, y, label="Data Points")

m, b = np.polyfit(x, y, 1)

x_line = np.linspace(0, 5.0, 100)
y_line = m * x_line + b

plt.plot(x_line, y_line, label="Best Fit Line")

plt.xlabel("Weight (1000s of pounds)")
plt.ylabel("Miles Per Gallon (MPG)")
plt.title("Weight vs MPG with Best Fit Line")

plt.xlim(0, 5.0)
plt.ylim(0, 35)

plt.grid(True)
plt.legend()

plt.show()