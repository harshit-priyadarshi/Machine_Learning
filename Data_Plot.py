import matplotlib.pyplot as plt

# Dataset
x = [3.5, 3.69, 3.44, 3.43, 4.34, 4.42, 2.37]   # Pounds in 1000s (feature)
y = [18, 15, 18, 16, 15, 14, 24]                # Miles per gallon (label)

plt.scatter(x, y)

plt.xlabel("Weight (1000s of pounds)")
plt.ylabel("Miles Per Gallon (MPG)")
plt.title("Weight vs MPG Scatter Plot")

plt.xlim(0, 5.0)
plt.ylim(0, 35)

plt.grid(True)

plt.show()