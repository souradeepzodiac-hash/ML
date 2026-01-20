import matplotlib.pyplot as plt


X = [-2, -1, 0, 1, 2]
Y = [1, 2, 3, 3, 4]

n = len(X)


sum_x = sum(X)
sum_y = sum(Y)

sum_xy = 0
sum_x2 = 0

for i in range(n):
    sum_xy += X[i] * Y[i]
    sum_x2 += X[i] * X[i]


m = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - (sum_x ** 2))

c = (sum_y - m * sum_x) / n

print("Slope (m):", m)
print("Intercept (c):", c)


Y_pred = []
for x in X:
    Y_pred.append(m * x + c)


plt.scatter(X, Y, label="Original Data", s=50)


plt.plot(X, Y_pred, label="Regression Line", linewidth=2)

plt.xlabel("X values")
plt.ylabel("Y values")
plt.title("Linear Regression (Without NumPy)")
plt.legend()
plt.grid(True)
plt.show()
