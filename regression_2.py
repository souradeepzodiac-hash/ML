import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


area = np.array([500, 750, 1000, 1250, 1500, 1750, 2000]).reshape(-1, 1)
price = np.array([1500000, 2000000, 2500000, 3000000, 3500000, 4000000, 4500000])


model = LinearRegression()
model.fit(area, price)


price_pred = model.predict(area)


mse = mean_squared_error(price, price_pred)
r2 = r2_score(price, price_pred)

print("Mean Squared Error:", mse)
print("R2 Score:", r2)


plt.scatter(area, price)
plt.plot(area, price_pred)
plt.xlabel("Area (sq ft)")
plt.ylabel("House Price")
plt.title("Simple Linear Regression - House Price Prediction")
plt.show()
