import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

hours = np.array([1,2,3,4,5,6,7,8]).reshape(-1,1)
marks = np.array([35,40,50,55,60,65,70,80])

model = LinearRegression()
model.fit(hours, marks)

predicted = model.predict(hours)

plt.scatter(hours, marks)
plt.plot(hours, predicted)
plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.show()

h = float(input("Enter hours studied: "))
print("Predicted marks:", model.predict([[h]])[0])
