# library imports
import pandas as pd 
from sklearn.linear_model import LinearRegression

# data set reading
mydata = pd.read_csv("Car_Mileage_Prediction_data.csv")
x = mydata[["engine_size", "weight", "age"]]
y = mydata[["mileage"]]

# model creation and training
model = LinearRegression()
model.fit(x,y)

cf = model.coef_
print("Coefficient = ", cf)
intercept = model.intercept_
print("Intercept = ", intercept)

# predicting new value with user input
engine_size = int(input("Enter the engine size:"))
weight = int(input("Enter the weight:"))
age = int(input("Enter the age:"))

new_mileage = model.predict([[engine_size, weight, age]])
print("Predicted mileage = ", new_mileage)