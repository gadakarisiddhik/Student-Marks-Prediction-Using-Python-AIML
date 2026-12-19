#===========================================
# Project : Student Marks Prediction
# Algorithm : Linear Regression
# Library : Sklearn

# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Step 2 : Create Traning Dataset
data = pd.DataFrame({
    "Study_Hours":[1,2,3,4,5,6,7,8,9,10],
    "Exam_Marks":[25,35,45,55,65,75,85,95,100,100]
})

# Step 3 : Display Data
print(data)

# Step 4 : Data Split 
x = data[["Study_Hours"]]
y = data["Exam_Marks"]

# print(x)
# print(y)

# Step 5 :  Create ML model
model = LinearRegression()

# Step 6 :  Train Model
model.fit(x,y)

# Step 7 :  Display Model Info
# print("COeFicient: ",model.coef_[0])
# print("Intercept: ",model.intercept_)

# Step 8 :  Take Input from User
while True:
    try:
        hours = float(input("Enter Your Daily Study Hrs: "))

        if hours < 0 or hours > 24 :
            print("Please Enter Between 0-24!")
            continue
        break
    except ValueError:
        print("Invalid Input! Please enter a number.")

# Step 9 : Prepare User data and Prediction
user_data = pd.DataFrame({
    "Study_Hours": [hours]
})

prediction = model.predict(user_data)

# Step 10 : Display Prediction
print("Student Study Hrs:",hours)
print("Student Predicted Marks:",round(prediction[0],2))

# Step 11 : Display Perfomance Message
if prediction[0] >= 80 :
    print("Performance:Exellent")
elif prediction[0] >= 60 :
    print("Performance:Good")
elif prediction[0] >= 40 :
    print("Performance:Average")
else:
    print("Performance:Need to improvement!")

# Step 12 : Visulization Dataset
plt.scatter(
    x["Study_Hours"], y,
    label = "Training Dataset"
)

plt.plot(
    x["Study_Hours"], model.predict(x),
    label = "Regression Line"
)

plt.scatter(
    [hours], prediction,
    color = "red", s = 100,
    label = "User Prediction"
)

plt.xlabel("Study Houers")
plt.ylabel("Exam Marks")
plt.title("Student Marks Prediction")
plt.legend()
plt.grid(True)
plt.show()

# Step 13 : End Project