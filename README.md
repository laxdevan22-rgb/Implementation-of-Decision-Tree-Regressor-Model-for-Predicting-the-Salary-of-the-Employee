# Implementation-of-Decision-Tree-Regressor-Model-for-Predicting-the-Salary-of-the-Employee

## AIM:
To write a program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1.Import necessary libraries (pandas, sklearn, metrics, etc.)

.2.Load the dataset from CSV file into a pandas DataFrame.

3.Explore the data using head(), info(), isnull().sum(). 

4.Encode categorical features (e.g., Position) using LabelEncoder. 

5.Select features (X) - Position, Level.

6.Select target (y) - Salary.

7.Split dataset into training and testing sets (80%-20%).

8.Initialize the DecisionTreeRegressor model. 

9.Train the model using training data (fit).

10.Predict salaries for test data.

11.Evaluate performance using R2 score. 12.Optionally visualize the tree or print feature importances. 
 

## Program:
```
/*
Program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee.
Developed by: V.LAKSHITA RAI
RegisterNumber: 212225220054 
*/

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn import metrics
import warnings
warnings.filterwarnings("ignore")


csv_path = "Salary.csv"    
try:
    data = pd.read_csv(csv_path)
except FileNotFoundError:
    raise FileNotFoundError(f"File not found at: {csv_path}. Update the path.")

print("Dataset Loaded Successfully!\n")


print("Shape:", data.shape)
display(data.head())
print("\nInfo:")
display(data.info())
print("\nMissing Values:\n", data.isnull().sum())


if "Position" in data.columns:
    le = LabelEncoder()
    data["Position"] = le.fit_transform(data["Position"])
    print("\nLabel Encoding Mapping (Position):")
    mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    print(mapping)


X = data[["Position", "Level"]]
y = data["Salary"]

print("\nFeature Sample:")
display(X.head())
print("\nTarget Sample:")
display(y.head())


X_train, X_test, Y_train, Y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)
print(f"\nTrain Size: {X_train.shape}, Test Size: {X_test.shape}")


dt = DecisionTreeRegressor(random_state=10)
dt.fit(X_train, Y_train)
print("\nModel Training Completed!")


y_pred = dt.predict(X_test)
print("\nPredicted Salaries:", y_pred)

r2 = metrics.r2_score(Y_test, y_pred)
print(f"\nR² Score: {r2:.4f}")

plt.figure(figsize=(12,8))
plot_tree(dt, feature_names=["Position", "Level"], filled=True)
plt.title("Decision Tree Regressor for Salary Prediction")
plt.show()

importances = pd.Series(dt.feature_importances_, index=["Position", "Level"])
print("\nFeature Importances:")
display(importances)

```

## Output:
<img width="707" height="732" alt="725359963-c029c616-696a-47d2-8478-470d8bb71330" src="https://github.com/user-attachments/assets/46acc6ec-4bda-4c90-ad78-dea290f84dba" />

<img width="1190" height="703" alt="725361686-9aa555c5-b38f-45ea-8d1c-91eb598c2fdd" src="https://github.com/user-attachments/assets/c00c8b99-1860-42c8-a04d-a548a991391e" />

<img width="1257" height="925" alt="725362174-9dffd51b-91db-424e-8715-723534f900af" src="https://github.com/user-attachments/assets/257e7152-a8ef-4164-9d68-8bcc66f00958" />





## Result:
Thus the program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee is written and verified using python programming.
