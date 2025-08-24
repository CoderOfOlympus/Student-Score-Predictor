import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,r2_score

data = pd.read_csv("student_scores.csv")
print(data.head())

plt.scatter(data["Hours"],data["Scores"],color="blue")
plt.title("Hours Vs Scores")
plt.xlabel("Hours studied")
plt.ylabel("Marks scored")
plt.grid(True)
plt.show()

X = data[["Hours"]]
Y = data["Scores"]

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=2)
model = LinearRegression()
model.fit(X_train,Y_train)

y_pred = model.predict(X_test)
print("Mean Absolute error",mean_absolute_error(Y_test,y_pred))
print("R2 score",r2_score(Y_test,y_pred))

hours = 6.25
predicted_score=model.predict([[hours]])
print(f"Predicted score for {hours} hours of study: {predicted_score[0]:.2f}")