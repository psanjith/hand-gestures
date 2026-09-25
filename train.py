import pandas as pd
# import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from features import normalize

data =pd.read_csv("gesture_data.csv")
y = data["label"]
X = data.drop(columns=['label']).values

print(X.shape)
print(y.value_counts())

# # normalize the data (17-30)

# x_coords = X[:, 0::2]
# y_coords = X[:, 1::2]


# # make wrist the origin (0,0)
# x_coords = x_coords - x_coords[:, 0:1]
# y_coords = y_coords - y_coords[:, 0:1]

# # distnce between points from wrist (v2 - v1)
# scale = np.max(np.sqrt(x_coords**2 + y_coords**2), axis=1, keepdims=True)

# x_coords = x_coords / scale
# y_coords = y_coords / scale

# X = np.hstack((x_coords, y_coords))
X = normalize(X)
print(X.shape)
print(X[0][:5])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(len(X_train), len(X_test))

# train by random forest classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# evaluate the model
predictions = model.predict(X_test)
print("Accuracy: ", accuracy_score(y_test, predictions))
print("Classification Report: ", (classification_report(y_test, predictions)))

joblib.dump(model, "gesture_model.pkl")
print("Model saved as gesture_model.pkl")