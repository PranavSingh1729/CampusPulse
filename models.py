import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score
)

FEATURES = ["Study_Hours", "Attendance", "Previous_Score"]


def load_data():
    return pd.read_csv("campuspulse_dataset.csv")


def get_risk_data():
    df = load_data()
    X = df[FEATURES]
    y = df["Academic_Risk"]
    return train_test_split(X, y, test_size=0.2, random_state=42)


def get_student():
    hours = float(input("Study hours per day: "))
    attendance = float(input("Attendance percentage: "))
    previous = float(input("Previous score: "))

    return pd.DataFrame(
        [[hours, attendance, previous]], columns=FEATURES
    )


# 1. Linear Regression
def predict_marks():
    df = load_data()
    X = df[FEATURES]
    y = df["Exam_Marks"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    print("Predicted Marks:", round(model.predict(get_student())[0], 2))


# Classification algorithms
def classify(algorithm):
    X_train, X_test, y_train, y_test = get_risk_data()

    models = {
        "logistic": LogisticRegression(max_iter=1000),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
        "bayes": GaussianNB()
    }

    model = models[algorithm]
    model.fit(X_train, y_train)

    prediction = model.predict(get_student())

    print("\nPredicted Academic Risk:", prediction[0])
    print("Accuracy:", round(accuracy_score(y_test, model.predict(X_test)), 2))


# 2. K-Means
def group_students():
    df = load_data()
    X = df[FEATURES]

    scaled = StandardScaler().fit_transform(X)
    model = KMeans(n_clusters=3, random_state=42, n_init=10)
    df["Group"] = model.fit_predict(scaled)

    print(df[["Student_ID", "Study_Hours", "Attendance",
               "Previous_Score", "Group"]].head(10))
    print("\nGroup Sizes:")
    print(df["Group"].value_counts())


# 3. Evaluation Metrics
def evaluate_models():
    X_train, X_test, y_train, y_test = get_risk_data()

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print("\n--- Classification Evaluation ---")
    print("Accuracy:", round(accuracy_score(y_test, pred), 3))
    print("Confusion Matrix:\n", confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, zero_division=0))

    df = load_data()
    X = df[FEATURES]
    y = df["Exam_Marks"]

    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    reg = LinearRegression()
    reg.fit(x_train, y_train)
    pred = reg.predict(x_test)

    print("\n--- Regression Evaluation ---")
    print("MAE:", round(mean_absolute_error(y_test, pred), 2))
    print("MSE:", round(mean_squared_error(y_test, pred), 2))
    print("R2 Score:", round(r2_score(y_test, pred), 2))


# 4. Gradient Descent
def gradient_descent():
    df = load_data()
    x = df["Study_Hours"]
    y = df["Exam_Marks"]

    mean = x.mean()
    std = x.std()
    x = (x - mean) / std

    weight = 0
    bias = 0
    lr = 0.01
    n = len(x)

    for _ in range(1000):
        pred = weight * x + bias
        dw = (-2 / n) * sum(x * (y - pred))
        db = (-2 / n) * sum(y - pred)

        weight -= lr * dw
        bias -= lr * db

    hours = float(input("Enter study hours: "))
    prediction = weight * ((hours - mean) / std) + bias

    print("Gradient Descent Predicted Marks:", round(prediction, 2))


# 5. Cross Validation
def cross_validation():
    df = load_data()
    X = df[FEATURES]
    y = df["Exam_Marks"]

    scores = cross_val_score(LinearRegression(), X, y, cv=5, scoring="r2")

    print("\n5-Fold Cross Validation Scores:", scores)
    print("Average R2 Score:", round(scores.mean(), 3))