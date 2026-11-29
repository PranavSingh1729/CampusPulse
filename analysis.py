import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler


# Data Preprocessing
def preprocess_data():
    df = pd.read_csv("campuspulse_dataset.csv")

    print("\nMissing Values:\n", df.isnull().sum())
    print("\nDuplicate Records:", df.duplicated().sum())

    features = ["Study_Hours", "Attendance", "Assignment_Avg",
                "Previous_Score", "Sleep_Hours"]

    scaled = StandardScaler().fit_transform(df[features])

    print("\nOriginal Shape:", df[features].shape)
    print("Scaled Shape:", scaled.shape)
    print("\nFirst 5 Scaled Records:\n", scaled[:5])


# Visualization
def show_graph():
    df = pd.read_csv("campuspulse_dataset.csv")

    plt.scatter(df["Study_Hours"], df["Exam_Marks"])
    plt.xlabel("Study Hours")
    plt.ylabel("Exam Marks")
    plt.title("Study Hours vs Exam Marks")
    plt.grid()
    plt.show()


# Outlier Detection using IQR
def detect_outliers():
    df = pd.read_csv("campuspulse_dataset.csv")

    for col in ["Study_Hours", "Attendance", "Exam_Marks"]:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outliers = df[(df[col] < lower) | (df[col] > upper)]

        print(f"\n{col} Outliers:", len(outliers))
        print(outliers[col].tolist())