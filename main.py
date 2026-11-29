from models import *
from analysis import *

while True:
    print("\n====== CampusPulse ======")
    print("1. View Student Data")
    print("2. Predict Exam Marks (Linear Regression)")
    print("3. Check Academic Risk (Logistic Regression)")
    print("4. Group Students (K-Means)")
    print("5. Preprocess Data")
    print("6. Show Graph")
    print("7. KNN Classification")
    print("8. Decision Tree")
    print("9. Naive Bayes")
    print("10. Model Evaluation")
    print("11. Gradient Descent")
    print("12. Cross Validation")
    print("13. Detect Outliers")
    print("14. Exit")

    choice = input("\nEnter choice: ")

    if choice == "1":
        print(load_data().head(10))
    elif choice == "2":
        predict_marks()
    elif choice == "3":
        classify("logistic")
    elif choice == "4":
        group_students()
    elif choice == "5":
        preprocess_data()
    elif choice == "6":
        show_graph()
    elif choice == "7":
        classify("knn")
    elif choice == "8":
        classify("tree")
    elif choice == "9":
        classify("bayes")
    elif choice == "10":
        evaluate_models()
    elif choice == "11":
        gradient_descent()
    elif choice == "12":
        cross_validation()
    elif choice == "13":
        detect_outliers()
    elif choice == "14":
        print("Thank you for using CampusPulse!")
        break
    else:
        print("Invalid choice.")