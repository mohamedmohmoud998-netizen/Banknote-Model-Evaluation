
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
from model_prediction import make_predictions

def evaluate_model():
    y_test, y_pred = make_predictions()

    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    return accuracy, cm, report


if __name__ == "__main__":
    accuracy, cm, report = evaluate_model()

    print("Accuracy:", accuracy)
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(report)
