# Model Evaluation – Banknote Authentication

**Module:** Model Evaluation  
**Project:** Banknote Authentication Using Machine Learning

## 1. Overview

This module evaluates the performance of the Logistic Regression model by comparing its predictions with the actual testing labels.

## 2. Evaluation Metrics

The module uses:

- **Accuracy:** Measures the overall percentage of correct predictions.
- **Confusion Matrix:** Shows the relationship between actual and predicted classes.
- **Classification Report:** Provides precision, recall, and F1-score.

## 3. Implementation

```python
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
```

## 4. Code Explanation

- `accuracy_score()`: Calculates the model's accuracy.
- `confusion_matrix()`: Creates a matrix comparing actual and predicted classes.
- `classification_report()`: Generates precision, recall, and F1-score.
- `make_predictions()`: Retrieves the actual and predicted values.
- `evaluate_model()`: Combines the evaluation calculations and returns their results.

## 5. Project Results

Using the current project implementation:

- Accuracy: approximately 98.55%.
- Correct predictions: 271.
- Incorrect predictions: 4.
- Testing samples: 275.

## 6. Dependencies

- Python
- Scikit-learn

## 7. Related Modules

- `model_training.py`
- `model_prediction.py`
- `data_preprocessing.py`

## 8. Execution

```bash
python model_evaluation.py
```

## 9. Conclusion

The Model Evaluation module measures the performance of the trained Logistic Regression model and provides important metrics to understand its classification results.
