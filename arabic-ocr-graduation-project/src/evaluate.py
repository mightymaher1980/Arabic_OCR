import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

def evaluate(model, X_test, y_test):
    probabilities = model.predict(X_test, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, average="weighted", zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, average="weighted", zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, average="weighted", zero_division=0
        )
    }

    return metrics, predictions, probabilities

def get_confusion_matrix(y_test, predictions):
    return confusion_matrix(y_test, predictions)

def get_report(y_test, predictions, target_names):
    return classification_report(
        y_test,
        predictions,
        target_names=target_names,
        digits=4,
        zero_division=0
    )
