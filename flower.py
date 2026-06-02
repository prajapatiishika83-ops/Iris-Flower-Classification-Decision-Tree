from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
# Load Dataset
iris = load_iris()
X = iris.data
y = iris.target
# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# Train Model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)
# Predictions
predictions = model.predict(X_test)
# Accuracy
accuracy = accuracy_score(y_test, predictions)
print("Accuracy:", round(accuracy * 100, 2), "%")
# Detailed Report
print(classification_report(y_test, predictions))
