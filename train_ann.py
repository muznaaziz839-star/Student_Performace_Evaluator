import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

# 📌 Load dataset
data = pd.read_excel("dataset.xlsx")

print("First 5 rows:\n", data.head())
print("Columns:\n", data.columns)
print("Shape:", data.shape)

# 📌 Define features and target
X = data[['attendance', 'assignment', 'quiz', 'mid', 'study_hours']]
y = data['result']

# 📌 Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 📌 Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 📌 Build ANN model
model = MLPClassifier(
    hidden_layer_sizes=(10, 5),
    activation='relu',
    max_iter=500
)

# 📌 Train model
model.fit(X_train, y_train)
print("Training Completed!")

# 📌 Predictions
y_pred = model.predict(X_test)

# 📌 Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# 📌 Save model & scaler
joblib.dump(model, "model.joblib")
joblib.dump(scaler, "scaler.joblib")

print("Model and scaler saved successfully!")