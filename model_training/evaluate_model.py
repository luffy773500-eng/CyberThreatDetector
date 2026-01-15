import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Load the Saved Model and Tools
print("Loading model and tools...")
model = joblib.load('../backend/cyber_model.pkl')
scaler = joblib.load('../backend/scaler.pkl')
encoders = joblib.load('../backend/encoders.pkl')

# 2. Load the Test Data
print("Loading test data...")
test_data = pd.read_csv(r"C:\Users\soura\projects\CyberThreatDetector\model_training\test_data.csv",encoding="latin1")

# 3. Preprocess the Test Data (EXACTLY like training data)
features = ['dur', 'proto', 'service', 'state', 'spkts', 'dpkts', 'sbytes', 'dbytes', 'rate', 'sttl', 'dttl']
target = 'label'

X_test = test_data[features]
y_test = test_data[target]

# Apply the same Encoders (Handle unknown labels safely)
for col, le in encoders.items():
    # If a label wasn't in the training set, replace it with a placeholder or 0
    X_test.loc[:, col] = X_test[col].astype(str).map(lambda x: le.transform([x])[0] if x in le.classes_ else 0)

# Apply the same Scaler
X_test_scaled = scaler.transform(X_test)

# 4. Make Predictions
print("Running predictions on test data...")
y_pred = model.predict(X_test_scaled)

# 5. Generate Evaluation Report
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

print("\n--- Detailed Classification Report ---")
print(classification_report(y_test, y_pred, target_names=['Normal', 'Attack']))

# 6. Visualize Confusion Matrix (Optional)
# This creates a heatmap showing how many were classified correctly vs incorrectly
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'Attack'], yticklabels=['Normal', 'Attack'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()