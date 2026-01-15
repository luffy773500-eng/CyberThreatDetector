import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
import joblib
print("Loading dataset...")
data = pd.read_csv(r"C:\Users\soura\projects\CyberThreatDetector\model_training\train_data.csv",encoding="latin1")
# 2. Preprocessing
# We select a few important columns for simplicity. 
# In a real project, you'd use more, but this makes it easier to learn.
# 'dur': duration, 'proto': protocol, 'sbytes': source bytes, 'dbytes': destination bytes
features = ['dur', 'proto', 'service', 'state', 'spkts', 'dpkts', 'sbytes', 'dbytes', 'rate', 'sttl', 'dttl']
target = 'label' # 0 for normal, 1 for attack

X = data[features]
y = data[target]

# Convert text columns (like 'proto': tcp, udp) into numbers
encoders = {}
for col in ['proto', 'service', 'state']:
    le = LabelEncoder()
    X.loc[:, col] = le.fit_transform(X[col].astype(str))
    encoders[col] = le

# Scale the numbers (make them roughly the same range)
scaler = StandardScaler()
X = scaler.fit_transform(X)

# 3. Train the Model
print("Training the AI model... (this might take a minute)")
# We use Random Forest because it's robust and easier for beginners than Transformers
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model.fit(X, y)

# 4. Save Everything
# We need to save the model AND the tools used to convert text/numbers
print("Saving model and tools...")
joblib.dump(model, 'cyber_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(encoders, 'encoders.pkl')

print("Success! Model saved as 'cyber_model.pkl'")