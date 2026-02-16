import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

# Resolve project-relative paths from this file location
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "churn.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "model.pkl")

# Load dataset
df = pd.read_csv(DATA_PATH)

# Split features and target before encoding
y = df["Churn"]
X = pd.get_dummies(df.drop("Churn", axis=1))

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Evaluate
preds = model.predict(X_test)
acc = accuracy_score(y_test, preds)
print("Accuracy:", acc)

# Save model
os.makedirs(MODELS_DIR, exist_ok=True)
joblib.dump(X.columns.tolist(), os.path.join(MODELS_DIR, "columns.pkl"))
joblib.dump(model, MODEL_PATH)
