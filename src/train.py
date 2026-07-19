from preprocess import load_and_clean, encode_features
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, f1_score
import joblib

# Load and prep data
df = load_and_clean("C:/Users/TK/churn-prediction/data/telco_churn.csv")
df_encoded, encoders = encode_features(df)

X = df_encoded.drop('Churn', axis=1)
y = df_encoded['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Logistic Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_reg = LogisticRegression(max_iter=1000, class_weight='balanced')
log_reg.fit(X_train_scaled, y_train)

# Random Forest
rf = RandomForestClassifier(
    n_estimators=300, max_depth=8, class_weight='balanced', random_state=42
)
rf.fit(X_train, y_train)

# Evaluate
def evaluate(model, X_test, y_test, name):
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    print(f"--- {name} ---")
    print(classification_report(y_test, preds))
    print("ROC-AUC:", roc_auc_score(y_test, probs))
    print("F1:", f1_score(y_test, preds))
    print(confusion_matrix(y_test, preds))

evaluate(log_reg, X_test_scaled, y_test, "Logistic Regression")
evaluate(rf, X_test, y_test, "Random Forest")

# Save best model
import os
import joblib

# Add this line to create the folder if it does not exist
os.makedirs("../models", exist_ok=True)

# Now your file save will work perfectly
joblib.dump(rf, "../models/churn_model.pkl")
joblib.dump(scaler, "../models/scaler.pkl")
joblib.dump(encoders, "../models/encoders.pkl")