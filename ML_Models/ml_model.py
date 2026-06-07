
# ================================================================
#                   7. MACHINE LEARNING MODELS
# ================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from imblearn.over_sampling import SMOTE
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# -------- LOAD CLEANED DATA --------
df = pd.read_csv('Cleaned_Data/churn_clean.csv')
print("Cleaned data loaded for ML!")
print(f"Shape: {df.shape}")


# Create folders if not exist
os.makedirs('Outputs/Charts', exist_ok=True)
os.makedirs('Model', exist_ok=True)

print("Folders ready!")

# ================================================================
#              STEP 1: PREPARE FEATURES & TARGET
# ================================================================

# Drop columns not needed for ML
df = df.drop([
    'customerID', 'Tenure_Group', 'Charge_Group',
    'Tenure_Order', 'Churn_Binary', 'Risk_Score'
], axis=1, errors='ignore')

# Separate features and target
X = df.drop('Churn', axis=1)
y = df['Churn'].map({'Yes': 1, 'No': 0})

print(f"\nFeatures shape : {X.shape}")
print(f"Target shape   : {y.shape}")
print(f"Churn = Yes    : {y.sum()}")
print(f"Churn = No     : {(y==0).sum()}")


# ================================================================
#              STEP 2: ENCODE CATEGORICAL COLUMNS
# ================================================================


# Save each encoder separately (needed for prediction later)
encoders = {}
cat_columns = X.select_dtypes(include='object').columns

for col in cat_columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    encoders[col] = le  # Save encoder for each column

print(f"\nEncoded {len(cat_columns)} categorical columns:")
print(list(cat_columns))


# ================================================================
#              STEP 3: HANDLE IMBALANCED DATA WITH SMOTE
# ================================================================


# SMOTE creates synthetic samples for minority class (Churn=Yes)
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

print(f"\nBefore SMOTE - Churn Yes: {y.sum()}, No: {(y==0).sum()}")
print(f"After SMOTE  - Churn Yes: {y_resampled.sum()}, No: {(y_resampled==0).sum()}")


# ================================================================
#              STEP 4: TRAIN TEST SPLIT
# ================================================================


X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled,
    test_size=0.2,
    random_state=42,
    stratify=y_resampled
)

print(f"\nTraining set : {X_train.shape}")
print(f"Testing set  : {X_test.shape}")

# ================================================================
#              STEP 5: TRAIN 3 MODELS
# ================================================================

# -------- MODEL 1: Decision Tree --------
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)
dt_acc  = accuracy_score(y_test, dt_pred)
print(f"\nDecision Tree Accuracy : {dt_acc*100:.2f}%")

# -------- MODEL 2: Random Forest --------
rfc = RandomForestClassifier(n_estimators=100, random_state=42)
rfc.fit(X_train, y_train)
rfc_pred = rfc.predict(X_test)
rfc_acc  = accuracy_score(y_test, rfc_pred)
print(f"Random Forest Accuracy : {rfc_acc*100:.2f}%")

# -------- MODEL 3: XGBoost --------
xgb = XGBClassifier(eval_metric='logloss', random_state=42)
xgb.fit(X_train, y_train)
xgb_pred = xgb.predict(X_test)
xgb_acc  = accuracy_score(y_test, xgb_pred)
print(f"XGBoost Accuracy       : {xgb_acc*100:.2f}%")

# ================================================================
#              STEP 6: MODEL ACCURACY COMPARISON CHART
# ================================================================

model_names = ['Decision Tree', 'Random Forest', 'XGBoost']
accuracies  = [dt_acc*100, rfc_acc*100, xgb_acc*100]
bar_colors  = ['#3498DB', '#2ECC71', '#E74C3C']

plt.figure(figsize=(8, 5))
bars = plt.bar(model_names, accuracies, color=bar_colors,
               edgecolor='white', width=0.5)

# Add accuracy label on top of each bar
for bar, acc in zip(bars, accuracies):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.3,
        f"{acc:.2f}%",
        ha='center', fontsize=11, fontweight='bold'
    )

plt.title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
plt.ylabel('Accuracy (%)')
plt.ylim(70, 100)
plt.tight_layout()
plt.savefig('Outputs/Charts/11_model_accuracy.png', bbox_inches='tight')
plt.show()
print("Chart 11 saved - Model Accuracy Comparison")

# ================================================================
#              STEP 7: BEST MODEL EVALUATION
# ================================================================

# Find best model automatically
best_acc  = max(dt_acc, rfc_acc, xgb_acc)
best_name = model_names[accuracies.index(max(accuracies))]
best_pred = [dt_pred, rfc_pred, xgb_pred][accuracies.index(max(accuracies))]

print(f"\nBest Model : {best_name}")
print(f"Accuracy   : {best_acc*100:.2f}%")

# Detailed classification report
print(f"\nClassification Report - {best_name}:")
print(classification_report(y_test, best_pred,
      target_names=['No Churn', 'Churned']))

# -------- CONFUSION MATRIX --------
cm = confusion_matrix(y_test, best_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['No Churn', 'Churned'],
    yticklabels=['No Churn', 'Churned']
)
plt.title(f'Confusion Matrix - {best_name}', fontsize=13, fontweight='bold')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('Outputs/Charts/12_confusion_matrix.png', bbox_inches='tight')
plt.show()
print("Chart 12 saved - Confusion Matrix")

# ================================================================
#              STEP 8: CROSS VALIDATION (Extra accuracy check)
# ================================================================

cv_scores = cross_val_score(rfc, X_resampled, y_resampled, cv=5)
print(f"\nRandom Forest Cross Validation Scores: {cv_scores}")
print(f"Mean CV Accuracy: {cv_scores.mean()*100:.2f}%")

# ================================================================
#              STEP 9: SAVE MODEL & ENCODERS
# ================================================================

os.makedirs('Model', exist_ok=True)

# Save trained Random Forest model
model_data = {"model": rfc, "feature_names": X.columns.tolist()}
with open("Model/customer_churn_model.pkl", "wb") as f:
    pickle.dump(model_data, f)

# Save encoders for prediction
with open("Model/encoders.pkl", "wb") as f:
    pickle.dump(encoders, f)

print("\nModel saved to Model/customer_churn_model.pkl")
print("Encoders saved to Model/encoders.pkl")

# ================================================================
#              STEP 10: TEST PREDICTION ON NEW CUSTOMER
# ================================================================

print("\n--- Testing Prediction on New Customer ---")

# Sample customer data
input_data = {
    'gender': 'Female',
    'SeniorCitizen': 0,
    'Partner': 'Yes',
    'Dependents': 'No',
    'tenure': 1,
    'PhoneService': 'No',
    'MultipleLines': 'No phone service',
    'InternetService': 'DSL',
    'OnlineSecurity': 'No',
    'OnlineBackup': 'Yes',
    'DeviceProtection': 'No',
    'TechSupport': 'No',
    'StreamingTV': 'No',
    'StreamingMovies': 'No',
    'Contract': 'Month-to-month',
    'PaperlessBilling': 'Yes',
    'PaymentMethod': 'Electronic check',
    'MonthlyCharges': 29.85,
    'TotalCharges': 29.85
}

# Convert to dataframe
input_df = pd.DataFrame([input_data])

# Load saved encoders and encode input
with open("Model/encoders.pkl", "rb") as f:
    saved_encoders = pickle.load(f)

for col, encoder in saved_encoders.items():
    if col in input_df.columns:
        input_df[col] = encoder.transform(input_df[col])

# Load saved model and predict
with open("Model/customer_churn_model.pkl", "rb") as f:
    saved_model_data = pickle.load(f)

loaded_model = saved_model_data["model"]
prediction   = loaded_model.predict(input_df)
pred_prob    = loaded_model.predict_proba(input_df)

print(f"Prediction         : {'Churn' if prediction[0] == 1 else 'No Churn'}")
print(f"Churn Probability  : {pred_prob[0][1]*100:.1f}%")
print(f"No Churn Prob      : {pred_prob[0][0]*100:.1f}%")

# ================================================================
#              FINAL ML SUMMARY
# ================================================================

print("\n" + "=" * 45)
print("        MACHINE LEARNING SUMMARY")
print("=" * 45)
print(f"  Decision Tree  Accuracy : {dt_acc*100:.2f}%")
print(f"  Random Forest  Accuracy : {rfc_acc*100:.2f}%")
print(f"  XGBoost        Accuracy : {xgb_acc*100:.2f}%")
print(f"  Best Model              : {best_name}")
print(f"  Best Accuracy           : {best_acc*100:.2f}%")
print(f"  CV Mean Accuracy        : {cv_scores.mean()*100:.2f}%")
print("=" * 45)
print("\nML SECTION COMPLETE!")
print("Model saved in Model/ folder")