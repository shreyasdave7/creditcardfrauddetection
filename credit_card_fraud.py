import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, roc_auc_score
from imblearn.over_sampling import SMOTE

# Step 1: Load Dataset
df = pd.read_csv('creditcard.csv')
print("Dataset shape:", df.shape)
print(df.head())

# Step 2: Basic EDA
print("\nClass Distribution:")
print(df['Class'].value_counts())  # 0 = non-fraud, 1 = fraud

# Plot Class Imbalance
sns.countplot(x='Class', data=df)
plt.title("Class Distribution (0: Non-Fraud, 1: Fraud)")
plt.show()

# Step 3: Scale 'Amount' column (others already PCA-transformed)
scaler = StandardScaler()
df['scaled_amount'] = scaler.fit_transform(df[['Amount']])
df.drop(['Time', 'Amount'], axis=1, inplace=True)

# Step 4: Split data into features and target
X = df.drop('Class', axis=1)
y = df['Class']

# Step 5: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Step 6: Handle Imbalance using SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

print("\nAfter SMOTE:")
print(pd.Series(y_resampled).value_counts())

# Step 7: Train Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_resampled, y_resampled)

# Step 8: Predict
y_pred = model.predict(X_test)

# Step 9: Evaluation
print("\nAccuracy Score:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ROC-AUC Score
y_probs = model.predict_proba(X_test)[:, 1]
roc_score = roc_auc_score(y_test, y_probs)
print("\nROC-AUC Score:", roc_score)
