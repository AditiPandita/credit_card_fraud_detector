import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv('creditcard.csv')
print(df.head())
print("Class distribution:")
print(df['Class'].value_counts())

# Plot class distribution
sns.countplot(x='Class', data=df)
plt.title("Fraud (1) vs Normal (0)")
plt.show()

# Check for missing values
print("\nMissing values:")
print(df.isnull().sum())

# Show dataset description
print("\nDataset Description:")
print(df.describe())

# Separate features and target
X = df.drop('Class', axis=1)
y = df['Class']

# Scale features
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Undersample to balance classes
fraud_indices = np.array(df[df['Class'] == 1].index)
normal_indices = df[df['Class'] == 0].index
normal_sample_indices = np.random.choice(normal_indices, len(fraud_indices), replace=False)
under_sample_indices = np.concatenate([fraud_indices, normal_sample_indices])

X_under = X_scaled[under_sample_indices]
y_under = y.iloc[under_sample_indices]

# Split data
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X_under, y_under, test_size=0.3, random_state=42)
print("Training set size:", X_train.shape)
print("Test set size:", X_test.shape)

# Import models and metrics
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score, f1_score

# Models to compare
models = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

results = {
    "Model": [],
    "Accuracy": [],
    "F1 Score": [],
    "ROC AUC": []
}

# Train and evaluate models
for name, model in models.items():
    print(f"\n🔍 {name}")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    print("ROC AUC Score:", roc_auc_score(y_test, y_pred))

    # Store results
    results["Model"].append(name)
    results["Accuracy"].append(accuracy_score(y_test, y_pred))
    results["F1 Score"].append(f1_score(y_test, y_pred))
    results["ROC AUC"].append(roc_auc_score(y_test, y_pred))

# Create results DataFrame
results_df = pd.DataFrame(results)
print("\n📊 Model Performance Summary:\n")
print(results_df)

# Plot F1 Score comparison
plt.figure(figsize=(10, 5))
sns.barplot(x="Model", y="F1 Score", data=results_df)
plt.title("F1 Score Comparison")
plt.ylabel("F1 Score")
plt.ylim(0, 1)
plt.tight_layout()
plt.show()
