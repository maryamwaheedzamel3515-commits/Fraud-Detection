import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from collections import Counter


# Suppress warnings (if needed)
import warnings
warnings.filterwarnings('ignore')

# Load the dataset
df = pd.read_csv('fraud.csv')
df=pd.DataFrame(df)
print(df.head(5))

# Data preprocessing
df['type'].replace({'CASH_OUT': 0, 'PAYMENT': 1, 'CASH_IN': 2, 'TRANSFER': 3, 'DEBIT': 4}, inplace=True)
df.drop(['nameOrig', 'nameDest'], axis=1, inplace=True)

# Split features and target
X = df.drop(['isFraud'], axis=1)
y = df['isFraud']


# Train-test split
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.7, random_state=42)

# Standardize features
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# Apply SMOTE to balance the dataset
smote = SMOTE(random_state=42)
x_resampled, y_resampled = smote.fit_resample(x_train_scaled, y_train)


resampled_counts = Counter(y_resampled)

# Create a barplot for the oversampled data
plt.figure(figsize=(6, 4))
sns.barplot(
    x=list(resampled_counts.keys()),
    y=list(resampled_counts.values()),
    palette='viridis'
)

# Set proper labels
plt.xlabel('Fraud Status (0 = Not Fraud, 1 = Fraud)', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.title('Distribution of Fraud and Non-Fraud Transactions After Oversampling', fontsize=14)

# Set the x-axis tick labels
plt.xticks(ticks=[0, 1], labels=['Not Fraud', 'Fraud'], fontsize=10)

# Show grid and plot
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

# Initialize models
models = {
    'Logistic Regression': LogisticRegression(random_state=42),
    'Decision Tree': DecisionTreeClassifier(class_weight='balanced', random_state=42),
    'Random Forest': RandomForestClassifier(class_weight='balanced', random_state=42, n_estimators=100)
}

# Train models and collect metrics
metrics = {}
for model_name, model in models.items():
    model.fit(x_resampled, y_resampled)
    y_pred = model.predict(x_test_scaled)
    
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    
    # Metrics
    metrics[model_name] = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0),
        'F1 Score': f1_score(y_test, y_pred, zero_division=0),
        'True Positives (TP)': tp,
        'True Negatives (TN)': tn,
        'False Positives (FP)': fp,
        'False Negatives (FN)': fn
    }

# Display metrics
for model_name, metric in metrics.items():
    print(f"\n{model_name} Metrics:")
    for key, value in metric.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")

# Plot metrics for comparison
labels = list(metrics.keys())
accuracy = [metric['Accuracy'] for metric in metrics.values()]
precision = [metric['Precision'] for metric in metrics.values()]
recall = [metric['Recall'] for metric in metrics.values()]
f1_score_vals = [metric['F1 Score'] for metric in metrics.values()]

x = np.arange(len(labels))
width = 0.2

plt.figure(figsize=(10, 6))
plt.bar(x - 1.5 * width, accuracy, width, label='Accuracy', color='skyblue')
plt.bar(x - 0.5 * width, precision, width, label='Precision', color='orange')
plt.bar(x + 0.5 * width, recall, width, label='Recall', color='green')
plt.bar(x + 1.5 * width, f1_score_vals, width, label='F1 Score', color='purple')

plt.xlabel('Algorithms', fontsize=12)
plt.ylabel('Metric Value', fontsize=12)
plt.title('Comparison of Performance Metrics', fontsize=14)
plt.xticks(x, labels, fontsize=10)
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# Plot Confusion Matrix for each model
for model_name, model in models.items():
    y_pred = model.predict(x_test_scaled)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    plt.figure(figsize=(5, 4))
    sns.heatmap([[tn, fp], [fn, tp]], annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Not Fraud', 'Fraud'], yticklabels=['Not Fraud', 'Fraud'])
    plt.title(f"Confusion Matrix: {model_name}")
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.show()
