from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Get current script directory
current_dir = os.path.dirname(os.path.abspath(__file__))

# Construct absolute path to the dataset (assuming it's in ../data/train.csv relative to this script)
csv_path = os.path.abspath(os.path.join(
    current_dir, '..', 'data', 'train.csv'))
print("Using CSV path:", csv_path)

# Load dataset
df = pd.read_csv(csv_path)

# Basic info about data
print("Dataset shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nDataset info:")
print(df.info())

# Check missing values
print("\nMissing values per column:")
print(df.isnull().sum())

# Visualize missing values heatmap
plt.figure(figsize=(8, 5))
sns.heatmap(df.isnull(), cbar=False, yticklabels=False, cmap='viridis')
plt.title('Heatmap of Missing Values in Titanic Dataset')
plt.savefig('results/heatmap_missing_values.png')
plt.show()


# Basic statistics
print("\nBasic statistics:")
print(df.describe())

# Distribution of survivors
plt.figure(figsize=(6, 4))
sns.countplot(x='Survived', data=df)
plt.title('Count of Survival (0 = No, 1 = Yes)')
plt.savefig('results/survival_count.png')
plt.show()

# Distribution by Sex
plt.figure(figsize=(6, 4))
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title('Survival Count by Sex')
plt.savefig('results/survival_by_sex.png')
plt.show()

# Distribution by Passenger Class
plt.figure(figsize=(6, 4))
sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title('Survival Count by Passenger Class')
plt.savefig('results/survival_by_class.png')
plt.show()

# Age distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x='Age', bins=30, kde=True,
             hue='Survived', multiple='stack')
plt.title('Age Distribution by Survival')
plt.savefig('results/age_distribution.png')
plt.show()

# --- Data Preprocessing ---

# Fill missing Age values with median
df['Age'].fillna(df['Age'].median(), inplace=True)

# Fill missing Embarked values with mode
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Drop unused columns
df.drop(columns=['Name', 'Ticket', 'Cabin'], inplace=True)

# Encode categorical variables
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

# Features and target
X = df.drop('Survived', axis=1).values
y = df['Survived'].values

# Normalize numerical features (Age and Fare columns)
scaler = StandardScaler()
# Columns 2 (Age) and 6 (Fare) in this dataset after drop and encoding
X[:, [2, 6]] = scaler.fit_transform(X[:, [2, 6]])

# --- Logistic Regression from scratch ---


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def compute_loss(y_true, y_pred):
    m = len(y_true)
    # Adding epsilon to avoid log(0)
    epsilon = 1e-15
    return -(1/m) * np.sum(y_true * np.log(y_pred + epsilon) + (1 - y_true) * np.log(1 - y_pred + epsilon))


def gradient_descent(X, y, weights, bias, lr):
    m = len(y)
    linear_model = np.dot(X, weights) + bias
    y_pred = sigmoid(linear_model)

    dw = (1/m) * np.dot(X.T, (y_pred - y))
    db = (1/m) * np.sum(y_pred - y)

    weights -= lr * dw
    bias -= lr * db

    loss = compute_loss(y, y_pred)
    return weights, bias, loss


def fit(X, y, lr=0.01, epochs=1000):
    weights = np.zeros(X.shape[1])
    bias = 0
    losses = []

    for i in range(epochs):
        weights, bias, loss = gradient_descent(X, y, weights, bias, lr)
        losses.append(loss)
        if i % 100 == 0:
            print(f"Epoch {i}, Loss: {loss:.4f}")
    return weights, bias, losses


def predict(X, weights, bias, threshold=0.5):
    linear_model = np.dot(X, weights) + bias
    y_pred_prob = sigmoid(linear_model)
    return (y_pred_prob >= threshold).astype(int)


# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Train model
weights, bias, losses = fit(X_train, y_train, lr=0.1, epochs=1000)

# Plot training loss
plt.figure(figsize=(8, 5))
plt.plot(losses)
plt.title('Loss over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.savefig('results/loss_over_epochs.png')
plt.show()

# Predict on test set
y_pred = predict(X_test, weights, bias)

# Evaluation

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-score: {f1:.4f}")

# Plot confusion matrix
plt.figure(figsize=(5, 4))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('results/confusion_matrix.png')
plt.show()
