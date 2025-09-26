# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import requests

# Load the Titanic dataset (update path if needed)
# Download the dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
response = requests.get(url)

# Save the content to a local file named titanic.csv
with open("titanic.csv", "wb") as f:
    f.write(response.content)

df = pd.read_csv("titanic.csv")

# ---------------------------
# 1. Basic Data Exploration
# ---------------------------
print("Shape of dataset:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nInfo about dataset:\n")
print(df.info())
print("\nMissing values:\n", df.isnull().sum())

# ---------------------------
# 2. Data Cleaning
# ---------------------------

# Fill missing Age with median
df['Age'] = df['Age'].fillna(df['Age'].median())

# Fill missing Embarked with mode
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Drop Cabin column (too many missing values)
df = df.drop(columns=['Cabin'])

# Verify cleaning
print("\nMissing values after cleaning:\n", df.isnull().sum())

# ---------------------------
# 3. Exploratory Data Analysis (EDA)
# ---------------------------

# Survival count
sns.countplot(data=df, x='Survived', palette='Set2', hue='Survived', legend=False)
plt.title("Survival Count (0 = Not Survived, 1 = Survived)")
plt.show()

# Survival by gender
sns.countplot(data=df, x='Sex', hue='Survived', palette='Set1')
plt.title("Survival by Gender")
plt.show()

# Survival by passenger class
sns.countplot(data=df, x='Pclass', hue='Survived', palette='Set3')
plt.title("Survival by Passenger Class")
plt.show()

# Age distribution
plt.figure(figsize=(8,5))
sns.histplot(df['Age'], bins=30, kde=True)
plt.title("Age Distribution")
plt.show()

# Survival by age
plt.figure(figsize=(8,5))
sns.kdeplot(df.loc[df['Survived']==1, 'Age'], label='Survived', fill=True)
sns.kdeplot(df.loc[df['Survived']==0, 'Age'], label='Not Survived', fill=True)
plt.title("Age Distribution by Survival")
plt.legend()
plt.show()

# Survival by embarkation point
sns.countplot(data=df, x='Embarked', hue='Survived', palette='pastel')
plt.title("Survival by Port of Embarkation")
plt.show()

# ---------------------------
# 4. Correlation Analysis
# ---------------------------
# Drop non-numeric columns before calculating correlation
df_numeric = df.select_dtypes(include=np.number)
plt.figure(figsize=(10,6))
sns.heatmap(df_numeric.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()
