# ---------------------------------------
# Ubuntu-Inspired Data Analysis Assignment
# Using pandas, matplotlib, and seaborn
# ---------------------------------------

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# Task 1: Load and Explore Dataset
# -------------------------------

try:
    # Load dataset (Iris dataset in CSV form)
    url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
    df = pd.read_csv(url)
    print("✅ Dataset successfully loaded!")
except FileNotFoundError:
    print("❌ File not found. Please check the file path.")
except Exception as e:
    print(f"❌ Error loading dataset: {e}")

# Display first rows
print("\nFirst 5 rows of the dataset:")
print(df.head())

# Dataset structure
print("\nDataset Info:")
print(df.info())

# Check missing values
print("\nMissing Values per Column:")
print(df.isnull().sum())

# Handle missing values (if any)
df = df.dropna()   # or: df.fillna(method='ffill', inplace=True)

# -------------------------------
# Task 2: Basic Data Analysis
# -------------------------------

# Basic statistics
print("\nSummary Statistics:")
print(df.describe())

# Group by categorical column (species)
print("\nAverage Sepal Length per Species:")
print(df.groupby("species")["sepal_length"].mean())

# Observations
print("\nFindings:")
print("- The dataset has 150 rows and 5 columns (4 numeric + 1 categorical).")
print("- No missing values detected.")
print("- Versicolor and Virginica species tend to have longer sepals compared to Setosa.")

# -------------------------------
# Task 3: Data Visualizations
# -------------------------------

sns.set(style="whitegrid")  # Better looking plots

# 1. Line Chart (Simulate trend by using row index as time)
plt.plot(df.index, df["sepal_length"], label="Sepal Length", color="orange")
plt.title("Sepal Length Trend Over Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart - Average petal length per species
df.groupby("species")["petal_length"].mean().plot(kind="bar", color=["purple","green","blue"])
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram - Distribution of Sepal Width
plt.hist(df["sepal_width"], bins=15, color="skyblue", edgecolor="black")
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot - Sepal Length vs Petal Length
sns.scatterplot(data=df, x="sepal_length", y="petal_length", hue="species", palette="Set2")
plt.title("Sepal Length vs Petal Length by Species")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

# -------------------------------
# Final Observations
# -------------------------------
print("\nFinal Observations:")
print("- Sepal length generally increases with petal length (positive correlation).")
print("- Setosa species is clearly distinct with smaller petal lengths.")
print("- Histograms show normal-like distributions for sepal width, with some skew.")
print("- Bar chart confirms Virginica has the largest petal lengths on average.")
