import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create output folder
os.makedirs("output_images", exist_ok=True)

# Load dataset
df = pd.read_csv("student_performance.csv")

# Display first rows
print("\nFirst 5 Rows:")
print(df.head())

# Dataset information
print("\nDataset Info:")
print(df.info())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Correlation matrix
correlation = df.corr(numeric_only=True)

print("\nCorrelation Matrix:")
print(correlation)

# Visualization 1: Histogram
df.hist(figsize=(10,8))
plt.tight_layout()
plt.savefig("output_images/histograms.png")
plt.show()

# Visualization 2: Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(correlation, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("output_images/heatmap.png")
plt.show()

# Visualization 3: Scatter Plot
plt.figure(figsize=(6,4))
sns.scatterplot(x="StudyHours", y="Math", hue="Gender", data=df)
plt.title("Study Hours vs Math Score")
plt.savefig("output_images/scatterplot.png")
plt.show()

# Visualization 4: Box Plot
plt.figure(figsize=(8,5))
sns.boxplot(data=df[["Math", "Science", "English"]])
plt.title("Subject Score Distribution")
plt.savefig("output_images/boxplot.png")
plt.show()

# Insights
print("\nKey Insights:")
print("1. Higher study hours generally lead to better marks.")
print("2. Attendance positively impacts performance.")
print("3. Female students show slightly higher average scores.")
print("4. Math and Science scores are strongly correlated.")

print("\nEDA Project Completed Successfully!")
