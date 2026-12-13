import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# EDA uses ONLY the cleaned development data (the test set is never inspected)
df = pd.read_csv("data/processed/dev_clean.csv")

features = [
    "length",
    "entropy",
    "digit_ratio",
    "uppercase_ratio",
    "special_char_ratio",
    "character_diversity"
]

# Create results directory
import os
os.makedirs("results", exist_ok=True)


# 1. Class distribution
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="label")

plt.title("Secret vs Non-Secret Candidates")
plt.xlabel("Label (0 = Non-Secret, 1 = Secret)")
plt.ylabel("Number of Candidates")

plt.savefig("results/class_distribution.png", dpi=300, bbox_inches="tight")
plt.close()


# 2. Candidate length distribution
plt.figure(figsize=(8, 5))

sns.boxplot(data=df, x="label", y="length")

plt.ylim(0, 300)

plt.title("Candidate Length by Class")
plt.xlabel("Label (0 = Non-Secret, 1 = Secret)")
plt.ylabel("Candidate Length")

plt.savefig("results/length_distribution.png", dpi=300, bbox_inches="tight")
plt.close()


# 3. Entropy by class
plt.figure(figsize=(8, 5))

sns.boxplot(data=df, x="label", y="entropy")

plt.title("Entropy by Class")
plt.xlabel("Label (0 = Non-Secret, 1 = Secret)")
plt.ylabel("Entropy")

plt.savefig("results/entropy_distribution.png", dpi=300, bbox_inches="tight")
plt.close()


# 4. Feature correlations
plt.figure(figsize=(9, 7))

correlation = df[features + ["label"]].corr()

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm"
)

plt.title("Feature Correlation Matrix")

plt.savefig("results/correlation_matrix.png", dpi=300, bbox_inches="tight")
plt.close()


print("EDA completed.")
print("Graphs saved in the results/ folder.")