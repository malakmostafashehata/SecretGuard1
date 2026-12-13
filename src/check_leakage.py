import os
import pandas as pd

df = pd.read_csv("data/secret_candidates.csv")

dev = df[df["split"] == "dev"].copy()
test = df[df["split"] == "test"].copy()

# Remove exact duplicate rows from dev
dev = dev.drop_duplicates()

# --------------------------------------------------
# Check candidates appearing in both splits
# --------------------------------------------------

dev_candidates = set(dev["candidate"])
test_candidates = set(test["candidate"])

overlap = dev_candidates.intersection(test_candidates)

print("=== LEAKAGE ANALYSIS ===")
print("Dev unique candidates:", len(dev_candidates))
print("Test unique candidates:", len(test_candidates))
print("Overlapping candidates:", len(overlap))

# --------------------------------------------------
# Check whether overlapping candidates have
# different labels
# --------------------------------------------------

conflicting = []

for candidate in overlap:

    dev_labels = set(
        dev.loc[dev["candidate"] == candidate, "label"]
    )

    test_labels = set(
        test.loc[test["candidate"] == candidate, "label"]
    )

    if dev_labels != test_labels:
        conflicting.append(
            (candidate, dev_labels, test_labels)
        )

print("Overlapping candidates with conflicting labels:",
      len(conflicting))

# --------------------------------------------------
# Remove overlapping candidates from DEV
# --------------------------------------------------

clean_dev = dev[
    ~dev["candidate"].isin(test_candidates)
].copy()

print("\n=== AFTER LEAKAGE REMOVAL ===")
print("Original dev after exact deduplication:", len(dev))
print("Removed because of test overlap:",
      len(dev) - len(clean_dev))
print("Clean dev:", len(clean_dev))

print("\nClean dev class distribution:")
print(clean_dev["label"].value_counts())

print("\nTest class distribution:")
print(test["label"].value_counts())

# --------------------------------------------------
# Save clean dev
# --------------------------------------------------

os.makedirs("data/processed", exist_ok=True)
clean_dev.to_csv(
    "data/processed/dev_clean.csv",
    index=False
)

print("\nSaved:")
print("data/processed/dev_clean.csv")