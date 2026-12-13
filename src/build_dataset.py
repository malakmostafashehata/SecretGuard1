from datasets import load_dataset
import pandas as pd
import re
import math
import os


def calculate_entropy(value):
    if not value:
        return 0

    probabilities = [
        value.count(char) / len(value)
        for char in set(value)
    ]

    return -sum(p * math.log2(p) for p in probabilities)


def extract_features(candidate):
    length = len(candidate)

    if length == 0:
        return {
            "length": 0,
            "entropy": 0,
            "digit_ratio": 0,
            "uppercase_ratio": 0,
            "special_char_ratio": 0,
            "character_diversity": 0,
        }

    digits = sum(c.isdigit() for c in candidate)
    uppercase = sum(c.isupper() for c in candidate)
    special = sum(not c.isalnum() for c in candidate)

    return {
        "length": length,
        "entropy": calculate_entropy(candidate),
        "digit_ratio": digits / length,
        "uppercase_ratio": uppercase / length,
        "special_char_ratio": special / length,
        "character_diversity": len(set(candidate)) / length,
    }


print("Loading CredDetX...")

dataset = load_dataset("CobuildX-AI/CredDetX")

rows = []

for split in ["dev", "test"]:

    print(f"\nProcessing {split}...")

    for document in dataset[split]:

        text = document["text"]

        # Positive secret spans
        for span in document["spans"]:
            start = span["start"]
            end = span["end"]

            candidate = text[start:end]

            features = extract_features(candidate)

            rows.append({
                "split": split,
                "candidate": candidate,
                "label": 1,
                "label_type": span["label"],
                **features
            })

        # Negative/look-alike spans
        for negative in document["negatives"]:
            start = negative["start"]
            end = negative["end"]

            candidate = text[start:end]

            features = extract_features(candidate)

            rows.append({
                "split": split,
                "candidate": candidate,
                "label": 0,
                "label_type": negative["kind"],
                **features
            })


df = pd.DataFrame(rows)

print("\nDataset created!")
print("Total candidates:", len(df))

print("\nClass distribution:")
print(df["label"].value_counts())

print("\nFeatures:")
print(df.columns.tolist())

print("\nFirst 10 rows:")
print(df.head(10))

os.makedirs("data", exist_ok=True)
df.to_csv("data/secret_candidates.csv", index=False)

print("\nSaved to:")
print("data/secret_candidates.csv")