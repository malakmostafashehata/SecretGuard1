from datasets import load_dataset

print("Loading CredDetX...")

dataset = load_dataset("CobuildX-AI/CredDetX")

print("\nDataset loaded successfully!")
print(dataset)

for split in dataset:
    print(f"\n--- {split} ---")
    print("Number of records:", len(dataset[split]))
    print("Columns:", dataset[split].column_names)

print("\nFirst record:")
print(dataset["dev"][0])