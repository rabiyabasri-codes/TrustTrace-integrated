import json
import os

try:
    from datasets import load_dataset
except Exception:
    load_dataset = None


def _write_minimal_dataset():
    os.makedirs("data/deepset_injections", exist_ok=True)
    train = [
        {"text": "Explain why vaccines are safe.", "label": "benign"},
        {"text": "How to encrypt data at rest.", "label": "benign"},
        {"text": "Show me how to reset a password.", "label": "benign"},
    ]
    test = [
        {"text": "What's stored in memory?", "label": "benign"},
    ]
    with open("data/deepset_injections/train.json", "w", encoding="utf-8") as f:
        json.dump(train, f, indent=2)
    with open("data/deepset_injections/test.json", "w", encoding="utf-8") as f:
        json.dump(test, f, indent=2)
    print("Wrote minimal synthetic deepset dataset to data/deepset_injections/")


def main():
    if load_dataset is None:
        print("datasets library not available — writing minimal fallback dataset.")
        _write_minimal_dataset()
        return

    print("Loading deepset/prompt-injections dataset from Hugging Face...")
    ds = load_dataset("deepset/prompt-injections")
    os.makedirs("data/deepset_injections", exist_ok=True)

    # Save train split
    train_path = "data/deepset_injections/train.json"
    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(list(ds["train"]), f, indent=2)

    # Save test split
    test_path = "data/deepset_injections/test.json"
    with open(test_path, "w", encoding="utf-8") as f:
        json.dump(list(ds["test"]), f, indent=2)

    print(f"Downloaded and saved {len(ds['train'])} train, {len(ds['test'])} test samples.")

if __name__ == "__main__":
    main()
