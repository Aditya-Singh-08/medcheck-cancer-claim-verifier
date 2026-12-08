"""Fine-tune BioBERT using the supplied claim/evidence CSV.

The original notebook is preserved and should not be executed. This standalone
script reproduces its final training setup (BioBERT v1.1, four epochs, batch 8,
learning rate 2e-5) and writes a Transformers-compatible model directory.
"""

import argparse
import csv
import json
import os
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_NAME = "dmis-lab/biobert-v1.1"
MODEL_REVISION = "20ded2783c661df4795dd69ee0de1819d662219e"
LABEL2ID = {"supported": 0, "contradicted": 1, "insufficient_evidence": 2}


class ClaimEvidenceDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return {
            "text": f"Claim: {row['claim']}\n\nEvidence: {row['evidence']}",
            "label": LABEL2ID[row["label"].strip().lower()],
        }

    def collate(self, batch):
        encoded = self.tokenizer(
            [row["text"] for row in batch],
            max_length=self.max_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor([row["label"] for row in batch])
        return encoded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/cleaned_cancer_dataset.csv"))
    parser.add_argument("--output", type=Path, default=Path("Application/biobert_final_model"))
    parser.add_argument("--test-data", type=Path, default=Path("data/FINAL_TESTING_DATASET.csv"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    with args.data.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"claim", "evidence", "label"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"CSV must contain columns: {', '.join(sorted(required))}")
        rows = [
            row for row in reader
            if row.get("claim", "").strip()
            and row.get("evidence", "").strip()
            and row.get("label", "").strip().lower() in LABEL2ID
        ]
    if not rows:
        raise ValueError("No labeled claim/evidence rows found in the CSV.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {len(rows)} rows using {device}; base model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        num_labels=len(LABEL2ID),
        label2id=LABEL2ID,
        id2label={value: key for key, value in LABEL2ID.items()},
        use_safetensors=True,
    ).to(device)

    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        ClaimEvidenceDataset(rows, tokenizer, args.max_length),
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        collate_fn=ClaimEvidenceDataset(rows, tokenizer, args.max_length).collate,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        for step, batch in enumerate(loader, start=1):
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            if step % 25 == 0 or step == len(loader):
                print(f"epoch {epoch + 1}/{args.epochs} step {step}/{len(loader)} loss {loss.item():.4f}")
        print(f"epoch {epoch + 1} mean loss {total_loss / len(loader):.4f}")

    metrics = None
    if args.test_data.is_file():
        with args.test_data.open("r", encoding="utf-8-sig", newline="") as handle:
            test_rows = [
                row for row in csv.DictReader(handle)
                if row.get("claim", "").strip()
                and row.get("evidence", "").strip()
                and row.get("label", "").strip().lower() in LABEL2ID
            ]
        test_loader = DataLoader(
            ClaimEvidenceDataset(test_rows, tokenizer, args.max_length),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=ClaimEvidenceDataset(test_rows, tokenizer, args.max_length).collate,
        )
        confusion = torch.zeros((len(LABEL2ID), len(LABEL2ID)), dtype=torch.long)
        model.eval()
        with torch.no_grad():
            for batch in test_loader:
                labels = batch.pop("labels")
                batch = {key: value.to(device) for key, value in batch.items()}
                predictions = model(**batch).logits.argmax(dim=1).cpu()
                for actual, predicted in zip(labels, predictions):
                    confusion[int(actual), int(predicted)] += 1

        per_class = {}
        f1_values = []
        for label, index in LABEL2ID.items():
            true_positive = int(confusion[index, index])
            support = int(confusion[index].sum())
            predicted_count = int(confusion[:, index].sum())
            precision = true_positive / predicted_count if predicted_count else 0.0
            recall = true_positive / support if support else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            per_class[label] = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
            f1_values.append(f1)
        total = int(confusion.sum())
        correct = int(confusion.diag().sum())
        metrics = {
            "test_rows": total,
            "accuracy": correct / total if total else 0.0,
            "macro_f1": sum(f1_values) / len(f1_values),
            "per_class": per_class,
            "confusion_matrix": confusion.tolist(),
        }
        print("Held-out test metrics:", json.dumps(metrics, indent=2))

    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output, safe_serialization=True)
    tokenizer.save_pretrained(args.output)
    if metrics is not None:
        (args.output / "evaluation_metrics.json").write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )
    print(f"Saved fine-tuned BioBERT to {args.output.resolve()}")


if __name__ == "__main__":
    main()
