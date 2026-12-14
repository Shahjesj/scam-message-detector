"""Fine-tune a small pretrained BERT for scam vs legitimate classification.

Real training, run locally on CPU:
    python scripts/train.py [--epochs 3] [--base-model google/bert_uncased_L-6_H-256_A-4]

Base model choice: google/bert_uncased_L-6_H-256_A-4 (6 layers, 256 hidden,
~11M params) is an official small BERT pretrained by Google. Full
DistilBERT fine-tuning was measured at >12 s/step on this ~1.5-CPU sandbox
(~1 hour for 2 epochs), so the smaller base is used; every layer is still
fine-tuned. Pass --base-model distilbert-base-uncased on a bigger machine.

Outputs:
    models/scam-detector/   fine-tuned weights + tokenizer
    docs/metrics.json       held-out test metrics + training log
    docs/confusion-matrix.png
    docs/loss-curve.png
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from scam_detector.data import LABEL_NAMES, build_dataset, dataset_summary

ROOT = Path(__file__).resolve().parents[1]
MAX_LENGTH = 96


class MessageDataset(Dataset):
    """Tokenizes without padding; the collator pads per-batch (dynamic
    padding) so short SMS messages don't pay for 96-token sequences."""

    def __init__(self, examples, tokenizer):
        self.examples = examples
        self.encodings = tokenizer(
            [e.text for e in examples],
            truncation=True,
            max_length=MAX_LENGTH,
        )

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.examples[idx].label,
        }


def collate(batch, pad_token_id: int):
    max_len = max(len(b["input_ids"]) for b in batch)
    input_ids, attention_mask, labels = [], [], []
    for b in batch:
        pad = max_len - len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad_token_id] * pad)
        attention_mask.append(b["attention_mask"] + [0] * pad)
        labels.append(b["labels"])
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


@torch.no_grad()
def evaluate(model, loader) -> tuple[list[int], list[int], float]:
    model.eval()
    preds, labels, total_loss = [], [], 0.0
    for batch in loader:
        out = model(**batch)
        total_loss += out.loss.item() * len(batch["labels"])
        preds += out.logits.argmax(dim=-1).tolist()
        labels += batch["labels"].tolist()
    return labels, preds, total_loss / len(labels)


def metrics_dict(labels, preds) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average=None, labels=[0, 1], zero_division=0
    )
    wp, wr, wf, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )
    cm = confusion_matrix(labels, preds, labels=[0, 1]).tolist()
    return {
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "per_class": {
            LABEL_NAMES[i]: {
                "precision": round(float(precision[i]), 4),
                "recall": round(float(recall[i]), 4),
                "f1": round(float(f1[i]), 4),
            }
            for i in (0, 1)
        },
        "weighted": {
            "precision": round(float(wp), 4),
            "recall": round(float(wr), 4),
            "f1": round(float(wf), 4),
        },
        "confusion_matrix": {"labels": ["legitimate", "scam"], "matrix": cm},
    }


def save_plots(history: list[dict], cm: list[list[int]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [h["step"] for h in history]
    plt.figure(figsize=(7, 4))
    plt.plot(steps, [h["loss"] for h in history], linewidth=1.2)
    plt.xlabel("Training step")
    plt.ylabel("Loss")
    plt.title("Fine-tuning loss (small pretrained BERT, scam vs legitimate)")
    plt.grid(alpha=0.3)
    plt.tight_layout(pad=1.2)
    plt.savefig(ROOT / "docs" / "loss-curve.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                    color="white" if cm[i][j] > max(max(r) for r in cm) / 2 else "black",
                    fontsize=14)
    ax.set_xticks([0, 1], ["pred legitimate", "pred scam"])
    ax.set_yticks([0, 1], ["legitimate", "scam"])
    ax.set_ylabel("true label")
    ax.set_title("Confusion matrix (held-out test set)")
    fig.subplots_adjust(left=0.2, right=0.95, top=0.88, bottom=0.15)
    plt.savefig(ROOT / "docs" / "confusion-matrix.png", dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--base-model", default="google/bert_uncased_L-6_H-256_A-4")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    # Measured on this sandbox: 4 threads thrash under the CPU quota
    # (7.6 s/step) while 2 threads run 2.1 s/step. Cap threads at 2.
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    start = time.time()

    splits = build_dataset(seed=args.seed)
    summary = dataset_summary(splits)
    print("Dataset:", json.dumps(summary, indent=2))

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=2,
        id2label={0: "legitimate", 1: "scam"},
        label2id={"legitimate": 0, "scam": 1},
    )

    from functools import partial

    loaders = {
        name: DataLoader(
            MessageDataset(split, tokenizer),
            batch_size=args.batch_size,
            shuffle=(name == "train"),
            collate_fn=partial(collate, pad_token_id=tokenizer.pad_token_id),
        )
        for name, split in splits.items()
    }

    # Class weights: scams are the minority; missing one costs more.
    n_scam = summary["train"]["scam"]
    n_legit = summary["train"]["legitimate"]
    class_weights = torch.tensor(
        [len(splits["train"]) / (2 * n_legit), len(splits["train"]) / (2 * n_scam)],
        dtype=torch.float,
    )
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(loaders["train"]) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    history: list[dict] = []
    epoch_log: list[dict] = []
    best_val_f1, best_state = -1.0, None
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_start = time.time()
        running, seen = 0.0, 0
        for batch in loaders["train"]:
            labels = batch.pop("labels")
            logits = model(**batch).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            running += loss.item() * len(labels)
            seen += len(labels)
            if step % 20 == 0 or step == 1:
                history.append({"step": step, "epoch": epoch, "loss": round(running / seen, 4)})
                print(f"epoch {epoch} step {step}/{total_steps} loss {running / seen:.4f} "
                      f"({time.time() - start:.0f}s elapsed)", flush=True)
                running, seen = 0.0, 0

        val_labels, val_preds, val_loss = evaluate(model, loaders["val"])
        val_metrics = metrics_dict(val_labels, val_preds)
        val_f1 = val_metrics["per_class"]["scam"]["f1"]
        epoch_log.append({
            "epoch": epoch,
            "seconds": round(time.time() - epoch_start, 1),
            "val_loss": round(val_loss, 4),
            "val_accuracy": val_metrics["accuracy"],
            "val_scam_f1": val_f1,
        })
        print(f"== epoch {epoch} done in {epoch_log[-1]['seconds']}s | "
              f"val acc {val_metrics['accuracy']:.4f} val scam-F1 {val_f1:.4f}", flush=True)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    test_labels, test_preds, test_loss = evaluate(model, loaders["test"])
    test_metrics = metrics_dict(test_labels, test_preds)
    # Honest breakdown: synthetic examples come from the same templates as
    # training, so UCI-only numbers are the stricter real-world signal.
    by_source = {}
    for source in ("uci", "synthetic-india"):
        idx = [i for i, e in enumerate(splits["test"]) if e.source == source]
        if idx:
            by_source[source] = metrics_dict(
                [test_labels[i] for i in idx], [test_preds[i] for i in idx]
            )
            by_source[source]["n"] = len(idx)
    test_metrics["by_source"] = by_source
    train_seconds = round(time.time() - start, 1)
    print("TEST:", json.dumps(test_metrics, indent=2))
    print(f"Total training wall time: {train_seconds}s")

    out_dir = ROOT / "models" / "scam-detector"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    save_plots(history, test_metrics["confusion_matrix"]["matrix"])
    report = {
        "base_model": args.base_model,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "max_length": MAX_LENGTH,
        "seed": args.seed,
        "device": "cpu",
        "training_seconds": train_seconds,
        "dataset": summary,
        "epoch_log": epoch_log,
        "loss_history": history,
        "test_loss": round(test_loss, 4),
        "test_metrics": test_metrics,
    }
    (ROOT / "docs" / "metrics.json").write_text(json.dumps(report, indent=2))
    print(f"Saved model to {out_dir} and metrics to docs/metrics.json")


if __name__ == "__main__":
    main()
