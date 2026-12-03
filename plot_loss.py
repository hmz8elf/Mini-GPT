import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HISTORY_PATH = "checkpoints/history.csv"
OUTPUT_PATH = "assets/loss.png"


def read_history(path):
    steps, train_loss, val_loss = [], [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"]))
            train_loss.append(float(row["train_loss"]))
            val_loss.append(float(row["val_loss"]))
    return steps, train_loss, val_loss


def main():
    steps, train_loss, val_loss = read_history(HISTORY_PATH)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(steps, train_loss, marker="o", label="train")
    ax.plot(steps, val_loss, marker="o", label="val")
    ax.set_xlabel("step")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title("MiniGPT - Tiny Shakespeare")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=150)
    print(f"Courbe enregistrée dans {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
