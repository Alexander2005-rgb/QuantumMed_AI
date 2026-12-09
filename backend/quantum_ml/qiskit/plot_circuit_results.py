
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]

RESULT_DIR = (
    ROOT / "research" / "results"
    / "quantum" / "circuit_experiments"
)

df = pd.read_csv(
    RESULT_DIR / "circuit_results.csv"
)

labels = (
    df["id"] + " (" + df["model"] + ")"
)

# Accuracy comparison
plt.figure(figsize=(10, 5))
plt.bar(labels, df["accuracy"])
plt.ylim(0, 1)
plt.title("Quantum Circuit Configuration vs Accuracy")
plt.xlabel("Experiment")
plt.ylabel("Validation Accuracy")
plt.xticks(rotation=25)
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "accuracy_comparison.png",
    dpi=300
)
plt.close()


# Training time comparison
plt.figure(figsize=(10, 5))
plt.bar(
    labels,
    df["training_time_seconds"]
)
plt.title("Quantum Circuit Training Time")
plt.xlabel("Experiment")
plt.ylabel("Training Time (seconds)")
plt.xticks(rotation=25)
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "training_time_comparison.png",
    dpi=300
)
plt.close()


# Sensitivity comparison
plt.figure(figsize=(10, 5))
plt.bar(labels, df["sensitivity"])
plt.ylim(0, 1)
plt.title("Quantum Circuit Configuration vs Sensitivity")
plt.xlabel("Experiment")
plt.ylabel("Sensitivity")
plt.xticks(rotation=25)
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "sensitivity_comparison.png",
    dpi=300
)
plt.close()

print("All comparison charts generated.")
