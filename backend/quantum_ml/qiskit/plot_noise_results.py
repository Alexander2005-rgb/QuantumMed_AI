
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]

RESULT_DIR = (
    ROOT / "research" / "results"
    / "quantum" / "noise_experiments"
)

df = pd.read_csv(
    RESULT_DIR / "noise_results.csv"
)

# 1. Classification performance
ax = df.plot(
    x="experiment",
    y=["accuracy", "sensitivity", "specificity"],
    kind="bar",
    figsize=(11, 6),
    ylim=(0, 1),
    rot=0
)

ax.set_title("Quantum Noise vs Classification Performance")
ax.set_xlabel("Noise Experiment")
ax.set_ylabel("Score")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    RESULT_DIR / "noise_performance.png",
    dpi=300
)
plt.close()


# 2. Quantum kernel estimation error
plt.figure(figsize=(10, 5))

plt.bar(
    df["experiment"],
    df["kernel_mae"]
)

plt.title("Quantum Noise vs Kernel Estimation Error")
plt.xlabel("Noise Experiment")
plt.ylabel("Mean Absolute Kernel Error")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    RESULT_DIR / "kernel_error.png",
    dpi=300
)
plt.close()


# 3. Simulation time
plt.figure(figsize=(10, 5))

plt.bar(
    df["experiment"],
    df["simulation_seconds"]
)

plt.title("Quantum Noise Simulation Time")
plt.xlabel("Noise Experiment")
plt.ylabel("Seconds")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    RESULT_DIR / "noise_simulation_time.png",
    dpi=300
)
plt.close()

print("Noise visualisations generated.")
