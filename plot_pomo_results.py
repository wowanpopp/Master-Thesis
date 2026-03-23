import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


# Config

RUN_DIR    = "runs_prpss_k8"       
OUTPUT_DIR = RUN_DIR               

TITLE    = "POMO K=8 Training"
SUBTITLE = "5 Aisles · 20 Cells · 12–15 Articles · 3640 Instances"

Y_MIN = 0.5    
Y_MAX = 1.5   

EMA_ALPHA = 0.2

SHOW_HEURISTICS = ["Largest Gap", "Composite", "S-Shape", "Return"]



def load(filename: str) -> pd.DataFrame:
    path = os.path.join(RUN_DIR, filename)
    if not os.path.exists(path):
        print(f"  WARNUNG: '{path}' nicht gefunden.")
        return pd.DataFrame()
    df = pd.read_csv(path)
    return df if not df.empty else pd.DataFrame()


def ema(series: pd.Series, alpha: float) -> pd.Series:
    return series.ewm(alpha=alpha, adjust=False).mean()


# Plot 1: Gap-Curve

def plot_gap_curves():
    train_df = load("train_log.csv")
    val_df   = load("val_log.csv")
    heur_df  = load("heuristics_log.csv")

    if train_df.empty and val_df.empty:
        print("Keine Daten gefunden. Abbruch.")
        return

    fig, ax = plt.subplots(figsize=(12, 7))

    # ── Epochen-Achse ────────────────────────────────────────────────
    epochs = val_df["epoch"].to_numpy() if "epoch" in val_df.columns \
             else train_df["epoch"].to_numpy()

    # ── Train-Gap  ───────────────────────
    if "train_gap" in train_df.columns:
        smoothed = ema(train_df["train_gap"], EMA_ALPHA)
        ax.plot(
            train_df["epoch"], smoothed,
            color="tab:blue", linewidth=2.5, zorder=3,
            label="Training Gap",
        )

    # ── Val-Gap ──────────────────────────────────────────────────────
    if "val_gap" in val_df.columns:
        ax.plot(
            val_df["epoch"], val_df["val_gap"],
            color="tab:orange", linewidth=2.2, linestyle="--",
            marker="o", markersize=5, zorder=3,
            label="Validation Gap",
        )

    # ── Heuristik-Baselines ──────────────────────────────────────────
    heuristic_styles = {
        "S-Shape":     dict(color="#d62728", linestyle=":",  linewidth=1.8),
        "Return":      dict(color="#9467bd", linestyle=":",  linewidth=1.8),
        "Largest Gap": dict(color="#2ca02c", linestyle="-.", linewidth=2.0),
        "Composite":   dict(color="#8c564b", linestyle="-.", linewidth=1.8),
    }

    if not heur_df.empty:
        row = heur_df.iloc[0]
        for name in SHOW_HEURISTICS:
            if name not in heur_df.columns:
                print(f"  Heuristik '{name}' nicht in heuristics_log.csv")
                continue
            y = float(row[name])
            ax.axhline(
                y=y,
                label=name,
                **heuristic_styles.get(name, dict(color="gray", linestyle=":")),
            )
    else:
        print("  heuristics_log.csv not found – no baselines plotted.")

    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlim(int(epochs.min()), int(epochs.max()))
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel("Optimality Gap (%)", fontsize=13)
    ax.set_title(f"{TITLE}\n{SUBTITLE}", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="upper right", framealpha=0.9)
    ax.grid(True, alpha=0.4)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "plot_gap_curves.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"  → Gap-Plot gespeichert: {out}")


# Plot 2: Entropy

def plot_entropy():
    train_df = load("train_log.csv")
    if train_df.empty or "entropy" not in train_df.columns:
        print("  Keine Entropy-Daten – Plot übersprungen.")
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        train_df["epoch"], train_df["entropy"],
        color="teal", linewidth=2.2,
        label="Entropy",
    )
    ax.fill_between(
        train_df["epoch"], train_df["entropy"],
        alpha=0.15, color="teal",
    )

    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel("Entropy H(π)", fontsize=13)
    ax.set_title(f"Policy Entropy – {TITLE}\n{SUBTITLE}",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.4)
    ax.set_xlim(train_df["epoch"].min(), train_df["epoch"].max())

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "plot_entropy.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"  → Entropy-Plot gespeichert: {out}")


# main

if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Plotting from '{RUN_DIR}':")
    plot_gap_curves()
    plot_entropy()
    print("Done.")
