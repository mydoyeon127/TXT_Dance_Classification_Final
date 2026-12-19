# 4개 모델의 기존 학습 이력으로 비교 그래프 생성

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures without opening separate windows.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "data" / "output"

MODELS = {
    "Baseline": "baseline_history.csv",
    "Smoothing": "smooth_history.csv",
    "Class Weight": "weighted_history.csv",
    "Dropout": "dropout_history.csv",
}

TRAIN_COLOR = "#3976B7"
VAL_COLOR = "#D08039"
CLIP_COLOR = "#287B70"
TEXT_COLOR = "#203044"
GRID_COLOR = "#DCE3EA"

REQUIRED = [
    "epoch", "train_loss", "val_loss", "train_acc", "val_acc",
    "val_clip_acc"
]


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "text.color": TEXT_COLOR,
        "axes.labelcolor": TEXT_COLOR,
        "axes.edgecolor": "#A6B2C0",
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def load_histories():
    histories = {}
    for name, filename in MODELS.items():
        path = OUTPUT_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"History file not found: {path}")
        df = pd.read_csv(path)
        missing = set(REQUIRED) - set(df.columns)
        if missing:
            raise ValueError(f"{filename}: missing columns {sorted(missing)}")
        df = df[REQUIRED].apply(pd.to_numeric, errors="raise")
        df = df.sort_values("epoch").reset_index(drop=True)
        if df.empty or not np.isfinite(df.to_numpy()).all():
            raise ValueError(f"{filename}: empty or invalid values.")
        if df["epoch"].duplicated().any():
            raise ValueError(f"{filename}: duplicated epochs.")
        for col in ("train_acc", "val_acc", "val_clip_acc"):
            if not df[col].between(0, 1).all():
                raise ValueError(f"{filename}: {col} must be a fraction from 0 to 1.")
        histories[name] = df
    return histories


def summarize(histories):
    rows = []
    for name, df in histories.items():
        # Training code saves a checkpoint only when val_acc increases.
        # idxmax therefore selects the FIRST epoch with maximum val_acc.
        best = df.loc[df["val_acc"].idxmax()]
        last = df.iloc[-1]

        rows.append({
            "model": name,
            "checkpoint_epoch": int(best["epoch"]),
            "val_sequence_accuracy_pct": 100 * best["val_acc"],
            "val_video_accuracy_pct": 100 * best["val_clip_acc"],
            "checkpoint_train_accuracy_pct": 100 * best["train_acc"],
            "checkpoint_train_loss": best["train_loss"],
            "checkpoint_val_loss": best["val_loss"],
            "last_epoch": int(last["epoch"]),
            "last_train_accuracy_pct": 100 * last["train_acc"],
            "last_val_accuracy_pct": 100 * last["val_acc"],
            "last_val_video_accuracy_pct": 100 * last["val_clip_acc"],
        })

    return pd.DataFrame(rows).set_index("model")


def style_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.75, alpha=0.85)
    ax.tick_params(length=3)


def save_figure(fig, filename):
    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.20)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_learning_curves(histories, summary, metric):
    if metric == "loss":
        title = "Training and validation loss"
        train_col, val_col = "train_loss", "val_loss"
        ylabel = "Cross-entropy loss"
        filename = "training_loss_4models.png"
        factor = 1
    else:
        title = "Training and validation sequence accuracy"
        train_col, val_col = "train_acc", "val_acc"
        ylabel = "Accuracy (%)"
        filename = "training_accuracy_4models.png"
        factor = 100

    fig, axes = plt.subplots(
        2, 2, figsize=(11, 7.1), sharex=True, sharey=True
    )

    for ax, (name, df) in zip(axes.flat, histories.items()):
        best_epoch = int(summary.loc[name, "checkpoint_epoch"])

        ax.plot(
            df["epoch"], df[train_col] * factor,
            color=TRAIN_COLOR, linewidth=2.2, label="Train"
        )
        ax.plot(
            df["epoch"], df[val_col] * factor,
            color=VAL_COLOR, linewidth=2.2, label="Validation"
        )
        ax.axvline(
            best_epoch, linestyle="--", color="#79879A",
            linewidth=1.15, alpha=0.85, label="Saved checkpoint"
        )
        ax.set_title(f"{name}  |  checkpoint: epoch {best_epoch}", loc="left", pad=10)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_xlim(left=1)
        style_axis(ax)

        if metric == "accuracy":
            ax.set_ylim(0, 105)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        else:
            ax.set_ylim(bottom=0)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle(title, x=0.06, y=0.98, ha="left", fontsize=18, fontweight="bold")
    fig.legend(
        handles, labels, ncol=3, loc="upper center",
        bbox_to_anchor=(0.52, 0.935), frameon=False
    )
    fig.tight_layout(rect=(0.02, 0.02, 0.99, 0.88), h_pad=2.0, w_pad=2.0)
    save_figure(fig, filename)


def plot_model_comparison(summary):
    names = summary.index.tolist()
    xpos = np.arange(len(names))
    width = 0.33

    fig, ax = plt.subplots(figsize=(10.2, 5.5))
    sequence = ax.bar(
        xpos - width / 2, summary["val_sequence_accuracy_pct"],
        width, color=TRAIN_COLOR, label="Sequence accuracy"
    )
    video = ax.bar(
        xpos + width / 2, summary["val_video_accuracy_pct"],
        width, color=CLIP_COLOR, label="Video accuracy"
    )

    for bars in (sequence, video):
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 1.5, f"{height:.2f}%",
                ha="center", va="bottom", fontsize=10, fontweight="medium"
            )

    ax.set_xticks(xpos)
    ax.set_xticklabels([
        f"{name}\n(epoch {int(summary.loc[name, 'checkpoint_epoch'])})"
        for name in names
    ])
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_ylabel("Validation accuracy (%)")
    style_axis(ax)

    fig.suptitle(
        "Validation performance by model",
        x=0.09, y=0.98, ha="left", fontsize=18, fontweight="bold"
    )
    fig.legend(loc="upper center", bbox_to_anchor=(0.53, 0.91), ncol=2, frameon=False)
    fig.text(
        0.09, 0.02,
        "Saved checkpoint = first epoch with the highest validation sequence accuracy.\n"
        "Video accuracy is calculated at the same checkpoint, not the last epoch.",
        fontsize=9, color="#526478"
    )
    fig.tight_layout(rect=(0.02, 0.10, 0.99, 0.84))
    save_figure(fig, "validation_model_comparison.png")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()
    histories = load_histories()
    summary = summarize(histories)

    # 세 그래프는 기존 검증 실험 결과를 시각화한다.
    plot_learning_curves(histories, summary, "loss")
    plot_learning_curves(histories, summary, "accuracy")
    plot_model_comparison(summary)

    summary_path = OUTPUT_DIR / "validation_model_summary.csv"
    summary.to_csv(summary_path, encoding="utf-8-sig", float_format="%.6f")
    print(f"Saved: {summary_path}")

    print("\nValidation: saved checkpoint results")
    print(summary[[
        "checkpoint_epoch",
        "val_sequence_accuracy_pct",
        "val_video_accuracy_pct"
    ]].round(2).to_string())

    # 기존 테스트 평가 결과가 있으면 검증 성능과 구분하여 출력한다.
    test_path = OUTPUT_DIR / "test_baseline_summary.csv"
    if test_path.is_file():
        print("\nFinal baseline TEST results (separate dataset):")
        print(pd.read_csv(test_path).round(2).to_string(index=False))

    print("\nDone. Check the data/output folder.")
    print("No models have been retrained or overwritten.")


if __name__ == "__main__":
    main()
