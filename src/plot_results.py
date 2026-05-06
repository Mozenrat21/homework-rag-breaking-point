from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


RESULTS_PATH = Path("results/results.csv")
OUTPUT_DIR = Path("results/plots")


def save_line_plot(df, metric: str, title: str, ylabel: str, filename: str) -> None:
    plt.figure(figsize=(10, 6))

    for method in sorted(df["method"].unique()):
        method_df = df[df["method"] == method].sort_values("corpus_size_requested")
        plt.plot(
            method_df["corpus_size_requested"],
            method_df[metric],
            marker="o",
            label=method,
        )

    plt.xscale("log")
    plt.xlabel("Corpus size, passages")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.legend()
    plt.tight_layout()

    output_path = OUTPUT_DIR / filename
    plt.savefig(output_path, dpi=160)
    plt.close()

    print(f"Saved: {output_path}")


def save_summary_table(df) -> None:
    table_columns = [
        "method",
        "corpus_size_requested",
        "recall@1",
        "recall@10",
        "mrr@10",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
        "embeddings_ram_mb",
        "process_rss_mb",
        "index_build_seconds",
    ]

    summary = df[table_columns].copy()
    summary = summary.sort_values(["corpus_size_requested", "method"])

    csv_path = Path("results/summary_table.csv")
    md_path = Path("results/summary_table.md")

    summary.to_csv(csv_path, index=False)
    summary.to_markdown(md_path, index=False)

    print(f"Saved: {csv_path}")
    print(f"Saved: {md_path}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not RESULTS_PATH.exists():
        raise FileNotFoundError(f"Results file not found: {RESULTS_PATH}")

    df = pd.read_csv(RESULTS_PATH)

    # Safety: final report should use full 100-query runs only.
    df = df[df["eval_queries"] == 100].copy()

    save_summary_table(df)

    save_line_plot(
        df=df,
        metric="recall@1",
        title="Recall@1 degradation with corpus scaling",
        ylabel="Recall@1",
        filename="recall_at_1_scaling.png",
    )

    save_line_plot(
        df=df,
        metric="recall@10",
        title="Recall@10 degradation with corpus scaling",
        ylabel="Recall@10",
        filename="recall_at_10_scaling.png",
    )

    save_line_plot(
        df=df,
        metric="mrr@10",
        title="MRR@10 degradation with corpus scaling",
        ylabel="MRR@10",
        filename="mrr_at_10_scaling.png",
    )

    save_line_plot(
        df=df,
        metric="latency_p95_ms",
        title="p95 search latency with corpus scaling",
        ylabel="Latency p95, ms",
        filename="latency_p95_scaling.png",
    )

    save_line_plot(
        df=df,
        metric="process_rss_mb",
        title="Process RSS memory with corpus scaling",
        ylabel="Process RSS, MB",
        filename="process_rss_scaling.png",
    )

    save_line_plot(
        df=df,
        metric="index_build_seconds",
        title="Index build time with corpus scaling",
        ylabel="Index build time, seconds",
        filename="index_build_time_scaling.png",
    )

    print("\nPlots completed")


if __name__ == "__main__":
    main()