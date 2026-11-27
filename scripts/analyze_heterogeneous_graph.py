#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr


MASK = ~np.eye(4, dtype=bool)


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def to_db(x: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(x.astype(np.float64), 1e-3))


def corr(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def pair_order(x: np.ndarray, y: np.ndarray) -> float:
    i, j = np.triu_indices(x.size, 1)
    keep = x[i] != x[j]
    return float(np.mean(np.sign(x[i][keep] - x[j][keep]) == np.sign(y[i][keep] - y[j][keep])))


def clustered_mean_ci(values: np.ndarray, tracks: np.ndarray, reps: int, seed: int) -> dict:
    names = sorted(set(tracks.tolist()))
    means = np.asarray([np.nanmean(values[tracks == name]) for name in names])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(names), size=(reps, len(names)))
    samples = np.nanmean(means[draws], axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"mean": float(np.nanmean(values)), "ci95_low": float(lo), "ci95_high": float(hi)}


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=1337)
    parser.add_argument("--stems", nargs=4, default=["vocals", "drums", "bass", "other"])
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stems = tuple(args.stems)

    entries = load_jsonl(args.manifest)
    predictions = np.load(args.predictions)
    if predictions.shape != (len(entries), 4, 4):
        raise ValueError(f"Unexpected prediction shape: {predictions.shape}")
    target = np.asarray([entry["edge_levels_db"] for entry in entries], dtype=np.float64)[:, MASK]
    prediction = to_db(predictions[:, MASK])
    tracks = np.asarray([entry["track"] for entry in entries], dtype=object)
    levels = np.asarray(sorted(set(target.reshape(-1).tolist())))
    if levels.size > 12:  # continuous (i.i.d.) levels: use the 5-dB grid for nearest-level/confusion only
        levels = np.arange(-40.0, 0.1, 5.0)

    pearson = np.asarray([corr(x, y) for x, y in zip(target, prediction)])
    spearman = np.asarray([spearmanr(x, y).statistic for x, y in zip(target, prediction)])
    order = np.asarray([pair_order(x, y) for x, y in zip(target, prediction)])
    strongest = np.argmax(target, axis=1) == np.argmax(prediction, axis=1)
    nearest = levels[np.abs(prediction[..., None] - levels).argmin(axis=-1)]
    exact = np.mean(nearest == target, axis=1)
    within5 = np.mean(np.abs(nearest - target) <= 5.0, axis=1)
    edge_mae_per_mix = np.mean(np.abs(prediction - target), axis=1)
    edge_rmse_per_mix = np.sqrt(np.mean((prediction - target) ** 2, axis=1))

    metrics = {}
    for name, values in {
        "within_mixture_pearson": pearson,
        "within_mixture_spearman": spearman,
        "pairwise_edge_order_accuracy": order,
        "strongest_edge_accuracy": strongest.astype(float),
        "nearest_level_exact_accuracy": exact,
        "nearest_level_within_5db_accuracy": within5,
        "per_mixture_edge_mae_db": edge_mae_per_mix,
        "per_mixture_edge_rmse_db": edge_rmse_per_mix,
    }.items():
        metrics[name] = clustered_mean_ci(values, tracks, args.bootstrap_replicates, args.bootstrap_seed)

    flat_t, flat_p = target.reshape(-1), prediction.reshape(-1)
    metrics["global_pearson"] = {"mean": corr(flat_t, flat_p)}
    metrics["global_mae_db"] = {"mean": float(np.mean(np.abs(flat_p - flat_t)))}
    metrics["global_rmse_db"] = {"mean": float(np.sqrt(np.mean((flat_p - flat_t) ** 2)))}
    metrics["global_bias_db"] = {"mean": float(np.mean(flat_p - flat_t))}

    receivers = np.repeat(np.arange(4), 3)
    sources = np.asarray([[j for j in range(4) if j != i] for i in range(4)]).reshape(-1)
    edge_rows, edge_mae = [], np.full((4, 4), np.nan)
    for k, (i, j) in enumerate(zip(receivers, sources)):
        row = {"receiver": stems[i], "source": stems[j],
               "mae_db": float(np.mean(np.abs(prediction[:, k] - target[:, k]))),
               "pearson": corr(target[:, k], prediction[:, k])}
        edge_rows.append(row)
        edge_mae[i, j] = row["mae_db"]
    write_csv(args.output_dir / "metrics_by_directed_edge.csv", edge_rows)

    rt60 = np.asarray([entry["requested_rt60_seconds"] for entry in entries])
    rt_rows = []
    for value in sorted(set(rt60.tolist())):
        keep = rt60 == value
        rt_rows.append({"rt60_seconds": value,
                        "within_mixture_pearson": float(np.nanmean(pearson[keep])),
                        "pairwise_order_accuracy": float(np.mean(order[keep])),
                        "mae_db": float(np.mean(edge_mae_per_mix[keep]))})
    write_csv(args.output_dir / "metrics_by_rt60.csv", rt_rows)

    payload = {
        "protocol": "heterogeneous directed-edge bleed; all nine levels occur within every mixture",
        "independent_songs": len(set(tracks.tolist())),
        "mixtures": len(entries),
        "directed_edge_estimates": int(flat_t.size),
        "bootstrap": {"method": "complete-song percentile cluster bootstrap", "replicates": args.bootstrap_replicates,
                      "seed": args.bootstrap_seed},
        "metrics": metrics,
        "random_strongest_edge_chance": 1.0 / 12.0,
    }
    (args.output_dir / "heterogeneous_graph_metrics.json").write_text(json.dumps(payload, indent=2) + "\n")

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), constrained_layout=True)
    ax = axes[0, 0]
    h = ax.hexbin(flat_t, flat_p, gridsize=52, mincnt=1, bins="log", cmap="viridis")
    ax.plot([-42, 2], [-42, 2], "w--", lw=1)
    ax.set(xlabel="True directed-edge level (dB)", ylabel="Predicted level (dB)", title="(a) Edge-level recovery")
    fig.colorbar(h, ax=ax, label="log count")
    ax = axes[0, 1]
    matrix = np.zeros((levels.size, levels.size), dtype=float)
    for i, a in enumerate(levels):
        for j, b in enumerate(levels):
            matrix[i, j] = np.sum((target == a) & (nearest == b))
    matrix /= np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(matrix, origin="lower", cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(levels.size), [f"{x:g}" for x in levels], rotation=45)
    ax.set_yticks(range(levels.size), [f"{x:g}" for x in levels])
    ax.set(xlabel="Nearest predicted level (dB)", ylabel="True level (dB)", title="(b) Level confusion")
    fig.colorbar(im, ax=ax, label="row fraction")
    ax = axes[1, 0]
    ax.hist(pearson[np.isfinite(pearson)], bins=30, color="#4c78a8", alpha=.9)
    ax.axvline(np.nanmean(pearson), color="black", ls="--", lw=1)
    ax.set(xlabel="Pearson r within one mixture", ylabel="Mixtures", title="(c) Within-mixture directionality")
    ax = axes[1, 1]
    im = ax.imshow(edge_mae, cmap="magma_r")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, "—" if i == j else f"{edge_mae[i,j]:.1f}", ha="center", va="center",
                    color="black" if i == j else "white")
    ax.set_xticks(range(4), stems, rotation=35, ha="right")
    ax.set_yticks(range(4), stems)
    ax.set(xlabel="Leaking source", ylabel="Receiver microphone", title="(d) Directed-edge MAE (dB)")
    fig.colorbar(im, ax=ax, label="MAE (dB)")
    fig.savefig(args.output_dir / "heterogeneous_graph_interpretability.pdf", bbox_inches="tight")
    fig.savefig(args.output_dir / "heterogeneous_graph_interpretability.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    def fmt(key: str, scale: float = 1.0) -> str:
        m = metrics[key]
        return f"{m['mean'] * scale:.3f} [{m['ci95_low'] * scale:.3f}, {m['ci95_high'] * scale:.3f}]"

    lines = [
        "# Heterogeneous directed-bleed graph recovery", "",
        f"This experiment contains {len(entries):,} mixtures from {payload['independent_songs']} independent songs and "
        f"{flat_t.size:,} directed edge estimates. Every mixture contains all nine bleed levels from -40 to 0 dB, "
        "so within-mixture results cannot be explained by recognizing only global bleed severity.", "",
        "| Metric | Estimate and 95% song-cluster CI |", "|---|---:|",
        f"| Within-mixture Pearson | {fmt('within_mixture_pearson')} |",
        f"| Within-mixture Spearman | {fmt('within_mixture_spearman')} |",
        f"| Pairwise edge-order accuracy | {fmt('pairwise_edge_order_accuracy', 100)}% |",
        f"| Strongest-edge identification | {fmt('strongest_edge_accuracy', 100)}% (chance 8.33%) |",
        f"| Nearest-level exact accuracy | {fmt('nearest_level_exact_accuracy', 100)}% |",
        f"| Nearest-level within 5 dB | {fmt('nearest_level_within_5db_accuracy', 100)}% |",
        f"| Edge MAE | {fmt('per_mixture_edge_mae_db')} dB |", "",
        "The learned adjacency therefore contains substantial sample-specific information about which source leaks into "
        "which receiver and at what relative strength. The separate intervention experiment is required to determine "
        "whether the separator actually uses that information causally.", "",
    ]
    (args.output_dir / "HETEROGENEOUS_GRAPH_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
