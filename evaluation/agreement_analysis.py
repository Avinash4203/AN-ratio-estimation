"""Agreement between the four- and three-landmark ratios (Table 1, Figure 3).

Computed from the expert annotations in original image coordinates.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "dataset_config.json"
REQUIRED = ("Ar", "Ba", "H", "PNS")
BOOTSTRAP_METRICS = (
    "pearson_r",
    "spearman_rho",
    "lin_ccc",
    "icc_a1",
    "mae",
    "rmse",
    "mean_bias_r3_minus_r4",
    "lower_loa",
    "upper_loa",
)
EPS = 1e-12


def lin_ccc(x, y):
    mx, my = np.mean(x), np.mean(y)
    vx, vy = np.mean((x - mx) ** 2), np.mean((y - my) ** 2)
    covariance = np.mean((x - mx) * (y - my))
    denominator = vx + vy + (mx - my) ** 2
    return float(2 * covariance / denominator) if denominator > EPS else float("nan")


def icc_a1(x, y):
    """Two-way random-effects, absolute-agreement, single-measure ICC(A,1)."""
    table = np.column_stack([x, y])
    n, k = table.shape
    grand = np.mean(table)
    ss_rows = k * np.sum((np.mean(table, axis=1) - grand) ** 2)
    ss_cols = n * np.sum((np.mean(table, axis=0) - grand) ** 2)
    ss_error = np.sum((table - grand) ** 2) - ss_rows - ss_cols
    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))
    denominator = ms_rows + (k - 1) * ms_error + (k / n) * (ms_cols - ms_error)
    if abs(denominator) <= EPS:
        return float("nan")
    return float((ms_rows - ms_error) / denominator)


def agreement_metrics(r4, r3):
    difference = r3 - r4
    bias = float(np.mean(difference))
    sd = float(np.std(difference, ddof=1))
    pearson = float(stats.pearsonr(r4, r3).statistic)
    return {
        "pearson_r": pearson,
        "spearman_rho": float(stats.spearmanr(r4, r3).statistic),
        "r_squared": pearson**2,
        "lin_ccc": lin_ccc(r4, r3),
        "icc_a1": icc_a1(r4, r3),
        "mae": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(difference**2))),
        "mean_bias_r3_minus_r4": bias,
        "difference_sd": sd,
        "lower_loa": bias - 1.96 * sd,
        "upper_loa": bias + 1.96 * sd,
        "r4_mean": float(np.mean(r4)),
        "r4_sd": float(np.std(r4, ddof=1)),
        "r3_mean": float(np.mean(r3)),
        "r3_sd": float(np.std(r3, ddof=1)),
    }


def reference_ratios(points):
    """R4 uses C, the projection of H onto the infinite Ar-Ba line; R3 does not."""
    ar, ba, h, pns = (points[name] for name in REQUIRED)
    direction = ba - ar
    squared_length = float(np.dot(direction, direction))
    if squared_length <= EPS:
        raise ValueError("Degenerate Ar-Ba reference line")
    c = ar + float(np.dot(h - ar, direction) / squared_length) * direction
    denominator_r4 = float(np.linalg.norm(pns - c))
    denominator_r3 = float(np.linalg.norm(pns - ar))
    if denominator_r4 <= EPS or denominator_r3 <= EPS:
        raise ValueError("Degenerate ratio denominator")
    return (
        float(np.linalg.norm(h - c) / denominator_r4),
        float(np.linalg.norm(h - ar) / denominator_r3),
    )


def load_ratios(annotation_path, case_mapping_path, categories_by_landmark):
    """Return paired (R4, R3) for cases with one visible annotation per landmark."""
    coco = json.loads(annotation_path.read_text())
    mapping = json.loads(case_mapping_path.read_text())
    landmark_of = {source: name for name, source in categories_by_landmark.items()}
    categories = {c["id"]: c["name"] for c in coco["categories"]}
    filenames = {image["id"]: image["file_name"] for image in coco["images"]}
    annotations = defaultdict(lambda: defaultdict(list))
    for annotation in coco["annotations"]:
        file_name = filenames.get(annotation["image_id"])
        landmark = landmark_of.get(categories.get(annotation["category_id"]))
        if file_name is not None and landmark is not None:
            annotations[file_name][landmark].append(annotation["keypoints"])

    pairs = []
    for file_name in sorted(mapping):
        found = annotations.get(file_name, {})
        if not all(len(found.get(name, [])) == 1 for name in REQUIRED):
            continue
        keypoints = {name: found[name][0] for name in REQUIRED}
        if not all(
            len(kp) >= 3 and kp[2] > 0 and np.isfinite(kp[:2]).all()
            for kp in keypoints.values()
        ):
            continue
        points = {
            name: np.asarray(kp[:2], dtype=np.float64) for name, kp in keypoints.items()
        }
        pair = reference_ratios(points)
        if not np.isfinite(pair).all():
            raise ValueError(f"Non-finite ratio for {file_name}")
        pairs.append(pair)
    if not pairs:
        raise RuntimeError("No eligible radiographs; check the annotation file")
    r4, r3 = np.asarray(pairs).T
    return r4, r3


def bootstrap_intervals(r4, r3, rounds, seed):
    """Paired percentile 95% confidence intervals."""
    rng = np.random.default_rng(seed)
    samples = {name: [] for name in BOOTSTRAP_METRICS}
    for _ in range(rounds):
        index = rng.integers(0, len(r4), size=len(r4))
        x, y = r4[index], r3[index]
        if np.std(x) <= EPS or np.std(y) <= EPS:
            continue
        metrics = agreement_metrics(x, y)
        for name in BOOTSTRAP_METRICS:
            if np.isfinite(metrics[name]):
                samples[name].append(metrics[name])
    return {
        name: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        for name, v in samples.items()
    }


def plot_agreement(r4, r3, metrics, output_dir):
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "svg.fonttype": "none",
        }
    )
    points = {"s": 23, "alpha": 0.65, "edgecolors": "black", "linewidths": 0.35}
    fig, (scatter, bland) = plt.subplots(1, 2, figsize=(11, 4.6))

    scatter.scatter(r4, r3, **points)
    minimum, maximum = min(r4.min(), r3.min()), max(r4.max(), r3.max())
    padding = 0.04 * (maximum - minimum)
    limits = [minimum - padding, maximum + padding]
    scatter.plot(
        limits, limits, linestyle="--", linewidth=1.5, label=r"Identity line ($y=x$)"
    )
    scatter.set(xlim=limits, ylim=limits, title="(a) Ratio comparison")
    scatter.set_aspect("equal", adjustable="box")
    scatter.set_xlabel(r"Four-landmark reference ratio ($R_4$)")
    scatter.set_ylabel(r"Proposed three-landmark ratio ($R_3$)")
    scatter.text(
        0.05,
        0.95,
        f"$n$ = {len(r4)}\nPearson $r$ = {metrics['pearson_r']:.4f}",
        transform=scatter.transAxes,
        verticalalignment="top",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
    )
    scatter.legend(loc="lower right", frameon=True)

    bland.scatter((r3 + r4) / 2, r3 - r4, **points)
    bias = metrics["mean_bias_r3_minus_r4"]
    bland.axhline(bias, color="black", linewidth=1.5, label=f"Mean bias = {bias:+.4f}")
    for key, name in (("upper_loa", "Upper"), ("lower_loa", "Lower")):
        bland.axhline(
            metrics[key],
            color="red",
            linestyle="--",
            linewidth=1.3,
            label=f"{name} LoA = {metrics[key]:+.4f}",
        )
    bland.axhline(0, color="gray", linestyle=":", linewidth=1)
    bland.set_xlabel(r"Mean of ratios, $(R_4+R_3)/2$")
    bland.set_ylabel(r"Difference, $R_3-R_4$")
    bland.set_title("(b) Bland-Altman analysis")
    bland.legend(loc="best", fontsize=8, frameon=True)

    fig.tight_layout()
    for suffix in ("svg", "pdf"):
        fig.savefig(output_dir / f"agreement_analysis.{suffix}", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True, help="COCO JSON")
    parser.add_argument(
        "--case_mapping",
        type=Path,
        required=True,
        help="filename_to_case.json written by prepare_dataset.py",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()

    config = json.loads(CONFIG.read_text())
    settings = config["agreement"]
    r4, r3 = load_ratios(
        args.annotations, args.case_mapping, config["annotation_categories"]
    )
    metrics = agreement_metrics(r4, r3)
    intervals = bootstrap_intervals(
        r4, r3, settings["bootstrap_rounds"], settings["bootstrap_seed"]
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "agreement_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "metrics": metrics,
                "bootstrap_95_percentile_CI": intervals,
            },
            indent=2,
        )
    )
    plot_agreement(r4, r3, metrics, args.output_dir)
    for name, value in metrics.items():
        interval = intervals.get(name)
        suffix = f" [{interval[0]:.4f}, {interval[1]:.4f}]" if interval else ""
        print(f"{name}: {value:.4f}{suffix}")
    print(f"Evaluation complete: {summary_path}")


if __name__ == "__main__":
    main()
