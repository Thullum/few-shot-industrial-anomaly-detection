"""Build measured LaTeX tables and compile a report without inventing results."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from industrial_ad.protocol import CATEGORIES, SEEDS, SHOTS, save_json
from industrial_ad.summarize import summarize
from industrial_ad.readiness import exact_cuda_benchmark

NAMES = {
    "template": "RGB template",
    "template_raw": "RGB without morphology",
    "official": "AnomalyDINO",
    "medoid25": r"25\% medoids",
    "random25": r"25\% random",
    "medoid50": r"50\% medoids",
    "coreset25": r"25\% greedy",
    "tile25": r"25\% tiled greedy",
}
DEVICE_NAMES = {"mps": "Apple MPS"}


def escape(text):
    return (
        str(text)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("#", "\\#")
    )


def table(headers, rows, alignment=None):
    alignment = alignment or ("l" + "c" * (len(headers) - 1))
    return (
        "\\begin{tabular}{"
        + alignment
        + "}\n\\toprule\n"
        + " & ".join(headers)
        + r"\\"
        + "\n\\midrule\n"
        + "\n".join(" & ".join(map(str, row)) + r"\\" for row in rows)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )


def pm(mean, std):
    if mean is None or pd.isna(mean):
        return "--"
    return f"{100 * mean:.2f} $\\pm$ {100 * std:.2f}"


def generate(results):
    status = summarize(results)
    records = [
        json.loads(p.read_text()) for p in results.glob("*/*/seed*/*/metrics.json")
    ]
    df = pd.DataFrame(records)
    manifest = json.loads((results / "manifest.json").read_text())
    meta = json.loads((ROOT / "project_metadata.json").read_text())
    out = ROOT / "report/generated"
    out.mkdir(exist_ok=True)

    def write(name, value):
        (out / (name + ".tex")).write_text(value + "\n")

    repo = meta.get("repository_url")
    if repo:
        if not repo.startswith("https://github.com/") or any(
            x in repo for x in ["{", "}", "\\", "%"]
        ):
            raise ValueError(
                "repository_url must be a real https://github.com/ owner/repo URL."
            )
        owner, _, name = repo.removeprefix("https://").rpartition("/")
        link = (
            rf"{{\upshape\urlstyle{{tt}}\href{{{repo}}}"
            rf"{{\nolinkurl{{{owner}/}}\allowbreak\mbox{{\nolinkurl{{{name}}}}}}}}}"
        )
    else:
        link = r"\textbf{public repository URL pending}"
    write("metadata", r"\newcommand{\RepositoryLink}{" + link + "}")
    write(
        "data_table",
        table(
            ["Category", "Normal train", "Normal test", "Defect test"],
            [
                [
                    escape(c),
                    manifest["categories"][c]["train_count"],
                    manifest["categories"][c]["test_good_count"],
                    manifest["categories"][c]["test_bad_count"],
                ]
                for c in CATEGORIES
            ],
        ),
    )
    main_methods = ["template", "official", "medoid25"]
    category_rows = []
    for c in CATEGORIES:
        for method in main_methods:
            row = [escape(c) if method == "template" else "", NAMES[method]]
            for shot in SHOTS:
                g = df[(df.category == c) & (df.shot == shot) & (df.method == method)]
                if set(g.seed) == {0, 1, 2} and g.pixel_auroc.notna().all():
                    row.append(
                        f"{100 * g.image_auroc.mean():.2f} / {100 * g.pixel_auroc.mean():.2f}"
                    )
                else:
                    row.append("--")
            category_rows.append(row)
    write(
        "category_table",
        table(
            [
                "Category",
                "Method",
                "1 shot I / P",
                "2 shots I / P",
                "4 shots I / P",
                "8 shots I / P",
            ],
            category_rows,
        ),
    )
    summ = {(x["method"], x["shot"]): x for x in status["summary"]}
    greedy_curve = all(
        summ.get(("coreset25", shot), {}).get("pixel_auroc_mean") is not None
        for shot in SHOTS
    )
    summary_methods = main_methods + (["coreset25"] if greedy_curve else [])
    rows = []
    for shot in SHOTS:
        for method in summary_methods:
            x = summ.get((method, shot), {})
            rows.append(
                [
                    str(shot) if method == "template" else "",
                    NAMES[method],
                    pm(x.get("image_auroc_mean"), x.get("image_auroc_std")),
                    pm(x.get("pixel_auroc_mean"), x.get("pixel_auroc_std")),
                ]
            )
    write("summary_table", table(["$K$", "Method", "I AUROC", "P AUROC"], rows))
    pooling_path = results / "analysis/rgb_pooling/per_run.csv"
    pooling_note = ""
    if pooling_path.exists():
        pooling = pd.read_csv(pooling_path)
        settings = pd.MultiIndex.from_product([CATEGORIES, SEEDS, ["original", "window"]])
        if not pooling.set_index(["category", "seed", "method"]).index.sort_values().equals(settings.sort_values()):
            raise ValueError("Incomplete or duplicate RGB pooling comparisons.")
        summary = pooling.groupby("method")
        means = 100 * summary.image_auroc.mean()
        counts = summary[["large_misses", "false_alarms"]].sum()
        pooling_note = (
            r"\paragraph{Does a contiguous response help RGB?} "
            r"On the same four-shot maps, we scored the strongest $14\times14$ window "
            "by its mean difference, using the DINO patch size and recalibrating on the "
            f"same normal images. Image AUROC was {means['window']:.2f}\\% versus "
            f"{means['original']:.2f}\\% for top-1\\% pooling. Large-defect misses were "
            f"{counts.loc['window', 'large_misses']} versus {counts.loc['original', 'large_misses']}, "
            f"and false alarms were {counts.loc['window', 'false_alarms']} versus "
            f"{counts.loc['original', 'false_alarms']}. The heatmaps were identical."
        )
    write("rgb_pooling", pooling_note)
    rows = []
    coreset = summ.get(("coreset25", 4), {})
    coreset_complete = coreset.get("complete") and coreset.get("pixel_auroc_mean") is not None
    coreset_contribution = ""
    coreset_discussion = ""
    coreset_conclusion = ""
    ablation_methods = ["official", "medoid25", "random25", "medoid50"]
    if coreset_complete:
        ablation_methods.insert(3, "coreset25")
    if summ.get(("tile25", 4), {}).get("pixel_auroc_mean") is not None:
        ablation_methods.insert(3, "tile25")
    for method in ablation_methods:
        x = summ.get((method, 4), {})
        rows.append(
            [
                NAMES[method],
                pm(x.get("image_auroc_mean"), x.get("image_auroc_std")),
                pm(x.get("pixel_auroc_mean"), x.get("pixel_auroc_std")),
            ]
        )
    write(
        "ablation_table", table(["Four-shot bank", "Image AUROC", "Pixel AUROC"], rows)
    )
    write(
        "coreset_method",
        (
            r"After reviewing the main results, we added a PatchCore-inspired "
            r"greedy control~\cite{patchcore} at the same patch budget per view. "
            "It starts with the patch closest to the view mean and repeatedly "
            "adds the patch farthest from its nearest retained neighbor in "
            "normalized feature space. We fixed this rule before scoring the follow-up."
        )
        if coreset_complete
        else "",
    )
    write(
        "coreset_followup",
        "Test whether selecting over the full bank improves on the fixed per-view budget."
        if coreset_complete
        else r"Test PatchCore-style greedy selection~\cite{patchcore} at the same patch budget.",
    )
    n = status["finished_runs_with_pixel_metrics"]
    is_final = (
        status["complete"]
        and bool(repo)
        and all(summ.get((m, 4), {}).get("complete") for m in ["random25", "medoid50"])
    )
    measurements_complete = status["complete"] and all(
        summ.get((m, 4), {}).get("complete") for m in ["random25", "medoid50"]
    )
    if measurements_complete:
        status_note = ""
        results_note = (
            "The comparison covers all 216 required runs and the four-shot bank controls."
        )
    else:
        status_note = (
            r"\paragraph{Experiment status.} This is a working report: "
            + str(n)
            + r" of 216 required runs have complete image and pixel metrics. The public repository link and any missing controls must be completed before submission."
        )
        results_note = (
            f"At this build, {n} of 216 required runs have both image and pixel metrics. "
            + "Dashes identify incomplete settings. The report does not substitute published benchmark results for measurements under this project protocol."
        )
    write("status_note", status_note)
    write("results_note", results_note)
    completed = [
        (k, summ.get(("official", k)), summ.get(("medoid25", k)))
        for k in SHOTS
        if summ.get(("official", k), {}).get("complete")
        and summ.get(("medoid25", k), {}).get("complete")
    ]
    if completed:
        gaps = [100 * (b["image_auroc_mean"] - a["image_auroc_mean"]) for _, a, b in completed]
        if len(gaps) == len(SHOTS) and all(x < 0 for x in gaps) and gaps == sorted(gaps, reverse=True):
            interpretation = (
                "The medoid bank loses image AUROC at every shot count. The loss grows "
                f"from {-gaps[0]:.2f} points at one shot to {-gaps[-1]:.2f} at eight. "
            )
        else:
            comparison = ", ".join(
                f"${gap:+.2f}$ at {k} {'shot' if k == 1 else 'shots'}"
                for (k, _, _), gap in zip(completed, gaps)
            )
            interpretation = f"The medoid bank changes image AUROC by {comparison} points. "
        controls = [summ.get((m, 4), {}) for m in ["medoid25", "random25", "medoid50"]]
        if all(x.get("complete") for x in controls):
            main, random, larger = (row["image_auroc_mean"] for row in controls)
            random_gap = 100 * (random - main)
            larger_gap = 100 * (larger - main)
            if random_gap > 0 and larger_gap > 0:
                interpretation += (
                    f"At four shots, keeping random patches at the same size recovers "
                    f"{random_gap:.2f} points. Doubling the medoid bank recovers "
                    f"{larger_gap:.2f} points."
                )
            else:
                interpretation += (
                    "Compared with quarter-bank medoids at four shots, the image AUROC "
                    f"changes by ${random_gap:+.2f}$ points for random selection and "
                    f"${larger_gap:+.2f}$ for the half-size medoid bank."
                )
        best = next((x for x in completed if x[0] == 4), completed[-1])
        k, a, b = best
        abstract_result = f"At {k} {'shot' if k == 1 else 'shots'}, the official and compressed methods achieve {100 * a['image_auroc_mean']:.2f}\\% and {100 * b['image_auroc_mean']:.2f}\\% mean image AUROC, respectively."
        if k == 4 and coreset_complete:
            greedy_auroc = 100 * coreset["image_auroc_mean"]
            full_auroc = 100 * a["image_auroc_mean"]
            medoid_auroc = 100 * b["image_auroc_mean"]
            coreset_contribution = (
                "At four shots, the same-budget greedy control recovers near-full "
                f"mean image AUROC ({greedy_auroc:.2f}\\% versus {full_auroc:.2f}\\%)."
            )
            bank_mib = df[df.shot == 4].groupby("method")["bank_vector_bytes"].mean() / 2**20
            abstract_result = (
                f"Image AUROC is {full_auroc:.2f}\\% with the full bank and "
                f"{medoid_auroc:.2f}\\% with medoids. At the same reduced bank size, "
                f"greedy selection reaches {greedy_auroc:.2f}\\%."
            )
            coreset_discussion = (
                f"Greedy selection reaches {greedy_auroc:.2f}\\% image AUROC with "
                f"{bank_mib['coreset25']:.2f} MiB of reference vectors. The full bank "
                f"reaches {full_auroc:.2f}\\% with {bank_mib['official']:.2f} MiB."
            )
            tiled = summ.get(("tile25", 4), {})
            if tiled.get("pixel_auroc_mean") is not None:
                tiled_auc = 100 * tiled["image_auroc_mean"]
                coreset_discussion += (
                    f" Restricting greedy selection to tiles gives {tiled_auc:.2f}\\%, "
                    f"compared with {medoid_auroc:.2f}\\% for block medoids."
                )
                if medoid_auroc < tiled_auc < greedy_auroc <= full_auroc:
                    coreset_discussion += (
                        " Selecting for coverage within a tile recovers some of the loss. "
                        "Allowing the same budget to move across the view recovers more."
                    )
            category_means = df[df.shot == 4].pivot_table(
                index="category", columns="method", values="image_auroc"
            )
            category_deltas = 100 * (category_means["coreset25"] - category_means["official"])
            coreset_discussion += (
                " For whole-view greedy, the three-seed mean image AUROC changes by "
                f"${category_deltas.min():+.2f}$ to ${category_deltas.max():+.2f}$ "
                "percentage points relative to the full bank."
            )
            coreset_conclusion = (
                f"At four shots, the follow-up greedy control reaches near-full mean image AUROC "
                f"({greedy_auroc:.2f}\\% versus {full_auroc:.2f}\\%) at roughly one quarter of "
                "the reference-vector storage. Patch selection matters at a fixed budget."
            )
            if greedy_curve and all(
                summ.get(("official", shot), {}).get("pixel_auroc_mean") is not None
                for shot in SHOTS
            ):
                largest_gaps = {}
                for metric in ("image_auroc_mean", "pixel_auroc_mean"):
                    largest_gaps[metric] = 100 * max(
                        abs(summ["coreset25", shot][metric] - summ["official", shot][metric])
                        for shot in SHOTS
                    )
                interpretation += (
                    " Across all four shot counts, whole-view greedy stayed within "
                    f"{largest_gaps['image_auroc_mean']:.2f} percentage points of the full "
                    r"bank's mean image AUROC (Fig.~\ref{fig:shot-curves}, bottom) and within "
                    f"{largest_gaps['pixel_auroc_mean']:.2f} points of its mean pixel AUROC."
                )
                coreset_conclusion = (
                    "Whole-view greedy retained roughly one quarter of the reference vectors "
                    "and reached near-full mean image AUROC at all four shot counts."
                )
        conclusion = f"At {k} shots, the measured image-AUROC change is ${100 * (b['image_auroc_mean'] - a['image_auroc_mean']):+.2f}$ percentage points under the shared protocol. "
    else:
        abstract_result = "The complete comparison is still being evaluated; no full-protocol performance claim is made in this draft. "
        interpretation = (
            "A complete six-category, three-seed comparison is not yet available. "
        )
        pilot = df[(df.category == "candle") & (df.shot == 1) & (df.seed == 0)]
        if set(main_methods).issubset(set(pilot.method)):
            p = pilot.set_index("method")
            interpretation += f"In the completed candle one-shot, seed-zero pilot, official AnomalyDINO obtains {100 * p.loc['official', 'image_auroc']:.2f}\\% image AUROC, compared with {100 * p.loc['template', 'image_auroc']:.2f}\\% for RGB templates and {100 * p.loc['medoid25', 'image_auroc']:.2f}\\% for compression. "
        interpretation += "A pilot result does not estimate variability across seeds or performance on all six categories."
        conclusion = "The current partial measurements are insufficient to claim an accuracy improvement across the full required protocol. "
    write("abstract_result", abstract_result)
    write("coreset_contribution", coreset_contribution)
    write("interpretation", interpretation)
    write("conclusion_result", conclusion)
    # Restrict efficiency to categories completed by every method under one common configuration.
    scope = []
    for c in CATEGORIES:
        g = df[
            (df.category == c)
            & (df.shot == 4)
            & (df.seed == 0)
            & df.method.isin(main_methods)
        ]
        if len(g) == 3 and all(isinstance(x, dict) for x in g.benchmark):
            scope.append(c)
    rows = []
    for method in main_methods:
        g = df[
            (df.category.isin(scope))
            & (df.shot == 4)
            & (df.seed == 0)
            & (df.method == method)
        ]
        if len(g):
            seconds = np.mean([b["mean_seconds"] for b in g.benchmark])
            peaks = [
                b.get("mps_memory", {}).get(
                    "sampled_peak_mps_tensor_bytes", b.get("peak_cuda_allocated_bytes")
                )
                for b in g.benchmark
            ]
            peaks = [x for x in peaks if x is not None]
            rows.append(
                [
                    NAMES[method],
                    f"{1000 * seconds:.1f}",
                    f"{g.bank_vector_bytes.mean() / 2**20:.2f}",
                    f"{max(peaks) / 2**20:.1f}" if peaks else "--",
                ]
            )
        else:
            rows.append([NAMES[method], "--", "--", "--"])
    write(
        "efficiency_table", table(["Method", "ms/img", "Bank MiB", "GPU MiB$^*$"], rows)
    )
    measured = df[
        df.category.isin(scope)
        & (df.shot == 4)
        & (df.seed == 0)
        & df.method.isin(main_methods)
    ]
    counts = sorted({b["images"] for b in measured.benchmark}) if len(measured) else []
    devices = sorted(set(measured.device)) if len(measured) else []
    device_label = ", ".join(escape(DEVICE_NAMES.get(device, device)) for device in devices)
    threads = (
        sorted({b["cpu_search_threads"] for b in measured.benchmark})
        if len(measured)
        else []
    )
    gpu_values = [
        b["peak_cuda_allocated_bytes"]
        for b in measured.benchmark
        if b.get("peak_cuda_allocated_bytes") is not None
    ]
    scope_label = (
        "all six categories" if len(scope) == 6 else ", ".join(escape(c) for c in scope)
    ) or "not yet available"
    note = (
        f"On {device_label} we timed "
        + ", ".join(map(str, counts))
        + f" images per method and category across {scope_label}, using "
        + ", ".join(map(str, threads))
        + (" CPU thread. " if threads == [1] else " CPU threads. ")
    )
    note += "The table averages time and bank size over categories. NumPy and FAISS each keep a copy of the bank. "
    note += (
        "Peak CUDA allocated memory ranges from "
        + f"{min(gpu_values) / 2**20:.1f} to {max(gpu_values) / 2**20:.1f} MiB. "
        if gpu_values
        else ""
    )
    if any(b.get("mps_memory") for b in measured.benchmark):
        note += r"$^*$The largest tensor allocation sampled every 5 ms over five forwards gives a lower bound on the MPS peak. "
    note += "The RGB method runs on the CPU, with the encoder still loaded."
    write("efficiency_note", note)
    if measurements_complete and len(scope) == 6:
        cost = {}
        for method in ["official", "medoid25"]:
            group = measured[measured.method == method]
            cost[method] = (
                group.bank_vector_bytes.mean() / 2**20,
                np.mean([b["mean_seconds"] for b in group.benchmark]) * 1000,
            )
        old, small = cost["official"], cost["medoid25"]
        conclusion += f" In the matched four-shot, seed-zero benchmark ({device_label}), one-copy vector storage falls from {old[0]:.2f} to {small[0]:.2f} MiB and mean inference time from {old[1]:.1f} to {small[1]:.1f} ms per image. "
        write("conclusion_result", conclusion)
    env = json.loads((results / "environment.json").read_text())
    hardware = (
        "The host is an Apple M1 Pro with 16 GB unified memory."
        if env["device"] == "mps"
        else "The recorded accelerator is "
        + escape(env.get("cuda_name") or env["device"])
        + "."
    )
    write(
        "hardware_note",
        "The main accuracy runs use "
        + escape(DEVICE_NAMES.get(env["device"], env["device"]))
        + " and PyTorch "
        + escape(env["torch"])
        + ". "
        + hardware,
    )
    cases_path = ROOT / "report/figures/qualitative_cases.json"
    cases = json.loads(cases_path.read_text()) if cases_path.exists() else []
    morphology_rows = []
    for k in SHOTS:
        raw, refined = summ.get(("template_raw", k), {}), summ.get(("template", k), {})
        if raw.get("complete") and refined.get("complete"):
            morphology_rows.append(
                [
                    str(k),
                    f"{100 * raw['image_auroc_mean']:.2f} / {100 * refined['image_auroc_mean']:.2f}",
                    f"{100 * raw['pixel_auroc_mean']:.2f} / {100 * refined['pixel_auroc_mean']:.2f}",
                ]
            )
    write(
        "morphology_table",
        table(["$K$", "Image raw / morph", "Pixel raw / morph"], morphology_rows),
    )
    error_path = results / "analysis/miss_rate_by_size.csv"
    if error_path.exists():
        errors = pd.read_csv(error_path)
        decisions = pd.read_csv(results / "analysis/decisions.csv")
        four_shot = decisions[decisions.shot == 4]
        decision_counts = four_shot.groupby("method").size()
        greedy_errors_complete = (
            coreset_complete
            and decision_counts.get("coreset25", 0) == decision_counts["official"]
        )
        error_methods = main_methods + (["coreset25"] if greedy_errors_complete else [])
        headers = ["Defect area", "RGB", "DINO", "Medoid"]
        if greedy_errors_complete:
            headers.append("Greedy")
        rows = []
        for size in ["<0.1%", "0.1-1%", ">=1%"]:
            labels = {
                "<0.1%": r"$<0.1\%$",
                "0.1-1%": r"$0.1$--$1\%$",
                ">=1%": r"$\geq1\%$",
            }
            row = [labels[size]]
            for method in error_methods:
                g = errors[
                    (errors.method == method)
                    & (errors.shot == 4)
                    & (errors.size_bin == size)
                ]
                row.append(f"{int(g.missed.sum())}/{int(g.decisions.sum())}")
            rows.append(row)
        row = ["Normal FP"]
        normal = four_shot[four_shot.label == 0]
        for method in error_methods:
            g = normal[normal.method == method]
            row.append(f"{int((g.outcome == 'FP').sum())}/{len(g)}")
        rows.append(row)
        write("error_table", table(headers, rows))
        small = errors[(errors.shot == 4) & (errors.size_bin == "<0.1%")].set_index(
            "method"
        )
        false_alarm_rates = normal.groupby("method").outcome.apply(
            lambda outcomes: (outcomes == "FP").mean()
        )
        error_note = (
            f"In the smallest-area bin, AnomalyDINO misses "
            f"{100 * small.loc['official', 'miss_rate']:.1f}\\% of defective decisions and the "
            f"quarter-bank medoids miss {100 * small.loc['medoid25', 'miss_rate']:.1f}\\%. "
        )
        if greedy_errors_complete:
            error_note += (
                f"Greedy misses {100 * small.loc['coreset25', 'miss_rate']:.1f}\\% "
                f"in that bin and raises false alarms on {100 * false_alarm_rates['coreset25']:.1f}\\% "
                f"of normal decisions, up from {100 * false_alarm_rates['official']:.1f}\\% "
                "for the full bank. "
            )
        error_note += "Each threshold is the 95th percentile of held-out normal scores."
        if greedy_errors_complete and false_alarm_rates[["official", "coreset25"]].min() > 0.05:
            error_note += r" Both test false-alarm rates exceed the nominal 5\%."
        write("error_note", error_note)
    coverage_path = results / "analysis/coverage.csv"
    if coverage_path.exists():
        cov = pd.read_csv(coverage_path)
        rows = []
        means = cov.groupby("method")[
            ["mean_distance", "p95_distance", "max_distance"]
        ].mean()
        coverage_methods = ["medoid25", "random25", "medoid50"]
        coreset_coverage_complete = coreset_complete and len(cov[cov.method == "coreset25"]) == len(CATEGORIES) * 3
        if coreset_coverage_complete:
            coverage_methods.insert(2, "coreset25")
        for method in coverage_methods:
            g = means.loc[method]
            rows.append(
                [
                    NAMES[method],
                    *[
                        f"{g[k]:.4f}"
                        for k in ["mean_distance", "p95_distance", "max_distance"]
                    ],
                ]
            )
        write("coverage_table", table(["Bank", "Mean", "95th pct.", "Maximum"], rows))
        if coreset_coverage_complete:
            g, b = means.loc["coreset25"], means.loc["random25"]
            coreset_discussion += (
                f" The average maximum distance is {g.max_distance:.4f} for greedy and "
                f"{b.max_distance:.4f} for random selection."
            )
            random_result = summ.get(("random25", 4), {})
            if random_result.get("complete"):
                gap = 100 * (coreset["image_auroc_mean"] - random_result["image_auroc_mean"])
                coreset_discussion += (
                    " The image AUROC difference for greedy relative to random is "
                    f"${gap:+.2f}$ points."
                )
    bank_benchmark = results / "benchmarks/mps_bank_comparison.json"
    if coreset_complete and bank_benchmark.exists():
        comparison = json.loads(bank_benchmark.read_text())
        banks = ["official", "medoid25", "coreset25"]
        expected = {(category, method) for category in CATEGORIES for method in banks}
        records = comparison["records"]
        if (
            comparison["device"] == "mps"
            and comparison["shot"] == 4
            and comparison["seed"] == 0
            and len(records) == len(expected)
            and {(row["category"], row["method"]) for row in records} == expected
            and all(row["benchmark"]["images"] == 20 for row in records)
        ):
            ms = {
                method: 1000 * np.mean(
                    [row["benchmark"]["mean_seconds"] for row in records if row["method"] == method]
                )
                for method in banks
            }
            coreset_discussion += (
                "\n\n"
                r"\Needspace{7\baselineskip}"
                "On Apple MPS at four shots and seed zero, the full, medoid, and "
                f"greedy banks take {ms['official']:.1f}, {ms['medoid25']:.1f}, and "
                f"{ms['coreset25']:.1f} ms per image after setup, averaged over "
                "20 images per category."
            )
    build_benchmark = results / "benchmarks/bank_build.json"
    if coreset_complete and build_benchmark.exists():
        seconds = json.loads(build_benchmark.read_text())["summary_seconds"]
        coreset_discussion += (
            " On the M1 Pro, with features already cached, bank construction took "
            f"{seconds['official']:.2f} s for the full bank, "
            f"{seconds['medoid25']:.2f} s for medoids, and {seconds['coreset25']:.2f} s "
            "for greedy (median across 18 four-shot settings, three builds per setting). "
            "These times include cache reads and indexing."
        )
    write("coreset_discussion", coreset_discussion)
    write("coreset_conclusion", coreset_conclusion)
    morphology_complete = len(morphology_rows) == 4
    coverage_complete = (
        results / "analysis/coverage_status.json"
    ).exists() and json.loads(
        (results / "analysis/coverage_status.json").read_text()
    ).get("complete", False)
    cuda_record = exact_cuda_benchmark(results)
    exact_gpu_peak = cuda_record is not None
    cuda_rows = []
    if cuda_record:
        for method in main_methods:
            g = [
                r["benchmark"] for r in cuda_record["records"] if r["method"] == method
            ]
            cuda_rows.append(
                [
                    NAMES[method],
                    f"{1000 * np.mean([r['mean_seconds'] for r in g]):.1f}",
                    f"{max(r['peak_cuda_allocated_bytes'] for r in g) / 2**20:.1f}",
                ]
            )
    write(
        "cuda_table",
        table(["Method", "ms/img", "Peak MiB"], cuda_rows)
        if cuda_rows
        else "",
    )
    if cuda_record:
        gpu_name = escape(cuda_record.get("hardware", {}).get("gpu_name") or "CUDA GPU")
        timed_images = sorted({r["benchmark"]["images"] for r in cuda_record["records"]})
        image_count = ", ".join(map(str, timed_images))
        cuda_note = (
            r"\begin{center}\footnotesize\input{generated/cuda_table}"
            r"\captionof{table}{"
            + gpu_name
            + f" CUDA benchmark at four shots and seed zero, with {image_count} timed images per category and method. "
            + r"Times are category means. Peak is the maximum PyTorch CUDA tensor allocation across categories.}"
            + r"\label{tab:cuda}\end{center}"
        )
    else:
        cuda_note = (
            "The sampled MPS allocation is the available lower bound on peak GPU memory. "
            "The release includes a separate CUDA benchmark command."
        )
    write("cuda_note", cuda_note)
    is_final = (
        is_final
        and bool(meta.get("repository_publication_verified"))
        and morphology_complete
        and error_path.exists()
        and coverage_complete
        and exact_gpu_peak
    )
    save_json(
        out / "build_status.json",
        {
            "experiment_complete": status["complete"],
            "required_runs_complete": n,
            "repository_url_present": bool(repo),
            "all_report_inputs_complete": bool(is_final),
            "qualitative_examples": len(cases),
            "morphology_runs_complete": morphology_complete,
            "categorized_errors_present": error_path.exists(),
            "coverage_study_complete": bool(coverage_complete),
            "allocator_peak_gpu_measured": exact_gpu_peak,
            "memory_limitation": None
            if exact_gpu_peak
            else "MPS sampling is a lower bound, not allocator-reported peak GPU memory",
        },
    )
    return is_final


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/main")
    p.add_argument("--no-compile", action="store_true")
    args = p.parse_args()
    final = generate(Path(args.results))
    if not args.no_compile:
        subprocess.run(
            [
                "/Library/TeX/texbin/latexmk"
                if Path("/Library/TeX/texbin/latexmk").exists()
                else "latexmk",
                "-pdf",
                "-interaction=nonstopmode",
                "-halt-on-error",
                "main.tex",
            ],
            cwd=ROOT / "report",
            check=True,
        )
        delivery = ROOT / "output/pdf/project_report.pdf"
        delivery.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "report/main.pdf", delivery)
    print(
        "Report inputs complete."
        if final
        else "Working report built; see report/generated/build_status.json for missing requirements."
    )


if __name__ == "__main__":
    main()
