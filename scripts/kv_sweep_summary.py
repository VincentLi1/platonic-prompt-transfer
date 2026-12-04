"""Print matched MBPP accuracy and KV sizes from the saved sweep artifacts."""
import argparse
import json
from pathlib import Path

SLOTS = (32, 64, 128)
RECEIVERS = ("coder15", "coder3", "qwen34", "coder7")


def load_reports(directory):
    reports = [
        json.loads((directory / f"results_neuralese_mbpp_kv_sizes_{receiver}.json").read_text())
        for receiver in RECEIVERS
    ]
    expected_ids = [row["id"] for row in reports[0]["cases"]]
    if len(expected_ids) != 64 or len(set(expected_ids)) != 64:
        raise ValueError("Expected the fixed 64 distinct MBPP tasks")
    for report in reports:
        rows = report["cases"]
        if [row["id"] for row in rows] != expected_ids:
            raise ValueError(f"Task IDs or order differ for {report['model']}")
        for key, hits in report["summary"].items():
            if hits != sum(row["conditions"][key]["pass"] for row in rows):
                raise ValueError(f"Summary differs from saved rows for {report['model']} {key}")
    return reports


def label(report):
    return f"{report['model']} ({report['quantization_bits']}-bit)"


def accuracy(report, key):
    hits = report["summary"][key]
    baseline = report["summary"]["exact"]
    ratio = f"{hits / baseline:.0%}" if baseline else "—"
    return f"{hits}/64 ({ratio})"


def format_tables(reports):
    lines = [
        "### Native caches",
        "",
        "| Recipient | Exact baseline | 32 slots | 64 slots | 128 slots |",
        "|---|---:|---:|---:|---:|",
    ]
    for report in reports:
        cells = [label(report), f"{report['summary']['exact']}/64"]
        cells.extend(accuracy(report, f"self{k}") for k in SLOTS)
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend([
        "",
        "### Mapped 0.5B donor caches",
        "",
        "| Recipient | 32 slots | 64 slots | 128 slots |",
        "|---|---:|---:|---:|",
    ])
    for report in reports:
        cells = [label(report)] + [accuracy(report, f"cross{k}") for k in SLOTS]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend([
        "",
        "### KV payload per example",
        "",
        "| Recipient | Median prefix tokens | Exact native, median | 32 slots | 64 slots | 128 slots |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for report in reports:
        median_tokens = report["native_prompt_tokens_median"]
        sizes = (median_tokens, *SLOTS)
        cells = [label(report), f"{median_tokens:g}"]
        cells.extend(f"{k * report['receiver_slot_bytes'] / 2**20:.2f} MiB" for k in sizes)
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend([
        "",
        "### Native caches capped at 128 slots",
        "",
        "| Recipient | Prefixes above 128 | Exact on longer prefixes | Pooled on longer prefixes | Capped across all | Native KV bytes used |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for report in reports:
        rows = report["cases"]
        longer = [row for row in rows if row["prompt_tokens"] > 128]
        long_exact = sum(row["conditions"]["exact"]["pass"] for row in longer)
        long_pooled = sum(row["conditions"]["self128"]["pass"] for row in longer)
        exact = report["summary"]["exact"]
        capped = exact - long_exact + long_pooled
        capped_slots = sum(min(row["prompt_tokens"], 128) for row in rows)
        exact_slots = sum(row["prompt_tokens"] for row in rows)
        cells = [label(report), f"{len(longer)}/64", f"{long_exact}/{len(longer)}",
                 f"{long_pooled}/{len(longer)}", f"{capped}/64 ({capped / exact:.0%})",
                 f"{capped_slots / exact_slots:.0%}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "outputs")
    args = parser.parse_args()
    print(format_tables(load_reports(args.results_dir)))


if __name__ == "__main__":
    main()
