import csv
import json
from pathlib import Path

from ..domain.gestures import LABELS


def save_reports(output: Path, settings: dict, results: dict) -> None:
    report = {"settings": settings, "labels": LABELS, "models": results}
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "view",
                "best_epoch",
                "threshold",
                "accuracy",
                "macro_f1",
                "false_commands",
                "no_command_examples",
            ]
        )
        for view, result in results.items():
            test = result["test"]
            writer.writerow(
                [
                    view,
                    result["best_epoch"],
                    result["threshold"],
                    test["accuracy"],
                    test["macro_f1"],
                    test["false_commands"],
                    test["no_command_examples"],
                ]
            )
    print(f"Saved results to {output}", flush=True)
