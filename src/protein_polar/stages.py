"""Stage descriptions and output paths shared by the CLI and dry runs."""

from typing import NamedTuple


class Stage(NamedTuple):
    """Describe a stage without importing its implementation."""

    summary: str
    dependency: str
    output: str


STAGES = {
    "run": Stage(
        "Run the pilot through collection",
        "structure or prepared inputs",
        "data/manifest.jsonl",
    ),
    "source": Stage("Cache and select a structure", "structure", "source/selected.cif"),
    "repair": Stage("Repair the selected structure", "source", "system/protein.cif"),
    "prepare": Stage("Prepare or verify the system", "inputs", "system/state.json"),
    "sample": Stage("Generate or import replicas", "prepare", "trajectories/"),
    "fragment": Stage("Extract fragment families", "sample", "fragments/index.jsonl"),
    "select": Stage(
        "Select the pilot families", "fragment", "selection/round_00.jsonl"
    ),
    "scan": Stage("Stage geodesic paths for review", "fragment", "scans/"),
    "collect-scan": Stage("Collect a named scan", "scan", "scans/"),
    "label": Stage("Stage or execute reference jobs", "select", "qm/"),
    "check-forces": Stage(
        "Compare reference forces with energy differences", "collect", "force-check/"
    ),
    "replace": Stage(
        "Replace a family with exhausted jobs",
        "label",
        "selection/replacements.jsonl",
    ),
    "collect": Stage(
        "Verify and partition reference results", "label", "data/manifest.jsonl"
    ),
    "benchmark": Stage("Score predictions or stage inference", "collect", "runs/"),
    "fit": Stage("Stage training jobs", "benchmark", "runs/"),
    "export": Stage("Stage a model export", "fit", "models/"),
    "dynamics": Stage("Run short trials of an exported model", "export", "dynamics/"),
    "observe": Stage(
        "Summarize the observables of one ensemble",
        "sample or dynamics",
        "observables/",
    ),
    "explore": Stage("Rescore or acquire training families", "export", "rounds/"),
    "validate": Stage(
        "Write the development report", "benchmark", "reports/decision.md"
    ),
    "evaluate": Stage(
        "Freeze and run the final evaluation once",
        "a completed evaluation plan",
        "evaluation/report.md",
    ),
    "bundle": Stage(
        "Archive one verified model with its evidence",
        "benchmark and export",
        "release/",
    ),
    "demo": Stage(
        "Run the synthetic CPU example", "bundled fixtures", "reports/decision.md"
    ),
}

JOB_STAGES = {
    "run",
    "label",
    "sample",
    "benchmark",
    "fit",
    "export",
    "dynamics",
    "explore",
    "evaluate",
}

# Discovery's site names distinguish interactions that share a pilot quota.
SCAN_KINDS = {
    "backbone": "backbone",
    "chi1": "sidechain",
    "hbond": "hbond",
    "salt": "salt",
    "water": "water",
    "ion": "ion",
    "close": "close",
}
