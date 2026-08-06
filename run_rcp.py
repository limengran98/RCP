#!/usr/bin/env python3
"""Run RCP across the benchmark datasets and missingness environments."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATASETS = (
    "cora", "citeseer", "pubmed", "wikics", "amazon-computers",
    "amazon-photo", "amazon-ratings", "chameleon", "squirrel", "flickr",
    "ogbn-arxiv",
)
ENVIRONMENTS = {
    "40_10_50_random": ("0.4,0.1,0.5", "random"),
    "40_10_50_degree": ("0.4,0.1,0.5", "degree-biased"),
    "40_10_50_feature_norm": ("0.4,0.1,0.5", "feature-norm-biased"),
    "40_10_50_class": ("0.4,0.1,0.5", "class-biased"),
    "10_10_80_random": ("0.1,0.1,0.8", "random"),
    "10_10_80_degree": ("0.1,0.1,0.8", "degree-biased"),
    "10_10_80_feature_norm": ("0.1,0.1,0.8", "feature-norm-biased"),
    "10_10_80_class": ("0.1,0.1,0.8", "class-biased"),
}


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="RCP reproduction workflow")
    parser.add_argument("--data-root", required=True, help="Directory used by PyG/OGB dataset loaders")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--environments", default=",".join(ENVIRONMENTS))
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--gpu", type=int, default=-1)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--classifiers", default="mlp")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    configs = json.loads((ROOT / "configs" / "datasets.json").read_text(encoding="utf-8"))
    datasets = parse_csv(args.datasets)
    environments = parse_csv(args.environments)
    unknown_datasets = sorted(set(datasets).difference(DATASETS))
    unknown_envs = sorted(set(environments).difference(ENVIRONMENTS))
    if unknown_datasets:
        raise ValueError(f"Unknown datasets: {unknown_datasets}")
    if unknown_envs:
        raise ValueError(f"Unknown environments: {unknown_envs}")

    for environment in environments:
        ratios, mechanism = ENVIRONMENTS[environment]
        for dataset in datasets:
            config = configs[dataset]
            run_name = f"{dataset}_{environment}_seed{args.seed}"
            command = [
                sys.executable, str(ROOT / "main.py"),
                "--datasets", config["loader"], "--methods", "rcp_select_dv",
                "--data-root", args.data_root, "--output-root", args.output_root,
                "--run-name", run_name, "--seed", str(args.seed), "--gpu", str(args.gpu),
                "--split-ratios", ratios, "--missing-mechanism", mechanism,
                "--protocol-id", f"rcp-public-{environment}", "--classifiers", args.classifiers,
                "--folds", str(args.folds), "--lsa-dim", str(config["lsa_dim"]),
                "--hop-steps", str(config["hop_steps"]), "--dv-epochs", str(config["dv_epochs"]),
                "--skip-clustering",
            ]
            if args.quick:
                command.append("--quick")
            print("$ " + " ".join(command), flush=True)
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
