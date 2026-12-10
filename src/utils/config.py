"""Configuration loading."""

import json
from pathlib import Path

PROJECT_ROOT = Path.cwd()


def load_config(path):
    p = Path(path).expanduser().resolve()
    with p.open(encoding="utf-8") as f:
        config = json.load(f)

    missing = {"datasets", "paths", "data", "model", "training", "loss", "cross_validation"} - set(config)
    if missing:
        raise ValueError(f"Missing config sections: {sorted(missing)}")

    config["_path"] = p
    config["paths"] = {
        name: (PROJECT_ROOT / value).resolve()
        for name, value in config["paths"].items()
    }

    dataset_sections = ("split", "train", "val")
    datasets = config["datasets"]

    if set(datasets) != set(dataset_sections):
        raise ValueError(
            f"Config 'datasets' section must contain exactly these keys: {dataset_sections}"
        )

    resolved_datasets = {}
    seen_paths = {}

    for section in dataset_sections:
        dataset_paths = datasets[section]
        if not isinstance(dataset_paths, list):
            raise ValueError(
                f"Config 'datasets.{section}' must be a list of dataset paths "
                "(tasks come from the <task>_mask_path columns of each manifest)"
            )

        resolved_datasets[section] = []
        for dataset_path in dataset_paths:
            resolved_dataset_path = (PROJECT_ROOT / dataset_path).resolve()

            if resolved_dataset_path in seen_paths:
                raise ValueError(
                    f"Dataset path '{resolved_dataset_path}' is used in both "
                    f"'{seen_paths[resolved_dataset_path]}' and '{section}'"
                )

            seen_paths[resolved_dataset_path] = section
            resolved_datasets[section].append(resolved_dataset_path)

    config["datasets"] = resolved_datasets

    _validate_cross_validation(config)

    return config


def _validate_cross_validation(config):
    """n_splits: GroupKFold parts (val = 1/n_splits of patients); n_folds: how many of them to train."""
    cv = config["cross_validation"]

    def is_int(value):
        return isinstance(value, int) and not isinstance(value, bool)

    n_splits = cv.get("n_splits")
    n_folds = cv.get("n_folds")
    if not is_int(n_splits) or n_splits < 2:
        raise ValueError("cross_validation.n_splits must be an integer >= 2")
    if not is_int(n_folds) or not 1 <= n_folds <= n_splits:
        raise ValueError("cross_validation.n_folds must be an integer in [1, n_splits]")

    if n_folds > 1 and not config["datasets"]["split"]:
        raise ValueError("cross_validation.n_folds > 1 requires at least one dataset in 'datasets.split'")


def fold_dir(run_dir, config, fold):
    """Output directory of a fold: the run itself for a single split, run/fold_<k> otherwise."""
    if config["cross_validation"]["n_folds"] == 1:
        return run_dir
    return run_dir / f"fold_{fold}"
