"""Train segmentation from a prepared dataset: python train.py --config config.json."""

import argparse
from datetime import datetime
import json
import shutil

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.loggers import TensorBoardLogger

from src.utils.callbacks import build_callbacks
from src.utils.config import fold_dir, load_config
from src.data_pipeline.data_module import SegmentationDataModule
from src.evaluation.diagnostics import generate_validation_diagnostics
from src.model.model_wrapper import SegmentationModelWrapper
from src.utils.utils import seed_everything


def save_json(path, data):
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to the JSON configuration file.")
    return parser.parse_args()

def train_fold(config, run_dir, data_module, fold):
    """Train and evaluate one fold; return its best monitored score."""
    seed_everything(config["training"]["seed"])

    output_dir = fold_dir(run_dir, config, fold)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_module.set_fold(fold)
    save_json(output_dir / "dataset_info.json", data_module.dataset_info)
    for index, (task_name, split) in enumerate(data_module.splits, start=1):
        save_json(output_dir / f"{task_name}_{index}_split.json", split)

    logger = TensorBoardLogger(
        save_dir=output_dir,
        name="tensorboard",
        version="",
    )
    model_wrapper = SegmentationModelWrapper(
        config=config,
        class_weights=data_module.class_weights,
        num_classes=data_module.num_classes,
        class_name_mappings=data_module.class_name_mappings,
    )
    model_wrapper.model.load_pretrained_weights(config["paths"]["input_checkpoint"])
    trainer = pl.Trainer(
        max_epochs=config["training"]["epochs"],
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=logger,
        callbacks=build_callbacks(config, output_dir / "checkpoints"),
        deterministic="warn",
        log_every_n_steps=config["tensorboard"]["log_every_n_steps"],
        gradient_clip_val=1.0
    )
    trainer.fit(model_wrapper, datamodule=data_module)

    checkpoint_callback = trainer.checkpoint_callback
    best_checkpoint = torch.load(
        checkpoint_callback.best_model_path,
        map_location="cpu",
        weights_only=False,
    )
    model_wrapper.load_state_dict(best_checkpoint["state_dict"])
    del best_checkpoint
    generate_validation_diagnostics(model_wrapper, data_module.val_dataset, output_dir, "val")

    best_score = checkpoint_callback.best_model_score
    return {
        "fold": fold,
        "best_model_path": checkpoint_callback.best_model_path,
        config["callbacks"]["monitor"]: float(best_score) if best_score is not None else None,
    }


def main():
    args = parse_args()

    config = load_config(args.config)

    if not any(paths for tasks in config["datasets"].values() for paths in tasks.values()):
        raise ValueError("Configure at least one dataset")

    run_name = str(config["run_name"])
    run_dir = config["paths"]["output_root"] / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(config["_path"], run_dir / "config.json")

    seed_everything(config["training"]["seed"])
    data_module = SegmentationDataModule(config, config["datasets"])
    data_module.setup()

    n_folds = config["cross_validation"]["n_folds"]
    monitor = config["callbacks"]["monitor"]
    fold_results = []

    for fold in range(n_folds):
        print(f"===== Fold {fold + 1}/{n_folds} =====")
        fold_results.append(train_fold(config, run_dir, data_module, fold))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if n_folds > 1:
        scores = [r[monitor] for r in fold_results if r[monitor] is not None]
        summary = {
            "monitor": monitor,
            "n_splits": config["cross_validation"]["n_splits"],
            "n_folds": n_folds,
            "mean": float(np.mean(scores)) if scores else None,
            "std": float(np.std(scores)) if scores else None,
            "folds": fold_results,
        }
        save_json(run_dir / "cv_summary.json", summary)
        print(f"Cross-validation {monitor}: {summary['mean']:.4f} +/- {summary['std']:.4f}")


if __name__ == "__main__":
    main()
