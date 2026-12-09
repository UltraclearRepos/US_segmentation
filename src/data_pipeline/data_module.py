"""LightningDataModule with patient-level (cross-validation) splitting."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from sklearn.model_selection import GroupKFold
from torch.utils.data import ConcatDataset, DataLoader

from src.data_pipeline.dataset import SegmentationDataset
from src.utils.utils import make_generator, worker_init_fn


def segmentation_collate(batch):
    """Stack model-sized tensors and keep native-sized masks as a list."""
    images, resized_masks, original_masks, task_names = zip(*batch)
    return (
        torch.stack(images),
        torch.stack(resized_masks),
        list(original_masks),
        task_names,
    )


class SegmentationDataModule(pl.LightningDataModule):
    def __init__(self, config, dataset_dirs):
        super().__init__()
        self.config = config
        self.cv_config = config["cross_validation"]
        self.n_folds = self.cv_config["n_folds"]
        self.fold = 0
        self.sources = None
        self.dataset_dirs = {
            section: {
                task_name: [Path(path) for path in paths]
                for task_name, paths in tasks.items()
            }
            for section, tasks in dataset_dirs.items()
        }
        self.dataset_config = config["data"]
        self.training_config = config["training"]
        self._create_class_name_mappings()

        class_counts = {len(mapping) for mapping in self.class_name_mappings.values()}
        if class_counts != {2}:
            raise ValueError("Each task must have exactly two classes")
        self.num_classes = 2

        print(f'Class name mappings: {self.class_name_mappings}')



    def _create_class_name_mappings(self):
        self.class_name_mappings = {}
        for section, task_name, dataset_dir in self._iter_dataset_dirs():
            mapping = self._load_classes(dataset_dir / "classes.csv")

            if task_name in self.class_name_mappings:
                if mapping != self.class_name_mappings[task_name]:
                    raise ValueError(
                        f"Class name mapping for task '{task_name}' is inconsistent across datasets"
                    )
            else:
                self.class_name_mappings[task_name] = mapping

    def _iter_dataset_dirs(self):
        for section, tasks in self.dataset_dirs.items():
            for task_name, dataset_dirs in tasks.items():
                for dataset_dir in dataset_dirs:
                    yield section, task_name, dataset_dir

    def _load_classes(self, classes_path):
        with classes_path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))

        required = {"class_id", "class_name"}
        if not rows or not required.issubset(rows[0]):
            raise ValueError(f"{classes_path} must contain: {sorted(required)}")

        classes = sorted(rows, key=lambda row: int(row["class_id"]))
        class_ids = [int(row["class_id"]) for row in classes]
        if class_ids != list(range(len(classes))):
            raise ValueError("class_id values must be consecutive and start at 0")
        if len(set(row["class_name"] for row in classes)) != len(classes):
            raise ValueError("class_name values must be unique")

        return {
            int(row["class_id"]): row["class_name"]
            for row in classes
        }

    def _load_patient_groups(self, manifest, dataset_dir):
        """Return the patient ID of every manifest row (same order as the manifest)."""
        patients_path = dataset_dir / "patients.csv"
        if not patients_path.exists():
            raise FileNotFoundError(f"Patient-level split requires {patients_path}")

        patients = pd.read_csv(patients_path, dtype=str)
        required = {"sample_id", "patient"}
        if not required.issubset(patients.columns):
            raise ValueError(f"{patients_path} must contain: {sorted(required)}")

        sample_to_patient = dict(zip(patients["sample_id"], patients["patient"]))
        groups = manifest["sample_id"].astype(str).map(sample_to_patient)
        if groups.isna().any():
            missing = manifest.loc[groups.isna(), "sample_id"].tolist()
            raise ValueError(f"{patients_path} has no patient for sample IDs: {missing}")
        return groups.to_numpy()

    def _make_folds(self, split_sources):
        """One patient-level split shared by all 'split' datasets.

        GroupKFold (no shuffle) assigns patients greedily so every fold gets a similar
        number of images. Splitting all datasets jointly keeps a patient in the same fold
        everywhere (e.g. thyroid and nodule datasets of the same patients).
        Returns the set of validation patients for each of the first n_folds folds.
        """
        if not split_sources:
            return []

        groups = np.concatenate([source["groups"] for source in split_sources])
        splitter = GroupKFold(n_splits=self.cv_config["n_splits"])
        folds = list(splitter.split(groups, groups=groups))[: self.n_folds]
        val_patients = [set(groups[val_idx].tolist()) for _, val_idx in folds]

        print(f"Validation patients per fold (n_splits={self.cv_config['n_splits']}):")
        for fold, patients in enumerate(val_patients):
            print(f"  fold {fold}: {sorted(patients)}")
            for source in split_sources:
                n_val = int(np.isin(source["groups"], list(patients)).sum())
                n_all = len(source["groups"])
                print(f"    {source['dataset_dir'].name}: {n_val}/{n_all} images ({n_val / n_all:.0%})")
        return val_patients

    def _per_sample_class_counts(self, dataset_dir, sample_ids, task_name):
        dataset = SegmentationDataset(
            dataset_dir,
            sample_ids.tolist(),
            self.dataset_config["image_size"],
            self.num_classes,
            task_name,
        )
        return np.stack([
            np.bincount(mask.ravel(), minlength=self.num_classes)
            for mask in dataset.iter_masks()
        ]).astype(np.int64)

    def _prepare_sources(self):
        """Read manifests, compute folds and per-sample class counts once for all folds."""
        self.sources = []
        for section, task_name, dataset_dir in self._iter_dataset_dirs():
            if section not in ("split", "train", "val"):
                raise ValueError(f"Unknown dataset section: {section}")

            manifest = pd.read_csv(dataset_dir / "manifest.csv")
            source = {
                "section": section,
                "task_name": task_name,
                "dataset_dir": dataset_dir,
                "sample_ids": manifest["sample_id"].to_numpy(),
            }
            if section == "split":
                source["groups"] = self._load_patient_groups(manifest, dataset_dir)
            if section in ("split", "train"):
                source["class_counts"] = self._per_sample_class_counts(
                    dataset_dir, source["sample_ids"], task_name
                )
            self.sources.append(source)

        self.val_patients_per_fold = self._make_folds(
            [source for source in self.sources if source["section"] == "split"]
        )

    def setup(self, stage=None):
        """Compute all folds once; datasets are built by set_fold()."""
        if self.sources is None:
            self._prepare_sources()

    def set_fold(self, fold):
        """Pick a precomputed fold: build its train/val datasets and class weights."""
        if self.sources is None:
            raise RuntimeError("Call setup() before set_fold()")
        if not 0 <= fold < self.n_folds:
            raise ValueError(f"Fold {fold} out of range for n_folds={self.n_folds}")
        self.fold = fold
        self.generator = make_generator(self.training_config["seed"] + 30)

        train_datasets = []
        val_datasets = []
        class_counts = {
            task_name: np.zeros(self.num_classes, dtype=np.int64)
            for task_name in self.class_name_mappings
        }
        self.class_weights = {}
        self.splits = []
        self.dataset_info = {
            task_name: {"classes": mapping, "sources": []}
            for task_name, mapping in self.class_name_mappings.items()
        }

        for source in self.sources:
            section = source["section"]
            task_name = source["task_name"]
            dataset_dir = source["dataset_dir"]
            sample_ids = source["sample_ids"]
            all_idx = np.arange(len(sample_ids))
            no_idx = np.array([], dtype=np.int64)
            split = None

            if section == "split":
                groups = source["groups"]
                is_val = np.isin(groups, list(self.val_patients_per_fold[fold]))
                train_idx, val_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)
                split = {
                    "dataset_dir": str(dataset_dir),
                    "fold": fold,
                    "n_splits": self.cv_config["n_splits"],
                    "train_patients": sorted(set(groups[train_idx].tolist())),
                    "val_patients": sorted(set(groups[val_idx].tolist())),
                    "train": sample_ids[train_idx].tolist(),
                    "val": sample_ids[val_idx].tolist(),
                }
                self.splits.append((task_name, split))
            elif section == "train":
                train_idx, val_idx = all_idx, no_idx
            else:
                train_idx, val_idx = no_idx, all_idx

            if len(train_idx):
                train_datasets.append(SegmentationDataset(
                    dataset_dir,
                    sample_ids[train_idx].tolist(),
                    self.dataset_config["image_size"],
                    self.num_classes,
                    task_name,
                    augmentation=self.dataset_config["augmentation"],
                ))
                class_counts[task_name] += source["class_counts"][train_idx].sum(axis=0)

            if len(val_idx):
                val_datasets.append(SegmentationDataset(
                    dataset_dir,
                    sample_ids[val_idx].tolist(),
                    self.dataset_config["image_size"],
                    self.num_classes,
                    task_name,
                ))

            self.dataset_info[task_name]["sources"].append({
                "dataset_dir": str(dataset_dir),
                "section": section,
                "fold": fold if split else None,
                "num_train_patients": len(split["train_patients"]) if split else None,
                "num_val_patients": len(split["val_patients"]) if split else None,
                "num_samples": len(sample_ids),
                "num_train": len(train_idx),
                "num_val": len(val_idx),
            })

        for task_name, counts in class_counts.items():
            frequencies = np.maximum(counts, 1) / max(counts.sum(), 1)
            weights = 1 / np.power(frequencies, self.config["loss"]["class_weight_power"])
            weights = torch.tensor(weights / weights.mean(), dtype=torch.float32)

            self.class_weights[task_name] = weights
            self.dataset_info[task_name]["class_counts"] = counts.tolist()
            self.dataset_info[task_name]["class_weights"] = weights.tolist()

        self.train_dataset = ConcatDataset(train_datasets)
        self.val_dataset = ConcatDataset(val_datasets)

    def _loader_kwargs(self):
        return {
            "batch_size": self.training_config["batch_size"],
            "num_workers": self.training_config["num_workers"],
            "pin_memory": self.training_config["pin_memory"],
            "persistent_workers": self.training_config["num_workers"] > 0,
            "worker_init_fn": worker_init_fn,
        }

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            shuffle=True,
            generator=self.generator,
            collate_fn=segmentation_collate,
            **self._loader_kwargs(),
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            shuffle=False,
            collate_fn=segmentation_collate,
            **self._loader_kwargs(),
        )
