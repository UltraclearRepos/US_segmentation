"""Prepare images, binarize masks and create a manifest for segmentation.

Source layout:
    images/              ultrasound images
    masks_<task>/        one or more mask folders, e.g. masks_thyroid/, masks_nodule/
    ...                  any other files (e.g. patients.csv) are copied as-is

Every mask folder must contain exactly one mask per image. Output manifest columns:
    sample_id, image_path, <task>_mask_path...
"""

import argparse
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from PIL import Image


EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MASK_DIR_PREFIX = "masks_"
MASK_COLUMN_SUFFIX = "_mask_path"


def supported_files(directory):
    return sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in EXTENSIONS
        ),
        key=lambda path: (
            (0, int(path.stem), path.suffix.lower())
            if path.stem.isdigit()
            else (1, path.stem.casefold(), path.suffix.lower())
        ),
    )


def find_mask_dirs(source_dir):
    """Map task name -> mask folder for every masks_<task>/ folder."""
    if (source_dir / "masks").exists():
        raise ValueError(
            f"{source_dir / 'masks'}: rename it to masks_<task> (e.g. masks_thyroid, masks_nodule)"
        )
    mask_dirs = {
        path.name[len(MASK_DIR_PREFIX):]: path
        for path in sorted(source_dir.iterdir())
        if path.is_dir() and path.name.startswith(MASK_DIR_PREFIX)
    }
    if not mask_dirs or "" in mask_dirs:
        raise ValueError(f"Expected one or more masks_<task> folders in {source_dir}")
    return mask_dirs


def build_samples(source_dir, mask_dirs):
    """One row per image with the matching mask path per task."""
    images = supported_files(source_dir / "images")
    if not images:
        raise ValueError(f"No supported files in {source_dir / 'images'}")

    stems = [path.stem for path in images]
    duplicates = sorted({stem for stem in stems if stems.count(stem) > 1})
    if duplicates:
        raise ValueError(f"Duplicate image names without extension: {duplicates}")

    samples = pd.DataFrame({"sample_id": stems, "image_source": images})
    for task_name, mask_dir in mask_dirs.items():
        masks_by_stem = {}
        for mask_path in supported_files(mask_dir):
            if mask_path.stem in masks_by_stem:
                raise ValueError(f"Multiple masks for {mask_path.stem} in {mask_dir}")
            masks_by_stem[mask_path.stem] = mask_path

        orphan_masks = sorted(set(masks_by_stem) - set(stems))
        missing_masks = sorted(set(stems) - set(masks_by_stem))
        if orphan_masks:
            raise ValueError(f"Masks without images in {mask_dir}: {orphan_masks}")
        if missing_masks:
            raise ValueError(f"Images without a mask in {mask_dir}: {missing_masks}")
        samples[task_name] = [masks_by_stem[stem] for stem in stems]
    return samples


def binarize_mask(path):
    with Image.open(path) as image:
        mask = np.asarray(image.convert("L"), dtype=np.uint8)
    return (mask >= 128).astype(np.uint8)


def prepare_dataset(source_dir, output_dir):
    source_dir = source_dir.resolve()
    output_dir = output_dir.resolve()

    if source_dir == output_dir:
        raise ValueError("Source and output directories must be different")
    if source_dir in output_dir.parents:
        raise ValueError("Output directory must not be inside the source directory")
    if not (source_dir / "images").is_dir():
        raise FileNotFoundError(f"Missing source images folder: {source_dir / 'images'}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")

    mask_dirs = find_mask_dirs(source_dir)
    samples = build_samples(source_dir, mask_dirs)

    output_dir.mkdir(parents=True, exist_ok=True)
    for source_entry in source_dir.iterdir():
        if source_entry.name in {mask_dir.name for mask_dir in mask_dirs.values()}:
            continue
        if source_entry.name == "classes.csv":
            continue  # classes are implied: 0 = background, 1 = task

        output_entry = output_dir / source_entry.name
        if source_entry.is_dir():
            shutil.copytree(source_entry, output_entry)
        else:
            shutil.copy2(source_entry, output_entry)

    manifest = pd.DataFrame({
        "sample_id": samples["sample_id"],
        "image_path": [
            (Path("images") / path.name).as_posix() for path in samples["image_source"]
        ],
    })
    for task_name, mask_dir in mask_dirs.items():
        (output_dir / mask_dir.name).mkdir()
        mask_paths = []
        for sample_id, mask_source in zip(samples["sample_id"], samples[task_name]):
            mask_target = Path(mask_dir.name) / f"{sample_id}.png"
            Image.fromarray(binarize_mask(mask_source), mode="L").save(output_dir / mask_target)
            mask_paths.append(mask_target.as_posix())
        manifest[f"{task_name}{MASK_COLUMN_SUFFIX}"] = mask_paths

    manifest.to_csv(output_dir / "manifest.csv", index=False)
    print(f"Prepared {len(manifest)} samples with tasks {list(mask_dirs)} in: {output_dir}")
    return output_dir


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()

def main():
    args = parse_args()
    prepare_dataset(args.source_dir, args.output_dir)


if __name__ == "__main__":
    main()
