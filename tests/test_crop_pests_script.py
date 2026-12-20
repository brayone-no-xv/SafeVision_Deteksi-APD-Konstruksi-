"""
Pengujian unit offline untuk skrip persiapan dataset AgroPest-12 (`scripts/train_crop_pests_yolov8s.py`).
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import yaml

from scripts.train_crop_pests_yolov8s import (
    normalize_class_names,
    prepare_yolo_dataset_config,
)


class TestCropPestsDatasetPreparation(unittest.TestCase):
    """Memastikan normalisasi `data.yaml` dan audit split YOLO bekerja lintas OS tanpa jaringan."""

    def test_normalize_class_names_list_and_dict(self) -> None:
        self.assertEqual(normalize_class_names(["Ants", "Bees"]), ["Ants", "Bees"])
        self.assertEqual(normalize_class_names({1: "Bees", 0: "Ants"}), ["Ants", "Bees"])

    def test_prepare_yolo_dataset_config_generates_absolute_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "crop-pests-dataset"
            for split in ("train", "valid", "test"):
                img_dir = root / split / "images"
                lbl_dir = root / split / "labels"
                img_dir.mkdir(parents=True, exist_ok=True)
                lbl_dir.mkdir(parents=True, exist_ok=True)
                (img_dir / f"{split}_01.jpg").write_bytes(b"fake-jpg")
                (lbl_dir / f"{split}_01.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

            source_yaml = root / "data.yaml"
            source_yaml.write_text(
                yaml.safe_dump(
                    {
                        "train": "../train/images",
                        "val": "../valid/images",
                        "test": "../test/images",
                        "nc": 2,
                        "names": ["Ants", "Bees"],
                    }
                ),
                encoding="utf-8",
            )

            output_yaml = Path(tmp) / "out" / "data_crop_pests.yaml"
            summary = prepare_yolo_dataset_config(root, output_yaml)

            self.assertTrue(output_yaml.is_file())
            self.assertEqual(summary["nc"], 2)
            self.assertEqual(summary["names"], ["Ants", "Bees"])
            self.assertEqual(summary["splits"]["train"]["images"], 1)
            self.assertEqual(summary["splits"]["train"]["labels"], 1)
            self.assertEqual(summary["splits"]["val"]["images"], 1)
            self.assertEqual(summary["splits"]["test"]["images"], 1)

            written = yaml.safe_load(output_yaml.read_text(encoding="utf-8"))
            self.assertEqual(Path(written["train"]).resolve(), (root / "train" / "images").resolve())
            self.assertEqual(Path(written["val"]).resolve(), (root / "valid" / "images").resolve())
            self.assertEqual(Path(written["test"]).resolve(), (root / "test" / "images").resolve())


if __name__ == "__main__":
    unittest.main()

