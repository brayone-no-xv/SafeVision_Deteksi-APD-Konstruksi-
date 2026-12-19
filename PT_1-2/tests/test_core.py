"""Pengujian unit untuk algoritma modul dan kontrol keamanan SceneSense.

Jalankan:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import io
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from core.charts import (
    build_comparison_chart,
    build_confusion_matrix_chart,
    build_dataset_distribution_chart,
    build_probability_chart,
)
from core.config import (
    BASE_DIR,
    DEFAULT_CLASS_NAMES,
    MAX_BATCH_FILES,
    MAX_FILE_SIZE_BYTES,
    MODULE_DATASET_COUNTS,
    MODULE_REFERENCE_INFO,
)
from core.inference import assess_prediction, get_status_copy
from core.integrity import (
    UnionFind,
    audit_image_batch,
    compute_dhash,
    compute_md5,
    hamming_distance_hex,
    is_degenerate_dhash,
)
from core.preprocessing import open_image, prepare_image_for_model
from core.security import (
    escape_html_text,
    resolve_safe_local_path,
    sanitize_csv_cell,
    sanitize_dataframe_for_csv,
    sanitize_filename,
    validate_batch_count,
    validate_model_info,
    validate_uploaded_bytes,
)


def _make_pattern_image(seed: int, size: tuple[int, int] = (160, 160)) -> Image.Image:
    """Membuat gambar gradien/pola deterministik untuk pengujian tanpa aset eksternal."""
    h, w = size[1], size[0]
    x = np.linspace(0, 255, w, dtype=np.float32)
    y = np.linspace(0, 255, h, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    r = np.clip((xx * (0.5 + 0.1 * (seed % 5)) + yy * 0.4) % 256, 0, 255)
    g = np.clip((np.sin(xx / (12.0 + seed)) * 120 + 128), 0, 255)
    b = np.clip((np.cos(yy / (15.0 + seed)) * 120 + 128), 0, 255)
    arr = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _encode_image(img: Image.Image, fmt: str = "PNG", **save_kwargs) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


class TestIntegrityAudit(unittest.TestCase):
    """Menguji algoritma Pertemuan 1: MD5, dHash 64-bit, konfirmasi 32x32, Union-Find."""

    def test_exact_and_near_duplicate_grouping(self) -> None:
        img_a = _make_pattern_image(seed=1, size=(180, 150))
        img_b = _make_pattern_image(seed=9, size=(180, 150))

        bytes_a1 = _encode_image(img_a, fmt="PNG")
        bytes_a2 = bytes_a1  # Duplikat persis (MD5 sama)
        bytes_a_jpg = _encode_image(img_a.resize((150, 150)), fmt="JPEG", quality=82)  # Near-duplicate
        bytes_b = _encode_image(img_b, fmt="PNG")

        items = [
            ("scene_a.png", bytes_a1, open_image(bytes_a1)),
            ("scene_a_copy.png", bytes_a2, open_image(bytes_a2)),
            ("scene_a_recompressed.jpg", bytes_a_jpg, open_image(bytes_a_jpg)),
            ("scene_b.png", bytes_b, open_image(bytes_b)),
        ]
        result = audit_image_batch(items)

        self.assertEqual(len(result["exact_pairs"]), 1)
        self.assertGreaterEqual(len(result["near_pairs"]), 1)
        # Ketiga varian scene_a berada di 1 grup Union-Find yang sama, terpisah dari scene_b
        group_by_file = {r["file"]: r["grup_id"] for r in result["records"]}
        self.assertEqual(group_by_file["scene_a.png"], group_by_file["scene_a_copy.png"])
        self.assertEqual(group_by_file["scene_a.png"], group_by_file["scene_a_recompressed.jpg"])
        self.assertNotEqual(group_by_file["scene_a.png"], group_by_file["scene_b.png"])

    def test_degenerate_blank_image_detected(self) -> None:
        blank = Image.new("RGB", (150, 150), color=(128, 128, 128))
        dhash = compute_dhash(blank)
        self.assertEqual(len(dhash), 16)
        self.assertTrue(is_degenerate_dhash(dhash))
        self.assertEqual(hamming_distance_hex("0" * 16, "f" * 16), 64)

    def test_md5_and_union_find(self) -> None:
        self.assertEqual(compute_md5(b"abc"), compute_md5(b"abc"))
        self.assertNotEqual(compute_md5(b"abc"), compute_md5(b"abd"))
        uf = UnionFind(4)
        uf.union(0, 1)
        uf.union(1, 2)
        self.assertEqual(uf.find(0), uf.find(2))
        self.assertNotEqual(uf.find(0), uf.find(3))


class TestPreprocessing(unittest.TestCase):
    """Menguji prapemrosesan Pertemuan 2 & 4 (`open_image` dan `prepare_image_for_model`)."""

    def test_prepare_output_shape_dtype_and_range(self) -> None:
        img = _make_pattern_image(seed=3, size=(220, 130))
        data = _encode_image(img, fmt="JPEG", quality=90)
        arr = prepare_image_for_model(data, img_size=(150, 150), use_tensorflow=True)

        self.assertEqual(arr.shape, (150, 150, 3))
        self.assertEqual(arr.dtype, np.float32)
        # Nilai tetap di rentang [0, 255] karena normalisasi berada di dalam model
        self.assertGreaterEqual(float(arr.min()), 0.0)
        self.assertLessEqual(float(arr.max()), 255.0)
        self.assertGreater(float(arr.max()), 1.0)

    def test_corrupt_bytes_raise_error(self) -> None:
        with self.assertRaises(Exception):
            open_image(b"not-a-valid-image-payload")


class TestInferenceAssessment(unittest.TestCase):
    """Menguji algoritma `assess_prediction` sesuai Pertemuan 4 modul."""

    def test_meyakinkan_status(self) -> None:
        prob = np.array([0.85, 0.05, 0.04, 0.03, 0.02, 0.01], dtype=np.float32)
        res = assess_prediction(prob, min_conf=0.60, min_margin=0.15)
        self.assertEqual(res["status"], "meyakinkan")
        self.assertEqual(res["top1_idx"], 0)
        self.assertEqual(res["top2_idx"], 1)
        self.assertAlmostEqual(res["margin"], 0.80, places=5)
        title, _ = get_status_copy(res["status"])
        self.assertIn("meyakinkan", title.lower())

    def test_campuran_status(self) -> None:
        prob = np.array([0.52, 0.43, 0.02, 0.01, 0.01, 0.01], dtype=np.float32)
        res = assess_prediction(prob, min_conf=0.50, min_margin=0.15)
        self.assertEqual(res["status"], "campuran")
        self.assertAlmostEqual(res["margin"], 0.09, places=5)

    def test_perlu_dicek_status(self) -> None:
        prob = np.array([0.35, 0.25, 0.15, 0.10, 0.10, 0.05], dtype=np.float32)
        res = assess_prediction(prob, min_conf=0.60, min_margin=0.15)
        self.assertEqual(res["status"], "perlu_dicek")

    def test_invalid_probability_rejected(self) -> None:
        with self.assertRaises(ValueError):
            assess_prediction(np.array([np.nan, 0.5, 0.5]))
        with self.assertRaises(ValueError):
            assess_prediction(np.array([1.0]))


class TestSecurityControls(unittest.TestCase):
    """Menguji validasi input, sanitasi CSV/HTML, path confinement, dan skema JSON."""

    def test_path_traversal_blocked(self) -> None:
        with self.assertRaises(ValueError):
            resolve_safe_local_path(BASE_DIR, "../rahasia.keras")
        with self.assertRaises(ValueError):
            resolve_safe_local_path(BASE_DIR, "subdir/best_model.keras")
        valid_path = resolve_safe_local_path(BASE_DIR, "model_info.json")
        self.assertEqual(valid_path.parent, BASE_DIR.resolve())

    def test_spoofed_and_oversized_upload_rejected(self) -> None:
        ok_empty, _ = validate_uploaded_bytes(b"", "kosong.jpg")
        self.assertFalse(ok_empty)

        ok_spoof, msg_spoof = validate_uploaded_bytes(b"<html><script>alert(1)</script></html>", "fake.jpg")
        self.assertFalse(ok_spoof)
        self.assertIn("rusak", msg_spoof.lower())

        ok_huge, msg_huge = validate_uploaded_bytes(b"x" * (MAX_FILE_SIZE_BYTES + 1), "huge.jpg")
        self.assertFalse(ok_huge)
        self.assertIn("melebihi batas", msg_huge.lower())

        ok_batch, _ = validate_batch_count(MAX_BATCH_FILES + 1)
        self.assertFalse(ok_batch)

    def test_filename_html_and_csv_injection_sanitization(self) -> None:
        dirty_name = "../../<img src=x onerror=alert(1)>.jpg"
        clean = sanitize_filename(dirty_name)
        self.assertNotIn("/", clean)
        self.assertNotIn("\\", clean)
        escaped = escape_html_text(clean)
        self.assertNotIn("<img", escaped)

        self.assertEqual(sanitize_csv_cell("=SUM(A1:A2)"), "'=SUM(A1:A2)")
        self.assertEqual(sanitize_csv_cell("+cmd|' /C calc'!A0"), "'+cmd|' /C calc'!A0")
        self.assertEqual(sanitize_csv_cell("gunung.jpg"), "gunung.jpg")

        df = pd.DataFrame({"file": ["=1+1.jpg", "normal.jpg"], "skor": [0.9, 0.8]})
        safe_df = sanitize_dataframe_for_csv(df)
        self.assertEqual(safe_df["file"].iloc[0], "'=1+1.jpg")
        self.assertEqual(safe_df["file"].iloc[1], "normal.jpg")

    def test_model_info_schema_validation(self) -> None:
        valid = validate_model_info(
            {
                "model_name": "MobileNetV2 (TL + FT)",
                "class_names": DEFAULT_CLASS_NAMES,
                "img_size": [150, 150],
                "test_accuracy": 0.9163,
                "macro_f1": 0.9182,
            }
        )
        self.assertEqual(valid["img_size"], [150, 150])

        with self.assertRaises(ValueError):
            validate_model_info({"model_name": "", "class_names": DEFAULT_CLASS_NAMES, "img_size": [150, 150]})
        with self.assertRaises(ValueError):
            validate_model_info({"model_name": "X", "class_names": ["only_one"], "img_size": [150, 150]})
        with self.assertRaises(ValueError):
            validate_model_info({"model_name": "X", "class_names": DEFAULT_CLASS_NAMES, "img_size": [150, 99999]})


class TestCharts(unittest.TestCase):
    """Memastikan seluruh fungsi visualisasi Plotly berjalan tanpa galat."""

    def test_all_charts_construct(self) -> None:
        prob = np.array([0.70, 0.10, 0.08, 0.05, 0.04, 0.03], dtype=np.float32)
        fig_prob = build_probability_chart(prob, DEFAULT_CLASS_NAMES, top_k=3)
        self.assertEqual(len(fig_prob.data), 1)

        comp_df = pd.DataFrame(MODULE_REFERENCE_INFO["comparison"])
        fig_comp = build_comparison_chart(comp_df)
        self.assertEqual(len(fig_comp.data), 3)

        fig_cm = build_confusion_matrix_chart(
            MODULE_REFERENCE_INFO["confusion_matrix"], DEFAULT_CLASS_NAMES
        )
        self.assertEqual(len(fig_cm.data), 1)

        fig_dist = build_dataset_distribution_chart(
            MODULE_DATASET_COUNTS, DEFAULT_CLASS_NAMES
        )
        self.assertEqual(len(fig_dist.data), 2)


if __name__ == "__main__":
    unittest.main()

