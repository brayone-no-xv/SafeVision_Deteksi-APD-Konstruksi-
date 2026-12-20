"""
Pengujian unit untuk memverifikasi algoritma modul (Pertemuan 1–4) dan keamanan input SafeVision.

Jalankan dengan:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import io
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image

from core.audit import (
    YoloBox,
    audit_yolo_annotation,
    compare_image_leakage,
    dhash_int,
    draw_yolo_ground_truth,
    md5_bytes,
)
from core.constants import BASE_DIR, DETECTION_COLUMNS, EXPECTED_CLASS_NAMES
from core.detector import (
    analyze_image,
    export_detections_to_csv_bytes,
    extract_class_mapping,
    image_to_png_bytes,
    verify_class_map_consistency,
)
from core.evaluation import (
    compute_recommended_conf_from_curve,
    compute_risk_recall_summary,
    compute_split_proportions,
    load_experiment_artifacts,
    round_slider_confidence,
    select_best_model_from_validation,
)
from core.security import (
    InputValidationError,
    is_safe_local_path,
    sanitize_csv_cell,
    sanitize_filename,
    validate_and_open_image,
    validate_label_text_bytes,
)


def _make_image_bytes(
    color: tuple[int, int, int] = (120, 140, 160),
    size: tuple[int, int] = (64, 64),
    fmt: str = "PNG",
) -> tuple[Image.Image, bytes]:
    """Membuat gambar sintetis untuk pengujian."""
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return img, buf.getvalue()


class TestAuditAlgorithms(unittest.TestCase):
    """Verifikasi algoritma Pertemuan 1 (Cell 8, Cell 12, Cell 14)."""

    def test_audit_empty_label_is_background_candidate(self) -> None:
        res = audit_yolo_annotation("   \n\n  ")
        self.assertTrue(res.is_empty_background)
        self.assertEqual(len(res.valid_boxes), 0)
        self.assertEqual(len(res.bad_rows), 0)

    def test_audit_valid_and_duplicate_boxes(self) -> None:
        label = (
            "0 0.5 0.5 0.4 0.4\n"
            "0 0.500000 0.500000 0.400000 0.400000\n"
            "2 0.25 0.25 0.2 0.2\n"
        )
        res = audit_yolo_annotation(label)
        self.assertFalse(res.is_empty_background)
        self.assertEqual(len(res.bad_rows), 0)
        self.assertEqual(len(res.valid_boxes), 3)
        self.assertEqual(len(res.duplicate_boxes), 1)
        self.assertEqual(res.class_counts[0], 2)
        self.assertEqual(res.class_counts[2], 1)

    def test_audit_detects_all_bad_row_categories(self) -> None:
        label = "\n".join(
            [
                "0 0.5 0.5 0.2",               # jumlah kolom bukan 5
                "0 abc 0.5 0.2 0.2",           # nilai bukan numerik
                "0 nan 0.5 0.2 0.2",           # NaN
                "1.5 0.5 0.5 0.2 0.2",         # class_id bukan integer
                "10 0.5 0.5 0.2 0.2",          # class_id di luar rentang
                "0 0.5 0.5 0.0 0.2",           # w <= 0 tidak valid
                "0 0.95 0.5 0.2 0.2",          # kotak keluar batas gambar (x2 = 1.05)
            ]
        )
        res = audit_yolo_annotation(label)
        self.assertEqual(len(res.valid_boxes), 0)
        self.assertEqual(len(res.bad_rows), 7)

    def test_draw_yolo_ground_truth_preserves_dimensions(self) -> None:
        img, _ = _make_image_bytes(size=(200, 100))
        vis = draw_yolo_ground_truth(img, [YoloBox(0, 0.5, 0.5, 0.4, 0.4)])
        self.assertEqual(vis.size, (200, 100))
        self.assertEqual(vis.mode, "RGB")

    def test_leakage_exact_and_distinct(self) -> None:
        img_a, bytes_a = _make_image_bytes(color=(100, 100, 100))
        exact = compare_image_leakage(bytes_a, img_a, bytes_a, img_a)
        self.assertTrue(exact.is_exact_duplicate)
        self.assertFalse(exact.is_near_duplicate_candidate)
        self.assertEqual(exact.hamming_distance, 0)
        self.assertEqual(exact.thumbnail_mad, 0.0)
        self.assertEqual(md5_bytes(bytes_a), exact.md5_a)
        self.assertIsInstance(dhash_int(img_a), int)

        # Buat gambar berbeda pola gradien
        arr_b = np.zeros((64, 64, 3), dtype=np.uint8)
        arr_b[:, :32] = 250
        arr_b[:, 32:] = 10
        img_b = Image.fromarray(arr_b, mode="RGB")
        buf_b = io.BytesIO()
        img_b.save(buf_b, format="PNG")
        distinct = compare_image_leakage(bytes_a, img_a, buf_b.getvalue(), img_b)
        self.assertFalse(distinct.is_exact_duplicate)
        self.assertFalse(distinct.is_near_duplicate_candidate)


class TestEvaluationArtifactsAndRules(unittest.TestCase):
    """Verifikasi kesesuaian artefak dan rumus evaluasi Pertemuan 1–3 terhadap modul."""

    def setUp(self) -> None:
        self.artifacts = load_experiment_artifacts()

    def test_split_proportions_match_module(self) -> None:
        prop = compute_split_proportions(self.artifacts["dataset_audit"]).set_index("split")
        self.assertAlmostEqual(prop.loc["train", "image_share_%"], 93.00, places=2)
        self.assertAlmostEqual(prop.loc["valid", "image_share_%"], 4.07, places=2)
        self.assertAlmostEqual(prop.loc["test", "image_share_%"], 2.93, places=2)
        self.assertAlmostEqual(prop.loc["train", "box_share_%"], 96.20, places=2)
        self.assertAlmostEqual(prop.loc["valid", "box_share_%"], 1.82, places=2)
        self.assertAlmostEqual(prop.loc["test", "box_share_%"], 1.98, places=2)

    def test_model_selection_locks_yolov8s(self) -> None:
        ranked, best_name = select_best_model_from_validation(self.artifacts["val_comparison"])
        self.assertEqual(best_name, "YOLOv8s")
        self.assertEqual(ranked.loc[0, "Model"], "YOLOv8s")
        self.assertEqual(ranked.loc[1, "Model"], "YOLOv8n")

    def test_risk_recall_matches_module_tables(self) -> None:
        val_rr, val_cnt = compute_risk_recall_summary(self.artifacts["val_per_class"])
        test_rr, test_cnt = compute_risk_recall_summary(self.artifacts["test_per_class"])
        self.assertEqual(val_cnt, 3)
        self.assertEqual(test_cnt, 3)
        self.assertAlmostEqual(val_rr, 0.6380, places=4)
        self.assertAlmostEqual(test_rr, 0.6909, places=4)

    def test_recommended_confidence_and_slider_rounding(self) -> None:
        info = self.artifacts["model_info"]
        self.assertEqual(round_slider_confidence(info["recommended_conf"]), 0.45)

        f1_curve = np.array([[0.2, 0.8, 0.5], [0.3, 0.9, 0.4]])
        conf_grid = np.array([0.1, 0.46, 0.8])
        rec = compute_recommended_conf_from_curve(f1_curve, conf_grid)
        self.assertAlmostEqual(rec, 0.46, places=4)


class TestDetectorAndSecurity(unittest.TestCase):
    """Verifikasi pipeline detektor Pertemuan 4 serta mekanisme keamanan input."""

    def test_class_mapping_and_consistency(self) -> None:
        raw_dict = {i: name for i, name in enumerate(EXPECTED_CLASS_NAMES)}
        id_map, names, name_map = extract_class_mapping(raw_dict)
        self.assertEqual(names, EXPECTED_CLASS_NAMES)
        self.assertEqual(id_map[0], "Hardhat")
        self.assertEqual(name_map["NO-Hardhat"], 2)
        self.assertTrue(verify_class_map_consistency(names, EXPECTED_CLASS_NAMES))
        self.assertFalse(verify_class_map_consistency(list(reversed(names)), EXPECTED_CLASS_NAMES))

    def test_analyze_image_with_mock_model(self) -> None:
        class _FakeTensor:
            def __init__(self, arr: np.ndarray) -> None:
                self._arr = arr

            def cpu(self) -> "_FakeTensor":
                return self

            def numpy(self) -> np.ndarray:
                return self._arr

        class _FakeBoxes:
            def __init__(self) -> None:
                self.xyxy = _FakeTensor(np.array([[10.2, 20.6, 50.1, 60.4]]))
                self.conf = _FakeTensor(np.array([0.87]))
                self.cls = _FakeTensor(np.array([2.0]))

            def __len__(self) -> int:
                return 1

        class _FakeResult:
            def __init__(self) -> None:
                self.boxes = _FakeBoxes()

            def plot(self) -> np.ndarray:
                # Kembalikan BGR biru murni (B=255, G=0, R=0) -> setelah konversi RGB jadi (0, 0, 255)
                bgr = np.zeros((64, 64, 3), dtype=np.uint8)
                bgr[:, :, 0] = 255
                return bgr

        fake_model = SimpleNamespace(predict=lambda **kwargs: [_FakeResult()])
        img, _ = _make_image_bytes()
        annotated, df = analyze_image(
            model=fake_model,
            image=img,
            conf=0.45,
            iou=0.50,
            selected_ids=[0, 2],
        )
        self.assertEqual(list(df.columns), DETECTION_COLUMNS)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.loc[0, "kelas"], "NO-Hardhat")
        self.assertEqual(df.loc[0, "label"], "Tanpa Helm")
        self.assertEqual(annotated.getpixel((0, 0)), (0, 0, 255))
        self.assertTrue(len(image_to_png_bytes(annotated)) > 0)

    def test_security_validations(self) -> None:
        # Path traversal containment (lintas OS: Windows & Linux)
        self.assertTrue(is_safe_local_path(BASE_DIR / "model_info.json"))
        self.assertFalse(is_safe_local_path(BASE_DIR.parent / "outside_project_file.txt"))
        self.assertFalse(is_safe_local_path(BASE_DIR / ".." / "outside_project_file.txt"))

        # Filename sanitization
        self.assertEqual(sanitize_filename("../../evil<script>.jpg"), "evil_script_.jpg")

        # CSV Formula Injection mitigation
        self.assertEqual(sanitize_csv_cell("=CMD|' /C calc'!A0"), "'=CMD|' /C calc'!A0")
        self.assertEqual(sanitize_csv_cell("normal_file.jpg"), "normal_file.jpg")
        df = pd.DataFrame([{"file": "=SUM(A1:A2)", "label": "Orang"}])
        csv_text = export_detections_to_csv_bytes(df).decode("utf-8")
        self.assertIn("'=SUM(A1:A2)", csv_text)

        # Reject disguised non-image file
        with self.assertRaises(InputValidationError):
            validate_and_open_image(b"<html>not an image</html>", filename="fake.jpg")

        # Reject disallowed extension
        _, valid_png = _make_image_bytes()
        with self.assertRaises(InputValidationError):
            validate_and_open_image(valid_png, filename="payload.exe")

        # Valid image passes
        opened = validate_and_open_image(valid_png, filename="site.png")
        self.assertEqual(opened.mode, "RGB")

        # Label validation rejects non-txt and non-utf8
        with self.assertRaises(InputValidationError):
            validate_label_text_bytes(b"0 0.5 0.5 0.2 0.2", filename="bad.csv")
        with self.assertRaises(InputValidationError):
            validate_label_text_bytes(b"\xff\xfe\x00", filename="bad.txt")


if __name__ == "__main__":
    unittest.main()
