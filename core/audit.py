"""
Algoritma audit anotasi YOLO, visualisasi ground truth, dan deteksi data leakage.

Seluruh fungsi pada modul ini mengimplementasikan kode Pertemuan 1 pada modul praktikum:
- Audit format baris anotasi YOLO (Cell 8)
- Konversi koordinat ternormalisasi YOLO ke piksel & visualisasi ground truth (Cell 14)
- Deteksi exact duplicate (MD5) dan near-duplicate (dHash + thumbnail MAD) lintas split (Cell 12)
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from core.constants import (
    EXPECTED_CLASS_NAMES,
    NEAR_DUP_DHASH_SIZE,
    NEAR_DUP_MAX_HAMMING,
    NEAR_DUP_MAX_MAD,
    NEAR_DUP_THUMB_SIZE,
    NUM_CLASSES,
)


@dataclass(frozen=True)
class YoloBox:
    """Representasi satu bounding box format YOLO ternormalisasi (skala 0–1)."""

    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float


@dataclass
class AnnotationAuditResult:
    """Ringkasan hasil audit satu berkas anotasi YOLO sesuai aturan Cell 8."""

    is_empty_background: bool
    valid_boxes: list[YoloBox]
    bad_rows: list[dict[str, object]]
    duplicate_boxes: list[dict[str, object]]
    class_counts: Counter


@dataclass(frozen=True)
class LeakageComparisonResult:
    """Hasil perbandingan kesamaan dua citra sesuai protokol audit leakage Cell 12."""

    md5_a: str
    md5_b: str
    is_exact_duplicate: bool
    dhash_a: int
    dhash_b: int
    hamming_distance: int
    thumbnail_mad: float
    is_near_duplicate_candidate: bool
    status_label: str


def audit_yolo_annotation(
    label_text: str,
    num_classes: int = NUM_CLASSES,
    label_name: str = "label.txt",
) -> AnnotationAuditResult:
    """
    Mengaudit isi file anotasi YOLO (.txt) baris demi baris sesuai algoritma Cell 8.

    Aturan validasi (identik dengan notebook eksperimen):
    1. File kosong dianggap kandidat background image (bukan error otomatis).
    2. Setiap baris non-kosong wajib terdiri dari tepat 5 kolom:
       `class_id x_center y_center width height`.
    3. Seluruh kolom harus numerik berhingga (bukan NaN/Inf) dan `class_id` berupa integer
       dalam rentang `[0, num_classes)`.
    4. Koordinat dasar harus memenuhi: `0 <= x <= 1`, `0 <= y <= 1`, `0 < w <= 1`, `0 < h <= 1`.
    5. Sudut bounding box hasil konversi (`x1, y1, x2, y2`) tidak boleh keluar batas `[0, 1]`.
    6. Duplikasi kotak dideteksi memakai kunci `(class_id, round(x, 6), round(y, 6), round(w, 6), round(h, 6))`.
    """
    lines = [line.strip() for line in label_text.splitlines() if line.strip()]
    if not lines:
        return AnnotationAuditResult(
            is_empty_background=True,
            valid_boxes=[],
            bad_rows=[],
            duplicate_boxes=[],
            class_counts=Counter(),
        )

    valid_boxes: list[YoloBox] = []
    bad_rows: list[dict[str, object]] = []
    duplicate_boxes: list[dict[str, object]] = []
    class_counts: Counter = Counter()
    seen_boxes: set[tuple[int, float, float, float, float]] = set()

    for line_no, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) != 5:
            bad_rows.append(
                {
                    "file": label_name,
                    "baris": line_no,
                    "alasan": "jumlah kolom bukan 5",
                    "isi": line[:120],
                }
            )
            continue

        try:
            cls_float = float(parts[0])
            vals = [float(v) for v in parts[1:]]
        except ValueError:
            bad_rows.append(
                {
                    "file": label_name,
                    "baris": line_no,
                    "alasan": "nilai bukan numerik",
                    "isi": line[:120],
                }
            )
            continue

        # Pastikan tidak ada nilai NaN/Infinity yang lolos perbandingan numerik
        if not math.isfinite(cls_float) or not all(math.isfinite(v) for v in vals):
            bad_rows.append(
                {
                    "file": label_name,
                    "baris": line_no,
                    "alasan": "nilai numerik tidak berhingga (NaN/Inf)",
                    "isi": line[:120],
                }
            )
            continue

        if not cls_float.is_integer():
            bad_rows.append(
                {
                    "file": label_name,
                    "baris": line_no,
                    "alasan": "class_id bukan integer",
                    "isi": line[:120],
                }
            )
            continue

        cls_id = int(cls_float)
        if not (0 <= cls_id < num_classes):
            bad_rows.append(
                {
                    "file": label_name,
                    "baris": line_no,
                    "alasan": f"class_id {cls_id} di luar rentang [0, {num_classes - 1}]",
                    "isi": line[:120],
                }
            )
            continue

        x, y, w, h = vals
        # Validasi rentang koordinat pusat dan dimensi kotak (skala 0–1)
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            bad_rows.append(
                {
                    "file": label_name,
                    "baris": line_no,
                    "alasan": f"koordinat dasar tidak valid: {vals}",
                    "isi": line[:120],
                }
            )
            continue

        # Konversi pusat-dimensi menjadi batas sudut ternormalisasi untuk cek keluar batas gambar
        x1, y1, x2, y2 = x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0
        if not (0.0 <= x1 <= 1.0 and 0.0 <= y1 <= 1.0 and 0.0 <= x2 <= 1.0 and 0.0 <= y2 <= 1.0):
            bad_rows.append(
                {
                    "file": label_name,
                    "baris": line_no,
                    "alasan": f"kotak keluar batas gambar: {vals}",
                    "isi": line[:120],
                }
            )
            continue

        key = (cls_id, round(x, 6), round(y, 6), round(w, 6), round(h, 6))
        if key in seen_boxes:
            duplicate_boxes.append(
                {
                    "file": label_name,
                    "baris": line_no,
                    "class_id": cls_id,
                    "koordinat": str(key[1:]),
                }
            )
        seen_boxes.add(key)

        class_counts[cls_id] += 1
        valid_boxes.append(YoloBox(cls_id, x, y, w, h))

    return AnnotationAuditResult(
        is_empty_background=False,
        valid_boxes=valid_boxes,
        bad_rows=bad_rows,
        duplicate_boxes=duplicate_boxes,
        class_counts=class_counts,
    )


def draw_yolo_ground_truth(
    image: Image.Image,
    boxes: list[YoloBox],
    class_names: list[str] = EXPECTED_CLASS_NAMES,
) -> Image.Image:
    """
    Mengubah koordinat YOLO ternormalisasi menjadi koordinat piksel dan menggambar
    bounding box ground truth pada salinan gambar sesuai Cell 14.

    Rumus konversi koordinat (Cell 14):
    - x1 = (x_center - width / 2) * W
    - y1 = (y_center - height / 2) * H
    - x2 = (x_center + width / 2) * W
    - y2 = (y_center + height / 2) * H
    """
    annotated = image.copy().convert("RGB")
    draw = ImageDraw.Draw(annotated)
    width_px, height_px = annotated.size
    stroke_width = max(2, width_px // 300)

    for box in boxes:
        x1 = (box.x_center - box.width / 2.0) * width_px
        y1 = (box.y_center - box.height / 2.0) * height_px
        x2 = (box.x_center + box.width / 2.0) * width_px
        y2 = (box.y_center + box.height / 2.0) * height_px

        label_text = (
            class_names[box.class_id]
            if 0 <= box.class_id < len(class_names)
            else str(box.class_id)
        )
        draw.rectangle([x1, y1, x2, y2], outline="red", width=stroke_width)
        draw.text((x1 + 2, max(0.0, y1 - 14.0)), label_text, fill="red")

    return annotated


def md5_bytes(data: bytes) -> str:
    """
    Menghitung hash MD5 dari payload biner file untuk deteksi exact duplicate (Cell 12).

    Catatan keamanan: MD5 di sini HANYA dipakai untuk fingerprint duplikasi file dataset
    sesuai spesifikasi modul, BUKAN untuk keamanan kriptografi/password.
    """
    return hashlib.md5(data).hexdigest()  # noqa: S324 - sesuai algoritma audit duplikasi Cell 12


def dhash_int(image: Image.Image, size: int = NEAR_DUP_DHASH_SIZE) -> int:
    """
    Menghitung 64-bit Difference Hash (dHash) gambar sesuai algoritma Cell 12.

    Mekanisme kerja:
    1. Konversi citra ke grayscale ("L") dan ubah ukuran menjadi (size + 1, size) dengan bilinear.
    2. Bandingkan intensitas piksel bertetangga secara horizontal: `g[:, 1:] > g[:, :-1]`.
    3. Rangkai 64 bit hasil perbandingan menjadi bilangan bulat 64-bit.
    """
    gray = np.asarray(
        image.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR),
        dtype=np.int16,
    )
    bits = (gray[:, 1:] > gray[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def compute_thumbnail_mad(img_a: Image.Image, img_b: Image.Image) -> float:
    """
    Menghitung Mean Absolute Difference (MAD) pada thumbnail grayscale 32×32 (Cell 12).

    Digunakan sebagai verifikasi kedua setelah jarak Hamming dHash <= 2 agar kandidat
    near-duplicate tidak memunculkan banyak false positive.
    """
    thumb_a = np.asarray(
        img_a.convert("L").resize(NEAR_DUP_THUMB_SIZE, Image.Resampling.BILINEAR),
        dtype=np.int16,
    )
    thumb_b = np.asarray(
        img_b.convert("L").resize(NEAR_DUP_THUMB_SIZE, Image.Resampling.BILINEAR),
        dtype=np.int16,
    )
    return float(np.mean(np.abs(thumb_a - thumb_b)))


def compare_image_leakage(
    bytes_a: bytes,
    img_a: Image.Image,
    bytes_b: bytes,
    img_b: Image.Image,
) -> LeakageComparisonResult:
    """
    Membandingkan dua gambar menggunakan protokol audit leakage Cell 12:
    - Exact duplicate: `md5_a == md5_b`
    - Near-duplicate candidate: `md5_a != md5_b` dan `Hamming(dHash) <= 2` dan `Thumbnail MAD <= 3.0`
    """
    md5_a = md5_bytes(bytes_a)
    md5_b = md5_bytes(bytes_b)
    is_exact = md5_a == md5_b

    dh_a = dhash_int(img_a)
    dh_b = dhash_int(img_b)
    hamming = (int(dh_a) ^ int(dh_b)).bit_count()
    mad = compute_thumbnail_mad(img_a, img_b)

    is_near = (not is_exact) and (hamming <= NEAR_DUP_MAX_HAMMING) and (mad <= NEAR_DUP_MAX_MAD)

    if is_exact:
        status = "Exact Duplicate (file identik berdasarkan MD5)"
    elif is_near:
        status = "Kandidat Near-Duplicate (Hamming <= 2 dan Thumbnail MAD <= 3.0; perlu review manual)"
    else:
        status = "Berbeda (tidak terindikasi exact maupun near-duplicate)"

    return LeakageComparisonResult(
        md5_a=md5_a,
        md5_b=md5_b,
        is_exact_duplicate=is_exact,
        dhash_a=dh_a,
        dhash_b=dh_b,
        hamming_distance=hamming,
        thumbnail_mad=mad,
        is_near_duplicate_candidate=is_near,
        status_label=status,
    )
