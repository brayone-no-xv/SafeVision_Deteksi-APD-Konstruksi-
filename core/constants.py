"""
Konstanta utama SafeVision berdasarkan Modul Praktikum Deteksi APD Konstruksi.

Seluruh urutan kelas, nama tampilan, indikator risiko, dan ambang batas
mengikuti spesifikasi notebook eksperimen (Cell 6, Cell 8, Cell 12, Cell 22, Cell 36).
"""

from __future__ import annotations

from pathlib import Path

# Direktori root proyek dan lokasi artefak lokal yang diizinkan
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "best_model.pt"
INFO_PATH = BASE_DIR / "model_info.json"
TRAIN_CONFIG_PATH = BASE_DIR / "training_config.json"
DATA_DIR = BASE_DIR / "data"

# Urutan 10 kelas resmi dataset Construction Site Safety Image Dataset Roboflow (Cell 6).
# Urutan indeks (0-9) WAJIB tetap karena menentukan makna class_id pada label YOLO dan output model.
EXPECTED_CLASS_NAMES: list[str] = [
    "Hardhat",
    "Mask",
    "NO-Hardhat",
    "NO-Mask",
    "NO-Safety Vest",
    "Person",
    "Safety Cone",
    "Safety Vest",
    "machinery",
    "vehicle",
]
NUM_CLASSES = len(EXPECTED_CLASS_NAMES)

# Kelas indikator pelanggaran/risiko APD untuk perhitungan Risk Recall (Cell 22 & app.py).
RISK_CLASSES: set[str] = {"NO-Hardhat", "NO-Mask", "NO-Safety Vest"}
RISK_CLASS_IDS: list[int] = [
    EXPECTED_CLASS_NAMES.index(cls_name)
    for cls_name in ["NO-Hardhat", "NO-Mask", "NO-Safety Vest"]
]

# Metadata tampilan Bahasa Indonesia dan emoji untuk antarmuka SafeVision (app.py Cell 36).
DISPLAY_META: dict[str, dict[str, str]] = {
    "Hardhat": {"label": "Helm Keselamatan", "emoji": "⛑️"},
    "Mask": {"label": "Masker", "emoji": "😷"},
    "NO-Hardhat": {"label": "Tanpa Helm", "emoji": "⚠️"},
    "NO-Mask": {"label": "Tanpa Masker", "emoji": "⚠️"},
    "NO-Safety Vest": {"label": "Tanpa Rompi Keselamatan", "emoji": "⚠️"},
    "Person": {"label": "Orang", "emoji": "👤"},
    "Safety Cone": {"label": "Kerucut Keselamatan", "emoji": "🚧"},
    "Safety Vest": {"label": "Rompi Keselamatan", "emoji": "🦺"},
    "machinery": {"label": "Mesin/Alat Berat", "emoji": "🚜"},
    "vehicle": {"label": "Kendaraan", "emoji": "🚛"},
}

# Kolom standar tabel hasil deteksi SafeVision (app.py Cell 36).
DETECTION_COLUMNS: list[str] = ["no", "kelas", "label", "confidence", "x1", "y1", "x2", "y2"]

# Batasan keamanan dan validasi input file
MAX_UPLOAD_MB: int = 20
MAX_UPLOAD_BYTES: int = MAX_UPLOAD_MB * 1024 * 1024
MAX_LABEL_BYTES: int = 1 * 1024 * 1024  # 1 MB maksimum untuk file anotasi .txt YOLO
MAX_LABEL_LINES: int = 5000             # Batas baris anotasi untuk mencegah exhaustion memori
MAX_BATCH_FILES: int = 20               # Batas jumlah foto per sesi unggah agar beban CPU/RAM terkendali
MAX_IMAGE_PIXELS: int = 25_000_000      # ~25 megapiksel untuk mitigasi decompression bomb

# Ekstensi gambar yang diizinkan sesuai SafeVision (app.py Cell 36) dan audit (Cell 8)
ALLOWED_IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_PIL_FORMATS: set[str] = {"JPEG", "PNG", "WEBP"}

# Ambang batas algoritma near-duplicate pada audit leakage (Cell 12)
NEAR_DUP_DHASH_SIZE: int = 8
NEAR_DUP_MAX_HAMMING: int = 2
NEAR_DUP_THUMB_SIZE: tuple[int, int] = (32, 32)
NEAR_DUP_MAX_MAD: float = 3.0


def get_display_meta(class_name: str) -> dict[str, str]:
    """Mengembalikan label Bahasa Indonesia dan emoji untuk suatu nama kelas dataset."""
    return DISPLAY_META.get(class_name, {"label": class_name, "emoji": "📦"})
