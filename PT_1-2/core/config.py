"""Konfigurasi terpusat, metadata kelas, batas keamanan, dan data acuan modul.

Catatan ruang lingkup:
- Seluruh nilai konfigurasi dan angka benchmark acuan diambil langsung dari
  `modul klasifikasi gambar.pdf` (Intel Image Classification, 6 kelas).
- Data acuan (`MODULE_REFERENCE_INFO`) HANYA digunakan untuk dokumentasi dan
  perbandingan teori ketika `model_info.json` lokal belum tersedia; tidak pernah
  dipakai untuk memalsukan hasil prediksi.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Lokasi berkas proyek lokal (tidak ada kredensial atau API key hardcoded)
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_FILENAME: str = "best_model.keras"
DEFAULT_INFO_FILENAME: str = "model_info.json"

MODEL_PATH: Path = BASE_DIR / DEFAULT_MODEL_FILENAME
INFO_PATH: Path = BASE_DIR / DEFAULT_INFO_FILENAME


def _env_int(name: str, default: int, min_val: int, max_val: int) -> int:
    """Membaca konfigurasi integer dari environment variable dengan batas aman."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        parsed = int(raw.strip())
    except ValueError:
        return default
    return max(min_val, min(max_val, parsed))


# ---------------------------------------------------------------------------
# Batas keamanan input unggahan untuk mencegah kelelahan memori / DoS
# ---------------------------------------------------------------------------
MAX_FILE_SIZE_MB: int = _env_int("SCENESENSE_MAX_FILE_MB", 10, 1, 50)
MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024
MAX_BATCH_FILES: int = _env_int("SCENESENSE_MAX_BATCH_FILES", 50, 1, 200)
MAX_IMAGE_PIXELS: int = _env_int(
    "SCENESENSE_MAX_IMAGE_PIXELS", 25_000_000, 1_000_000, 100_000_000
)

ALLOWED_IMAGE_EXTENSIONS: tuple[str, ...] = ("jpg", "jpeg", "png", "webp")
ALLOWED_PIL_FORMATS: frozenset[str] = frozenset({"JPEG", "PNG", "WEBP"})

# ---------------------------------------------------------------------------
# Parameter standar dataset & model sesuai modul (Intel Image Classification)
# ---------------------------------------------------------------------------
DEFAULT_CLASS_NAMES: list[str] = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street",
]
DEFAULT_IMG_SIZE: tuple[int, int] = (150, 150)

# Threshold default penilaian keyakinan prediksi (Pertemuan 4, assess_prediction)
DEFAULT_MIN_CONF: float = 0.60
DEFAULT_MIN_MARGIN: float = 0.15

# Threshold default audit near-duplicate (Pertemuan 1, Cell 10)
DEFAULT_DHASH_MAX_HAMMING: int = 6
DEFAULT_THUMB_MAX_MAD: float = 12.0
DEFAULT_THUMB_MIN_CORR: float = 0.96

# ---------------------------------------------------------------------------
# Metadata tampilan bahasa Indonesia untuk 6 kelas pemandangan sesuai modul
# ---------------------------------------------------------------------------
CLASS_META: dict[str, dict[str, str]] = {
    "buildings": {
        "label": "Bangunan",
        "emoji": "🏢",
        "color": "#8B5CF6",
        "desc": "Gedung, rumah, atau struktur buatan manusia sebagai objek utama.",
        "cues": "Garis lurus arsitektural, jendela, fasad, dan bentuk geometris tegas.",
        "confusable": "Sering beririsan secara visual dengan Jalan (street).",
    },
    "forest": {
        "label": "Hutan",
        "emoji": "🌲",
        "color": "#16A34A",
        "desc": "Kumpulan pepohonan rapat, vegetasi hijau mendominasi gambar.",
        "cues": "Tekstur dedaunan rapat, batang pohon, serta dominasi warna hijau/alami.",
        "confusable": "Relatif mudah dibedakan; dapat beririsan jika berlatar gunung.",
    },
    "glacier": {
        "label": "Gletser",
        "emoji": "🧊",
        "color": "#06B6D4",
        "desc": "Hamparan es atau salju, sering tampak putih-kebiruan.",
        "cues": "Permukaan es/salju terang, nuansa putih-biru dingin, dan kontur bersalju.",
        "confusable": "Pasangan paling sering tertukar dengan Gunung (mountain).",
    },
    "mountain": {
        "label": "Gunung",
        "emoji": "⛰️",
        "color": "#B45309",
        "desc": "Puncak atau lereng gunung dengan kontur berbatu.",
        "cues": "Siluet puncak, lereng curam, kontur batuan, dan lanskap terbuka tinggi.",
        "confusable": "Pasangan paling sering tertukar dengan Gletser (glacier).",
    },
    "sea": {
        "label": "Laut",
        "emoji": "🌊",
        "color": "#2563EB",
        "desc": "Perairan luas, pantai, atau garis cakrawala laut.",
        "cues": "Permukaan air luas, ombak/riak, garis horizon datar, dan warna biru air.",
        "confusable": "Dapat beririsan dengan Gletser jika terdapat es di permukaan air.",
    },
    "street": {
        "label": "Jalan",
        "emoji": "🛣️",
        "color": "#64748B",
        "desc": "Jalan raya atau suasana kota dari sudut pandang jalan.",
        "cues": "Perspektif badan jalan, trotoar, kendaraan, atau deretan gedung di sisi jalan.",
        "confusable": "Sering beririsan secara visual dengan Bangunan (buildings).",
    },
}


def get_class_meta(cls_name: str) -> dict[str, str]:
    """Mengembalikan metadata tampilan untuk nama kelas tertentu secara aman."""
    return CLASS_META.get(
        cls_name,
        {
            "label": cls_name.title(),
            "emoji": "🖼️",
            "color": "#0E7490",
            "desc": "Kategori citra pemandangan.",
            "cues": "-",
            "confusable": "-",
        },
    )


# ---------------------------------------------------------------------------
# Data acuan eksperimen langsung dari `modul klasifikasi gambar.pdf`
# (Halaman 11, 35, 38, 40, 42, 43-44)
# ---------------------------------------------------------------------------
MODULE_DATASET_COUNTS: dict[str, dict[str, int]] = {
    "seg_train": {
        "buildings": 2191,
        "forest": 2271,
        "glacier": 2404,
        "mountain": 2512,
        "sea": 2274,
        "street": 2382,
    },
    "seg_test": {
        "buildings": 437,
        "forest": 474,
        "glacier": 553,
        "mountain": 525,
        "sea": 510,
        "street": 501,
    },
}

MODULE_REFERENCE_INFO: dict[str, Any] = {
    "source": "Data acuan eksperimen modul (modul klasifikasi gambar.pdf)",
    "model_name": "MobileNetV2 (TL + FT)",
    "class_names": list(DEFAULT_CLASS_NAMES),
    "img_size": list(DEFAULT_IMG_SIZE),
    "params": 2_265_670,
    "val_macro_f1": 0.9108,
    "test_accuracy": 0.9163,
    "macro_f1": 0.9182,
    "macro_f1_clean": 0.9185,
    "n_train_total_official": 14_034,
    "n_test_images": 3_000,
    "n_test_clean": 2_984,
    "n_test_leak": 16,
    "split": "Group-aware stratified split 85% train / 15% val (MD5 + dHash); seg_test utuh (3.000 gambar)",
    "tensorflow_version": "2.21.0",
    "keras_version": "3.13.2",
    "comparison": [
        {
            "Model": "Baseline CNN",
            "Params": 424_006,
            "Epoch": "12/30",
            "Train Acc": 0.7950,
            "Val Acc": 0.7984,
            "Gap Train-Val": -0.0034,
            "Val Macro F1": 0.7949,
            "Test Accuracy": 0.7850,
            "Test Macro F1": 0.7814,
            "Test Macro F1 (bersih)": 0.7811,
            "Selisih Val-Test": 0.0134,
            "Waktu (mnt)": 4.7,
        },
        {
            "Model": "MobileNetV2 (TL + FT)",
            "Params": 2_265_670,
            "Epoch": "30/30",
            "Train Acc": 0.9380,
            "Val Acc": 0.9095,
            "Gap Train-Val": 0.0285,
            "Val Macro F1": 0.9108,
            "Test Accuracy": 0.9163,
            "Test Macro F1": 0.9182,
            "Test Macro F1 (bersih)": 0.9185,
            "Selisih Val-Test": -0.0068,
            "Waktu (mnt)": 8.6,
        },
    ],
    # Confusion matrix MobileNetV2 (TL + FT) pada 3.000 gambar uji (Halaman 40 modul)
    # Baris = Aktual, Kolom = Prediksi; urutan = DEFAULT_CLASS_NAMES
    "confusion_matrix": [
        [418, 0, 0, 0, 2, 17],
        [0, 470, 1, 2, 1, 0],
        [3, 1, 478, 53, 16, 2],
        [2, 0, 63, 448, 11, 1],
        [4, 0, 12, 8, 485, 1],
        [47, 1, 0, 1, 2, 450],
    ],
}

