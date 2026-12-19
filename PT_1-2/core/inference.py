"""Pemuatan model aman, pemeriksaan kompatibilitas, inferensi, dan penilaian keyakinan.

Mengacu pada:
- `modul klasifikasi gambar.pdf` Pertemuan 4 (`load_model`, `version_mismatch`,
  `predict`, `assess_prediction`, `status_text`)
- `5_6061925891070501592.pdf` (diagnostik & verifikasi kontrak model `cek_model.py`)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from core.config import (
    BASE_DIR,
    DEFAULT_MIN_CONF,
    DEFAULT_MIN_MARGIN,
)
from core.preprocessing import prepare_image_for_model
from core.security import resolve_safe_local_path, validate_model_info

logger = logging.getLogger(__name__)


def check_tf_availability() -> tuple[bool, str, str]:
    """Memeriksa ketersediaan TensorFlow & Keras secara aman tanpa menghentikan aplikasi.

    Mengembalikan tuple `(tersedia, versi_tf, versi_keras)`.
    """
    try:
        import keras
        import tensorflow as tf

        return True, str(tf.__version__), str(keras.__version__)
    except Exception:
        return False, "-", "-"


def check_version_mismatch(info: dict[str, Any]) -> list[str]:
    """Membandingkan versi major.minor TensorFlow/Keras terpasang dengan versi training.

    Tujuan: memberi peringatan dini sesuai modul Pertemuan 4 karena perbedaan
    versi minor TensorFlow/Keras dapat memengaruhi kompatibilitas file `.keras`
    atau konsistensi numerik hasil prediksi.
    """
    available, tf_ver, keras_ver = check_tf_availability()
    if not available:
        return ["TensorFlow/Keras belum terpasang di lingkungan Python ini."]

    def _major_minor(version_str: str) -> str:
        return ".".join(str(version_str).split("+")[0].split(".")[:2])

    warnings_out: list[str] = []
    for lib_name, current_v, expected_v in (
        ("TensorFlow", tf_ver, info.get("tensorflow_version")),
        ("Keras", keras_ver, info.get("keras_version")),
    ):
        if expected_v and _major_minor(current_v) != _major_minor(expected_v):
            warnings_out.append(
                f"{lib_name} terpasang {current_v}, sedangkan model dilatih dengan {expected_v}"
            )
    return warnings_out


def load_model_info_safe(base_dir: Path = BASE_DIR, filename: str = "model_info.json") -> dict[str, Any]:
    """Membaca dan memvalidasi berkas `model_info.json` dari direktori proyek."""
    safe_path = resolve_safe_local_path(base_dir, filename)
    with safe_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return validate_model_info(raw)


def load_keras_model_safe(base_dir: Path = BASE_DIR, filename: str = "best_model.keras") -> Any:
    """Memuat model `.keras` lokal secara aman dengan `compile=False` dan `safe_mode=True`.

    Mekanisme keamanan:
    - Memverifikasi path berada di dalam `base_dir` (anti path traversal).
    - Menggunakan `compile=False` (cukup untuk inferensi, mempercepat loading).
    - Mengaktifkan `safe_mode=True` pada Keras 3 untuk mencegah deserialisasi
      kode Python/Lambda arbitrer yang tidak aman di dalam arsip `.keras`.
    """
    safe_path = resolve_safe_local_path(base_dir, filename)
    import tensorflow as tf

    try:
        return tf.keras.models.load_model(str(safe_path), compile=False, safe_mode=True)
    except TypeError:
        # Fallback apabila versi TF/Keras tidak menerima argumen safe_mode
        logger.info("Argumen safe_mode tidak didukung pada versi Keras ini; memuat dengan compile=False.")
        return tf.keras.models.load_model(str(safe_path), compile=False)


def verify_model_contract(
    model: Any,
    expected_img_size: tuple[int, int],
    expected_n_classes: int,
) -> dict[str, Any]:
    """Memverifikasi kontrak bentuk input/output model dan uji forward pass dummy.

    Mengimplementasikan pengecekan `cek_model.py` pada panduan Streamlit
    (`5_6061925891070501592.pdf`) untuk memastikan:
    - Dimensi input cocok `(None, H, W, 3)`
    - Dimensi output cocok `(None, N_CLASSES)`
    - Prediksi dummy menghasilkan probabilitas softmax valid (total ~ 1.0, bebas NaN).
    """
    in_shape = tuple(model.input_shape) if not isinstance(model.input_shape, list) else tuple(model.input_shape[0])
    out_shape = tuple(model.output_shape) if not isinstance(model.output_shape, list) else tuple(model.output_shape[0])

    expected_in = (None, expected_img_size[0], expected_img_size[1], 3)
    expected_out = (None, expected_n_classes)

    dummy = np.zeros((1, expected_img_size[0], expected_img_size[1], 3), dtype=np.float32)
    dummy_out = np.asarray(model.predict(dummy, verbose=0), dtype=np.float32)
    prob_sum = float(np.sum(dummy_out[0]))
    is_finite = bool(np.all(np.isfinite(dummy_out)))
    prob_valid = is_finite and abs(prob_sum - 1.0) < 1e-2

    return {
        "input_shape": in_shape,
        "output_shape": out_shape,
        "input_ok": in_shape == expected_in,
        "output_ok": out_shape == expected_out,
        "params": int(model.count_params()),
        "dummy_prob_sum": round(prob_sum, 4),
        "prob_valid": prob_valid,
        "all_ok": (in_shape == expected_in) and (out_shape == expected_out) and prob_valid,
    }


def predict_batch(
    model: Any,
    datas: tuple[bytes, ...],
    img_size: tuple[int, int],
) -> np.ndarray:
    """Menjalankan inferensi batch secara konsisten dengan prapemrosesan modul."""
    batch = np.stack(
        [prepare_image_for_model(d, img_size=img_size, use_tensorflow=True) for d in datas]
    )
    probs = np.asarray(model.predict(batch, verbose=0), dtype=np.float32)
    return probs


def assess_prediction(
    prob: np.ndarray,
    min_conf: float = DEFAULT_MIN_CONF,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> dict[str, Any]:
    """Menilai tingkat keyakinan hasil prediksi tanpa memodifikasi model.

    Mekanisme aturan keputusan (persis dengan `assess_prediction` di Pertemuan 4):
    1. Urutkan indeks kelas berdasarkan probabilitas tertinggi (`top1`) dan kedua (`top2`).
    2. Hitung selisih (*margin*) `margin = top1 - top2`.
    3. Klasifikasikan status keyakinan:
       - `perlu_dicek`: `top1 < min_conf` (keyakinan utama terlalu rendah).
       - `campuran`: `top1 >= min_conf` namun `margin < min_margin` (dua kandidat berdekatan).
       - `meyakinkan`: `top1 >= min_conf` dan `margin >= min_margin`.
    """
    arr = np.asarray(prob, dtype=np.float64).ravel()
    if arr.size < 2:
        raise ValueError("Vektor probabilitas harus memiliki minimal 2 kelas.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Vektor probabilitas mengandung nilai tidak terdefinisi (NaN/Inf).")

    order = np.argsort(arr)[::-1]
    top1_idx, top2_idx = int(order[0]), int(order[1])
    top1, top2 = float(arr[top1_idx]), float(arr[top2_idx])
    margin = top1 - top2

    if top1 < min_conf:
        status = "perlu_dicek"
    elif margin < min_margin:
        status = "campuran"
    else:
        status = "meyakinkan"

    return {
        "status": status,
        "top1_idx": top1_idx,
        "top2_idx": top2_idx,
        "top1": top1,
        "top2": top2,
        "margin": margin,
    }


def get_status_copy(status: str) -> tuple[str, str]:
    """Mengembalikan judul dan penjelasan status prediksi sesuai modul Pertemuan 4."""
    mapping = {
        "meyakinkan": (
            "✅ Hasil cukup meyakinkan",
            "Model melihat satu kategori yang paling dominan pada gambar ini.",
        ),
        "campuran": (
            "🟡 Gambar memiliki ciri campuran",
            "Dua kategori teratas memiliki skor yang berdekatan. Ini wajar pada pemandangan "
            "yang memuat lebih dari satu unsur, misalnya gunung dan hutan atau gunung dan gletser.",
        ),
        "perlu_dicek": (
            "🔎 Hasil perlu diperiksa",
            "Model belum cukup yakin. Gambar mungkin kurang jelas, memiliki banyak unsur, "
            "atau berada di luar enam kategori yang dikenali.",
        ),
    }
    if status not in mapping:
        raise ValueError(f"Status penilaian tidak dikenal: {status}")
    return mapping[status]

