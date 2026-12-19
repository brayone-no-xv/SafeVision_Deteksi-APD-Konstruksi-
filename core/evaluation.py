"""
Pengolahan artefak eksperimen, perhitungan proporsi split, seleksi model, dan threshold.

Seluruh fungsi mengikuti aturan dan rumus dari Pertemuan 1, 2, dan 3:
- Proporsi gambar dan bounding box per split (Cell 10)
- Perhitungan Risk Recall untuk kelas pelanggaran NO-* (Cell 22)
- Pengurutan dan penguncian model terbaik dari Validation set (Cell 22)
- Penentuan recommended confidence dari kurva F1 validation dan pembulatan slider (Cell 34 & app.py)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.constants import DATA_DIR, INFO_PATH, RISK_CLASS_IDS, TRAIN_CONFIG_PATH
from core.security import is_safe_local_path


def load_json_artifact(path: Path) -> dict:
    """Membaca artefak JSON lokal setelah memastikan path berada di dalam direktori proyek."""
    if not is_safe_local_path(path):
        raise ValueError("Path artefak berada di luar direktori proyek yang diizinkan.")
    if not path.is_file():
        raise FileNotFoundError(f"Artefak JSON tidak ditemukan: {path.name}")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Struktur JSON pada {path.name} tidak valid.")
    return data


def load_csv_artifact(filename: str) -> pd.DataFrame:
    """Membaca tabel CSV hasil eksperimen dari folder `data/` secara aman."""
    csv_path = DATA_DIR / filename
    if not is_safe_local_path(csv_path, allowed_root=DATA_DIR):
        raise ValueError("Nama berkas CSV tidak valid.")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Tabel eksperimen `{filename}` tidak ditemukan.")
    return pd.read_csv(csv_path)


def load_experiment_artifacts() -> dict[str, object]:
    """Memuat seluruh artefak tabular dan konfigurasi eksperimen modul."""
    return {
        "model_info": load_json_artifact(INFO_PATH),
        "training_config": load_json_artifact(TRAIN_CONFIG_PATH),
        "dataset_audit": load_csv_artifact("dataset_audit.csv"),
        "class_distribution": load_csv_artifact("class_distribution.csv"),
        "val_comparison": load_csv_artifact("validation_model_comparison.csv"),
        "val_per_class": load_csv_artifact("val_per_class_metrics.csv"),
        "test_comparison": load_csv_artifact("test_model_comparison.csv"),
        "test_per_class": load_csv_artifact("test_per_class_metrics.csv"),
    }


def compute_split_proportions(audit_df: pd.DataFrame) -> pd.DataFrame:
    """
    Menghitung persentase jumlah gambar dan jumlah bounding box per split (Cell 10).

    Rumus:
    - `image_share_% = 100 * images / sum(images)`
    - `box_share_%   = 100 * valid_boxes / sum(valid_boxes)`
    """
    summary = audit_df[["split", "images", "valid_boxes"]].copy()
    total_images = float(summary["images"].sum())
    total_boxes = float(summary["valid_boxes"].sum())
    summary["image_share_%"] = (
        100.0 * summary["images"] / total_images if total_images > 0 else 0.0
    )
    summary["box_share_%"] = (
        100.0 * summary["valid_boxes"] / total_boxes if total_boxes > 0 else 0.0
    )
    return summary


def pivot_class_distribution(class_df: pd.DataFrame) -> pd.DataFrame:
    """Menyusun tabel pivot distribusi bounding box per kelas dan split (Cell 10)."""
    pivot = (
        class_df.pivot(index="class_name", columns="split", values="instances")
        .fillna(0)
        .astype(int)
    )
    ordered_cols = [c for c in ["train", "valid", "test"] if c in pivot.columns]
    return pivot[ordered_cols]


def compute_risk_recall_summary(per_class_df: pd.DataFrame) -> tuple[float, int]:
    """
    Menghitung rata-rata Recall pada 3 kelas pelanggaran APD (NO-Hardhat, NO-Mask, NO-Safety Vest).

    Sesuai aturan Cell 22: tidak merata-ratakan subset kelas risiko seolah ketiganya lengkap;
    jika jumlah kelas risiko yang hadir < 3, nilai yang dikembalikan adalah NaN.
    """
    risk_subset = per_class_df.set_index("class_id").reindex(RISK_CLASS_IDS)
    present = int(risk_subset["Recall"].notna().sum())
    value = float(risk_subset["Recall"].mean()) if present == len(RISK_CLASS_IDS) else float("nan")
    return value, present


def select_best_model_from_validation(val_df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """
    Mengurutkan kandidat model pada validation set sesuai protokol penguncian Cell 22.

    Kriteria pengurutan:
    1. `mAP50-95` tertinggi (descending) — metrik seleksi utama.
    2. `Risk Recall (NO-*)` tertinggi (descending) — pemecah seri keselamatan.
    3. `Inference ms/image` tercepat (ascending) — pemecah seri efisiensi.
    """
    ranked = val_df.sort_values(
        by=["mAP50-95", "Risk Recall (NO-*)", "Inference ms/image"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    best_model_name = str(ranked.loc[0, "Model"])
    return ranked, best_model_name


def compute_recommended_conf_from_curve(
    f1_curve: np.ndarray,
    conf_grid: np.ndarray,
    fallback: float = 0.35,
) -> float:
    """
    Menentukan confidence threshold rekomendasi dari kurva F1 validation (Cell 34).

    Mekanisme:
    - Hitung rata-rata F1 lintas kelas untuk tiap titik threshold (`np.nanmean(f1_curve, axis=0)`).
    - Pilih threshold pada indeks maksimum (`np.nanargmax(mean_f1)`).
    - Batasi nilai ke rentang aman `[0.05, 0.90]` memakai `np.clip`.
    """
    recommended = fallback
    try:
        arr_f1 = np.asarray(f1_curve, dtype=float)
        arr_conf = np.asarray(conf_grid, dtype=float)
        if arr_f1.ndim != 2 or arr_f1.shape[1] != len(arr_conf):
            raise ValueError("Bentuk kurva F1 tidak sesuai dengan grid confidence.")
        mean_f1 = np.nanmean(arr_f1, axis=0)
        recommended = float(arr_conf[int(np.nanargmax(mean_f1))])
    except Exception:
        recommended = fallback
    return float(np.clip(recommended, 0.05, 0.90))


def round_slider_confidence(recommended_conf: float) -> float:
    """
    Membulatkan recommended_conf ke kelipatan 0,05 dalam rentang slider [0,10; 0,90].

    Sesuai `app.py` baris 159–160 (Pertemuan 4):
    `min(0.90, max(0.10, round(DEFAULT_CONF / 0.05) * 0.05))`
    Untuk recommended_conf = 0.459459..., hasil pembulatan adalah 0.45.
    """
    rounded = round(float(recommended_conf) / 0.05) * 0.05
    return round(min(0.90, max(0.10, rounded)), 2)
