"""Skrip diagnostik lokal untuk memverifikasi artefak model dan lingkungan Python.

Mengacu pada panduan verifikasi `cek_model.py` dalam `5_6061925891070501592.pdf`
dan bagian pemeriksaan versi pada `modul klasifikasi gambar.pdf` Pertemuan 4.

Jalankan:
    python cek_model.py
"""

from __future__ import annotations

import sys

from core.config import (
    BASE_DIR,
    DEFAULT_INFO_FILENAME,
    DEFAULT_MODEL_FILENAME,
    INFO_PATH,
    MODEL_PATH,
)
from core.inference import (
    check_tf_availability,
    check_version_mismatch,
    load_keras_model_safe,
    load_model_info_safe,
    verify_model_contract,
)


def main() -> int:
    """Memeriksa TensorFlow/Keras, validitas model_info.json, dan kontrak best_model.keras."""
    print("=== Diagnostik Lokal SceneSense ===")
    tf_ok, tf_ver, keras_ver = check_tf_availability()
    print(f"Python     : {sys.version.split()[0]}")
    print(f"TensorFlow : {tf_ver if tf_ok else 'TIDAK TERPASANG'}")
    print(f"Keras      : {keras_ver if tf_ok else 'TIDAK TERPASANG'}")

    if not INFO_PATH.is_file():
        print(f"[PERINGATAN] Berkas {DEFAULT_INFO_FILENAME} belum ditemukan di folder proyek.")
        return 1

    try:
        info = load_model_info_safe(BASE_DIR, DEFAULT_INFO_FILENAME)
        print(f"[OK] {DEFAULT_INFO_FILENAME} valid — model: {info['model_name']}, "
              f"kelas: {len(info['class_names'])}, input: {tuple(info['img_size'])}")
    except Exception as exc:
        print(f"[GAGAL] {DEFAULT_INFO_FILENAME} tidak valid: {exc}")
        return 1

    for warn in check_version_mismatch(info):
        print(f"[PERINGATAN VERSI] {warn}")

    if not MODEL_PATH.is_file():
        print(f"[PERINGATAN] Berkas {DEFAULT_MODEL_FILENAME} belum ditemukan di folder proyek.")
        print("Letakkan best_model.keras dan model_info.json hasil ekspor notebook Kaggle di folder proyek.")
        return 1

    if not tf_ok:
        print("[GAGAL] TensorFlow belum terpasang; jalankan: pip install -r requirements.txt")
        return 1

    try:
        model = load_keras_model_safe(BASE_DIR, DEFAULT_MODEL_FILENAME)
        contract = verify_model_contract(
            model,
            expected_img_size=tuple(info["img_size"]),
            expected_n_classes=len(info["class_names"]),
        )
        print(f"Input shape   : {contract['input_shape']} (sesuai={contract['input_ok']})")
        print(f"Output shape  : {contract['output_shape']} (sesuai={contract['output_ok']})")
        print(f"Total params  : {contract['params']:,}")
        print(f"Dummy softmax : sum={contract['dummy_prob_sum']} (valid={contract['prob_valid']})")
        if contract["all_ok"]:
            print("[OK] Model terverifikasi dan siap dijalankan di Streamlit.")
            return 0
        print("[GAGAL] Kontrak bentuk input/output atau softmax model tidak sesuai.")
        return 1
    except Exception as exc:
        print(f"[GAGAL] Tidak dapat memuat atau menguji model: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

