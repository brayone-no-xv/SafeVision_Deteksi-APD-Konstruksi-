"""Validasi input, sanitasi data, dan pengamanan operasi berkas lokal.

Praktik keamanan yang diterapkan sesuai karakteristik aplikasi Streamlit lokal:
1. Pembatasan ukuran berkas, jumlah berkas per batch, dan jumlah piksel
   (mitigasi decompression bomb & kelelahan memori).
2. Validasi format citra berdasarkan konten aktual (magic bytes / header PIL),
   bukan semata ekstensi nama berkas.
3. Sanitasi nama berkas & escape HTML untuk mencegah injeksi HTML/XSS pada kartu.
4. Netralisasi formula CSV (CWE-1236) sebelum ekspor laporan batch.
5. Pembatasan path lokal ke direktori proyek (`BASE_DIR`) dan validasi skema
   `model_info.json` untuk mencegah path traversal atau metadata rusak.
"""

from __future__ import annotations

import html
import io
import re
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, UnidentifiedImageError

from core.config import (
    ALLOWED_PIL_FORMATS,
    MAX_BATCH_FILES,
    MAX_FILE_SIZE_BYTES,
    MAX_FILE_SIZE_MB,
    MAX_IMAGE_PIXELS,
)

# Terapkan batas piksel global Pillow untuk mitigasi image decompression bomb
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def resolve_safe_local_path(base_dir: Path, filename: str) -> Path:
    """Memastikan path berkas lokal berada di dalam `base_dir` (anti path traversal).

    Tujuan: mencegah akses berkas di luar direktori kerja proyek melalui karakter
    seperti `..` atau path absolut yang tidak sah.
    """
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise ValueError("Nama berkas lokal tidak valid.")
    resolved_base = base_dir.resolve()
    candidate = (resolved_base / filename).resolve()
    if resolved_base not in candidate.parents and candidate != resolved_base:
        raise ValueError("Akses path di luar direktori proyek ditolak.")
    return candidate


def sanitize_filename(name: str, max_length: int = 80) -> str:
    """Membersihkan nama berkas dari pemisah direktori dan karakter kontrol."""
    if not isinstance(name, str):
        return "berkas_tanpa_nama"
    # Ambil hanya basename tanpa komponen path
    cleaned = name.replace("\\", "/").split("/")[-1]
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned).strip()
    if not cleaned:
        return "berkas_tanpa_nama"
    if len(cleaned) > max_length:
        stem, dot, ext = cleaned.rpartition(".")
        if dot and len(ext) <= 10:
            keep = max(1, max_length - len(ext) - 1)
            cleaned = f"{stem[:keep]}.{ext}"
        else:
            cleaned = cleaned[:max_length]
    return cleaned


def escape_html_text(text: str) -> str:
    """Melakukan HTML-escaping aman sebelum teks dirender ke blok HTML kustom."""
    return html.escape(str(text), quote=True)


def sanitize_csv_cell(value: Any) -> Any:
    """Menetralkan karakter awal formula spreadsheet (CWE-1236 / CSV Injection).

    Mekanisme: apabila sel bertipe string diawali karakter `=`, `+`, `-`, `@`,
    tab, atau carriage return, tambahkan awalan petik tunggal (`'`) agar tidak
    dieksekusi sebagai rumus saat berkas CSV dibuka di Excel/Calc.
    """
    if isinstance(value, str) and value and value[0] in _FORMULA_PREFIXES:
        return f"'{value}"
    return value


def sanitize_dataframe_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Mengembalikan salinan DataFrame dengan seluruh kolom teks ternetralisasi."""
    safe_df = df.copy()
    for col in safe_df.columns:
        if pd.api.types.is_object_dtype(safe_df[col]) or pd.api.types.is_string_dtype(
            safe_df[col]
        ):
            safe_df[col] = safe_df[col].map(sanitize_csv_cell)
    return safe_df


def validate_batch_count(count: int) -> tuple[bool, str]:
    """Memvalidasi jumlah berkas dalam satu batch unggahan."""
    if count > MAX_BATCH_FILES:
        return (
            False,
            f"Jumlah berkas ({count}) melebihi batas maksimum {MAX_BATCH_FILES} "
            "berkas per batch untuk menjaga stabilitas memori.",
        )
    return True, ""


def validate_uploaded_bytes(data: bytes, filename: str) -> tuple[bool, str]:
    """Memvalidasi byte unggahan citra sebelum diproses lebih lanjut.

    Tahapan pemeriksaan:
    1. Memastikan payload tidak kosong dan tidak melampaui `MAX_FILE_SIZE_BYTES`.
    2. Membaca header berkas via Pillow untuk memastikan format aktual termasuk
       `ALLOWED_PIL_FORMATS` (JPEG, PNG, WEBP) — bukan hanya mengecek ekstensi.
    3. Memastikan dimensi piksel (`width * height`) tidak melewati `MAX_IMAGE_PIXELS`.
    """
    safe_name = sanitize_filename(filename)

    if not data:
        return False, f"Berkas '{safe_name}' kosong dan tidak dapat diproses."

    if len(data) > MAX_FILE_SIZE_BYTES:
        size_mb = len(data) / (1024 * 1024)
        return (
            False,
            f"Ukuran berkas '{safe_name}' ({size_mb:.2f} MB) melebihi batas "
            f"maksimum {MAX_FILE_SIZE_MB} MB.",
        )

    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt = (im.format or "").upper()
            if fmt not in ALLOWED_PIL_FORMATS:
                return (
                    False,
                    f"Format aktual berkas '{safe_name}' ({fmt or 'tidak dikenal'}) "
                    "tidak didukung. Gunakan gambar JPG, PNG, atau WEBP.",
                )
            width, height = im.size
            if width <= 0 or height <= 0:
                return False, f"Dimensi gambar '{safe_name}' tidak valid."
            if width * height > MAX_IMAGE_PIXELS:
                return (
                    False,
                    f"Resolusi gambar '{safe_name}' ({width}×{height} px) melebihi "
                    f"batas keamanan {MAX_IMAGE_PIXELS:,} piksel.",
                )
    except Image.DecompressionBombError:
        return (
            False,
            f"Gambar '{safe_name}' ditolak karena melampaui batas aman jumlah piksel.",
        )
    except (UnidentifiedImageError, OSError, ValueError):
        return (
            False,
            f"Berkas '{safe_name}' rusak atau bukan gambar yang valid.",
        )

    return True, ""


def validate_model_info(raw: Any) -> dict[str, Any]:
    """Memvalidasi struktur dan tipe kunci wajib pada berkas `model_info.json`.

    Kunci wajib berdasarkan format ekspor Cell 33 `modul klasifikasi gambar.pdf`:
    - `model_name`: str non-kosong
    - `class_names`: list[str] minimal 2 kelas unik
    - `img_size`: list/tuple 2 bilangan bulat dalam rentang aman [16, 2048]
    """
    if not isinstance(raw, dict):
        raise ValueError("Isi model_info.json harus berupa objek JSON (dictionary).")

    model_name = raw.get("model_name")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("Kunci 'model_name' pada model_info.json tidak valid.")

    class_names = raw.get("class_names")
    if (
        not isinstance(class_names, list)
        or len(class_names) < 2
        or not all(isinstance(c, str) and c.strip() for c in class_names)
    ):
        raise ValueError(
            "Kunci 'class_names' harus berupa daftar minimal 2 nama kelas bertipe teks."
        )

    img_size = raw.get("img_size")
    if (
        not isinstance(img_size, (list, tuple))
        or len(img_size) != 2
        or not all(isinstance(v, int) and 16 <= v <= 2048 for v in img_size)
    ):
        raise ValueError(
            "Kunci 'img_size' harus berupa 2 bilangan bulat (tinggi, lebar) antara 16 dan 2048."
        )

    # Salin dan pastikan metrik numerik opsional berada pada rentang masuk akal
    validated = dict(raw)
    validated["model_name"] = model_name.strip()
    validated["class_names"] = [c.strip() for c in class_names]
    validated["img_size"] = [int(img_size[0]), int(img_size[1])]

    for rate_key in ("test_accuracy", "macro_f1", "macro_f1_clean", "val_macro_f1"):
        if rate_key in validated and validated[rate_key] is not None:
            val = float(validated[rate_key])
            if not (0.0 <= val <= 1.0):
                raise ValueError(
                    f"Nilai metrik '{rate_key}' harus berada dalam rentang [0.0, 1.0]."
                )
            validated[rate_key] = val

    return validated

