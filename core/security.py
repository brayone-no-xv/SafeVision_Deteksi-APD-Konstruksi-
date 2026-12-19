"""
Modul validasi, sanitasi input, dan mitigasi keamanan aplikasi SafeVision.

Mekanisme keamanan yang diterapkan:
1. Validasi batas ukuran file, ekstensi, dan format biner gambar (mencegah file palsu & DoS memori).
2. Perlindungan terhadap decompression bomb dengan pembatasan piksel maksimum Pillow.
3. Sanitasi nama file dari karakter kontrol dan path traversal (../, \\, /).
4. Pencegahan CSV Formula Injection saat mengekspor hasil deteksi ke CSV.
5. Verifikasi containment path lokal agar pembacaan artefak tetap di dalam direktori proyek.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

from PIL import Image, ImageOps

from core.constants import (
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_PIL_FORMATS,
    BASE_DIR,
    MAX_IMAGE_PIXELS,
    MAX_LABEL_BYTES,
    MAX_LABEL_LINES,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_MB,
)

# Terapkan batas piksel global Pillow untuk mitigasi decompression bomb pada citra berbahaya.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

# Karakter awal berbahaya yang dapat dieksekusi sebagai formula pada aplikasi spreadsheet (Excel/Calc).
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._\- ]+")


class InputValidationError(ValueError):
    """Kesalahan validasi input pengguna yang aman untuk ditampilkan di antarmuka."""


def is_safe_local_path(target_path: Path, allowed_root: Path = BASE_DIR) -> bool:
    """
    Memastikan path artefak lokal berada di dalam direktori proyek yang diizinkan.

    Mekanisme: menyelesaikan path absolut (termasuk symlink) dengan `.resolve()`
    lalu memverifikasi relasi parent menggunakan `is_relative_to`.
    """
    try:
        resolved_root = allowed_root.resolve(strict=True)
        resolved_target = target_path.resolve(strict=False)
        return resolved_target.is_relative_to(resolved_root)
    except (OSError, ValueError):
        return False


def sanitize_filename(filename: str, fallback: str = "gambar") -> str:
    """
    Membersihkan nama file dari path traversal, karakter kontrol, dan simbol tidak aman.

    Tujuannya mencegah manipulasi path saat dipakai sebagai label tampilan, kunci widget,
    nama file unduhan, maupun kolom nama file pada ekspor CSV.
    """
    # Ambil hanya nama berkas terakhir agar segmen direktori (../ atau C:\) terbuang.
    base_name = Path(str(filename or "")).name.strip()
    cleaned = _SAFE_FILENAME_RE.sub("_", base_name).strip(" .")
    if not cleaned:
        return fallback
    # Batasi panjang nama file agar tampilan dan sistem berkas tetap aman.
    return cleaned[:120]


def sanitize_csv_cell(value: object) -> object:
    """
    Mencegah CSV Formula Injection pada nilai string sebelum diekspor ke berkas CSV.

    Jika string diawali karakter '=', '+', '-', '@', tab, atau CR, tambahkan prefix
    tanda petik tunggal (') sehingga aplikasi spreadsheet memperlakukannya sebagai teks biasa.
    """
    if isinstance(value, str):
        stripped = value.lstrip(" ")
        if stripped and stripped[0] in _CSV_FORMULA_PREFIXES:
            return f"'{value}"
    return value


def validate_and_open_image(
    data: bytes,
    filename: str = "upload.jpg",
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> Image.Image:
    """
    Memvalidasi berkas gambar unggahan dan membukanya secara aman sebagai citra RGB.

    Alur validasi:
    1. Periksa ekstensi nama file terhadap daftar putih (JPG/JPEG/PNG/WEBP).
    2. Periksa ukuran payload biner agar tidak kosong dan tidak melebihi batas (20 MB).
    3. Jalankan `Image.verify()` (konsisten dengan audit Cell 8) untuk mendeteksi gambar rusak.
    4. Pastikan format internal biner (magic header) cocok dengan daftar putih format gambar.
    5. Buka ulang gambar, periksa batas total piksel, terapkan rotasi EXIF (`exif_transpose`),
       dan konversi ke ruang warna `"RGB"` sesuai spesifikasi SafeVision (app.py Cell 36).
    """
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext and ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise InputValidationError(
            f"Ekstensi file `{safe_name}` tidak didukung. Gunakan JPG, JPEG, PNG, atau WEBP."
        )

    if not data:
        raise InputValidationError(f"File `{safe_name}` kosong dan tidak dapat diproses.")

    if len(data) > max_bytes:
        raise InputValidationError(
            f"File `{safe_name}` melebihi batas maksimum {MAX_UPLOAD_MB} MB."
        )

    try:
        # Langkah 1: verifikasi integritas struktur file gambar (Cell 8: im.verify()).
        with Image.open(io.BytesIO(data)) as verified_img:
            detected_format = (verified_img.format or "").upper()
            verified_img.verify()
    except Image.DecompressionBombError as exc:
        raise InputValidationError(
            f"Resolusi gambar `{safe_name}` terlalu besar dan ditolak demi keamanan memori."
        ) from exc
    except Exception as exc:
        raise InputValidationError(
            f"File `{safe_name}` bukan gambar yang valid atau mengalami kerusakan."
        ) from exc

    if detected_format not in ALLOWED_PIL_FORMATS:
        raise InputValidationError(
            f"Format biner file `{safe_name}` ({detected_format or 'tidak dikenal'}) "
            "tidak termasuk format gambar yang diizinkan (JPEG, PNG, WEBP)."
        )

    try:
        # Langkah 2: buka ulang setelah verify(), terapkan orientasi EXIF, dan konversi ke RGB.
        with Image.open(io.BytesIO(data)) as img:
            if img.width * img.height > MAX_IMAGE_PIXELS:
                raise InputValidationError(
                    f"Resolusi gambar `{safe_name}` melebihi batas piksel maksimum yang diizinkan."
                )
            img.load()
            return ImageOps.exif_transpose(img).convert("RGB")
    except InputValidationError:
        raise
    except Exception as exc:
        raise InputValidationError(
            f"Gagal mendekode konten gambar `{safe_name}` secara aman."
        ) from exc


def validate_label_text_bytes(data: bytes, filename: str = "label.txt") -> str:
    """
    Memvalidasi file anotasi YOLO (.txt) sebelum diaudit.

    Mekanisme: memeriksa ekstensi `.txt`, batas ukuran (1 MB), dekode UTF-8 ketat,
    serta membatasi jumlah baris agar tidak membebani pemrosesan.
    """
    safe_name = sanitize_filename(filename, fallback="label.txt")
    if Path(safe_name).suffix.lower() != ".txt":
        raise InputValidationError(
            f"File anotasi `{safe_name}` harus berekstensi `.txt` sesuai format label YOLO."
        )

    if len(data) > MAX_LABEL_BYTES:
        raise InputValidationError(
            f"File anotasi `{safe_name}` melebihi batas maksimum 1 MB."
        )

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InputValidationError(
            f"File anotasi `{safe_name}` harus menggunakan encoding teks UTF-8 yang valid."
        ) from exc

    line_count = len(text.splitlines())
    if line_count > MAX_LABEL_LINES:
        raise InputValidationError(
            f"File anotasi `{safe_name}` memiliki {line_count} baris (melebihi batas {MAX_LABEL_LINES} baris)."
        )

    return text
