"""Audit integritas citra dan deteksi duplikat (Pertemuan 1 modul).

Mengimplementasikan secara persis algoritma audit data pada Notebook Cell 9–10
di `modul klasifikasi gambar.pdf`:
1. **MD5 Hash**: mendeteksi duplikat persis (*exact duplicate*) di level byte.
2. **dHash 64-bit (Difference Hash 8×8)**:
   - Konversi citra ke grayscale (`L`) dan resize bilinear ke `(9, 8)`.
   - Bandingkan piksel bertetangga secara horizontal: `g[:, 1:] > g[:, :-1]`.
   - Hasil 64 bit dikemas menjadi string heksadesimal 16 karakter.
   - Hash degeneratif (`0000000000000000` atau `ffffffffffffffff`) ditandai
     karena gambar seragam/polos tidak bermakna untuk pencocokan kemiripan.
3. **Konfirmasi Near-Duplicate (Cell 10)**:
   - Kandidat pasangan memiliki jarak Hamming dHash `<= 6`.
   - Dikonfirmasi pada thumbnail grayscale `32×32`:
     *Mean Absolute Difference* (`MAD <= 12.0`) dan korelasi Pearson (`>= 0.96`).
4. **Pengelompokan Union-Find (Disjoint Set Union)**:
   - Menyatukan gambar duplikat persis dan near-duplicate ke dalam grup yang sama
     agar pembagian train/val bersifat *group-aware* dan bebas *data leakage*.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from PIL import Image

from core.config import (
    DEFAULT_DHASH_MAX_HAMMING,
    DEFAULT_IMG_SIZE,
    DEFAULT_THUMB_MAX_MAD,
    DEFAULT_THUMB_MIN_CORR,
)
from core.preprocessing import inspect_image_metadata

DEGENERATE_DHASHES: frozenset[str] = frozenset({"0" * 16, "f" * 16})


def compute_md5(data: bytes) -> str:
    """Menghitung hash MD5 dari payload byte mentah untuk deteksi duplikat persis."""
    return hashlib.md5(data).hexdigest()


def compute_dhash(img: Image.Image) -> str:
    """Menghitung dHash 64-bit (8×8 gradien horizontal) sesuai Cell 9 modul.

    Mekanisme kerja:
    1. Ubah citra menjadi grayscale (`L`) berukuran lebar 9 × tinggi 8 (bilinear).
    2. Bandingkan tiap piksel dengan piksel di sebelah kirinya (`g[:, 1:] > g[:, :-1]`).
    3. Kemas 64 bit hasil perbandingan ke representasi heksadesimal 16 karakter.
    """
    gray = np.asarray(
        img.convert("L").resize((9, 8), resample=Image.Resampling.BILINEAR),
        dtype=np.int16,
    )
    bits = (gray[:, 1:] > gray[:, :-1]).flatten()
    return np.packbits(bits).tobytes().hex()


def is_degenerate_dhash(dhash_hex: str) -> bool:
    """Mengecek apakah dHash tergolong degeneratif (seluruh bit 0 atau seluruh bit 1)."""
    return dhash_hex.lower() in DEGENERATE_DHASHES


def hamming_distance_hex(hash_a: str, hash_b: str) -> int:
    """Menghitung jarak Hamming (jumlah bit berbeda) antara dua dHash 64-bit hex."""
    return (int(hash_a, 16) ^ int(hash_b, 16)).bit_count()


def compute_thumbnail_32(img: Image.Image) -> np.ndarray:
    """Membuat thumbnail grayscale 32×32 bertipe `float32` untuk konfirmasi kemiripan."""
    return np.asarray(
        img.convert("L").resize((32, 32), resample=Image.Resampling.BILINEAR),
        dtype=np.float32,
    )


def compare_thumbnails(thumb_a: np.ndarray, thumb_b: np.ndarray) -> tuple[float, float]:
    """Menghitung Mean Absolute Difference (MAD) dan korelasi Pearson dua thumbnail.

    Tujuan: mencegah *false positive* dari dHash semata sebagaimana diterapkan pada
    Notebook Cell 10 modul.
    """
    mad = float(np.mean(np.abs(thumb_a - thumb_b)))
    flat_a = thumb_a.ravel()
    flat_b = thumb_b.ravel()
    std_a = float(np.std(flat_a))
    std_b = float(np.std(flat_b))
    if std_a < 1e-6 or std_b < 1e-6:
        corr = 1.0 if mad < 1e-6 else 0.0
    else:
        corr = float(np.corrcoef(flat_a, flat_b)[0, 1])
    return mad, corr


class UnionFind:
    """Struktur Disjoint Set Union (Union-Find) dengan path compression.

    Fungsi: mengelompokkan gambar-gambar yang saling duplikat atau near-duplicate
    secara transitif (jika A~B dan B~C, maka A, B, C masuk satu grup yang sama).
    """

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def audit_image_batch(
    items: list[tuple[str, bytes, Image.Image]],
    target_size: tuple[int, int] = DEFAULT_IMG_SIZE,
    max_hamming: int = DEFAULT_DHASH_MAX_HAMMING,
    max_mad: float = DEFAULT_THUMB_MAX_MAD,
    min_corr: float = DEFAULT_THUMB_MIN_CORR,
) -> dict[str, Any]:
    """Menjalankan audit integritas lengkap Pertemuan 1 pada sekumpulan citra.

    Parameter:
    - `items`: daftar tuple `(nama_berkas, bytes_mentah, pil_image_rgb)`.
    - `target_size`: ukuran input standar model `(150, 150)`.
    - `max_hamming`, `max_mad`, `min_corr`: ambang konfirmasi near-duplicate sesuai Cell 10.

    Mengembalikan ringkasan audit per berkas, pasangan duplikat persis (MD5),
    pasangan near-duplicate terkonfirmasi (dHash + thumbnail 32×32), dan grup Union-Find.
    """
    n = len(items)
    uf = UnionFind(n)
    records: list[dict[str, Any]] = []
    thumbs: list[np.ndarray] = []

    for idx, (name, raw_bytes, pil_img) in enumerate(items):
        meta = inspect_image_metadata(raw_bytes, target_size=target_size)
        md5_val = compute_md5(raw_bytes)
        dhash_val = compute_dhash(pil_img)
        degen = is_degenerate_dhash(dhash_val)
        thumbs.append(compute_thumbnail_32(pil_img))
        records.append(
            {
                "index": idx,
                "file": name,
                "format": meta["format"],
                "dimensi": f"{meta['width']}×{meta['height']}",
                "standar_150": meta["is_standard_size"],
                "exif_orientation": meta["exif_orientation"],
                "ukuran_kb": meta["size_kb"],
                "md5": md5_val,
                "dhash": dhash_val,
                "dhash_degeneratif": degen,
            }
        )

    exact_pairs: list[dict[str, Any]] = []
    near_pairs: list[dict[str, Any]] = []

    for i in range(n):
        for j in range(i + 1, n):
            rec_i, rec_j = records[i], records[j]
            if rec_i["md5"] == rec_j["md5"]:
                uf.union(i, j)
                exact_pairs.append(
                    {
                        "file_a": rec_i["file"],
                        "file_b": rec_j["file"],
                        "jenis": "Duplikat persis (MD5 sama)",
                        "hamming": 0,
                        "mad": 0.0,
                        "korelasi": 1.0,
                    }
                )
                continue

            # Lewati pencocokan dHash bila salah satu gambar bersifat degeneratif
            if rec_i["dhash_degeneratif"] or rec_j["dhash_degeneratif"]:
                continue

            hamming = hamming_distance_hex(rec_i["dhash"], rec_j["dhash"])
            if hamming <= max_hamming:
                mad, corr = compare_thumbnails(thumbs[i], thumbs[j])
                if mad <= max_mad and corr >= min_corr:
                    uf.union(i, j)
                    near_pairs.append(
                        {
                            "file_a": rec_i["file"],
                            "file_b": rec_j["file"],
                            "jenis": "Near-duplicate terkonfirmasi (dHash + thumbnail 32×32)",
                            "hamming": hamming,
                            "mad": round(mad, 2),
                            "korelasi": round(corr, 4),
                        }
                    )

    # Susun ID grup yang deterministik untuk setiap citra
    root_to_gid: dict[int, int] = {}
    group_members: dict[int, list[str]] = {}
    for i in range(n):
        root = uf.find(i)
        if root not in root_to_gid:
            root_to_gid[root] = len(root_to_gid) + 1
        gid = root_to_gid[root]
        records[i]["grup_id"] = f"G{gid:02d}"
        group_members.setdefault(gid, []).append(records[i]["file"])

    duplicate_groups = [
        {"grup_id": f"G{gid:02d}", "jumlah": len(files), "anggota": ", ".join(files)}
        for gid, files in group_members.items()
        if len(files) > 1
    ]

    return {
        "records": records,
        "exact_pairs": exact_pairs,
        "near_pairs": near_pairs,
        "duplicate_groups": duplicate_groups,
        "n_non_standard_size": sum(1 for r in records if not r["standar_150"]),
        "n_rotated_exif": sum(1 for r in records if r["exif_orientation"] != 1),
        "n_degenerate_dhash": sum(1 for r in records if r["dhash_degeneratif"]),
    }

