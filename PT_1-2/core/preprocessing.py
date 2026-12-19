"""Prapemrosesan citra yang konsisten dengan pipeline pelatihan di modul.

Mengacu pada Pertemuan 2 (`load_image`) dan Pertemuan 4 (`open_image` & `prepare`)
di `modul klasifikasi gambar.pdf`:
1. Orientasi EXIF diluruskan (`ImageOps.exif_transpose`) lalu dikonversi ke RGB.
2. Untuk inferensi, gambar di-decode lalu di-resize secara bilinear ke `IMG_SIZE`
   (150×150), dibulatkan dan di-clip ke `[0, 255]` sebagai `uint8`, kemudian
   dikonversi ke `float32` tetap dalam rentang `[0, 255]`.
3. Normalisasi piksel (`Rescaling(1/255)` pada Baseline CNN atau
   `mobilenet_v2.preprocess_input` pada MobileNetV2) sengaja diletakkan di dalam
   graf model Keras agar tidak terjadi ketidaksinkronan antara training dan deployment.
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from core.config import DEFAULT_IMG_SIZE, MAX_IMAGE_PIXELS

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

_TF_DECODABLE_FORMATS = frozenset({"JPEG", "PNG", "BMP", "GIF"})
_EXIF_ORIENTATION_TAG = 0x0112


def open_image(data: bytes) -> Image.Image:
    """Membuka, memvalidasi keterbacaan piksel, meluruskan EXIF, dan mengonversi ke RGB.

    Fungsi: memaksa Pillow membaca seluruh data piksel melalui `img.load()` sehingga
    berkas gambar terpotong/korup terdeteksi sejak awal sebelum masuk ke pipeline.
    """
    img = Image.open(io.BytesIO(data))
    img.load()
    return ImageOps.exif_transpose(img).convert("RGB")


def inspect_image_metadata(data: bytes, target_size: tuple[int, int] = DEFAULT_IMG_SIZE) -> dict[str, Any]:
    """Mengekstrak metadata teknis citra untuk audit integritas Pertemuan 1."""
    with Image.open(io.BytesIO(data)) as im:
        fmt = (im.format or "UNKNOWN").upper()
        width, height = im.size
        mode = im.mode
        exif_orientation = int(im.getexif().get(_EXIF_ORIENTATION_TAG, 1))
    return {
        "format": fmt,
        "width": width,
        "height": height,
        "mode": mode,
        "exif_orientation": exif_orientation,
        "is_standard_size": (height, width) == tuple(target_size),
        "size_kb": round(len(data) / 1024.0, 2),
    }


def prepare_image_for_model(
    data: bytes,
    img_size: tuple[int, int] = DEFAULT_IMG_SIZE,
    use_tensorflow: bool = True,
) -> np.ndarray:
    """Menyiapkan tensor citra `float32` `[0, 255]` berukuran `(H, W, 3)` sesuai modul.

    Mekanisme kerja (identik dengan `prepare()` di `gambar.py` dan `load_image()`
    di notebook Kaggle Pertemuan 2):
    - Jika format didukung decoder TensorFlow (`JPEG/PNG/BMP/GIF`) dan orientasi EXIF
      normal (`1`) serta TensorFlow tersedia, gambar di-decode menggunakan
      `tf.io.decode_image(..., channels=3, expand_animations=False)` dan di-resize
      dengan `tf.image.resize(..., method="bilinear")`.
    - Jika foto memiliki rotasi EXIF atau berformat WEBP (tidak didukung
      `tf.io.decode_image`), decoder Pillow (`open_image`) digunakan lebih dahulu.
    - Hasil resize dibulatkan (`round`), di-clip ke `[0, 255]`, dikonversi ke
      `uint8`, lalu dikembalikan sebagai `float32` tanpa membagi 255.
    """
    with Image.open(io.BytesIO(data)) as im:
        fmt = (im.format or "").upper()
        orientation = int(im.getexif().get(_EXIF_ORIENTATION_TAG, 1))

    if use_tensorflow:
        try:
            import tensorflow as tf

            if fmt in _TF_DECODABLE_FORMATS and orientation == 1:
                img_tensor = tf.io.decode_image(
                    data, channels=3, expand_animations=False
                )
            else:
                img_tensor = np.asarray(open_image(data), dtype=np.uint8)

            resized = tf.image.resize(img_tensor, img_size, method="bilinear")
            rounded_uint8 = tf.cast(
                tf.clip_by_value(tf.round(resized), 0, 255), tf.uint8
            )
            return tf.cast(rounded_uint8, tf.float32).numpy()
        except ImportError:
            pass

    # Fallback Pillow (digunakan untuk pratinjau prapemrosesan bila TF belum terpasang)
    pil_img = open_image(data)
    # PIL resize menerima (width, height), sedangkan img_size berformat (height, width)
    resized_pil = pil_img.resize(
        (img_size[1], img_size[0]), resample=Image.Resampling.BILINEAR
    )
    arr_uint8 = np.clip(np.round(np.asarray(resized_pil, dtype=np.float32)), 0, 255).astype(
        np.uint8
    )
    return arr_uint8.astype(np.float32)

