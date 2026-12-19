# SceneSense — Aplikasi Streamlit Klasifikasi Citra Pemandangan

Aplikasi web interaktif berbasis **Python & Streamlit** yang mengimplementasikan materi dan kisi-kisi pembelajaran dari:
- `modul klasifikasi gambar.pdf` (*Modul Praktikum Klasifikasi Citra Pemandangan — Intel Image Classification: Pertemuan 1–4*)
- `5_6061925891070501592.pdf` (*Panduan Menjalankan Aplikasi Streamlit & Verifikasi Model*)

## Pemetaan Materi Modul ke Komponen Aplikasi

| Pertemuan & Materi Modul | Implementasi di Aplikasi | Berkas Utama |
|---|---|---|
| **Pertemuan 1** — EDA 6 kelas, audit dimensi/korup, duplikat persis **MD5**, **dHash 64-bit (8×8)**, konfirmasi thumbnail **32×32** (`MAD <= 12.0`, `korelasi >= 0.96`), pengelompokan **Union-Find** | Tab **Audit Integritas & Prapemrosesan** + Tab **Kategori & Dataset** | `core/integrity.py`, `core/charts.py` |
| **Pertemuan 2** — Prapemrosesan konsisten (`EXIF transpose` → `RGB` → `resize bilinear 150×150` → `uint8` → `float32 [0, 255]`, normalisasi di dalam model) & **Baseline CNN** | Pipeline prapemrosesan otomatis + pratinjau tensor sebelum/sesudah resize + ringkasan arsitektur Baseline CNN | `core/preprocessing.py`, `app.py` |
| **Pertemuan 3** — **MobileNetV2 (Transfer Learning + Fine-Tuning)**, pembekuan `BatchNormalization`, seleksi berbasis **Validation Macro F1** | Tab **Tentang Model & Evaluasi** (perbandingan Baseline CNN vs MobileNetV2 TL+FT) | `core/config.py`, `core/charts.py` |
| **Pertemuan 4** — Evaluasi uji penuh vs uji bersih (16 duplikat train-test), confusion matrix, analisis kesalahan (`glacier ↔ mountain`, `buildings ↔ street`), serta aplikasi **SceneSense** (`assess_prediction`, unggah tunggal/batch, kamera, ekspor CSV) | Tab **Klasifikasi** + Tab **Tentang Model & Evaluasi** + diagnostik `cek_model.py` | `app.py`, `core/inference.py`, `cek_model.py` |

## Struktur Direktori Proyek

```text
PT_1-2/
├── app.py                # Entry point aplikasi Streamlit SceneSense
├── cek_model.py          # Skrip diagnostik lokal artefak model & versi TF/Keras
├── requirements.txt      # Dependensi minimal terverifikasi
├── README.md             # Dokumentasi instalasi, konfigurasi, dan penggunaan
├── core/
│   ├── __init__.py
│   ├── config.py         # Konfigurasi, metadata 6 kelas, batas keamanan, data acuan modul
│   ├── security.py       # Validasi berkas, anti decompression bomb, sanitasi HTML/CSV, path guard
│   ├── preprocessing.py  # open_image() & prepare_image_for_model() sesuai load_image() modul
│   ├── integrity.py      # MD5, dHash 64-bit, konfirmasi thumbnail 32×32, Union-Find
│   ├── inference.py      # Pemuatan model aman (safe_mode), cek versi, verify_model_contract, assess_prediction
│   └── charts.py         # Visualisasi Plotly (probabilitas, perbandingan model, confusion matrix, EDA)
└── tests/
    └── test_core.py      # Unit test algoritma modul & kontrol keamanan
```

## Instalasi & Menjalankan Secara Lokal

1. **Buat dan aktifkan virtual environment** (Windows PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Pasang dependensi**:
   ```powershell
   pip install -r requirements.txt
   ```

3. **Penempatan artefak model (untuk mengaktifkan inferensi di Tab 1)**:
   - Jalankan notebook Kaggle sesuai Pertemuan 1–4 hingga mengekspor `streamlit_export.zip`.
   - Ekstrak dan letakkan **`best_model.keras`** dan **`model_info.json`** di folder yang sama dengan `app.py`.
   - Verifikasi kesiapan artefak dengan:
     ```powershell
     python cek_model.py
     ```
   - *Catatan:* Apabila `best_model.keras` belum ditempatkan di folder proyek, aplikasi tetap berjalan dengan jujur tanpa memalsukan prediksi (Tab Audit Integritas, Prapemrosesan, Kategori & Dataset, serta Evaluasi Acuan Modul tetap berfungsi penuh).

4. **Jalankan pengujian unit**:
   ```powershell
   python -m unittest discover -s tests -v
   ```

5. **Jalankan aplikasi Streamlit**:
   ```powershell
   streamlit run app.py
   ```
   Akses melalui browser di `http://localhost:8501`.

## Konfigurasi Opsional (Environment Variables)

Tidak ada API key atau kredensial yang dibutuhkan maupun ditulis keras (*hardcoded*). Batas keamanan unggahan dapat disesuaikan lewat variabel lingkungan bila diperlukan:
- `SCENESENSE_MAX_FILE_MB` (default: `10`, rentang `1–50`)
- `SCENESENSE_MAX_BATCH_FILES` (default: `50`, rentang `1–200`)
- `SCENESENSE_MAX_IMAGE_PIXELS` (default: `25000000`)

## Praktik Keamanan yang Diterapkan

- Validasi payload gambar berbasis isi aktual/header Pillow (`JPEG/PNG/WEBP`), batas ukuran berkas, batas jumlah batch, serta pembatasan piksel (`Image.MAX_IMAGE_PIXELS`) untuk mitigasi *decompression bomb*.
- Sanitasi nama berkas, *HTML escaping* pada komponen kartu kustom, dan netralisasi awalan formula (`=`, `+`, `-`, `@`) pada ekspor CSV untuk mitigasi *CSV Formula Injection* (CWE-1236).
- Pemuatan model lokal dibatasi di dalam direktori proyek (`resolve_safe_local_path`), menggunakan `compile=False` dan `safe_mode=True` (Keras 3), serta validasi skema `model_info.json`.
- Penanganan kesalahan tanpa menampilkan *stack trace* atau path sistem internal ke antarmuka pengguna.

> Mekanisme di atas dirancang sesuai profil risiko aplikasi lokal; tidak ada jaminan mutlak bahwa aplikasi bebas dari seluruh kerentanan, terutama jika diekspos ke jaringan publik tanpa lapisan autentikasi dan *reverse proxy*.

