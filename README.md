# SafeVision — Deteksi APD Konstruksi (YOLOv8n vs YOLOv8s & Streamlit)

Aplikasi Streamlit ini mengimplementasikan seluruh materi dan kisi-kisi **Modul Praktikum Deteksi APD Konstruksi: YOLOv8n vs YOLOv8s dan Deployment SafeVision dengan Streamlit** (4 Pertemuan).

## Ringkasan Cakupan Modul

- **Pertemuan 1 (Audit Data & Leakage)**: Audit kualitas gambar & anotasi YOLO (Cell 8), distribusi bounding box per kelas & proporsi split (Cell 10), audit *exact duplicate* (MD5) dan *near-duplicate* (dHash + thumbnail 32×32 MAD) (Cell 12), serta visualisasi *ground truth* format YOLO (Cell 14).
- **Pertemuan 2 (Training Terkontrol)**: Konfigurasi eksperimen *apple-to-apple* (`training_config.json`, `seed=42`, `epochs=60`, `imgsz=640`, `batch=16`, `AdamW`, `patience=10`) antara *baseline* `YOLOv8n` dan *challenger* `YOLOv8s`.
- **Pertemuan 3 (Seleksi & Evaluasi Model)**: Penguncian model terbaik dari Validation set (`YOLOv8s`, Validation mAP50–95 = `0.5501`, Risk Recall NO-*= `0.6380`), evaluasi akhir Test set (`Test mAP50–95 = 0.4885`, Risk Recall NO-* = `0.6909`), metrik per kelas, *sensitivity check*, dan penetapan *recommended confidence* dari validation F1 curve (`0.4595` → dibulatkan `0.45`).
- **Pertemuan 4 (Deployment SafeVision)**: Antarmuka deteksi APD interaktif dengan unggah multi-foto/kamera, pengaturan `Batas keyakinan minimum` & `IoU untuk NMS`, filter 10 kelas, indikator risiko `NO-*`, serta unduh gambar beranotasi (PNG) dan hasil tabel (CSV).

## Struktur Proyek

```text
SafeVision_Deteksi APD Konstruksi
├── .github/
│   └── workflows/
│       └── streamlit-setup-check.yml   # CI otomatis setup library, verifikasi, & workflow Kaggle/YOLOv8s
├── app.py                              # Kode utama aplikasi Streamlit (SafeVision APD)
├── requirements.txt                    # Dependensi Python (headless untuk Streamlit Cloud & CI)
├── packages.txt                        # Dependensi sistem Linux (libgl1, libglib2.0-0) untuk Streamlit Cloud
├── model_info.json                     # Metadata eksperimen YOLOv8s (hasil notebook Kaggle)
├── training_config.json                # Konfigurasi training terkontrol (Cell 16)
├── best_model.pt                       # [Letakkan di sini] Checkpoint YOLOv8s hasil training Kaggle
├── core/
│   ├── constants.py                    # Definisi 10 kelas, metadata tampilan, dan batas validasi
│   ├── security.py                     # Validasi file gambar/label, sanitasi nama file & CSV
│   ├── audit.py                        # Algoritma audit YOLO, ground truth, MD5/dHash/MAD leakage
│   ├── evaluation.py                   # Perhitungan proporsi split, seleksi model, threshold F1
│   └── detector.py                     # Pemuatan aman model YOLOv8, cek class map, inferensi
├── data/                               # Tabel CSV hasil audit dan evaluasi eksperimen modul
├── scripts/
│   ├── __init__.py
│   └── train_crop_pests_yolov8s.py     # Skrip terpisah unduh dataset AgroPest-12 & training YOLOv8s
└── tests/
    ├── test_core.py                    # Pengujian unit algoritma & validasi keamanan SafeVision
    └── test_crop_pests_script.py       # Pengujian unit offline persiapan dataset AgroPest-12
```

## Catatan Penting Mengenai `best_model.pt`

File bobot hasil training **`best_model.pt`** (~22 MB, dilatih 60 epoch pada GPU Tesla T4 Kaggle menggunakan *Construction Site Safety Image Dataset Roboflow*) tidak disertakan di dalam dokumen PDF modul.

- Letakkan file `best_model.pt` hasil ekspor `ppe_streamlit_project.zip` (Pertemuan 4) pada folder yang sama dengan `app.py` untuk mengaktifkan inferensi deteksi langsung di tab **Deteksi**.
- Tanpa `best_model.pt`, seluruh fitur dokumentasi, tabel kelas, audit anotasi/leakage interaktif, dan evaluasi YOLOv8n vs YOLOv8s tetap berjalan penuh tanpa error.

## Instalasi & Cara Menjalankan Lokal

### Menggunakan Virtual Environment (`.venv`)

```powershell
# 1. Buat virtual environment (disarankan Python 3.11–3.13 sesuai modul)
python -m venv .venv

# 2. Pasang dependensi
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Jalankan pengujian unit
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 4. Jalankan aplikasi Streamlit
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Aplikasi akan tersedia pada **`http://localhost:8501`**.

## Automasi Setup & Verifikasi via GitHub Actions (Tanpa Eksekusi Lokal)

Repositori ini dilengkapi workflow [`.github/workflows/streamlit-setup-check.yml`](.github/workflows/streamlit-setup-check.yml) yang otomatis berjalan di runner `ubuntu-latest` (Python 3.12) setiap `push` / `pull_request` ke branch `main` maupun secara manual melalui **Actions → Streamlit Setup & Check → Run workflow**:

- Memasang dependensi sistem Linux headless (`libgl1`, `libglib2.0-0`) agar OpenCV & Ultralytics berjalan tanpa error `libGL.so.1`.
- Memasang `torch` & `torchvision` versi CPU serta seluruh library di `requirements.txt` (termasuk `ultralytics`, `streamlit`, `kagglehub`, dan `pyyaml`), lalu memverifikasi integritasnya dengan `pip check`.
- Memeriksa sintaks seluruh modul (`app.py`, `core/`, `scripts/`, `tests/`), memverifikasi import seluruh library inti, dan menjalankan seluruh pengujian unit (`unittest`).
- Pada pemicu manual (`workflow_dispatch`), tersedia opsi:
  - `download_dataset` (default `true`): mengunduh & mengaudit dataset Kaggle AgroPest-12 via `kagglehub`, lalu mengunggah `dataset_summary.json` & `data_crop_pests.yaml` sebagai artifact `crop-pests-yolov8s-output`.
  - `run_training` (default `false`), `epochs`, dan `imgsz`: menjalankan training `YOLOv8s` di CI (disarankan 1–3 epoch untuk *smoke test* CPU) dan mengunggah bobot hasil training (`best.pt`) sebagai artifact.
  - GitHub Secrets opsional (`KAGGLE_USERNAME`, `KAGGLE_KEY`, atau `KAGGLE_API_TOKEN`) otomatis diteruskan bila dikonfigurasi; untuk dataset publik, unduhan tetap berjalan meski secrets belum diisi.

## Skrip Terpisah Dataset Kaggle AgroPest-12 (`YOLOv8s` Object Detection)

Untuk eksperimen deteksi hama tanaman menggunakan dataset Kaggle **`rupankarmajumdar/crop-pests-dataset`** (*AgroPest-12*, format bounding box YOLO) tanpa memengaruhi aplikasi SafeVision APD, gunakan skrip terpisah `scripts/train_crop_pests_yolov8s.py`:

```bash
# 1. Unduh dataset via kagglehub, buat data_crop_pests.yaml ber-path absolut, & audit split
python scripts/train_crop_pests_yolov8s.py --download-only

# 2. Training penuh YOLOv8s Object Detection (disarankan pada lingkungan GPU Kaggle/Colab)
python scripts/train_crop_pests_yolov8s.py --epochs 60 --imgsz 640 --batch 16
```

Hasil konfigurasi `data_crop_pests.yaml`, ringkasan audit `dataset_summary.json`, dan bobot model (`weights/best.pt`) tersimpan pada folder `runs/crop_pests_yolov8s/` (diabaikan oleh Git sesuai `.gitignore`).

## Catatan Deployment ke Streamlit Community Cloud (`share.streamlit.io`)

> **Penting:** GitHub Actions hanya berjalan di server CI sementara dan **tidak** menginstal library ke container `share.streamlit.io`. Streamlit Community Cloud memasang seluruh dependensi secara mandiri dari file `requirements.txt` dan `packages.txt` pada root repositori GitHub Anda.

Repositori ini sudah dikonfigurasi agar langsung siap di-deploy ke `share.streamlit.io`:
- `requirements.txt` menggunakan **`ultralytics-opencv-headless==8.4.210`** (bebas error GUI/X11 dan kompatibel dengan `uv` maupun `pip` di Streamlit Cloud).
- `packages.txt` mencantumkan **`libgl1`** dan **`libglib2.0-0`** untuk dependensi sistem Linux headless.
- Saat deploy di `share.streamlit.io`, buka **Advanced settings** lalu pilih **Python 3.12**, dan pastikan file `requirements.txt` + `packages.txt` sudah ter-push ke branch `main`. Jika aplikasi sudah terlanjur di-deploy sebelumnya, klik **Manage app → ⋮ → Reboot app** (atau *Delete & redeploy* jika versi Python perlu diganti ke 3.12).
