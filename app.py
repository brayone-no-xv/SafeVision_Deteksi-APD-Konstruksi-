"""
SafeVision – Deteksi APD & Keselamatan Konstruksi.

Aplikasi Streamlit yang mengimplementasikan seluruh kisi-kisi Modul Praktikum
Deteksi APD Konstruksi (YOLOv8n vs YOLOv8s dan Deployment SafeVision):
- Pertemuan 1: Audit kualitas dataset, distribusi kelas, audit data leakage
  (MD5, dHash, thumbnail MAD), dan visualisasi ground truth format YOLO.
- Pertemuan 2: Protokol training terkontrol YOLOv8n (baseline) vs YOLOv8s (challenger).
- Pertemuan 3: Seleksi & penguncian model pada validation set, evaluasi test set,
  metrik per kelas, sensitivity check, dan penetapan recommended confidence.
- Pertemuan 4: Antarmuka deployment SafeVision untuk inferensi deteksi APD.

Jalankan:
    python -m streamlit run app.py
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st
import kagglehub


from core.audit import (
    audit_yolo_annotation,
    compare_image_leakage,
    draw_yolo_ground_truth,
)
from core.constants import (
    EXPECTED_CLASS_NAMES,
    INFO_PATH,
    MAX_BATCH_FILES,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_MB,
    MODEL_PATH,
    RISK_CLASSES,
    get_display_meta,
)
from core.detector import (
    ModelLoadStatus,
    analyze_image,
    export_detections_to_csv_bytes,
    image_to_png_bytes,
    load_yolo_model_safe,
)
from core.evaluation import (
    compute_risk_recall_summary,
    compute_split_proportions,
    load_experiment_artifacts,
    pivot_class_distribution,
    round_slider_confidence,
    select_best_model_from_validation,
)
from core.security import (
    InputValidationError,
    sanitize_filename,
    validate_and_open_image,
    validate_label_text_bytes,
)

# Download latest version
path = kagglehub.dataset_download("rupankarmajumdar/crop-pests-dataset")
print("Path to dataset files:", path)

# ---------------------------------------------------------------------------
# Konfigurasi halaman & gaya antarmuka (sesuai SafeVision app.py Cell 36)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SafeVision – Deteksi APD Konstruksi",
    page_icon="⚠️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS statis murni tanpa interpolasi input pengguna untuk mencegah XSS.
st.markdown(
    """
    <style>
    .block-container {max-width: 1250px; padding-top: 1.4rem;}
    .hero {
        padding: 1.35rem 1.55rem;
        border-radius: 20px;
        background: linear-gradient(120deg, #0f766e, #0369a1 55%, #1d4ed8);
        color: white;
        margin-bottom: 1rem;
    }
    .hero h1 {margin: 0; color: white; font-size: 2rem;}
    .hero p {margin: 0.35rem 0 0; color: rgba(255, 255, 255, 0.9);}
    .foot {opacity: 0.65; text-align: center; font-size: 0.82rem; margin-top: 2rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cache artefak eksperimen & model (invalidasi otomatis berdasarkan mtime)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_experiment_artifacts(info_mtime: float) -> dict[str, object]:
    """Memuat metadata eksperimen dan tabel CSV hasil audit/evaluasi modul."""
    _ = info_mtime  # Parameter kunci cache agar muat ulang jika model_info.json berubah.
    return load_experiment_artifacts()


@st.cache_resource(show_spinner="Memuat model deteksi...")
def cached_model_status(model_exists: bool, model_mtime: float, info_mtime: float) -> ModelLoadStatus:
    """
    Memuat checkpoint lokal `best_model.pt` dengan caching resource Streamlit.

    Cache otomatis diinvalidasi apabila file `best_model.pt` baru diletakkan atau diperbarui
    di direktori proyek (terdeteksi melalui `model_exists` dan `model_mtime`).
    """
    _ = (model_exists, model_mtime, info_mtime)
    artifacts = cached_experiment_artifacts(info_mtime)
    return load_yolo_model_safe(
        model_path=MODEL_PATH,
        model_info=artifacts["model_info"],  # type: ignore[arg-type]
    )


def _get_file_mtime(path: Path) -> float:
    """Mengembalikan timestamp modifikasi berkas atau 0.0 jika berkas belum ada."""
    try:
        return path.stat().st_mtime if path.is_file() else 0.0
    except OSError:
        return 0.0


# ---------------------------------------------------------------------------
# Pemuatan artefak utama secara aman
# ---------------------------------------------------------------------------
if not INFO_PATH.is_file():
    st.error("File metadata eksperimen `model_info.json` belum ditemukan.")
    st.markdown(
        "Letakkan **model_info.json** dan **best_model.pt** di folder yang sama dengan `app.py`."
    )
    st.stop()

try:
    info_mtime = _get_file_mtime(INFO_PATH)
    artifacts = cached_experiment_artifacts(info_mtime)
    info: dict = artifacts["model_info"]  # type: ignore[assignment]
except Exception:
    st.error(
        "Gagal membaca artefak eksperimen. Periksa integritas `model_info.json` "
        "dan file CSV di folder `data/`."
    )
    st.stop()

model_exists = MODEL_PATH.is_file()
model_mtime = _get_file_mtime(MODEL_PATH)
model_status = cached_model_status(model_exists, model_mtime, info_mtime)

CLASS_NAMES: list[str] = model_status.class_names or list(EXPECTED_CLASS_NAMES)
CLASS_ID_TO_NAME: dict[int, str] = model_status.class_id_to_name
NAME_TO_CLASS_ID: dict[str, int] = model_status.name_to_class_id

# Nilai awal confidence berasal dari validation F1 curve (0.4595 -> dibulatkan 0.45).
DEFAULT_CONF = round_slider_confidence(float(info.get("recommended_conf", 0.35)))


# ---------------------------------------------------------------------------
# Sidebar — Pengaturan deteksi, ringkasan model, dan cara pakai (app.py Cell 36)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚠️ SafeVision")
    st.caption("Deteksi APD dan objek keselamatan konstruksi")

    st.markdown("### Pengaturan deteksi")
    conf = st.slider(
        "Batas keyakinan minimum",
        min_value=0.10,
        max_value=0.90,
        value=DEFAULT_CONF,
        step=0.05,
        help="Nilai awal berasal dari kurva F1 pada validation set. Anda tetap dapat mengubahnya untuk eksplorasi.",
    )
    iou = st.slider(
        "IoU untuk NMS",
        min_value=0.20,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Mengatur penyaringan kotak prediksi yang saling tumpang tindih; ini berbeda dari IoU evaluasi mAP.",
    )

    with st.expander("Pilih kelas yang ditampilkan"):
        selected_names = st.multiselect(
            "Kelas",
            options=CLASS_NAMES,
            default=CLASS_NAMES,
            format_func=lambda x: f"{get_display_meta(x)['emoji']} {get_display_meta(x)['label']}",
        )
    selected_ids = [NAME_TO_CLASS_ID[name] for name in selected_names if name in NAME_TO_CLASS_ID]
    if not selected_ids:
        st.warning("Pilih minimal satu kelas agar deteksi dijalankan.")

    st.markdown("### Model")
    st.write(f"**{info.get('model_name', MODEL_PATH.stem)}**")
    if model_status.available:
        st.success("Checkpoint `best_model.pt` aktif & class map terverifikasi.")
    else:
        st.warning("`best_model.pt` belum termuat (mode dokumentasi & audit aktif).")

    st.metric("Validation mAP50-95", f"{float(info.get('val_map50_95', float('nan'))):.3f}")
    st.metric("Test mAP50-95", f"{float(info.get('test_map50_95', float('nan'))):.3f}")
    if "val_risk_recall" in info:
        st.metric("Val recall kelas NO-*", f"{float(info['val_risk_recall']):.3f}")
    st.caption(f"Input {int(info.get('imgsz', 640))} px · {len(CLASS_NAMES)} kelas")

    st.markdown("### Cara pakai")
    st.markdown(
        "1. Unggah satu atau beberapa foto, atau gunakan kamera.\n"
        "2. Periksa kotak deteksi dan skor keyakinan.\n"
        "3. Lihat ringkasan objek dan indikator APD.\n"
        "4. Unduh gambar beranotasi atau CSV bila diperlukan."
    )


# ---------------------------------------------------------------------------
# Hero Header & Disclaimer Keselamatan (app.py Cell 36)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>⚠️ SafeVision</h1>
        <p>Deteksi perlengkapan keselamatan, pekerja, kendaraan, dan objek terkait pada area konstruksi.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(
    "Aplikasi ini adalah alat bantu deteksi visual. Tidak adanya label pelanggaran "
    "tidak membuktikan bahwa kondisi lapangan sepenuhnya aman."
)

if model_status.version_warning:
    st.warning(model_status.version_warning)


# ---------------------------------------------------------------------------
# Navigasi Tab Utama (Selaras dengan Pertemuan 1–4 Modul Praktikum)
# ---------------------------------------------------------------------------
tab_detect, tab_classes, tab_audit, tab_eval, tab_model = st.tabs(
    [
        "🔍 Deteksi",
        "📋 Kelas",
        "🧪 Audit Data & Leakage",
        "📈 Evaluasi Model",
        "📊 Tentang Model",
    ]
)


# ===========================================================================
# TAB 1: DETEKSI APD (Pertemuan 4 — SafeVision Core)
# ===========================================================================
with tab_detect:
    if not model_status.available:
        st.error(model_status.error_message or "File model `best_model.pt` belum lengkap.")
        st.info(
            "Untuk menjalankan inferensi deteksi APD secara langsung:\n"
            "1. Jalankan notebook eksperimen pada Kaggle (Pertemuan 1–4) untuk melatih YOLOv8s "
            "dan menghasilkan paket `ppe_streamlit_project.zip`.\n"
            "2. Ekstrak file **`best_model.pt`** (sekitar 22 MB) ke direktori yang sama dengan `app.py`.\n"
            "3. Muat ulang halaman ini — SafeVision otomatis memverifikasi kesesuaian 10 kelas "
            "dan mengaktifkan inferensi.\n\n"
            "Demi keamanan sistem, unggahan file model `.pt` melalui browser dinonaktifkan "
            "untuk mencegah risiko deserialisasi berkas tidak tepercaya. Sementara itu, Anda tetap "
            "dapat mengeksplorasi tab **Kelas**, **Audit Data & Leakage**, **Evaluasi Model**, dan **Tentang Model**."
        )
    else:
        source = st.radio(
            "Sumber gambar",
            ["📁 Upload file", "📷 Kamera"],
            horizontal=True,
            label_visibility="collapsed",
        )
        items: list[tuple[str, bytes]] = []

        if source.startswith("📁"):
            uploaded = st.file_uploader(
                f"Seret atau pilih foto (JPG/PNG/WEBP, maksimum {MAX_UPLOAD_MB} MB per file, "
                f"maksimum {MAX_BATCH_FILES} file). Boleh lebih dari satu.",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=True,
            )
            if uploaded and len(uploaded) > MAX_BATCH_FILES:
                st.warning(
                    f"Jumlah file melebihi batas {MAX_BATCH_FILES} foto per sesi. "
                    f"Hanya {MAX_BATCH_FILES} foto pertama yang diproses."
                )
                uploaded = uploaded[:MAX_BATCH_FILES]

            for file in uploaded or []:
                safe_name = sanitize_filename(file.name)
                data = file.getvalue()
                if len(data) > MAX_UPLOAD_BYTES:
                    st.warning(
                        f"File `{safe_name}` lebih besar dari {MAX_UPLOAD_MB} MB dan dilewati."
                    )
                    continue
                items.append((safe_name, data))
        else:
            shot = st.camera_input("Ambil foto area kerja")
            if shot is not None:
                shot_bytes = shot.getvalue()
                if len(shot_bytes) > MAX_UPLOAD_BYTES:
                    st.warning(f"Foto kamera melebihi batas {MAX_UPLOAD_MB} MB dan dilewati.")
                else:
                    items.append(("foto_kamera.jpg", shot_bytes))

        if not items:
            st.info("Unggah foto area konstruksi untuk memulai deteksi.")
        elif not selected_ids:
            st.info("Pilih minimal satu kelas pada sidebar.")
        else:
            all_rows: list[pd.DataFrame] = []
            total_counts: Counter = Counter()
            total_risks: Counter = Counter()
            processed_count = 0
            imgsz = int(info.get("imgsz", 640))

            for idx, (safe_name, data) in enumerate(items, start=1):
                try:
                    image = validate_and_open_image(data, filename=safe_name)
                except InputValidationError as exc:
                    st.warning(str(exc))
                    continue

                with st.spinner(f"Menganalisis {safe_name}..."):
                    try:
                        annotated, df = analyze_image(
                            model=model_status.model,
                            image=image,
                            conf=conf,
                            iou=iou,
                            selected_ids=selected_ids,
                            imgsz=imgsz,
                            class_id_to_name=CLASS_ID_TO_NAME,
                        )
                    except Exception:
                        # Jangan mengekspos traceback atau path internal sistem ke antarmuka.
                        st.error(f"Deteksi untuk `{safe_name}` gagal diproses.")
                        continue

                processed_count += 1
                if not df.empty:
                    counts = Counter(df["kelas"].tolist())
                    total_counts.update(counts)
                    for risk in RISK_CLASSES:
                        total_risks[risk] += counts.get(risk, 0)
                    df.insert(0, "file", safe_name)
                    all_rows.append(df)
                else:
                    counts = Counter()

                st.markdown(f"### {idx}. {safe_name}")
                left, right = st.columns([1.35, 1], gap="large")
                with left:
                    st.image(annotated, width="stretch", alt=f"Hasil deteksi untuk {safe_name}")
                    st.download_button(
                        "⬇️ Unduh gambar beranotasi",
                        data=image_to_png_bytes(annotated),
                        file_name=f"deteksi_{Path(safe_name).stem}.png",
                        mime="image/png",
                        key=f"img_{idx}_{safe_name}",
                        width="stretch",
                    )

                with right:
                    st.metric("Jumlah objek terdeteksi", int(sum(counts.values())))
                    if counts:
                        for cls_name, count in counts.most_common():
                            meta_item = get_display_meta(cls_name)
                            st.markdown(
                                f"- {meta_item['emoji']} **{meta_item['label']}**: {count}"
                            )
                    else:
                        st.info("Tidak ada objek yang melewati batas keyakinan saat ini.")

                    image_risks = {r: counts.get(r, 0) for r in RISK_CLASSES if counts.get(r, 0) > 0}
                    if image_risks:
                        labels = ", ".join(
                            f"{get_display_meta(k)['label']} ({v})"
                            for k, v in sorted(image_risks.items())
                        )
                        st.warning(f"**Indikator yang perlu diperiksa:** {labels}")
                    else:
                        st.info(
                            "Tidak ada label `NO-*` yang terdeteksi pada threshold saat ini. "
                            "Ini bukan bukti bahwa kondisi pasti aman."
                        )

                    if not df.empty:
                        show_df = df[["label", "confidence", "x1", "y1", "x2", "y2"]].copy()
                        show_df["confidence"] = (show_df["confidence"] * 100).round(1).astype(str) + "%"
                        with st.expander("Lihat detail setiap deteksi"):
                            st.dataframe(show_df, width="stretch", hide_index=True)

                st.divider()

            if len(items) > 1:
                st.markdown("## Ringkasan seluruh gambar")
                m1, m2, m3 = st.columns(3)
                m1.metric("Gambar berhasil dianalisis", processed_count)
                m2.metric("Total objek terdeteksi", int(sum(total_counts.values())))
                m3.metric("Indikator NO-*", int(sum(total_risks.values())))
                if all_rows:
                    combined = pd.concat(all_rows, ignore_index=True)
                    st.download_button(
                        "⬇️ Unduh seluruh hasil (CSV)",
                        data=export_detections_to_csv_bytes(combined),
                        file_name="hasil_deteksi_ppe.csv",
                        mime="text/csv",
                        width="stretch",
                    )


# ===========================================================================
# TAB 2: KELAS & FORMAT ANOTASI YOLO (Pertemuan 1 & 4)
# ===========================================================================
with tab_classes:
    st.markdown("### Kelas yang dikenali model")
    st.write(
        "Model dilatih pada 10 kelas asli dataset. Nama Indonesia hanya memudahkan pembacaan antarmuka."
    )
    class_rows = []
    for cls_id, name in enumerate(CLASS_NAMES):
        meta_item = get_display_meta(name)
        class_rows.append(
            {
                "class_id": cls_id,
                "Kelas dataset": name,
                "Tampilan": f"{meta_item['emoji']} {meta_item['label']}",
                "Indikator risiko": "Ya" if name in RISK_CLASSES else "Tidak",
            }
        )
    st.dataframe(pd.DataFrame(class_rows), width="stretch", hide_index=True)

    st.info(
        "**Catatan interpretasi deteksi objek (Pertemuan 1 & 4):**\n"
        "- Berbeda dari *image classification* (1 label per gambar), *object detection* memprediksi "
        "jenis objek sekaligus lokasinya melalui *bounding box*.\n"
        "- Satu baris label YOLO berisi `class_id x_center y_center width height` pada skala **0–1** "
        "agar tidak bergantung pada resolusi gambar.\n"
        "- Satu pekerja dapat menghasilkan beberapa deteksi sekaligus (misalnya `Person`, `Safety Vest`, "
        "dan `NO-Hardhat`), sehingga jumlah deteksi tidak sama dengan jumlah orang."
    )


# ===========================================================================
# TAB 3: AUDIT DATA & LEAKAGE (Pertemuan 1 — Cell 8, 10, 12, 14)
# ===========================================================================
with tab_audit:
    audit_df: pd.DataFrame = artifacts["dataset_audit"]  # type: ignore[assignment]
    class_dist_df: pd.DataFrame = artifacts["class_distribution"]  # type: ignore[assignment]

    st.markdown("### 1. Ringkasan Audit Kualitas Dataset (Cell 8)")
    st.write(
        "Audit memeriksa gambar rusak, ukuran citra, pasangan gambar-label, jumlah kolom, "
        "`class_id`, koordinat dasar, *bounding box* keluar batas, serta duplikasi kotak. "
        "Error kritis (`corrupt_images`, `orphan_labels`, `bad_rows`) harus bernilai 0 sebelum training."
    )
    st.dataframe(audit_df, width="stretch", hide_index=True)
    st.caption(
        "Seluruh citra pada ketiga split beresolusi dominan `640×640`. "
        "Missing/empty label diperlakukan sebagai kandidat *background image*, bukan error otomatis."
    )

    st.markdown("### 2. Distribusi Instance Bounding Box & Proporsi Split (Cell 10)")
    col_prop, col_leak = st.columns(2, gap="large")
    with col_prop:
        split_prop_df = compute_split_proportions(audit_df)
        st.markdown("**Proporsi gambar dan bounding box per split**")
        st.dataframe(
            split_prop_df.style.format({"image_share_%": "{:.2f}", "box_share_%": "{:.2f}"}),
            width="stretch",
            hide_index=True,
        )
    with col_leak:
        st.markdown("**Hasil Audit Data Leakage Lintas Split (Cell 12)**")
        l1, l2 = st.columns(2)
        l1.metric("Grup Exact Duplicate (MD5)", int(info.get("exact_cross_split_groups", 0)))
        l2.metric("Kandidat Near-Duplicate", int(info.get("near_duplicate_candidates", 0)))
        l3, l4 = st.columns(2)
        l3.metric(
            "Validation resmi / bersih",
            f"{int(info.get('val_images_official', 114))} / {int(info.get('val_images_evaluated', 114))}",
        )
        l4.metric(
            "Test resmi / bersih",
            f"{int(info.get('test_images_official', 82))} / {int(info.get('test_clean_images', 82))}",
        )

    pivot_df = pivot_class_distribution(class_dist_df)
    st.markdown("**Distribusi bounding box per kelas dan split**")
    st.dataframe(pivot_df, width="stretch")
    st.bar_chart(pivot_df)

    st.divider()
    st.markdown("### 3. Utilitas Interaktif Audit Anotasi YOLO & Ground Truth (Cell 8 & Cell 14)")
    st.write(
        "Unggah satu gambar dan satu file anotasi `.txt` berformat YOLO untuk memvalidasi baris "
        "anotasi dan memvisualisasikan *ground truth bounding box*."
    )
    up_col1, up_col2 = st.columns(2)
    with up_col1:
        gt_img_file = st.file_uploader(
            "Gambar sampel (JPG/PNG/WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            key="gt_image_uploader",
        )
    with up_col2:
        gt_txt_file = st.file_uploader(
            "File label YOLO (.txt)",
            type=["txt"],
            key="gt_label_uploader",
        )

    if gt_img_file is not None and gt_txt_file is not None:
        try:
            gt_img_name = sanitize_filename(gt_img_file.name)
            gt_txt_name = sanitize_filename(gt_txt_file.name, fallback="label.txt")
            gt_image = validate_and_open_image(gt_img_file.getvalue(), filename=gt_img_name)
            label_text = validate_label_text_bytes(gt_txt_file.getvalue(), filename=gt_txt_name)
            audit_res = audit_yolo_annotation(
                label_text=label_text,
                num_classes=len(CLASS_NAMES),
                label_name=gt_txt_name,
            )

            a1, a2, a3, a4 = st.columns(4)
            a1.metric("Resolusi", f"{gt_image.width}×{gt_image.height}")
            a2.metric("Valid boxes", len(audit_res.valid_boxes))
            a3.metric("Bad rows (kritis)", len(audit_res.bad_rows))
            a4.metric("Duplicate boxes", len(audit_res.duplicate_boxes))

            if audit_res.is_empty_background:
                st.info("File label kosong: diperlakukan sebagai kandidat *background image*.")
            if audit_res.bad_rows:
                st.error("Ditemukan masalah data kritis (`bad_rows`) pada anotasi:")
                st.dataframe(pd.DataFrame(audit_res.bad_rows), width="stretch", hide_index=True)
            if audit_res.duplicate_boxes:
                st.warning("Ditemukan duplikasi bounding box:")
                st.dataframe(
                    pd.DataFrame(audit_res.duplicate_boxes), width="stretch", hide_index=True
                )

            gt_vis = draw_yolo_ground_truth(gt_image, audit_res.valid_boxes, CLASS_NAMES)
            st.image(
                gt_vis,
                caption=f"Visualisasi Ground Truth YOLO — {gt_img_name}",
                width="stretch",
            )
        except InputValidationError as exc:
            st.warning(str(exc))
        except Exception:
            st.error("Gagal memproses audit anotasi dan visualisasi ground truth.")

    st.divider()
    st.markdown("### 4. Utilitas Interaktif Uji Leakage Dua Gambar (Cell 12)")
    st.write(
        "Memeriksa apakah dua gambar merupakan *exact duplicate* (MD5 identik) atau kandidat "
        "*near-duplicate* menggunakan algoritma modul: **dHash 64-bit (`Hamming ≤ 2`)** dan "
        "**Thumbnail 32×32 grayscale (`MAD ≤ 3,0`)**."
    )
    lk_col1, lk_col2 = st.columns(2)
    with lk_col1:
        leak_file_a = st.file_uploader(
            "Gambar A (mis. dari split train)",
            type=["jpg", "jpeg", "png", "webp"],
            key="leak_img_a",
        )
    with lk_col2:
        leak_file_b = st.file_uploader(
            "Gambar B (mis. dari split valid/test)",
            type=["jpg", "jpeg", "png", "webp"],
            key="leak_img_b",
        )

    if leak_file_a is not None and leak_file_b is not None:
        try:
            bytes_a = leak_file_a.getvalue()
            bytes_b = leak_file_b.getvalue()
            img_a = validate_and_open_image(bytes_a, filename=sanitize_filename(leak_file_a.name))
            img_b = validate_and_open_image(bytes_b, filename=sanitize_filename(leak_file_b.name))
            cmp_res = compare_image_leakage(bytes_a, img_a, bytes_b, img_b)

            if cmp_res.is_exact_duplicate:
                st.error(cmp_res.status_label)
            elif cmp_res.is_near_duplicate_candidate:
                st.warning(cmp_res.status_label)
            else:
                st.success(cmp_res.status_label)

            r1, r2, r3 = st.columns(3)
            r1.metric("MD5 Identik", "Ya" if cmp_res.is_exact_duplicate else "Tidak")
            r2.metric("dHash Hamming Distance", f"{cmp_res.hamming_distance} (batas ≤ 2)")
            r3.metric("Thumbnail 32×32 MAD", f"{cmp_res.thumbnail_mad:.3f} (batas ≤ 3.0)")
        except InputValidationError as exc:
            st.warning(str(exc))
        except Exception:
            st.error("Gagal membandingkan kedua gambar.")


# ===========================================================================
# TAB 4: EVALUASI YOLOv8n vs YOLOv8s (Pertemuan 2 & 3)
# ===========================================================================
with tab_eval:
    train_cfg: dict = artifacts["training_config"]  # type: ignore[assignment]
    val_comp_df: pd.DataFrame = artifacts["val_comparison"]  # type: ignore[assignment]
    val_pc_df: pd.DataFrame = artifacts["val_per_class"]  # type: ignore[assignment]
    test_comp_df: pd.DataFrame = artifacts["test_comparison"]  # type: ignore[assignment]
    test_pc_df: pd.DataFrame = artifacts["test_per_class"]  # type: ignore[assignment]

    st.markdown("### 1. Protokol Training Terkontrol (Pertemuan 2 — Cell 16)")
    st.write(
        "YOLOv8n digunakan sebagai *baseline* ringan dan YOLOv8s sebagai *challenger* dengan "
        "kapasitas lebih besar. Seluruh parameter training dibuat identik (*apple-to-apple*) "
        "dengan `seed=42`, `deterministic=True`, `epochs=60`, `imgsz=640`, `batch=16`, "
        "`optimizer=AdamW`, `lr0=0.001`, dan *early stopping* `patience=10`."
    )
    with st.expander("Lihat konfigurasi training lengkap (`training_config.json`)"):
        st.json(train_cfg, expanded=True)

    st.markdown("### 2. Seleksi & Penguncian Model pada Validation Set (Pertemuan 3 — Cell 22 & 23)")
    ranked_val, locked_model_name = select_best_model_from_validation(val_comp_df)
    st.success(
        f"**MODEL TERKUNCI: {locked_model_name}** · Validation mAP50–95 = "
        f"`{float(info.get('val_map50_95', 0.5501)):.4f}` "
        "(diurutkan berdasarkan `mAP50-95` tertinggi, lalu `Risk Recall (NO-*)`, lalu `Inference ms/image`). "
        "Test set belum digunakan pada tahap pemilihan model."
    )
    st.dataframe(
        ranked_val.style.format(
            {
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "Mean F1": "{:.4f}",
                "mAP50": "{:.4f}",
                "mAP75": "{:.4f}",
                "mAP50-95": "{:.4f}",
                "Risk Recall (NO-*)": "{:.4f}",
                "Risk Classes Evaluated": "{:.0f}",
                "Params": "{:,}",
                "Model MB": "{:.1f}",
                "Train min": "{:.1f}",
                "Inference ms/image": "{:.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    val_chart_df = ranked_val.set_index("Model")[
        ["Precision", "Recall", "mAP50", "mAP50-95", "Risk Recall (NO-*)"]
    ]
    st.markdown("**Perbandingan Validation — Baseline (YOLOv8n) vs Challenger (YOLOv8s)**")
    st.bar_chart(val_chart_df)

    val_risk_mean, val_risk_present = compute_risk_recall_summary(val_pc_df)
    with st.expander(
        f"Metrik per kelas pada Validation Set — {locked_model_name} "
        f"(Risk Recall NO-* = {val_risk_mean:.4f} dari {val_risk_present}/3 kelas risiko)"
    ):
        st.dataframe(
            val_pc_df.style.format(
                {c: "{:.4f}" for c in ["Precision", "Recall", "F1", "AP50", "mAP50-95"]}
            ),
            width="stretch",
            hide_index=True,
        )

    st.divider()
    st.markdown("### 3. Evaluasi Akhir pada Test Set Setelah Model Dikunci (Cell 25, 27, 29, 34)")
    st.write(
        "Setelah model dikunci dari validation set, kedua model dievaluasi pada test set resmi "
        "untuk mengukur kemampuan generalisasi akhir. Hasil test tidak digunakan untuk mengganti model terpilih."
    )
    st.dataframe(
        test_comp_df.fillna("").style.format(
            {
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "Mean F1": "{:.4f}",
                "mAP50": "{:.4f}",
                "mAP75": "{:.4f}",
                "mAP50-95": "{:.4f}",
                "Risk Recall (NO-*)": "{:.4f}",
                "Risk Classes Evaluated": "{:.0f}",
                "Inference ms/image": "{:.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    test_pc_sorted = test_pc_df.sort_values("mAP50-95", ascending=True).reset_index(drop=True)
    st.markdown(f"**Metrik per kelas pada Test Set — {locked_model_name} (diurutkan berdasarkan mAP50–95)**")
    t_left, t_right = st.columns([1.25, 1], gap="large")
    with t_left:
        st.dataframe(
            test_pc_sorted.style.format(
                {c: "{:.4f}" for c in ["Precision", "Recall", "F1", "AP50", "mAP50-95"]}
            ),
            width="stretch",
            hide_index=True,
        )
    with t_right:
        st.bar_chart(test_pc_sorted.set_index("class_name")[["mAP50-95"]])

    c_sens, c_conf = st.columns(2)
    with c_sens:
        st.info(
            "**Sensitivity Check Exact Duplicate (Cell 29):**\n"
            "Tidak ada exact duplicate yang perlu dikeluarkan; **test resmi = test bersih** "
            f"(`mAP50-95 = {float(info.get('test_clean_map50_95', 0.4885)):.4f}`)."
        )
    with c_conf:
        st.info(
            "**Recommended Confidence dari Validation F1 Curve (Cell 34):**\n"
            f"Titik maksimum mean F1 berada pada **`{float(info.get('recommended_conf', 0.4595)):.4f}`**, "
            f"dan dibulatkan ke kelipatan 0,05 oleh aplikasi menjadi **`{DEFAULT_CONF:.2f}`**."
        )


# ===========================================================================
# TAB 5: TENTANG MODEL (Pertemuan 4 — SafeVision Tab Tentang Model)
# ===========================================================================
with tab_model:
    st.markdown("### Tentang eksperimen")
    st.write(
        "Model dipilih dari perbandingan YOLOv8n dan YOLOv8s dengan protokol yang sama. "
        "Model terbaik dikunci berdasarkan **validation mAP50-95**, kemudian baru "
        "dievaluasi pada test set."
    )
    cols = st.columns(4)
    cols[0].metric("Val Precision", f"{float(info.get('val_precision', float('nan'))):.3f}")
    cols[1].metric("Val Recall", f"{float(info.get('val_recall', float('nan'))):.3f}")
    cols[2].metric("Val mAP50", f"{float(info.get('val_map50', float('nan'))):.3f}")
    cols[3].metric("Val mAP50-95", f"{float(info.get('val_map50_95', float('nan'))):.3f}")
    st.markdown(
        "**Batasan:** hasil bergantung pada data, sudut pengambilan gambar, kualitas anotasi, "
        "dan threshold inferensi. Aplikasi tidak menggantikan inspeksi keselamatan manusia."
    )
    st.caption(
        f"Dataset: {info.get('dataset_name', 'Construction Site Safety Image Dataset Roboflow')}, "
        f"lisensi {info.get('dataset_license', 'CC BY 4.0')}."
    )
    with st.expander("Metadata eksperimen"):
        st.json(info, expanded=False)

st.markdown(
    '<div class="foot">SafeVision · YOLOv8 + Streamlit · Deteksi APD konstruksi</div>',
    unsafe_allow_html=True,
)
