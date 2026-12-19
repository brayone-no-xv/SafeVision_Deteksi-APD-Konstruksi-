"""SceneSense — Aplikasi Streamlit Klasifikasi Citra Pemandangan.

Mengimplementasikan materi dan kisi-kisi pembelajaran dari:
- `modul klasifikasi gambar.pdf` (Pertemuan 1–4: EDA & Audit Integritas MD5/dHash,
  Prapemrosesan Konsisten, Baseline CNN vs MobileNetV2 TL+FT, dan Aplikasi SceneSense)
- `5_6061925891070501592.pdf` (Verifikasi model, lingkungan, dan diagnostik lokal)

Jalankan secara lokal:
    streamlit run app.py
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from core.charts import (
    build_comparison_chart,
    build_confusion_matrix_chart,
    build_dataset_distribution_chart,
    build_probability_chart,
)
from core.config import (
    ALLOWED_IMAGE_EXTENSIONS,
    BASE_DIR,
    DEFAULT_CLASS_NAMES,
    DEFAULT_DHASH_MAX_HAMMING,
    DEFAULT_IMG_SIZE,
    DEFAULT_INFO_FILENAME,
    DEFAULT_MIN_CONF,
    DEFAULT_MIN_MARGIN,
    DEFAULT_MODEL_FILENAME,
    DEFAULT_THUMB_MAX_MAD,
    DEFAULT_THUMB_MIN_CORR,
    INFO_PATH,
    MAX_BATCH_FILES,
    MAX_FILE_SIZE_MB,
    MODEL_PATH,
    MODULE_DATASET_COUNTS,
    MODULE_REFERENCE_INFO,
    get_class_meta,
)
from core.inference import (
    assess_prediction,
    check_tf_availability,
    check_version_mismatch,
    get_status_copy,
    load_keras_model_safe,
    load_model_info_safe,
    predict_batch,
    verify_model_contract,
)
from core.integrity import audit_image_batch
from core.preprocessing import inspect_image_metadata, open_image, prepare_image_for_model
from core.security import (
    escape_html_text,
    sanitize_dataframe_for_csv,
    sanitize_filename,
    validate_batch_count,
    validate_uploaded_bytes,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("scenesense")

# ---------------------------------------------------------------------------
# Konfigurasi halaman Streamlit
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SceneSense — Klasifikasi Citra Pemandangan",
    page_icon="🏞️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Gaya tampilan antarmuka (berbasis tata letak modul Pertemuan 4)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;800&display=swap');
    html, body, [class*="css"], .stMarkdown, .stButton button {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    .block-container { padding-top: 1.5rem; max-width: 1200px; }

    .hero {
        background: linear-gradient(120deg, #0F766E 0%, #0E7490 45%, #1D4ED8 100%);
        border-radius: 22px; padding: 28px 32px; color: white; margin-bottom: 1.15rem;
        box-shadow: 0 12px 30px rgba(14, 116, 144, .22);
    }
    .hero h1 { color: white; font-size: 2.05rem; font-weight: 800; margin: 0 0 .35rem 0; }
    .hero p  { color: rgba(255,255,255,.90); font-size: 1.0rem; margin: 0; }
    .chips { margin-top: 14px; display: flex; flex-wrap: wrap; gap: 8px; }
    .chip  {
        background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.26);
        border-radius: 999px; padding: 4px 12px; font-size: .84rem;
    }

    .result-card {
        border-radius: 18px; padding: 22px 24px; color: white; margin-bottom: .8rem;
        box-shadow: 0 8px 22px rgba(0,0,0,.12);
    }
    .result-card .small {
        font-size: .82rem; opacity: .88; text-transform: uppercase; letter-spacing: .08em;
    }
    .result-card .big   { font-size: 2.1rem; font-weight: 800; line-height: 1.15; margin: 4px 0; }
    .result-card .conf  { font-size: 1.02rem; }

    .class-card {
        border: 1px solid rgba(128,128,128,.24); border-radius: 16px; padding: 16px;
        height: 100%; background: rgba(128,128,128,.04);
    }
    .class-card .em { font-size: 1.9rem; }
    .class-card b   { font-size: 1.04rem; }
    .class-card p   { font-size: .88rem; opacity: .84; margin: .35rem 0 0 0; }

    .mini-card {
        border: 1px solid rgba(128,128,128,.24); border-radius: 14px;
        padding: 10px 12px; margin-top: 6px;
    }
    .mini-card .lbl { font-weight: 700; }
    .footer { text-align: center; opacity: .58; font-size: .82rem; margin-top: 2.4rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Pemuatan artefak model & cache berbasis mtime file
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model Keras…")
def cached_load_model(filename: str, mtime: float) -> Any:
    """Cache resource model Keras; otomatis dimuat ulang bila mtime file berubah."""
    _ = mtime
    return load_keras_model_safe(BASE_DIR, filename)


@st.cache_data(show_spinner=False)
def cached_load_info(filename: str, mtime: float) -> dict[str, Any]:
    """Cache pembacaan dan validasi skema `model_info.json`."""
    _ = mtime
    return load_model_info_safe(BASE_DIR, filename)


@st.cache_data(show_spinner=False, max_entries=50)
def cached_predict(
    datas: tuple[bytes, ...],
    img_size: tuple[int, int],
    model_mtime: float,
) -> np.ndarray:
    """Cache prediksi berdasarkan isi byte gambar dan mtime model.

    Tujuan: menggeser slider threshold keyakinan/margin di sidebar tidak memicu
    inferensi ulang karena probabilitas mentah model tidak berubah.
    """
    model_obj = cached_load_model(DEFAULT_MODEL_FILENAME, model_mtime)
    return predict_batch(model_obj, datas, img_size)


def load_runtime_artifacts() -> dict[str, Any]:
    """Memeriksa dan memuat artefak lokal (`best_model.keras` & `model_info.json`) secara aman.

    Jika salah satu berkas belum tersedia, fungsi mengembalikan status jelas tanpa
    menghentikan seluruh aplikasi sehingga tab audit, kategori, dan evaluasi modul
    tetap dapat diakses secara transparan.
    """
    tf_ok, tf_ver, keras_ver = check_tf_availability()
    has_model = MODEL_PATH.is_file()
    has_info = INFO_PATH.is_file()

    state: dict[str, Any] = {
        "tf_available": tf_ok,
        "tf_version": tf_ver,
        "keras_version": keras_ver,
        "has_model_file": has_model,
        "has_info_file": has_info,
        "model_ready": False,
        "info_loaded": False,
        "model": None,
        "model_mtime": 0.0,
        "info": MODULE_REFERENCE_INFO,
        "error_message": None,
    }

    if has_info:
        try:
            state["info"] = cached_load_info(
                DEFAULT_INFO_FILENAME, INFO_PATH.stat().st_mtime
            )
            state["info_loaded"] = True
        except Exception as exc:
            logger.warning("Gagal memvalidasi model_info.json: %s", exc)
            state["error_message"] = (
                "Berkas `model_info.json` ditemukan tetapi format atau skemanya tidak valid. "
                "Pastikan berkas berasal dari ekspor notebook modul."
            )

    if has_model and state["info_loaded"] and tf_ok:
        try:
            mtime = MODEL_PATH.stat().st_mtime
            model_obj = cached_load_model(DEFAULT_MODEL_FILENAME, mtime)
            state["model"] = model_obj
            state["model_mtime"] = mtime
            state["model_ready"] = True
        except Exception as exc:
            logger.exception("Gagal memuat best_model.keras: %s", exc)
            state["error_message"] = (
                "Berkas `best_model.keras` gagal dimuat. Periksa kecocokan versi "
                "TensorFlow/Keras dengan lingkungan saat pelatihan."
            )
    elif has_model and not tf_ok:
        state["error_message"] = (
            "Berkas `best_model.keras` ditemukan, tetapi TensorFlow/Keras belum terpasang "
            "di lingkungan Python aktif."
        )

    return state


def collect_valid_images(
    raw_items: list[tuple[str, bytes]],
) -> tuple[list[Image.Image], list[str], list[bytes], list[str]]:
    """Memvalidasi dan membuka batch citra unggahan secara aman.

    Mengembalikan `(images_rgb, sanitized_names, raw_bytes_list, warnings_list)`.
    """
    images: list[Image.Image] = []
    names: list[str] = []
    datas: list[bytes] = []
    warnings_out: list[str] = []

    ok_count, count_msg = validate_batch_count(len(raw_items))
    if not ok_count:
        warnings_out.append(count_msg)
        raw_items = raw_items[:MAX_BATCH_FILES]

    for raw_name, payload in raw_items:
        safe_name = sanitize_filename(raw_name)
        valid, err_msg = validate_uploaded_bytes(payload, safe_name)
        if not valid:
            warnings_out.append(err_msg)
            continue
        try:
            pil_img = open_image(payload)
            images.append(pil_img)
            names.append(safe_name)
            datas.append(payload)
        except Exception as exc:
            logger.info("Gagal membuka citra '%s': %s", safe_name, exc)
            warnings_out.append(
                f"Berkas '{safe_name}' tidak dapat dibaca sebagai gambar yang utuh, dilewati."
            )

    return images, names, datas, warnings_out


# ---------------------------------------------------------------------------
# Inisialisasi state artefak
# ---------------------------------------------------------------------------
runtime = load_runtime_artifacts()
active_info = runtime["info"]
CLASS_NAMES: list[str] = list(active_info.get("class_names", DEFAULT_CLASS_NAMES))
IMG_SIZE: tuple[int, int] = tuple(active_info.get("img_size", DEFAULT_IMG_SIZE))

# ---------------------------------------------------------------------------
# Sidebar — Pengaturan tampilan, status model, dan panduan singkat
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🏞️ SceneSense")
    st.caption("Klasifikasi citra pemandangan berbasis deep learning (Intel Image Classification)")

    st.markdown("### ⚙️ Tampilan & Penilaian")
    top_k = st.radio(
        "Jumlah kandidat yang ditampilkan",
        [3, 6],
        horizontal=True,
        index=0,
        help="Tampilkan 3 kandidat teratas untuk tampilan ringkas, atau seluruh 6 kategori.",
    )
    with st.expander("Pengaturan lanjutan", expanded=False):
        st.caption("Pengaturan ini hanya mengubah cara hasil dijelaskan, bukan bobot model AI.")
        threshold = st.slider(
            "Skor minimum hasil meyakinkan",
            min_value=0.40,
            max_value=0.90,
            value=DEFAULT_MIN_CONF,
            step=0.05,
            help="Jika skor tertinggi lebih rendah dari batas ini, status ditandai 'Perlu diperiksa'.",
        )
        margin_threshold = st.slider(
            "Batas kedekatan dua kandidat (margin)",
            min_value=0.05,
            max_value=0.30,
            value=DEFAULT_MIN_MARGIN,
            step=0.05,
            help="Jika selisih skor top-1 dan top-2 lebih kecil dari batas ini, status ditandai 'Ciri campuran'.",
        )

    st.markdown("### 🧠 Status Model Lokal")
    if runtime["model_ready"]:
        st.success(f"Model aktif: **{active_info['model_name']}**")
    else:
        st.warning("Mode pratinjau modul — `best_model.keras` belum tersedia di folder proyek.")

    st.metric(
        "Akurasi uji" + ("" if runtime["info_loaded"] else " (acuan modul)"),
        f"{active_info['test_accuracy'] * 100:.2f}%",
    )
    st.metric(
        "Macro F1 uji" + ("" if runtime["info_loaded"] else " (acuan modul)"),
        f"{active_info['macro_f1']:.4f}",
    )
    if "macro_f1_clean" in active_info:
        st.caption(
            f"Macro F1 uji bersih (tanpa duplikat train): {active_info['macro_f1_clean']:.4f}"
        )
    st.caption(
        f"{active_info['params']:,} parameter · input {IMG_SIZE[0]}×{IMG_SIZE[1]} px · "
        f"uji {active_info['n_test_images']:,} gambar"
    )

    if runtime["model_ready"]:
        for warn_msg in check_version_mismatch(active_info):
            st.warning(
                f"⚠️ {warn_msg}. Gunakan versi yang selaras dengan `requirements.txt` "
                "agar hasil prediksi konsisten."
            )

    st.markdown("### 📖 Alur Praktikum")
    st.markdown(
        "1. **Klasifikasi**: unggah 1/banyak foto atau ambil lewat kamera.\n"
        "2. **Audit Integritas**: cek MD5, dHash 64-bit, near-duplicate & prapemrosesan.\n"
        "3. **Kategori**: pelajari 6 kelas pemandangan & sebaran dataset.\n"
        "4. **Tentang Model**: bandingkan Baseline CNN vs MobileNetV2 (TL + FT)."
    )

# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
chips_html = "".join(
    f'<span class="chip">{get_class_meta(c)["emoji"]} {escape_html_text(get_class_meta(c)["label"])}</span>'
    for c in CLASS_NAMES
)
st.markdown(
    f"""
    <div class="hero">
      <h1>🏞️ SceneSense</h1>
      <p>Klasifikasi citra pemandangan dan audit integritas data berbasis Deep Learning sesuai Modul Praktikum Intel Image Classification.</p>
      <div class="chips">{chips_html}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if runtime["error_message"]:
    st.error(runtime["error_message"])

st.caption(
    "SceneSense mengenali 6 kategori pemandangan (*scene classification*). "
    "Hasil menunjukkan kategori yang paling dominan pada keseluruhan gambar, "
    "bukan mendeteksi setiap objek di dalamnya."
)

tab_pred, tab_audit, tab_kelas, tab_model = st.tabs(
    [
        "🔍 Klasifikasi (Pertemuan 4)",
        "🧪 Audit Integritas & Prapemrosesan (Pertemuan 1–2)",
        "🗂️ Kategori & Dataset",
        "📊 Tentang Model & Evaluasi (Pertemuan 2–4)",
    ]
)

# ===========================================================================
# TAB 1 — KLASIFIKASI PEMANDANGAN (Pertemuan 4: SceneSense)
# ===========================================================================
with tab_pred:
    if not runtime["model_ready"]:
        missing_files: list[str] = []
        if not runtime["has_model_file"]:
            missing_files.append(f"`{DEFAULT_MODEL_FILENAME}`")
        if not runtime["has_info_file"]:
            missing_files.append(f"`{DEFAULT_INFO_FILENAME}`")

        st.warning(
            "**Artefak model terlatih belum ditemukan di direktori proyek:** "
            + (", ".join(missing_files) if missing_files else "TensorFlow/Keras belum siap.")
            + "\n\nSesuai Pertemuan 4 modul, jalankan notebook Kaggle hingga tahap ekspor "
            "`streamlit_export.zip`, lalu letakkan `best_model.keras` dan `model_info.json` "
            "di folder yang sama dengan `app.py`, kemudian muat ulang halaman ini. "
            "Aplikasi **tidak** menghasilkan prediksi simulasi/palsu tanpa model terlatih."
        )

    src = st.radio(
        "Sumber gambar",
        ["📁 Upload file", "📷 Kamera"],
        horizontal=True,
        label_visibility="collapsed",
        key="pred_source",
    )

    raw_uploads: list[tuple[str, bytes]] = []
    if src.startswith("📁"):
        uploaded_files = st.file_uploader(
            f"Seret & lepas foto di sini (JPG/PNG/WEBP, maks. {MAX_FILE_SIZE_MB} MB/berkas, "
            f"maks. {MAX_BATCH_FILES} berkas)",
            type=list(ALLOWED_IMAGE_EXTENSIONS),
            accept_multiple_files=True,
            help="Format HEIC belum didukung; ubah terlebih dahulu ke JPG/PNG/WEBP.",
            key="pred_uploader",
        )
        for uf in uploaded_files or []:
            raw_uploads.append((uf.name, uf.getvalue()))
    else:
        shot = st.camera_input("Ambil foto pemandangan", key="pred_camera")
        if shot is not None:
            raw_uploads.append(("foto_kamera.jpg", shot.getvalue()))

    images, names, datas, val_warnings = collect_valid_images(raw_uploads)
    for w in val_warnings:
        st.warning(w)

    if not images:
        st.info(
            "👆 Belum ada gambar. Unggah foto pemandangan (gunung, hutan, laut, jalan, "
            "bangunan, atau gletser) untuk memulai analisis."
        )
    elif not runtime["model_ready"]:
        # Tanpa best_model.keras: tampilkan validasi & pratinjau prapemrosesan jujur
        st.info(
            "Gambar lolos validasi keamanan dan prapemrosesan `150×150` bilinear. "
            "Inferensi kelas akan aktif otomatis segera setelah `best_model.keras` dan "
            "`model_info.json` tersedia."
        )
        preview_cols = st.columns(min(3, len(images)))
        for idx, img in enumerate(images[:6]):
            meta_img = inspect_image_metadata(datas[idx], target_size=IMG_SIZE)
            tensor = prepare_image_for_model(
                datas[idx], img_size=IMG_SIZE, use_tensorflow=runtime["tf_available"]
            )
            with preview_cols[idx % len(preview_cols)]:
                st.image(img, width="stretch", caption=names[idx])
                st.caption(
                    f"Asli: {meta_img['width']}×{meta_img['height']} ({meta_img['format']}, "
                    f"EXIF={meta_img['exif_orientation']}) → Tensor: {tensor.shape} "
                    f"[{tensor.min():.0f}..{tensor.max():.0f}]"
                )
    else:
        try:
            with st.spinner("Menganalisis gambar dengan model terlatih…"):
                probs = cached_predict(tuple(datas), IMG_SIZE, runtime["model_mtime"])
        except Exception as exc:
            logger.exception("Kesalahan saat inferensi model: %s", exc)
            st.error(
                "Terjadi kesalahan saat menjalankan prediksi model. Jalankan `python cek_model.py` "
                "untuk memeriksa kompatibilitas bentuk input/output model."
            )
            probs = None

        if probs is not None:
            # ---------------- Satu gambar: tampilan detail ----------------
            if len(images) == 1:
                prob = probs[0]
                assessment = assess_prediction(prob, threshold, margin_threshold)
                idx1 = assessment["top1_idx"]
                idx2 = assessment["top2_idx"]
                cls1, conf1 = CLASS_NAMES[idx1], assessment["top1"]
                cls2, conf2 = CLASS_NAMES[idx2], assessment["top2"]
                m1, m2 = get_class_meta(cls1), get_class_meta(cls2)
                status_title, status_desc = get_status_copy(assessment["status"])

                left_col, right_col = st.columns([1, 1.15], gap="large")
                with left_col:
                    st.image(images[0], width="stretch", caption=names[0])
                with right_col:
                    st.markdown(
                        f"""
                        <div class="result-card" style="background: linear-gradient(135deg, {m1['color']}, {m1['color']}CC);">
                          <div class="small">Kategori paling dominan</div>
                          <div class="big">{m1['emoji']} {escape_html_text(m1['label'])}</div>
                          <div class="conf">Skor keyakinan model <b>{conf1 * 100:.1f}%</b> · Margin top-1 vs top-2: <b>{assessment['margin'] * 100:.1f}%</b></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    if assessment["status"] == "meyakinkan":
                        st.success(f"**{status_title}**  \n{status_desc}")
                    elif assessment["status"] == "campuran":
                        st.warning(
                            f"**{status_title}**  \n{status_desc}  \n"
                            f"Kandidat terdekat: **{m2['emoji']} {m2['label']} ({conf2 * 100:.1f}%)**."
                        )
                    else:
                        st.warning(
                            f"**{status_title}**  \n{status_desc}  \n"
                            "Jangan gunakan hasil ini sebagai keputusan pasti."
                        )

                    st.caption(m1["desc"])
                    st.markdown(f"**Kandidat kategori** (top {top_k})")
                    st.plotly_chart(
                        build_probability_chart(prob, CLASS_NAMES, top_k),
                        width="stretch",
                        config={"displayModeBar": False},
                    )
                    st.caption(
                        "Skor menunjukkan keyakinan relatif softmax terhadap enam kategori. "
                        "Nilai ini bukan jaminan kebenaran dan bukan probabilitas dunia nyata yang terkalibrasi."
                    )

            # ---------------- Banyak gambar: galeri + tabel + CSV aman ----------------
            else:
                assessments = [
                    assess_prediction(p, threshold, margin_threshold) for p in probs
                ]
                pred_idx = np.array([a["top1_idx"] for a in assessments])
                second_idx = np.array([a["top2_idx"] for a in assessments])
                confs = np.array([a["top1"] for a in assessments])
                second_confs = np.array([a["top2"] for a in assessments])
                margins = np.array([a["margin"] for a in assessments])
                statuses = [a["status"] for a in assessments]
                counts_series = pd.Series(
                    [get_class_meta(CLASS_NAMES[i])["label"] for i in pred_idx]
                ).value_counts()

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Jumlah gambar", len(images))
                c2.metric(
                    "Kategori terbanyak",
                    f"{counts_series.index[0]} ({counts_series.iloc[0]})",
                )
                c3.metric("Ciri campuran", statuses.count("campuran"))
                c4.metric("Perlu diperiksa", statuses.count("perlu_dicek"))

                st.markdown("#### Hasil per gambar")
                ncol = 4
                badge_map = {
                    "meyakinkan": "✅",
                    "campuran": "🟡",
                    "perlu_dicek": "🔎",
                }
                for start in range(0, len(images), ncol):
                    cols = st.columns(ncol)
                    for col, i in zip(cols, range(start, min(start + ncol, len(images)))):
                        m = get_class_meta(CLASS_NAMES[pred_idx[i]])
                        safe_short = escape_html_text(names[i][:26])
                        with col:
                            st.image(images[i], width="stretch")
                            st.markdown(
                                f"""
                                <div class="mini-card" style="border-left: 5px solid {m['color']};">
                                  <div class="lbl">{badge_map[statuses[i]]} {m['emoji']} {escape_html_text(m['label'])}</div>
                                  <div style="font-size:.85rem;opacity:.82">Skor {confs[i] * 100:.1f}% · {safe_short}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                df_out = pd.DataFrame(
                    probs.round(4),
                    columns=[get_class_meta(c)["label"] for c in CLASS_NAMES],
                )
                status_label_map = {
                    "meyakinkan": "Meyakinkan",
                    "campuran": "Ciri campuran",
                    "perlu_dicek": "Perlu diperiksa",
                }
                df_out.insert(0, "file", names)
                df_out.insert(
                    1,
                    "kategori_dominan",
                    [get_class_meta(CLASS_NAMES[i])["label"] for i in pred_idx],
                )
                df_out.insert(2, "skor_utama", confs.round(4))
                df_out.insert(
                    3,
                    "kandidat_2",
                    [get_class_meta(CLASS_NAMES[i])["label"] for i in second_idx],
                )
                df_out.insert(4, "skor_kandidat_2", second_confs.round(4))
                df_out.insert(5, "selisih_top1_top2", margins.round(4))
                df_out.insert(6, "status", [status_label_map[s] for s in statuses])

                with st.expander("📋 Lihat tabel lengkap"):
                    st.dataframe(df_out, width="stretch", hide_index=True)

                safe_csv_bytes = (
                    sanitize_dataframe_for_csv(df_out).to_csv(index=False).encode("utf-8")
                )
                st.download_button(
                    "⬇️ Unduh hasil (CSV)",
                    safe_csv_bytes,
                    file_name="hasil_klasifikasi.csv",
                    mime="text/csv",
                    width="stretch",
                )

# ===========================================================================
# TAB 2 — AUDIT INTEGRITAS, DUPLIKAT (MD5 + dHash) & PRAPEMROSESAN
# (Pertemuan 1 Cell 9–10 & Pertemuan 2 `load_image`)
# ===========================================================================
with tab_audit:
    st.markdown("#### Audit Integritas Citra & Deteksi Duplikat (Pertemuan 1)")
    st.markdown(
        "Mengimplementasikan langsung algoritma audit data pada modul: "
        "**MD5** untuk duplikat persis (*exact duplicate*), **dHash 64-bit (8×8)** "
        "dengan konfirmasi thumbnail grayscale **32×32** (`MAD <= 12.0`, `korelasi >= 0.96`), "
        "serta pengelompokan **Union-Find** untuk mencegah *data leakage* saat pembagian train/validasi."
    )

    with st.expander("⚙️ Parameter ambang konfirmasi near-duplicate (default modul Cell 10)"):
        p1, p2, p3 = st.columns(3)
        max_hamming = p1.slider(
            "Maks. jarak Hamming dHash", 0, 12, DEFAULT_DHASH_MAX_HAMMING, 1
        )
        max_mad = p2.slider(
            "Maks. MAD thumbnail 32×32", 2.0, 25.0, DEFAULT_THUMB_MAX_MAD, 0.5
        )
        min_corr = p3.slider(
            "Min. korelasi Pearson 32×32", 0.80, 0.99, DEFAULT_THUMB_MIN_CORR, 0.01
        )

    audit_uploads = st.file_uploader(
        "Unggah satu atau beberapa gambar untuk diaudit (coba unggah gambar yang sama atau hasil resize/kompresi ulang)",
        type=list(ALLOWED_IMAGE_EXTENSIONS),
        accept_multiple_files=True,
        key="audit_uploader",
    )

    audit_raw = [(f.name, f.getvalue()) for f in (audit_uploads or [])]
    a_imgs, a_names, a_datas, a_warns = collect_valid_images(audit_raw)
    for w in a_warns:
        st.warning(w)

    if not a_imgs:
        st.info(
            "👆 Unggah minimal 1 gambar untuk memeriksa dimensi, EXIF, MD5, dHash, dan "
            "pratinjau prapemrosesan `150×150` bilinear. Unggah 2+ gambar untuk menguji deteksi "
            "duplikat persis & near-duplicate Union-Find."
        )
    else:
        items = list(zip(a_names, a_datas, a_imgs))
        audit_res = audit_image_batch(
            items,
            target_size=IMG_SIZE,
            max_hamming=max_hamming,
            max_mad=max_mad,
            min_corr=min_corr,
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Gambar valid", len(a_imgs))
        k2.metric(f"Bukan {IMG_SIZE[0]}×{IMG_SIZE[1]} px", audit_res["n_non_standard_size"])
        k3.metric("Pasangan duplikat MD5", len(audit_res["exact_pairs"]))
        k4.metric("Pasangan near-duplicate", len(audit_res["near_pairs"]))

        df_audit = pd.DataFrame(audit_res["records"]).drop(columns=["index"])
        st.markdown("##### Tabel Audit per Gambar")
        st.dataframe(df_audit, width="stretch", hide_index=True)

        all_pairs = audit_res["exact_pairs"] + audit_res["near_pairs"]
        if all_pairs:
            st.markdown("##### Pasangan Duplikat / Near-Duplicate Terdeteksi")
            st.dataframe(pd.DataFrame(all_pairs), width="stretch", hide_index=True)
            st.markdown("##### Grup Union-Find (Group-Aware Split)")
            st.dataframe(
                pd.DataFrame(audit_res["duplicate_groups"]),
                width="stretch",
                hide_index=True,
            )
            st.info(
                "Dalam protokol Pertemuan 2, seluruh anggota dalam `grup_id` yang sama "
                "wajib ditempatkan pada split yang sama (train saja atau validasi saja) "
                "agar skor validasi tidak bias akibat kebocoran data."
            )
        elif len(a_imgs) >= 2:
            st.success(
                "Tidak ditemukan duplikat persis (MD5) maupun near-duplicate (dHash + konfirmasi 32×32) "
                "pada kumpulan gambar ini."
            )

        st.markdown("---")
        st.markdown("#### Pratinjau Prapemrosesan Konsisten (Pertemuan 2: `load_image`)")
        selected_idx = st.selectbox(
            "Pilih gambar untuk melihat perbandingan sebelum & sesudah resize bilinear",
            options=list(range(len(a_imgs))),
            format_func=lambda i: a_names[i],
        )
        tensor_arr = prepare_image_for_model(
            a_datas[selected_idx],
            img_size=IMG_SIZE,
            use_tensorflow=runtime["tf_available"],
        )
        resized_preview = Image.fromarray(tensor_arr.astype(np.uint8))

        pc1, pc2 = st.columns(2, gap="large")
        with pc1:
            st.image(
                a_imgs[selected_idx],
                width="stretch",
                caption=f"Citra asli (setelah EXIF transpose RGB): {a_imgs[selected_idx].size[0]}×{a_imgs[selected_idx].size[1]} px",
            )
        with pc2:
            st.image(
                resized_preview,
                width="stretch",
                caption=f"Input tensor model: {IMG_SIZE[0]}×{IMG_SIZE[1]}×3 bilinear, float32 rentang [{tensor_arr.min():.0f}, {tensor_arr.max():.0f}]",
            )
        st.caption(
            "Catatan modul: nilai piksel dipertahankan pada rentang `[0, 255]` (`float32`) "
            "karena layer normalisasi (`Rescaling(1/255)` atau `mobilenet_v2.preprocess_input`) "
            "berada langsung di dalam graf model Keras."
        )

# ===========================================================================
# TAB 3 — KATEGORI PEMANDANGAN & SEBARAN DATASET (Pertemuan 1 & 4)
# ===========================================================================
with tab_kelas:
    st.markdown(
        "SceneSense dilatih pada dataset **Intel Image Classification** untuk mengenali "
        "**6 kategori pemandangan** berikut. Gunakan foto yang menampilkan salah satu "
        "kategori ini sebagai pemandangan utama."
    )
    st.info(
        "💡 **Batasan Cakupan (Out-of-Distribution):** Foto di luar enam kategori—"
        "misalnya orang, hewan, makanan, atau dokumen—berada di luar cakupan model. "
        "Mekanisme `assess_prediction` dapat memberi tanda *Perlu diperiksa*, tetapi "
        "tidak dapat menjamin seluruh gambar di luar cakupan selalu terdeteksi."
    )

    cols = st.columns(3)
    for i, c in enumerate(CLASS_NAMES):
        m = get_class_meta(c)
        with cols[i % 3]:
            st.markdown(
                f"""
                <div class="class-card" style="border-top: 4px solid {m['color']};">
                  <div class="em">{m['emoji']}</div>
                  <b>{escape_html_text(m['label'])}</b>
                  <span style="opacity:.58;font-size:.82rem"> · {escape_html_text(c)}</span>
                  <p>{escape_html_text(m['desc'])}</p>
                  <p style="font-size:.81rem;opacity:.72"><b>Ciri:</b> {escape_html_text(m['cues'])}</p>
                  <p style="font-size:.81rem;opacity:.72"><b>Catatan:</b> {escape_html_text(m['confusable'])}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("")

    st.markdown("#### Distribusi Dataset Resmi Modul (`seg_train` vs `seg_test`)")
    st.plotly_chart(
        build_dataset_distribution_chart(MODULE_DATASET_COUNTS, DEFAULT_CLASS_NAMES),
        width="stretch",
        config={"displayModeBar": False},
    )
    st.caption(
        "Total resmi Intel Image Classification pada modul: **14.034** gambar `seg_train` "
        "(dibagi 85% latih / 15% validasi secara *group-aware*) dan **3.000** gambar `seg_test` "
        "(2.984 gambar uji bersih di luar 16 gambar yang memiliki duplikat pada data latih)."
    )

# ===========================================================================
# TAB 4 — TENTANG MODEL, EVALUASI & DIAGNOSTIK LINGKUNGAN (Pertemuan 2–4)
# ===========================================================================
with tab_model:
    source_tag = (
        "Sumber metrik: `model_info.json` lokal"
        if runtime["info_loaded"]
        else "Sumber metrik: Data acuan eksperimen modul (`modul klasifikasi gambar.pdf`)"
    )
    st.caption(source_tag)
    st.markdown(
        f"Model terpilih pada modul adalah **{active_info['model_name']}**, dipilih berdasarkan "
        "**Validation Macro F1** tertinggi (bukan dengan mengintip data uji), kemudian "
        "kinerja akhirnya dievaluasi pada data uji (`seg_test`)."
    )

    st.markdown("#### Arsitektur Model dalam Modul (Pertemuan 2 & 3)")
    arch_c1, arch_c2 = st.columns(2, gap="large")
    with arch_c1:
        st.markdown("**1. Baseline CNN (Dari Nol — 424.006 parameter)**")
        st.markdown(
            "- Input `(150, 150, 3)` → Augmentasi (train saja: Flip Horizontal, Rotation 0.08, Zoom 0.10, Contrast 0.10)\n"
            "- Normalisasi internal `Rescaling(1/255)`\n"
            "- 3 blok `Conv2D(32/64/128)` + `BatchNormalization` + `ReLU` + `MaxPooling2D`\n"
            "- `Conv2D(256)` + `BatchNormalization` + `ReLU` → `GlobalAveragePooling2D`\n"
            "- `Dropout(0.30)` → `Dense(6, activation='softmax')`"
        )
    with arch_c2:
        st.markdown("**2. MobileNetV2 (TL + FT — 2.265.670 parameter) ⭐ Terpilih**")
        st.markdown(
            "- Normalisasi internal `mobilenet_v2.preprocess_input` (rentang `[-1, 1]`)\n"
            "- **Tahap 1 — Feature Extraction (10 epoch)**: backbone ImageNet dibekukan (`trainable=False`), melatih classifier head (`GlobalAveragePooling2D` → `Dropout(0.25)` → `Dense(6, softmax)`).\n"
            "- **Tahap 2 — Fine-Tuning (20 epoch)**: membuka 30 layer terakhir backbone dengan learning rate kecil (`1e-4`), sedangkan seluruh layer `BatchNormalization` tetap dibekukan demi stabilitas."
        )

    st.markdown("#### Cara Membaca Status Prediksi (`assess_prediction`)")
    st.markdown(
        f"- **✅ Hasil cukup meyakinkan**: skor tertinggi `≥ {threshold * 100:.0f}%` dan selisih "
        f"top-1 terhadap top-2 `≥ {margin_threshold * 100:.0f}%`.\n"
        f"- **🟡 Ciri campuran**: skor tertinggi `≥ {threshold * 100:.0f}%`, tetapi selisih "
        f"dua kandidat teratas `< {margin_threshold * 100:.0f}%` (lazim pada scene gabungan, "
        "misalnya gunung bersalju/gletser atau jalan perkotaan/bangunan).\n"
        f"- **🔎 Perlu diperiksa**: skor tertinggi `< {threshold * 100:.0f}%`; gambar mungkin "
        "kabur, ambigu, atau di luar cakupan enam kategori."
    )

    comp_df = pd.DataFrame(active_info.get("comparison", []))
    if not comp_df.empty:
        st.markdown("#### Perbandingan Model (Validasi & Uji)")
        st.dataframe(comp_df, width="stretch", hide_index=True)
        st.plotly_chart(
            build_comparison_chart(comp_df),
            width="stretch",
            config={"displayModeBar": False},
        )

    cm = active_info.get("confusion_matrix", MODULE_REFERENCE_INFO["confusion_matrix"])
    if cm:
        st.markdown("#### Confusion Matrix — MobileNetV2 (TL + FT) pada 3.000 Gambar Uji")
        st.plotly_chart(
            build_confusion_matrix_chart(cm, DEFAULT_CLASS_NAMES),
            width="stretch",
            config={"displayModeBar": False},
        )
        st.caption(
            "Pola kesalahan utama pada modul (Halaman 40–41): pasangan **glacier ↔ mountain** "
            "(53 glacier diprediksi mountain; 63 mountain diprediksi glacier) dan "
            "**buildings ↔ street** (47 street diprediksi buildings; 17 buildings diprediksi street), "
            "yang secara visual memang kerap muncul bersamaan dalam satu pemandangan."
        )

    st.markdown("#### Diagnostik Lingkungan & Artefak Lokal (Panduan `cek_model.py`)")
    diag_rows = [
        {
            "Komponen": "TensorFlow",
            "Status": f"Terpasang ({runtime['tf_version']})" if runtime["tf_available"] else "Belum terpasang",
            "Referensi Modul": active_info.get("tensorflow_version", "2.21.0"),
        },
        {
            "Komponen": "Keras",
            "Status": f"Terpasang ({runtime['keras_version']})" if runtime["tf_available"] else "Belum terpasang",
            "Referensi Modul": active_info.get("keras_version", "3.13.2"),
        },
        {
            "Komponen": DEFAULT_MODEL_FILENAME,
            "Status": "Tersedia & siap inferensi" if runtime["model_ready"] else ("Tersedia (belum dimuat)" if runtime["has_model_file"] else "Belum ada di folder proyek"),
            "Referensi Modul": "Ekspor Kaggle (`streamlit_export.zip`)",
        },
        {
            "Komponen": DEFAULT_INFO_FILENAME,
            "Status": "Tersedia & valid" if runtime["info_loaded"] else ("Tersedia (tidak valid)" if runtime["has_info_file"] else "Belum ada (menampilkan data acuan modul)"),
            "Referensi Modul": "Ekspor Kaggle (`streamlit_export.zip`)",
        },
    ]
    st.dataframe(pd.DataFrame(diag_rows), width="stretch", hide_index=True)

    if runtime["model_ready"] and st.button("🩺 Uji Kontrak Input/Output Model (`cek_model`)"):
        try:
            contract = verify_model_contract(runtime["model"], IMG_SIZE, len(CLASS_NAMES))
            if contract["all_ok"]:
                st.success(
                    f"Kontrak model valid! Input: `{contract['input_shape']}`, "
                    f"Output: `{contract['output_shape']}`, Parameter: `{contract['params']:,}`, "
                    f"Jumlah softmax dummy: `{contract['dummy_prob_sum']}`."
                )
            else:
                st.error(
                    f"Ketidaksesuaian kontrak model terdeteksi: input={contract['input_shape']}, "
                    f"output={contract['output_shape']}, jumlah softmax={contract['dummy_prob_sum']}."
                )
        except Exception as exc:
            logger.exception("Gagal memverifikasi kontrak model: %s", exc)
            st.error("Gagal menjalankan uji kontrak model.")

    st.markdown("#### Detail Eksperimen")
    detail_lines = [
        f"- Dataset: Intel Image Classification (Kaggle): {active_info.get('n_train_total_official', 14034):,} `seg_train`, "
        f"{active_info['n_test_images']:,} `seg_test`",
        f"- Ukuran input: {IMG_SIZE[0]}×{IMG_SIZE[1]} piksel RGB (`float32` rentang `[0, 255]`, normalisasi di dalam model)",
    ]
    if "split" in active_info:
        detail_lines.append(f"- Pembagian data: {active_info['split']}")
    if "n_test_leak" in active_info:
        detail_lines.append(
            f"- Audit kebocoran uji: {active_info['n_test_leak']} gambar uji punya kembaran di data latih "
            f"(Macro F1 bersih: {active_info.get('macro_f1_clean', float('nan')):.4f})"
        )
    detail_lines.append(
        f"- Versi pelatihan acuan: TensorFlow {active_info.get('tensorflow_version', '-')}, "
        f"Keras {active_info.get('keras_version', '-')}"
    )
    st.markdown("\n".join(detail_lines))

st.markdown(
    '<div class="footer">SceneSense · Klasifikasi Citra Pemandangan berbasis TensorFlow & Streamlit · Mengacu pada Modul Praktikum</div>',
    unsafe_allow_html=True,
)

