"""
SceneSense — Klasifikasi Pemandangan yang Mudah Dipahami
Model: hasil terbaik dari notebook Kaggle (Intel Image Classification)

Jalankan:  streamlit run app.py
"""
import html
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageOps

# ------------------------------------------------------------------
# Konfigurasi halaman
# ------------------------------------------------------------------
st.set_page_config(
    page_title="SceneSense — Analisis Pemandangan",
    page_icon="🏞️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "best_model.keras"
INFO_PATH = BASE_DIR / "model_info.json"

# Label tampilan (bahasa Indonesia) untuk tiap kelas dataset
CLASS_META = {
    "buildings": {"label": "Bangunan", "emoji": "🏢", "color": "#8B5CF6",
                  "desc": "Gedung, rumah, atau struktur buatan manusia sebagai objek utama."},
    "forest":    {"label": "Hutan", "emoji": "🌲", "color": "#16A34A",
                  "desc": "Kumpulan pepohonan rapat, vegetasi hijau mendominasi gambar."},
    "glacier":   {"label": "Gletser", "emoji": "🧊", "color": "#06B6D4",
                  "desc": "Hamparan es atau salju, sering tampak putih-kebiruan."},
    "mountain":  {"label": "Gunung", "emoji": "⛰️", "color": "#B45309",
                  "desc": "Puncak atau lereng gunung dengan kontur berbatu."},
    "sea":       {"label": "Laut", "emoji": "🌊", "color": "#2563EB",
                  "desc": "Perairan luas, pantai, atau garis cakrawala laut."},
    "street":    {"label": "Jalan", "emoji": "🛣️", "color": "#64748B",
                  "desc": "Jalan raya atau suasana kota dari sudut pandang jalan."},
}

# ------------------------------------------------------------------
# Gaya tampilan
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;800&display=swap');
    html, body, [class*="css"], .stMarkdown, .stButton button { font-family: 'Plus Jakarta Sans', sans-serif; }
    .block-container { padding-top: 1.6rem; max-width: 1200px; }

    .hero {
        background: linear-gradient(120deg, #0F766E 0%, #0E7490 45%, #1D4ED8 100%);
        border-radius: 22px; padding: 30px 34px; color: white; margin-bottom: 1.2rem;
        box-shadow: 0 12px 30px rgba(14, 116, 144, .25);
    }
    .hero h1 { color: white; font-size: 2.1rem; font-weight: 800; margin: 0 0 .3rem 0; }
    .hero p  { color: rgba(255,255,255,.88); font-size: 1.02rem; margin: 0; }
    .chips { margin-top: 14px; display: flex; flex-wrap: wrap; gap: 8px; }
    .chip  { background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.25);
             border-radius: 999px; padding: 4px 12px; font-size: .85rem; }

    .result-card {
        border-radius: 18px; padding: 22px 24px; color: white; margin-bottom: .8rem;
        box-shadow: 0 8px 22px rgba(0,0,0,.12);
    }
    .result-card .small { font-size: .85rem; opacity: .85; text-transform: uppercase; letter-spacing: .08em; }
    .result-card .big   { font-size: 2.2rem; font-weight: 800; line-height: 1.15; margin: 4px 0; }
    .result-card .conf  { font-size: 1.05rem; }

    .class-card {
        border: 1px solid rgba(128,128,128,.22); border-radius: 16px; padding: 16px;
        height: 100%; background: rgba(128,128,128,.04);
    }
    .class-card .em { font-size: 2rem; }
    .class-card b   { font-size: 1.05rem; }
    .class-card p   { font-size: .88rem; opacity: .8; margin: .3rem 0 0 0; }

    .mini-card { border: 1px solid rgba(128,128,128,.22); border-radius: 14px; padding: 10px 12px; margin-top: 6px; }
    .mini-card .lbl { font-weight: 700; }
    .footer { text-align: center; opacity: .55; font-size: .82rem; margin-top: 2.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------
# Muat model & info (di-cache supaya tidak dimuat ulang tiap klik)
# ------------------------------------------------------------------
# Waktu modifikasi file ikut jadi kunci cache: kalau model diganti, otomatis dimuat ulang.
@st.cache_resource(show_spinner="Memuat model…")
def load_model(path: str, mtime: float):
    import tensorflow as tf  # import di sini supaya halaman tetap tampil cepat
    return tf.keras.models.load_model(path, compile=False)


@st.cache_data
def load_info(path: str, mtime: float):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


if not MODEL_PATH.exists() or not INFO_PATH.exists():
    st.error("File model belum ada.")
    st.markdown(
        "Letakkan **`best_model.keras`** dan **`model_info.json`** (hasil download "
        "`streamlit_export.zip` dari notebook Kaggle) di folder yang sama dengan `app.py`, "
        "lalu refresh halaman ini."
    )
    st.stop()

info = load_info(str(INFO_PATH), INFO_PATH.stat().st_mtime)
CLASS_NAMES = info["class_names"]
IMG_SIZE = tuple(info["img_size"])
model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)


def version_mismatch():
    """Bandingkan versi major.minor TensorFlow/Keras sekarang dengan versi saat training."""
    import keras
    import tensorflow as tf
    mm = lambda v: ".".join(str(v).split("+")[0].split(".")[:2])
    out = []
    for lib, now, want in [("TensorFlow", tf.__version__, info.get("tensorflow_version")),
                           ("Keras", keras.__version__, info.get("keras_version"))]:
        if want and mm(now) != mm(want):
            out.append(f"{lib} terpasang {now}, model dilatih dengan {want}")
    return out


def meta(cls):
    return CLASS_META.get(cls, {"label": cls.title(), "emoji": "🖼️", "color": "#0E7490", "desc": ""})


def open_image(data: bytes) -> Image.Image:
    """Buka & validasi gambar (rotasi EXIF diluruskan, dipaksa RGB). Error di sini = file rusak."""
    img = Image.open(io.BytesIO(data))
    img.load()
    return ImageOps.exif_transpose(img).convert("RGB")


def prepare(data: bytes) -> np.ndarray:
    """Sama persis dengan load_image() di notebook: decode TF → resize bilinear → bulatkan ke uint8.
    Decoder PIL hanya dipakai kalau foto perlu diputar (EXIF) atau formatnya tidak didukung TF (WEBP).
    Nilai tetap 0-255; normalisasi sudah ada di dalam model."""
    import tensorflow as tf
    with Image.open(io.BytesIO(data)) as im:
        fmt, orientation = im.format, im.getexif().get(0x0112, 1)
    if fmt in ("JPEG", "PNG", "BMP", "GIF") and orientation == 1:
        img = tf.io.decode_image(data, channels=3, expand_animations=False)
    else:
        img = np.asarray(open_image(data), dtype=np.uint8)
    arr = tf.image.resize(img, IMG_SIZE, method="bilinear")
    arr = tf.cast(tf.clip_by_value(tf.round(arr), 0, 255), tf.uint8)
    return tf.cast(arr, tf.float32).numpy()


@st.cache_data(show_spinner=False, max_entries=50)
def predict(datas: tuple, model_key: float) -> np.ndarray:
    """Prediksi di-cache berdasarkan isi file (dan versi model): geser slider tidak memicu prediksi ulang."""
    batch = np.stack([prepare(d) for d in datas])
    return model.predict(batch, verbose=0)


def assess_prediction(prob, min_conf=0.60, min_margin=0.15):
    """Nilai tingkat keyakinan prediksi tanpa mengubah model.

    - perlu_dicek: skor tertinggi rendah
    - campuran: dua kandidat teratas berdekatan
    - meyakinkan: skor utama cukup tinggi dan terpisah dari kandidat kedua
    """
    order = np.argsort(prob)[::-1]
    top1_idx, top2_idx = int(order[0]), int(order[1])
    top1, top2 = float(prob[top1_idx]), float(prob[top2_idx])
    margin = top1 - top2
    if top1 < min_conf:
        status = "perlu_dicek"
    elif margin < min_margin:
        status = "campuran"
    else:
        status = "meyakinkan"
    return {
        "status": status,
        "top1_idx": top1_idx,
        "top2_idx": top2_idx,
        "top1": top1,
        "top2": top2,
        "margin": margin,
    }


def status_text(status):
    return {
        "meyakinkan": ("✅ Hasil cukup meyakinkan", "Model melihat satu kategori yang paling dominan pada gambar ini."),
        "campuran": ("🟡 Gambar memiliki ciri campuran", "Dua kategori teratas memiliki skor yang berdekatan. Ini wajar pada pemandangan yang memuat lebih dari satu unsur, misalnya gunung dan hutan."),
        "perlu_dicek": ("🔎 Hasil perlu diperiksa", "Model belum cukup yakin. Gambar mungkin kurang jelas, memiliki banyak unsur, atau berada di luar enam kategori yang dikenali."),
    }[status]


def prob_chart(prob, top_k):
    """Bar chart horizontal untuk top-k kategori, yang tertinggi di atas."""
    order = np.argsort(prob)[-top_k:]
    height = 70 + 42 * top_k
    labels = [f"{meta(CLASS_NAMES[i])['emoji']} {meta(CLASS_NAMES[i])['label']}" for i in order]
    colors = [meta(CLASS_NAMES[i])["color"] for i in order]
    fig = go.Figure(go.Bar(
        x=prob[order] * 100, y=labels, orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{p * 100:.1f}%" for p in prob[order]], textposition="outside", textfont=dict(size=14),
        hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
    ))
    fig.update_layout(
        height=height, margin=dict(l=10, r=40, t=10, b=10),
        xaxis=dict(range=[0, 112], showgrid=False, visible=False),
        yaxis=dict(tickfont=dict(size=14)),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🏞️ SceneSense")
    st.caption("Klasifikasi citra pemandangan berbasis deep learning")

    st.markdown("### ⚙️ Tampilan")
    top_k = st.radio("Jumlah kandidat yang ditampilkan", [3, 6], horizontal=True, index=0,
                     help="Tampilkan 3 kandidat teratas untuk tampilan ringkas, atau seluruh 6 kategori.")
    with st.expander("Pengaturan lanjutan"):
        st.caption("Pengaturan ini hanya mengubah cara hasil dijelaskan, bukan model AI.")
        threshold = st.slider(
            "Skor minimum untuk hasil yang cukup yakin", 0.40, 0.90, 0.60, 0.05,
            help="Jika skor tertinggi lebih rendah dari batas ini, hasil ditandai 'perlu diperiksa'.",
        )
        margin_threshold = st.slider(
            "Batas kedekatan dua kandidat", 0.05, 0.30, 0.15, 0.05,
            help="Jika selisih dua kandidat teratas lebih kecil dari batas ini, hasil ditandai sebagai 'ciri campuran'.",
        )

    st.markdown("### 🧠 Model")
    st.markdown(f"**{info['model_name']}**")
    st.metric("Akurasi uji", f"{info['test_accuracy'] * 100:.2f}%")
    st.metric("Macro F1 uji", f"{info['macro_f1']:.4f}")
    if "macro_f1_clean" in info:
        st.caption(f"Macro F1 uji tanpa gambar duplikat train: {info['macro_f1_clean']:.4f}")
    st.caption(f"{info['params']:,} parameter · input {IMG_SIZE[0]}×{IMG_SIZE[1]} px · "
               f"diuji pada {info['n_test_images']:,} gambar")
    for msg in version_mismatch():
        st.warning(f"⚠️ {msg}. Pasang versi yang sama (lihat requirements.txt dari notebook) "
                   "agar hasil prediksi konsisten.")

    st.markdown("### 📖 Cara pakai")
    st.markdown(
        "1. Unggah satu atau beberapa foto, atau ambil foto dari kamera.\n"
        "2. Aplikasi menampilkan kategori pemandangan yang paling dominan.\n"
        "3. Perhatikan status hasil: meyakinkan, campuran, atau perlu diperiksa.\n"
        "4. Jika banyak gambar, hasil dapat diunduh sebagai CSV."
    )

# ------------------------------------------------------------------
# Hero
# ------------------------------------------------------------------
chips = "".join(f'<span class="chip">{meta(c)["emoji"]} {meta(c)["label"]}</span>' for c in CLASS_NAMES)
st.markdown(
    f"""
    <div class="hero">
      <h1>🏞️ SceneSense</h1>
      <p>Unggah foto pemandangan. SceneSense akan membantu mengenali kategori yang paling dominan dan menjelaskan seberapa meyakinkan hasilnya.</p>
      <div class="chips">{chips}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_pred, tab_kelas, tab_model = st.tabs(["🔍 Klasifikasi", "🗂️ Kategori", "📊 Tentang Model"])

st.caption("SceneSense mengenali 6 kategori pemandangan. Hasil menunjukkan kategori yang paling dominan pada keseluruhan gambar, bukan mendeteksi setiap objek di dalamnya.")

# ------------------------------------------------------------------
# Tab 1 — Klasifikasi
# ------------------------------------------------------------------
with tab_pred:
    src = st.radio("Sumber gambar", ["📁 Upload file", "📷 Kamera"], horizontal=True,
                   label_visibility="collapsed")

    images, names, datas = [], [], []

    def add(data, name):
        try:
            images.append(open_image(data))
            names.append(name)
            datas.append(data)
        except Exception:
            st.warning(f"File **{html.escape(name)}** tidak bisa dibaca sebagai gambar, dilewati.")

    if src.startswith("📁"):
        files = st.file_uploader(
            "Seret & lepas foto di sini (JPG/PNG/WEBP, boleh lebih dari satu)",
            type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True,
            help="Format HEIC dari iPhone belum didukung, ubah dulu ke JPG.",
        )
        for f in files or []:
            add(f.getvalue(), f.name)
    else:
        shot = st.camera_input("Ambil foto")
        if shot:
            add(shot.getvalue(), "foto_kamera.jpg")

    if not images:
        st.info("👆 Belum ada gambar. Unggah foto pemandangan untuk mulai menganalisis. Anda bisa mencoba foto gunung, hutan, laut, jalan, bangunan, atau gletser.")
    else:
        with st.spinner("Menganalisis gambar…"):
            probs = predict(tuple(datas), MODEL_PATH.stat().st_mtime)

        # ---------- Satu gambar: tampilan detail ----------
        if len(images) == 1:
            prob = probs[0]
            assessment = assess_prediction(prob, threshold, margin_threshold)
            idx = assessment["top1_idx"]
            idx2 = assessment["top2_idx"]
            cls, conf = CLASS_NAMES[idx], assessment["top1"]
            cls2, conf2 = CLASS_NAMES[idx2], assessment["top2"]
            m, m2 = meta(cls), meta(cls2)
            title, explanation = status_text(assessment["status"])

            left, right = st.columns([1, 1.15], gap="large")
            with left:
                st.image(images[0], width="stretch", caption=names[0])
            with right:
                st.markdown(
                    f"""
                    <div class="result-card" style="background: linear-gradient(135deg, {m['color']}, {m['color']}CC);">
                      <div class="small">Kategori paling dominan</div>
                      <div class="big">{m['emoji']} {m['label']}</div>
                      <div class="conf">Skor keyakinan model <b>{conf * 100:.1f}%</b></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if assessment["status"] == "meyakinkan":
                    st.success(f"**{title}**  \n{explanation}")
                elif assessment["status"] == "campuran":
                    st.warning(f"**{title}**  \n{explanation}  \nKandidat terdekat: **{m2['emoji']} {m2['label']} ({conf2 * 100:.1f}%)**.")
                else:
                    st.warning(f"**{title}**  \n{explanation}  \nJangan gunakan hasil ini sebagai keputusan pasti.")

                st.caption(m["desc"])
                st.markdown(f"**Kandidat kategori** (top {top_k})")
                st.plotly_chart(prob_chart(prob, top_k), width="stretch",
                                config={"displayModeBar": False})
                st.caption("Skor menunjukkan tingkat keyakinan relatif model terhadap enam kategori. Nilai ini bukan jaminan kebenaran dan bukan probabilitas dunia nyata yang terkalibrasi.")

        # ---------- Banyak gambar: galeri + tabel ----------
        else:
            assessments = [assess_prediction(p, threshold, margin_threshold) for p in probs]
            pred_idx = np.array([a["top1_idx"] for a in assessments])
            second_idx = np.array([a["top2_idx"] for a in assessments])
            confs = np.array([a["top1"] for a in assessments])
            second_confs = np.array([a["top2"] for a in assessments])
            margins = np.array([a["margin"] for a in assessments])
            statuses = [a["status"] for a in assessments]
            ringkas = pd.Series([meta(CLASS_NAMES[i])["label"] for i in pred_idx]).value_counts()

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Jumlah gambar", len(images))
            m2.metric("Kategori terbanyak", f"{ringkas.index[0]} ({ringkas.iloc[0]})")
            m3.metric("Ciri campuran", statuses.count("campuran"))
            m4.metric("Perlu diperiksa", statuses.count("perlu_dicek"))

            st.markdown("#### Hasil per gambar")
            ncol = 4
            for start in range(0, len(images), ncol):
                cols = st.columns(ncol)
                for col, i in zip(cols, range(start, min(start + ncol, len(images)))):
                    m = meta(CLASS_NAMES[pred_idx[i]])
                    with col:
                        st.image(images[i], width="stretch")
                        badge = {"meyakinkan": "✅", "campuran": "🟡", "perlu_dicek": "🔎"}[statuses[i]]
                        st.markdown(
                            f"""<div class="mini-card" style="border-left: 5px solid {m['color']};">
                                <div class="lbl">{badge} {m['emoji']} {m['label']}</div>
                                <div style="font-size:.85rem;opacity:.8">Skor {confs[i] * 100:.1f}% · {html.escape(names[i][:26])}</div>
                                </div>""",
                            unsafe_allow_html=True,
                        )

            df = pd.DataFrame(probs.round(4), columns=[meta(c)["label"] for c in CLASS_NAMES])
            df.insert(0, "file", names)
            df.insert(1, "kategori_dominan", [meta(CLASS_NAMES[i])["label"] for i in pred_idx])
            df.insert(2, "skor_utama", confs.round(4))
            df.insert(3, "kandidat_2", [meta(CLASS_NAMES[i])["label"] for i in second_idx])
            df.insert(4, "skor_kandidat_2", second_confs.round(4))
            df.insert(5, "selisih_top1_top2", margins.round(4))
            df.insert(6, "status", [{"meyakinkan": "Meyakinkan", "campuran": "Ciri campuran", "perlu_dicek": "Perlu diperiksa"}[s] for s in statuses])
            with st.expander("📋 Lihat tabel lengkap"):
                st.dataframe(df, width="stretch", hide_index=True)
            st.download_button("⬇️ Unduh hasil (CSV)", df.to_csv(index=False).encode("utf-8"),
                               "hasil_klasifikasi.csv", "text/csv", width="stretch")

# ------------------------------------------------------------------
# Tab 2 — Kategori
# ------------------------------------------------------------------
with tab_kelas:
    st.markdown("SceneSense dilatih untuk mengenali **6 kategori pemandangan** berikut. Untuk hasil terbaik, gunakan foto yang memang menampilkan salah satu kategori ini sebagai pemandangan utama.")
    st.info("💡 Foto yang tidak termasuk enam kategori—misalnya orang, hewan, makanan, atau dokumen—berada di luar cakupan model. Aplikasi dapat memberi tanda ketika hasil kurang meyakinkan, tetapi tidak dapat menjamin semua gambar di luar cakupan akan selalu terdeteksi.")
    cols = st.columns(3)
    for i, c in enumerate(CLASS_NAMES):
        m = meta(c)
        with cols[i % 3]:
            st.markdown(
                f"""<div class="class-card" style="border-top: 4px solid {m['color']};">
                    <div class="em">{m['emoji']}</div><b>{m['label']}</b>
                    <span style="opacity:.55;font-size:.8rem"> · {c}</span>
                    <p>{m['desc']}</p></div>""",
                unsafe_allow_html=True,
            )
            st.write("")

# ------------------------------------------------------------------
# Tab 3 — Tentang model
# ------------------------------------------------------------------
with tab_model:
    st.markdown(f"Model yang digunakan: **{info['model_name']}**. Model ini dipilih berdasarkan Macro F1 terbaik pada data validasi, kemudian kinerjanya dilaporkan pada data uji.")
    st.markdown("#### Cara membaca hasil")
    st.markdown(
        "- **✅ Hasil cukup meyakinkan**: satu kategori lebih dominan dibanding kandidat lainnya.\n"
        "- **🟡 Ciri campuran**: dua kategori teratas memiliki skor berdekatan, misalnya foto gunung dengan hutan yang sama-sama dominan.\n"
        "- **🔎 Perlu diperiksa**: skor tertinggi masih rendah; gambar mungkin kurang jelas atau di luar cakupan enam kategori.\n"
        "\n**Catatan:** aplikasi mengklasifikasikan keseluruhan pemandangan (*scene classification*), bukan mendeteksi setiap objek di dalam foto."
    )
    comp = pd.DataFrame(info.get("comparison", []))
    if not comp.empty:
        st.markdown("#### Perbandingan model (validasi & uji)")
        st.dataframe(comp, width="stretch", hide_index=True)

        fig = go.Figure()
        for metric, color in [("Val Macro F1", "#94A3B8"), ("Test Accuracy", "#0E7490"),
                              ("Test Macro F1", "#16A34A")]:
            if metric in comp:
                fig.add_bar(name=metric, x=comp["Model"], y=comp[metric], marker_color=color,
                            text=[f"{v:.4f}" for v in comp[metric]], textposition="outside")
        fig.update_layout(barmode="group", height=340, yaxis=dict(range=[0, 1.08]),
                          margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.12),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    st.markdown("#### Detail")
    lines = [
        f"- Dataset: Intel Image Classification (Kaggle): {info['n_train_images']:,} latih"
        + (f", {info['n_val_images']:,} validasi" if "n_val_images" in info else "")
        + f", {info['n_test_images']:,} uji",
        f"- Ukuran input: {IMG_SIZE[0]}×{IMG_SIZE[1]} piksel RGB",
    ]
    if "split" in info:
        lines.append(f"- Pembagian data: {info['split']}")
    if "n_test_leak" in info:
        lines.append(f"- Gambar uji yang punya kembaran di data latih: {info['n_test_leak']} "
                     f"(Macro F1 tanpa gambar tersebut: {info.get('macro_f1_clean', float('nan')):.4f})")
    lines.append(f"- Dilatih dengan TensorFlow {info.get('tensorflow_version', '-')}, "
                 f"Keras {info.get('keras_version', '-')}")
    st.markdown("\n".join(lines))

st.markdown('<div class="footer">SceneSense · Klasifikasi pemandangan berbasis TensorFlow & Streamlit</div>',
            unsafe_allow_html=True)
