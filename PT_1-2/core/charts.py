"""Komponen visualisasi Plotly yang selaras dengan modul klasifikasi citra."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from core.config import get_class_meta


def build_probability_chart(
    prob: np.ndarray,
    class_names: list[str],
    top_k: int = 3,
) -> go.Figure:
    """Membuat grafik batang horizontal untuk top-k kategori dengan skor tertinggi di atas."""
    k = max(1, min(int(top_k), len(class_names)))
    order = np.argsort(prob)[-k:]
    height = 70 + 42 * k
    labels = [
        f"{get_class_meta(class_names[i])['emoji']} {get_class_meta(class_names[i])['label']}"
        for i in order
    ]
    colors = [get_class_meta(class_names[i])["color"] for i in order]

    fig = go.Figure(
        go.Bar(
            x=prob[order] * 100.0,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{p * 100:.1f}%" for p in prob[order]],
            textposition="outside",
            textfont=dict(size=14),
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=45, t=10, b=10),
        xaxis=dict(range=[0, 114], showgrid=False, visible=False),
        yaxis=dict(tickfont=dict(size=14)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_comparison_chart(comp_df: pd.DataFrame) -> go.Figure:
    """Membuat grafik perbandingan Val Macro F1, Test Accuracy, dan Test Macro F1 antarmodel."""
    fig = go.Figure()
    metrics = [
        ("Val Macro F1", "#94A3B8"),
        ("Test Accuracy", "#0E7490"),
        ("Test Macro F1", "#16A34A"),
    ]
    for metric, color in metrics:
        if metric in comp_df.columns:
            fig.add_bar(
                name=metric,
                x=comp_df["Model"],
                y=comp_df[metric],
                marker_color=color,
                text=[f"{v:.4f}" for v in comp_df[metric]],
                textposition="outside",
            )
    fig.update_layout(
        barmode="group",
        height=350,
        yaxis=dict(range=[0, 1.10], title="Skor"),
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", y=1.14),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_confusion_matrix_chart(
    matrix: list[list[int]],
    class_names: list[str],
) -> go.Figure:
    """Membuat heatmap confusion matrix uji untuk MobileNetV2 (TL + FT) sesuai halaman 40 modul."""
    labels = [f"{get_class_meta(c)['label']} ({c})" for c in class_names]
    z = np.asarray(matrix, dtype=int)

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            colorscale="Blues",
            text=z,
            texttemplate="%{text}",
            textfont=dict(size=13),
            hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        height=430,
        xaxis=dict(title="Prediksi Model", side="bottom"),
        yaxis=dict(title="Label Aktual", autorange="reversed"),
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_dataset_distribution_chart(
    dataset_counts: dict[str, dict[str, int]],
    class_names: list[str],
) -> go.Figure:
    """Membuat grafik distribusi kelas seg_train vs seg_test (Pertemuan 1 EDA)."""
    labels = [f"{get_class_meta(c)['emoji']} {get_class_meta(c)['label']}" for c in class_names]
    train_vals = [dataset_counts["seg_train"].get(c, 0) for c in class_names]
    test_vals = [dataset_counts["seg_test"].get(c, 0) for c in class_names]

    fig = go.Figure()
    fig.add_bar(
        name="seg_train (14.034)",
        x=labels,
        y=train_vals,
        marker_color="#0E7490",
        text=train_vals,
        textposition="outside",
    )
    fig.add_bar(
        name="seg_test (3.000)",
        x=labels,
        y=test_vals,
        marker_color="#16A34A",
        text=test_vals,
        textposition="outside",
    )
    fig.update_layout(
        barmode="group",
        height=330,
        yaxis=dict(title="Jumlah Gambar", range=[0, max(train_vals) * 1.18]),
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", y=1.14),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig

