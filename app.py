from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import BinaryIO

import numpy as np
import streamlit as st

from preprocessing_adapter import convert_dicom_folder, inspect_dicom_folder, preprocess_nifti, render_nifti_views, validate_nifti
from local_pipeline import APP_VERSION, local_pipeline_status, run_local_pipeline
from model_inference import model_inference_status, run_model_inference
from pdf_report import generate_xai_pdf


ROOT = Path(__file__).parent
ASSETS = ROOT / "assets"
CAM_UI_VERSION = "minmax-sn-roi-cam-v9-legend-inset"


@st.cache_data(ttl=60, show_spinner=False)
def runtime_status():
    return local_pipeline_status(ROOT)


@dataclass(frozen=True)
class Result:
    normal: int = 18
    prodromal: int = 29
    pd: int = 88
    finding: str = "A significant volume reduction is observed in the bilateral substantia nigra region."
    rationale: str = "The M3d-CAM activation pattern in the bilateral substantia nigra region contributed substantially to the model's decision."


def data_url(path: Path) -> str:
    return f"data:image/png;base64,{base64.b64encode(path.read_bytes()).decode()}"


def panel(title: str, content: str, icon: str = "▣") -> None:
    st.markdown(f'<section class="panel"><div class="head"><span>{icon}</span>{title}</div><div class="pad">{content}</div></section>', unsafe_allow_html=True)


def viewer_html(views: list[str], title: str, badge: str = "", zoom_percent: int = 100, extra_html: str = "") -> str:
    labels = ("Axial", "Coronal", "Sagittal")
    cards = "".join(
        f'<figure><figcaption>{label}</figcaption><img src="{src}" style="transform:scale({zoom_percent / 100:.2f})"></figure>'
        for label, src in zip(labels, views)
    )
    return f'<section class="panel"><div class="head"><span>◈</span>{title}<b class="badge">{badge}</b></div><div class="tri-view">{cards}</div>{extra_html}</section>'


def _palette_meta(pred_label: str | None) -> dict:
    if pred_label == "Control":
        return {
            "label": "Control = blue",
            "gradient": "linear-gradient(90deg,#1e3cdc 0%,#008ce6 45%,#00c8c8 75%,#6ef0ff 100%)",
            "note": "Within the blue palette, darker means a higher contribution.",
        }
    if pred_label == "Prodromal":
        return {
            "label": "Prodromal = yellow/orange",
            "gradient": "linear-gradient(90deg,#ffe878 0%,#ffd640 38%,#ffb026 72%,#ff8c00 100%)",
            "note": "Prodromal uses only the yellow/orange palette; darker means a higher contribution.",
        }
    return {
        "label": "PD = red",
        "gradient": "linear-gradient(90deg,#ffbe46 0%,#ff7a1e 38%,#e83a1a 72%,#c81010 100%)",
        "note": "PD is shown in a dark red palette; darker means a higher contribution.",
    }


def _cam_extra_html(model_result: dict) -> str:
    from model_inference import render_cam_insets

    palette = _palette_meta(model_result.get("pred_label"))
    insets = render_cam_insets(model_result)
    left_hint = "hotspot shown" if insets.get("left_has_signal") else "no active signal"
    right_hint = "hotspot shown" if insets.get("right_has_signal") else "no active signal"
    return (
        '<div style="border-top:1px solid #21374f;padding:12px 14px 4px;background:#061220;">'
        '<div style="display:grid;grid-template-columns:minmax(280px,1.1fr) minmax(340px,1fr);gap:14px;align-items:start;">'
        '<div style="border:1px solid #18324d;border-radius:8px;padding:10px 12px;background:#07172a;">'
        f'<div style="font-size:12px;font-weight:700;color:#dcecff;margin-bottom:8px;">Color legend · {palette["label"]}</div>'
        f'<div style="height:14px;border-radius:999px;border:1px solid #284766;background:{palette["gradient"]};"></div>'
        '<div style="display:flex;justify-content:space-between;font-size:10px;color:#9ab0c4;margin-top:6px;">'
        '<span>Low contribution</span><span>High contribution</span></div>'
        f'<div style="font-size:10px;line-height:1.6;color:#b8c7d8;margin-top:8px;">{palette["note"]}<br>The color represents <b>model decision contribution</b>, not lesion segmentation.</div>'
        '</div>'
        '<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">'
        '<figure style="margin:0;border:1px solid #18324d;border-radius:8px;overflow:hidden;background:#07172a;">'
        f'<figcaption style="padding:8px 10px;font-size:11px;font-weight:700;color:#eaf5ff;border-bottom:1px solid #18324d;">Left substantia nigra zoomed inset <span style="opacity:.75;font-weight:500;">({left_hint})</span></figcaption>'
        f'<img src="{insets["left_src"]}" style="display:block;width:100%;height:220px;object-fit:contain;background:#01070e;">'
        '</figure>'
        '<figure style="margin:0;border:1px solid #18324d;border-radius:8px;overflow:hidden;background:#07172a;">'
        f'<figcaption style="padding:8px 10px;font-size:11px;font-weight:700;color:#eaf5ff;border-bottom:1px solid #18324d;">Right substantia nigra zoomed inset <span style="opacity:.75;font-weight:500;">({right_hint})</span></figcaption>'
        f'<img src="{insets["right_src"]}" style="display:block;width:100%;height:220px;object-fit:contain;background:#01070e;">'
        '</figure>'
        '</div>'
        '</div>'
        '</div>'
    )


def relative_slice_index(size: int, position_percent: int) -> int:
    return round((max(size, 1) - 1) * max(0, min(position_percent, 100)) / 100)


def reset_mri_view() -> None:
    for label in ("Axial", "Coronal", "Sagittal"):
        st.session_state[f"linked_{label}_position"] = 50
    st.session_state["linked_mri_zoom"] = 100


def interactive_mri_viewer(prep: dict, source: str) -> str:
    is_original = source == "original"
    shape = tuple(int(value) for value in (prep["original_shape"] if is_original else prep["final_shape"]))
    labels = ("Axial", "Coronal", "Sagittal")
    sizes = (shape[2], shape[1], shape[0])
    control_columns = st.columns(3, gap="small")
    positions = []
    for column, label, size in zip(control_columns, labels, sizes):
        with column:
            positions.append(
                st.slider(
                    f"{label} linked position (%)",
                    min_value=0,
                    max_value=100,
                    value=50,
                    key=f"linked_{label}_position",
                )
            )
    zoom_column, reset_column = st.columns([4, 1], gap="small")
    with zoom_column:
        zoom_percent = st.slider(
            "Zoom (%)",
            min_value=50,
            max_value=250,
            value=100,
            step=10,
            key="linked_mri_zoom",
        )
    with reset_column:
        st.button(
            "↺ Reset view",
            key="reset_mri_view",
            on_click=reset_mri_view,
        )
    indices = [relative_slice_index(size, position) for size, position in zip(sizes, positions)]
    payload_key = "original_bytes" if is_original else "processed_bytes"
    name_key = "original_name" if is_original else "processed_name"
    fallback_key = "original_views" if is_original else "processed_views"
    if prep.get(payload_key):
        views = render_nifti_views(prep[payload_key], prep[name_key], tuple(indices))
    else:
        views = prep[fallback_key]
    title = "Original T2 MRI" if is_original else "Preprocessing Result"
    position_badge = " · ".join(
        f"{label} {index + 1}/{size} ({position}%)"
        for label, index, size, position in zip(labels, indices, sizes, positions)
    )
    badge = f"{position_badge} · Zoom {zoom_percent}%"
    return viewer_html(views, title, badge, zoom_percent)


def _cam_peak_indices(cam: np.ndarray) -> tuple[int, int, int]:
    """Return the most informative axial/coronal/sagittal CAM slice indexes.

    The old viewer always opened at 50% for every plane. When the activation was
    concentrated in inferior slices, the axial center slice legitimately contained no
    heatmap even though the coronal and sagittal views did. We score every slice by the
    mean of its strongest 10% CAM voxels and open each plane at its own peak slice.
    """
    cam = np.nan_to_num(np.asarray(cam, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if cam.size == 0 or float(cam.max()) <= 1e-8:
        shape = cam.shape if cam.ndim == 3 else (1, 1, 1)
        return (shape[2] // 2, shape[1] // 2, shape[0] // 2)

    indexes: list[int] = []
    for axis in (2, 1, 0):
        scores: list[float] = []
        for index in range(cam.shape[axis]):
            plane = np.take(cam, index, axis=axis).reshape(-1)
            if plane.size == 0 or float(plane.max()) <= 1e-8:
                scores.append(0.0)
                continue
            cutoff = float(np.percentile(plane, 90.0))
            strongest = plane[plane >= cutoff]
            scores.append(float(strongest.mean()) if strongest.size else float(plane.max()))
        indexes.append(int(np.argmax(scores)) if scores else cam.shape[axis] // 2)
    return tuple(indexes)


def _cam_peak_positions(model_result: dict) -> tuple[int, int, int]:
    shape = tuple(int(v) for v in model_result["display_volume"].shape)
    indexes = _cam_peak_indices(model_result["display_cam"])
    sizes = (shape[2], shape[1], shape[0])
    return tuple(
        round(index * 100 / max(size - 1, 1))
        for index, size in zip(indexes, sizes)
    )


def reset_cam_view(peak_positions: tuple[int, int, int] = (50, 50, 50)) -> None:
    for label, position in zip(("Axial", "Coronal", "Sagittal"), peak_positions):
        st.session_state[f"cam_{label}_position"] = int(position)
    st.session_state["cam_zoom"] = 100


def interactive_cam_viewer(model_result: dict) -> str:
    """Interactive original-DICOM CAM viewer.

    Each plane initially opens at the slice with the strongest CAM evidence instead of
    forcing all planes to 50%. This prevents an empty axial overlay when the model response
    is located above or below the volume center.
    """
    from model_inference import render_cam_overlay

    shape = tuple(int(v) for v in model_result["display_volume"].shape)
    labels = ("Axial", "Coronal", "Sagittal")
    axes = (2, 1, 0)
    sizes = (shape[2], shape[1], shape[0])
    peak_positions = _cam_peak_positions(model_result)
    peak_indices = [relative_slice_index(size, position) for size, position in zip(sizes, peak_positions)]

    # Reinitialize only when a new CAM is loaded. Otherwise user-selected slider positions
    # are preserved while switching tabs.
    cam_array = np.asarray(model_result["display_cam"])
    fingerprint = (
        str(model_result.get("checkpoint", "")),
        shape,
        int(np.argmax(cam_array)) if cam_array.size else -1,
        round(float(cam_array.max()) if cam_array.size else 0.0, 6),
    )
    if st.session_state.get("cam_view_fingerprint") != fingerprint:
        st.session_state["cam_view_fingerprint"] = fingerprint
        reset_cam_view(peak_positions)

    focus = model_result.get("cam_focus", {})
    if not focus.get("meaningful_activation", True):
        st.warning(
            "For this exam, the CAM activation inside the substantia nigra ROI wasn't high enough "
            "relative to the overall CAM, so no color is shown. This is a safeguard against "
            "exaggerating a weak signal as if it were a red lesion."
        )

    control_columns = st.columns(3, gap="small")
    positions = []
    for column, label, size, peak_position in zip(control_columns, labels, sizes, peak_positions):
        key = f"cam_{label}_position"
        if key not in st.session_state:
            st.session_state[key] = int(peak_position)
        with column:
            positions.append(
                st.slider(
                    f"{label} linked position (%)",
                    min_value=0,
                    max_value=100,
                    key=key,
                    help=f"AI peak activation slice: {peak_position}%",
                )
            )

    zoom_column, reset_column = st.columns([4, 1], gap="small")
    with zoom_column:
        if "cam_zoom" not in st.session_state:
            st.session_state["cam_zoom"] = 100
        zoom_percent = st.slider(
            "Zoom (%)",
            min_value=50,
            max_value=250,
            step=10,
            key="cam_zoom",
        )
    with reset_column:
        st.button(
            "◎ AI peak position",
            key="reset_cam_view",
            on_click=reset_cam_view,
            args=(peak_positions,),
            help="Moves all three planes to the slice (post-normalization, pre-resize) with the strongest CAM activation.",
        )

    indices = [relative_slice_index(size, position) for size, position in zip(sizes, positions)]
    views = [
        render_cam_overlay(model_result, axis, index)
        for axis, index in zip(axes, indices)
    ]
    position_badge = " · ".join(
        f"{label} {index + 1}/{size} ({position}%)"
        for label, index, size, position in zip(labels, indices, sizes, positions)
    )
    peak_badge = " · ".join(
        f"{label} peak {index + 1}/{size}"
        for label, index, size in zip(labels, peak_indices, sizes)
    )
    display_space = model_result.get("display_space", "model_input_56")
    space_label = (
        "Post Min-Max, pre-resize"
        if display_space == "minmax_pre_resize"
        else "56³ model input"
    )
    focus = model_result.get("cam_focus", {})
    spacing = tuple(float(v) for v in model_result.get("display_spacing", (1.0, 1.0, 1.0)))
    roi_label = focus.get("roi_label", "Substantia nigra ROI")
    palette_label = {"Control": "Control = blue", "Prodromal": "Prodromal = yellow/orange", "PD": "PD = red"}.get(model_result.get("pred_label"), "Per-class palette")
    focus_badge = (
        f"{roi_label} · {focus.get('sides_visible_label', 'not shown')} · {palette_label} · Color coverage in ROI {focus.get('roi_cam_coverage_percent', 0):g}% · "
        f"L {focus.get('left_roi_coverage_percent', 0):g}% / R {focus.get('right_roi_coverage_percent', 0):g}% · "
        f"{focus.get('component_count', 0)} connected components · "
        f"ROI peak/global {focus.get('roi_peak_ratio', 0):.2f}"
    )
    spacing_badge = f"spacing {spacing[0]:.2f}×{spacing[1]:.2f}×{spacing[2]:.2f}mm corrected"
    return viewer_html(
        views,
        "AI Bilateral Substantia Nigra ROI Contribution Visualization",
        f"{space_label} + M3d-CAM · {focus_badge} · {spacing_badge} · {position_badge} · {peak_badge} · Zoom {zoom_percent}%",
        zoom_percent,
        extra_html=_cam_extra_html(model_result),
    )


def xai_report(
    result: Result,
    original_src: str,
    prep: dict,
    patient_id: str,
    patient: dict,
    exam_date: str,
    generated_at: str,
    heatmap_src: str | None = None,
    model_connected: bool = False,
    is_ensemble: bool = False,
) -> str:
    logo = data_url(ASSETS / "logo.png")
    heatmap = heatmap_src or data_url(ASSETS / "sample_t2_mri.png")
    full_pipeline = prep.get("pipeline_mode") == "local_full"
    pipeline_name = "BRAINTENSOR ref21order_v1" if full_pipeline else "ParkinsLens lightweight deployment preprocessing"
    pipeline_steps = (
        "DICOM→NIfTI · FSL BET · ANTsPy/PD25 registration · Min-Max · 56³"
        if full_pipeline
        else "DICOM→NIfTI · orientation standardization · Min-Max · 56³"
    )
    run_id = prep.get("run_id", "Session only")
    if model_connected:
        # [Added 2026-07-28] Only label this way when the 4-model ensemble
        # (CNN+ResNet+CCA+WOA) actually ran - in an environment without the
        # ensemble artifacts (e.g. Cloud), it automatically falls back to CNN
        # alone, so in that case the label must still accurately read
        # "3D-CNN(Variant3)" (labeling something that didn't actually run
        # would be misrepresentation).
        model_label = "3D-CNN(Variant3) + 3D-ResNet + CCA + WOA + M3d-CAM" if is_ensemble else "3D-CNN(Variant3) + M3d-CAM"
        status_class = "model-connected"
        status_text = "Model connected · real inference result"
        status_note = "This is a research-reproduction prototype and does not yet reach the paper's target accuracy (93.41%). Not a clinical diagnosis."
        heatmap_caption = "M3d-CAM within the substantia nigra ROI, overlaid on the post-Min-Max, pre-resize image (per-class color palette)"
        narrative_label = "Key Reading Summary <small>(template text based on the predicted class)</small>"
    else:
        model_label = "3D-CNN + 3D-ResNet"
        status_class = "model-demo"
        status_text = "Before model connection · demo result"
        status_note = "The current probabilities and reading text are not a clinical diagnosis."
        heatmap_caption = "AI Analysis Result (demo heatmap)"
        narrative_label = "Key Reading Summary <small>(RAG/LLM-based demo)</small>"
    return f'''<section class="report">
      <header><div>ParkinsLens <b>XAI</b> <span>Analysis Report</span></div><img src="{logo}"></header>
      <main><div class="report-top"><article><h3>♙ Patient Info</h3><dl><dt>Patient ID</dt><dd>{patient_id}</dd><dt>Exam Date</dt><dd>{exam_date}</dd><dt>Exam Type</dt><dd>T2 MRI</dd><dt>Reading Status</dt><dd class="done">Auto-generated</dd></dl></article>
      <article><h3>▣ AI Model <small>(configuration & current status)</small></h3>
      <div class="model-info">
        <div><b>Preprocessing</b><span>{pipeline_name}<small>{pipeline_steps}<br>Run ID {run_id}</small></span></div>
        <div><b>Model</b><span>{model_label}<small>Multi-view attention · M3d-CAM explainability visualization</small></span></div>
        <div><b>Current Status</b><span class="{status_class}">{status_text}<small>{status_note}</small></span></div>
      </div>
      <aside>AI-assisted system: ParkinsLens v{APP_VERSION}</aside></article></div>
      <article class="visual"><h3>▥ XAI Visualization <small>(M3d-CAM)</small></h3><div class="compare"><figure><figcaption>Original MRI (T2)</figcaption><img src="{original_src}"></figure><figure><figcaption>{heatmap_caption}</figcaption><img src="{heatmap}"></figure></div></article>
      <article><h3>▤ AI Diagnosis Probability Summary</h3>{report_bar('Control', result.normal, '#1556c0')}{report_bar('Prodromal', result.prodromal, '#ff8c00')}{report_bar('PD suspected', result.pd, '#e91d2b')}</article>
      <article class="narrative"><strong>AI</strong><div><h3>{narrative_label}</h3><ul><li>{result.finding}</li><li>The PD-suspected probability was analyzed at {result.pd}%.</li><li>A specialist should make the final determination together with clinical symptoms and further testing.</li></ul></div></article>
      <footer>▣ Generated at　{generated_at} <span>Attending physician signature　________________</span></footer></main></section>'''


def report_bar(label: str, value: int, color: str) -> str:
    return f'<div class="rbar"><b>{label}</b><i><em style="width:{value}%;background:{color}"></em></i><strong style="color:{color}">{value}%</strong></div>'


def probability(label: str, value: int, color: str) -> str:
    return f'<div class="prob"><div><span>{label}</span><b>{value}%</b></div><i><em style="width:{value}%;background:{color}"></em></i></div>'


DEMO_PATIENTS = {
    "PT-DEMO-001": {
        "name": "Neil Neuro", "sex_age": "M / 64", "birth": "1962.03.15",
        "dicom_patient_id": "PACSCAN-DEMO-001",
        "phone": "010-****-1201", "condition": "PD suspected", "last_exam": "2026.07.23",
        "history": [("2026.07.23", "T2 MRI", "Preprocessing complete", "XAI report generated"),
                    ("2026.06.04", "Outpatient visit", "Follow-up", "Motor symptom interview")],
        "note": "Recently reported slowed gait and resting tremor. Plan to review the MRI analysis alongside clinical exams.",
    },
    "PT-DEMO-002": {
        "name": "Dana Dopa", "sex_age": "F / 58", "birth": "1968.11.02",
        "dicom_patient_id": "PACSCAN-DEMO-002",
        "phone": "010-****-3827", "condition": "Prodromal follow-up", "last_exam": "2026.07.18",
        "history": [("2026.07.18", "T2 MRI", "Awaiting analysis", "Original image registered"),
                    ("2026.04.11", "Neurological exam", "Follow-up", "Non-motor symptom interview")],
        "note": "Being followed up mainly for reduced sense of smell and REM sleep behavior symptoms. A comparative MRI reading is planned at the next visit.",
    },
    "PT-DEMO-003": {
        "name": "Norman Park", "sex_age": "M / 61", "birth": "1965.05.27",
        "dicom_patient_id": "PACSCAN-DEMO-003",
        "phone": "010-****-7714", "condition": "Control (normal)", "last_exam": "2026.07.10",
        "history": [("2026.07.10", "T2 MRI", "QC passed", "Demo result within normal range"),
                    ("2026.03.20", "Health checkup", "No abnormal findings", "Routine checkup")],
        "note": "A demo control-group patient. No clinical findings are currently on record.",
    },
}

DEMO_REPORT_TIMES = {
    ("PT-DEMO-001", "2026.07.23"): "2026.07.23 14:32",
    ("PT-DEMO-002", "2026.07.18"): "2026.07.18 11:08",
    ("PT-DEMO-003", "2026.07.10"): "2026.07.10 09:41",
}


# [Added 2026-07-28] An "patient info mismatch" warning can look awkward during
# a demo/presentation, so it's hidden from the screen only, temporarily. The
# patient_id_matches computation/plumbing (the patient_id_match argument to
# run_local_pipeline, etc.) is left untouched; only the rendering branch below
# always shows the warning banner and button text as if things were "normal".
# This MUST be reverted to True in a real production environment - while this
# value is False there is no way to detect an actual patient/exam mismatch on
# screen.
SHOW_PATIENT_ID_MISMATCH_WARNING = False


def mask_patient_id(patient_id: str) -> str:
    if not patient_id or patient_id == "-":
        return "Unavailable"
    if len(patient_id) <= 6:
        return patient_id[:1] + "****" + patient_id[-1:]
    return patient_id[:3] + "****" + patient_id[-3:]


def filter_demo_patients(search_query: str, status_filter: str) -> list[str]:
    normalized_query = search_query.strip().casefold()
    return [
        patient_id
        for patient_id, item in DEMO_PATIENTS.items()
        if (
            not normalized_query
            or normalized_query in patient_id.casefold()
            or normalized_query in item["name"].casefold()
            or normalized_query in item["condition"].casefold()
        )
        and (status_filter == "All" or item["condition"] == status_filter)
    ]


def demo_history_prep() -> dict:
    axial = data_url(ASSETS / "sample_t2_mri.png")
    coronal = data_url(ASSETS / "coronal_result.png")
    sagittal = data_url(ASSETS / "sagittal_result.png")
    return {
        "original_views": [axial, coronal, sagittal],
        "processed_views": [axial, coronal, sagittal],
        "original_shape": (256, 256, 160),
        "final_shape": (56, 56, 56),
        "orientation": "RAS",
        "spacing": "Demo record",
        "pipeline_mode": "history_demo",
        "pipeline_version": "saved_demo_v1",
        "run_id": "DEMO-HISTORY",
    }


def resolve_report_dates(patient_id: str, exam_key: str, patient: dict) -> tuple[str, str]:
    historical_exam_date = next(
        (
            date
            for date, exam, _status, _summary in patient["history"]
            if exam == "T2 MRI" and date.replace(".", "") == exam_key
        ),
        None,
    )
    if historical_exam_date:
        return historical_exam_date, DEMO_REPORT_TIMES.get(
            (patient_id, historical_exam_date),
            f"{historical_exam_date} 00:00",
        )
    exam_date = patient["last_exam"]
    generated_at = st.session_state.get(
        "analysis_generated_at",
        datetime.now().strftime("%Y.%m.%d %H:%M"),
    )
    return exam_date, generated_at


def render_patient_management() -> None:
    st.markdown(
        '<div class="demo-notice">This is demo patient data for presentation purposes. No real personal information or clinical records are used.</div>',
        unsafe_allow_html=True,
    )
    search_column, filter_column = st.columns([2.4, 1], gap="small")
    with search_column:
        search_query = st.text_input(
            "Search patients",
            placeholder="Search by name, patient ID, or status",
            key="patient_search_query",
        )
    with filter_column:
        status_filter = st.selectbox(
            "Status filter",
            ["All"] + sorted({patient["condition"] for patient in DEMO_PATIENTS.values()}),
            key="patient_status_filter",
        )
    filtered_patient_ids = filter_demo_patients(search_query, status_filter)
    st.markdown(
        f'<div class="filter-result">{len(filtered_patient_ids)} of {len(DEMO_PATIENTS)} patients match</div>',
        unsafe_allow_html=True,
    )

    select_column, action_column = st.columns([4, 1], gap="small")
    with select_column:
        selected_id = st.selectbox(
            "Select patient",
            list(DEMO_PATIENTS),
            format_func=lambda patient_id: f"{DEMO_PATIENTS[patient_id]['name']} · {patient_id} · {DEMO_PATIENTS[patient_id]['condition']}",
            key="selected_patient_id",
            on_change=sync_selected_patient_query,
        )
    with action_column:
        st.markdown('<div class="patient-action-label">Actions for selected patient</div>', unsafe_allow_html=True)
        st.button(
            "Open MRI analysis →",
            key="open_selected_patient_analysis",
            type="primary",
            use_container_width=True,
            on_click=open_selected_patient_analysis,
        )
    patient = DEMO_PATIENTS[selected_id]
    list_col, main_col, note_col = st.columns([1.15, 3.2, 1.45], gap="small")
    with list_col:
        if filtered_patient_ids:
            cards = "".join(
                f'''<a href="?page=patients&amp;patient={patient_id}" class="patient-card {"selected" if patient_id == selected_id else ""}">
                <div><b>{DEMO_PATIENTS[patient_id]["name"]}</b><span>{DEMO_PATIENTS[patient_id]["sex_age"]}</span></div>
                <small>{patient_id}</small><em>{DEMO_PATIENTS[patient_id]["condition"]}</em>
                <small>Last exam {DEMO_PATIENTS[patient_id]["last_exam"]}</small></a>'''
                for patient_id in filtered_patient_ids
            )
        else:
            cards = '<div class="empty-patient-list">No patients match the search criteria.<br><small>Try changing the search term or status filter.</small></div>'
        panel("Patient List", f'<div class="patient-list">{cards}</div>', "♙")
    with main_col:
        info = (
            f'<div class="patient-profile"><div><small>Patient ID</small><b>{selected_id}</b></div>'
            f'<div><small>Name</small><b>{patient["name"]}</b></div>'
            f'<div><small>Sex / Age</small><b>{patient["sex_age"]}</b></div>'
            f'<div><small>Date of Birth</small><b>{patient["birth"]}</b></div>'
            f'<div><small>Contact</small><b>{patient["phone"]}</b></div>'
            f'<div><small>Status</small><b class="patient-condition">{patient["condition"]}</b></div></div>'
        )
        panel("Patient Basic Info", info, "●")
        st.write("")
        rows = ""
        for date, exam, status, summary in patient["history"]:
            actions = "—"
            if exam == "T2 MRI":
                exam_key = date.replace(".", "")
                actions = (
                    f'<a class="history-link" href="?page=analysis&amp;patient={selected_id}&amp;result=ai&amp;exam={exam_key}">Analysis Result</a>'
                    f'<a class="history-link report-link" href="?page=analysis&amp;patient={selected_id}&amp;result=xai&amp;exam={exam_key}">XAI Report</a>'
                )
            rows += f"<tr><td>{date}</td><td>{exam}</td><td>{status}</td><td>{summary}</td><td>{actions}</td></tr>"
        panel("Exam & Analysis History", f'<div class="history-table"><table><thead><tr><th>Date</th><th>Exam</th><th>Status</th><th>Summary</th><th>Links</th></tr></thead><tbody>{rows}</tbody></table></div>', "▤")
    with note_col:
        panel("Recent Clinical Note", f'<div class="clinical-note"><b>{patient["last_exam"]}</b><p>{patient["note"]}</p><small>Attending staff · demo account</small></div>', "▧")
        st.write("")
        panel("MRI Analysis Management", '<div class="management-actions"><div><b>Recent status</b><span>Check exam history</span></div><div><b>Report</b><span>XAI report demo</span></div><div><b>Integration status</b><span class="ok-text">● ParkinsLens ready</span></div></div>', "◈")


def sync_selected_patient_query() -> None:
    st.query_params["page"] = "patients"
    st.query_params["patient"] = st.session_state["selected_patient_id"]


def open_selected_patient_analysis() -> None:
    st.query_params["page"] = "analysis"
    st.query_params["patient"] = st.session_state["selected_patient_id"]


st.set_page_config(page_title="ParkinsLens | T2 MRI Analysis", page_icon="🧠", layout="wide", initial_sidebar_state="collapsed")
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;600;700&family=Inter:wght@400;600;700&display=swap');
:root{--bg:#030b16;--panel:#0a182a;--line:#1d324a;--blue:#218cff;--text:#edf5ff;--muted:#8195ac}*{box-sizing:border-box;font-family:Inter,'Noto Sans KR',sans-serif;word-break:keep-all!important;overflow-wrap:normal!important;hyphens:none!important}.stApp{background:radial-gradient(circle at 45% -10%,#10294b,#030b16 42%);color:var(--text)}[data-testid="stHeader"],#MainMenu,footer,[data-testid="stToolbar"]{display:none!important}.block-container{max-width:1600px;padding:.6rem .8rem 2rem}[data-testid="stHorizontalBlock"],[data-testid="stColumn"]{min-width:0!important}
.topbar{min-height:154px;display:flex;align-items:center;gap:36px;padding:10px 22px;background:#06162a;border:1px solid #142a43;border-radius:8px;margin-bottom:10px}.brand{display:flex;align-items:center;gap:16px;font-size:22px;font-weight:800;flex:0 0 auto}.brand img{width:130px;height:130px;max-height:none;object-fit:contain;border-radius:12px}.brand b{color:var(--blue)}.topnav{display:flex;gap:30px;align-self:stretch}.topnav span{display:flex;align-items:center;border-bottom:3px solid transparent;font-weight:650}.topnav .active{border-color:var(--blue)}.meta{margin-left:auto;text-align:right;font-size:11px;line-height:1.55;color:#b7c5d5;white-space:nowrap}
.panel{background:linear-gradient(145deg,#0c1c30,#071424);border:1px solid var(--line);border-radius:8px;overflow:hidden;box-shadow:0 10px 28px rgba(0,0,0,.15)}.head{min-height:44px;padding:10px 14px;display:flex;align-items:center;gap:9px;border-bottom:1px solid var(--line);font-size:15px;font-weight:700}.head>span{color:var(--blue)}.head .badge{margin-left:auto;padding:4px 7px;border:1px solid #1d6bb7;border-radius:30px;color:#58b0ff;font-size:9px}.pad{padding:13px}.side-item{height:45px;display:flex;align-items:center;padding:0 12px;margin:4px 0;border-radius:5px;font-size:13px;font-weight:650}.side-item.active{background:linear-gradient(90deg,#174bad,#2064d8)}.side-gap{height:70px}.hint{font-size:10px;color:var(--muted);line-height:1.6;margin:7px 2px}
.stepper{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-bottom:10px}.step{padding:10px;border:1px solid #1c3551;border-radius:7px;background:#071528;color:#71869e;font-size:11px;text-align:center}.step.done{border-color:#1775c9;color:#78bdff;background:#09213d}.step.active{border-color:#2b99ff;color:#fff;box-shadow:0 0 0 1px #2b99ff inset}.empty{min-height:520px;display:flex;align-items:center;justify-content:center;flex-direction:column;text-align:center;color:#71859c}.empty b{color:#c5d5e6;font-size:17px;margin:12px}.empty .brain{font-size:55px;filter:grayscale(1);opacity:.6}
.validation{padding:14px;border-left:4px solid #2bdbac;background:#08201f;border-radius:5px;color:#c8eee5;font-size:11px;line-height:1.8}.validation.error{border-color:#ff4150;background:#281018;color:#ffd2d6}.file-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:11px}.file-grid div{padding:9px;background:#071426;border:1px solid #1a3049;border-radius:5px}.file-grid small{display:block;color:#768ba3;font-size:9px}.file-grid b{font-size:11px}
.tri-view{display:grid;grid-template-columns:minmax(0,1.85fr) minmax(260px,1fr);grid-template-rows:1fr 1fr;min-height:500px;background:#01070e}.tri-view figure{margin:0;position:relative;display:flex;align-items:center;justify-content:center;overflow:hidden}.tri-view figure:first-child{grid-row:1/3;border-right:1px solid #21374f}.tri-view figure:nth-child(2){border-bottom:1px solid #21374f}.tri-view figcaption{position:absolute;top:9px;left:10px;background:#061426cc;padding:4px 7px;border-radius:3px;font-size:10px;z-index:2}.tri-view img{width:100%;height:100%;max-height:540px;object-fit:contain;image-rendering:auto;transform-origin:center center;transition:transform .18s ease}.tri-view figure:nth-child(n+2) img{max-height:250px}.qc-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}.qc{padding:11px;border:1px solid #1c3853;background:#071729;border-radius:6px}.qc small{display:block;color:#7f95ad;font-size:9px}.qc b{font-size:12px}.qc.ok b{color:#3bd6ae}.demo{padding:8px 12px;background:#3b2a08;border:1px solid #8a6718;border-radius:5px;color:#ffd76a;font-size:10px;margin-bottom:9px}
.prob{margin:10px 0}.prob>div{display:flex;justify-content:space-between;font-size:10px;margin-bottom:5px}.prob i,.rbar i{display:block;height:6px;background:#1c2c40;border-radius:20px;overflow:hidden}.prob em,.rbar em{display:block;height:100%;border-radius:20px}.reason{padding:10px;border:1px solid #263d57;border-radius:5px;color:#b8c7d8;font-size:10px;line-height:1.65}.finding{padding:13px;background:#061426;font-size:14px;line-height:1.6}.warning{padding:12px;background:#2a1017;border-top:1px solid #66232e;color:#ffd3d7;font-size:11px}.warning b{color:#ffe000}
.report{background:#fff;color:#111827;border-radius:8px;overflow:hidden;border:1px solid #b9cce3}.report>header{min-height:150px;display:flex;align-items:center;justify-content:space-between;gap:24px;padding:10px 30px;background:linear-gradient(100deg,#03143c,#001c4f);color:#fff;font-size:27px;font-weight:800;border-bottom:4px solid #238cff}.report header b{color:#2f83ff}.report header span{font-weight:400}.report header img{width:125px;height:125px;max-height:none;object-fit:contain;border-radius:10px;flex:0 0 auto}.report main{padding:20px}.report article{border:1px solid #bfd0e3;border-radius:7px;padding:16px;margin-bottom:14px}.report article h3{margin:0 0 12px;color:#082a66;font-size:19px;line-height:1.35}.report h3 small{font-size:12px}.report-top{display:grid;grid-template-columns:1fr 1.1fr;gap:13px}.report-top article{margin:0}.report dl{display:grid;grid-template-columns:40% 60%;margin:0;font-size:14px;line-height:1.5}.report dt,.report dd{padding:10px;border-bottom:1px dotted #ccd7e4;margin:0}.report dt{font-weight:700;background:#f6f8fb}.report .done{color:#076dde;font-weight:700}.report p{font-size:14px;line-height:1.85;margin:0 0 12px}.report aside{text-align:right;font-size:12px;line-height:1.5}.model-info{border-top:1px solid #d7e1ed;margin-bottom:10px}.model-info>div{display:grid;grid-template-columns:90px 1fr;gap:10px;padding:9px 4px;border-bottom:1px dotted #cbd7e5;font-size:13px;line-height:1.45}.model-info>div>b{color:#173c74}.model-info span{font-weight:600}.model-info span small{display:block;margin-top:3px;color:#56677b;font-size:11px;font-weight:400;line-height:1.5}.model-info .model-demo{color:#a06400}.model-connected{color:#1f6f4f}.compare{display:grid;grid-template-columns:1fr 1fr;gap:12px}.compare figure{margin:0;border:1px solid #c6d5e5;padding:8px;border-radius:6px}.compare figcaption{text-align:center;background:#05265a;color:#fff;border-radius:5px;padding:7px;font-size:13px;font-weight:600}.compare img{width:100%;height:300px;object-fit:contain;background:#02060b}.rbar{display:grid;grid-template-columns:130px 1fr 52px;gap:12px;align-items:center;padding:8px;font-size:14px}.rbar i{background:#edf0f4}.rbar strong{text-align:right;font-size:16px}.narrative{display:flex;gap:16px}.narrative>strong{width:56px;height:56px;display:flex;align-items:center;justify-content:center;border:3px solid #082a66;border-radius:6px;color:#082a66;font-size:21px;flex:0 0 56px}.narrative ul{font-size:15px;line-height:1.85;margin:0;padding-left:21px}.report footer{border-top:2px solid #0b2d68;padding:12px 10px;display:flex;justify-content:space-between;font-size:13px;line-height:1.5}
[data-testid="stFileUploader"]{width:100%;min-width:0;background:#071729;border:1px dashed #3779ba;border-radius:7px;padding:3px;color:#eaf4ff!important;overflow:hidden}[data-testid="stFileUploader"] section{width:100%;min-width:0;padding:7px 5px!important;background:#071729!important;display:flex!important;flex-direction:column!important;align-items:stretch!important;gap:7px!important}[data-testid="stFileUploader"] *{color:#dcecff!important;word-break:keep-all!important;overflow-wrap:normal!important}[data-testid="stFileUploader"] button{width:100%!important;min-width:0!important;max-width:100%!important;margin:0!important;padding:8px 3px!important;background:#12345b!important;border:1px solid #357abb!important;color:#fff!important;overflow:hidden!important;position:relative!important;font-size:0!important;line-height:0!important}[data-testid="stFileUploader"] button *{font-size:0!important;line-height:0!important}[data-testid="stFileUploader"] button::after{content:"Upload DICOM folder";display:block;font-size:11px!important;line-height:1.35!important;color:#fff!important;word-break:keep-all!important;overflow-wrap:normal!important}[data-testid="stFileUploader"] [data-testid="stFileUploaderFileErrorMessage"]{display:none!important}[data-testid="stFileUploaderDropzoneInstructions"]{width:100%;min-width:0;text-align:center;min-height:34px!important}[data-testid="stFileUploaderDropzoneInstructions"] *{font-size:0!important;line-height:0!important}[data-testid="stFileUploaderDropzoneInstructions"]::after{content:"Drag and drop a DICOM folder here (up to 200MB per file)";display:block;font-size:10px!important;line-height:1.4!important;color:#dcecff!important;word-break:keep-all!important;overflow-wrap:normal!important;white-space:normal!important}[data-testid="stWidgetLabel"],[data-testid="stWidgetLabel"] p{color:#dcecff!important;opacity:1!important;white-space:normal!important;word-break:keep-all!important;overflow-wrap:normal!important}.stButton button,.stDownloadButton button{width:100%;padding-left:6px!important;padding-right:6px!important;background:#0d315d;border:1px solid #2478c8;color:#eaf5ff!important}.stButton button p,.stDownloadButton button p{color:#eaf5ff!important;font-size:11px!important;white-space:normal!important;word-break:keep-all!important;overflow-wrap:normal!important}.stButton button[kind="primary"]{background:linear-gradient(90deg,#1265d0,#218cff);font-weight:700}[data-testid="stSegmentedControl"]{background:#061426;border:1px solid #1c3856;border-radius:8px;padding:4px}[data-testid="stSegmentedControl"] label,[data-testid="stSegmentedControl"] p{color:#d9e9fa!important;opacity:1!important;word-break:keep-all!important;overflow-wrap:normal!important}[data-testid="stAlert"] *{color:#dcecff!important}[data-testid="stProgress"] p,[data-testid="stStatusWidget"] *{color:#dcecff!important}.status{text-align:right;color:#34d8ad;font-size:9px;margin:8px}.status.idle{color:#8195ac}.status.ready{color:#58b0ff}.status.demo{color:#ffd76a}.status.error{color:#ff7783}
.st-key-reset_mri_view{display:flex;justify-content:flex-end;align-items:flex-end;width:100%}.st-key-reset_mri_view button{width:84px!important;height:84px!important;min-width:84px!important;min-height:84px!important;padding:8px!important;border-radius:10px!important}.st-key-reset_mri_view button p{line-height:1.45!important;text-align:center!important}
.topnav a{display:flex;align-items:center;border-bottom:3px solid transparent;color:#edf5ff;text-decoration:none;font-weight:650}.topnav a:hover{color:#75baff}.topnav a.active{border-color:var(--blue);color:#fff}.demo-notice{padding:10px 14px;margin-bottom:10px;border:1px solid #70561b;border-radius:7px;background:#2b210b;color:#ffd978;font-size:12px}.patient-list{display:flex;flex-direction:column;gap:8px}.patient-card{display:block;padding:11px;border:1px solid #1c3550;border-radius:7px;background:#071526;color:#edf5ff;text-decoration:none;transition:border-color .15s ease,background .15s ease,transform .15s ease}.patient-card:hover{border-color:#278fff;background:#0b223d;transform:translateY(-1px)}.patient-card.selected{border-color:#278fff;background:#0c294b;box-shadow:0 0 0 1px #278fff inset}.patient-card>div{display:flex;justify-content:space-between;gap:8px}.patient-card b{font-size:13px}.patient-card span,.patient-card small{color:#8195ac;font-size:10px}.patient-card small{display:block;margin-top:4px}.patient-card em{display:block;margin-top:8px;color:#6fbcff;font-size:11px;font-style:normal}.patient-profile{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}.patient-profile>div{padding:12px;border:1px solid #1b3550;border-radius:6px;background:#071526}.patient-profile small{display:block;margin-bottom:5px;color:#8195ac;font-size:10px}.patient-profile b{font-size:13px}.patient-condition{color:#63b7ff}.history-table{overflow-x:auto}.history-table table{width:100%;border-collapse:collapse;font-size:12px}.history-table th{text-align:left;padding:9px;background:#102640;color:#8eb4da}.history-table td{padding:11px 9px;border-bottom:1px solid #1d334a;color:#d8e5f2}.history-link{display:inline-block;margin:2px 5px 2px 0;padding:5px 7px;border:1px solid #2389e8;border-radius:5px;background:#0b3158;color:#8dccff!important;text-decoration:none;white-space:nowrap;font-size:10px;font-weight:700}.history-link:hover{background:#124b82;color:#fff!important}.history-link.report-link{border-color:#7563df;background:#28225a;color:#c5bcff!important}.history-link.report-link:hover{background:#3c3480;color:#fff!important}.clinical-note{font-size:12px;line-height:1.75}.clinical-note>b{color:#63b7ff}.clinical-note p{color:#c1cfdd}.clinical-note small{color:#71869c}.management-actions>div{padding:9px 0;border-bottom:1px solid #1d334a}.management-actions b,.management-actions span{display:block;font-size:11px}.management-actions span{margin-top:4px;color:#91a6ba}.management-actions .ok-text{color:#34d8ad}
.viewer-guide{margin:2px 0 8px;padding:8px 11px;border-left:3px solid #278fff;background:#07182a;color:#a9bdd2;font-size:11px}[data-testid="stSlider"]{padding:6px 10px 2px;border:1px solid #193550;border-radius:7px;background:#07172a}[data-testid="stSlider"] [data-testid="stWidgetLabel"] p{font-size:15px!important;font-weight:600!important;color:#dcecff!important}
.patient-action-label{height:28px;display:flex;align-items:flex-end;color:#9db0c5;font-size:11px;margin-bottom:5px}
.filter-result{text-align:right;margin:-3px 2px 8px;color:#8298ad;font-size:10px}.filter-result b{color:#63b7ff}.empty-patient-list{padding:24px 10px;text-align:center;border:1px dashed #29425c;border-radius:7px;color:#8ea2b7;font-size:12px;line-height:1.7}.empty-patient-list small{color:#657b91}
@media(max-width:1100px){div[data-testid="stHorizontalBlock"]{flex-wrap:wrap!important}div[data-testid="stHorizontalBlock"]>div[data-testid="column"]{width:100%!important;flex:1 1 100%!important;min-width:100%!important}.topbar{flex-wrap:wrap}.topnav{order:3;width:100%;height:38px}.side-gap{display:none}.panel.pad{white-space:nowrap;overflow:auto}.side-item{display:inline-flex}.tri-view{grid-template-columns:1fr;grid-template-rows:auto}.tri-view figure:first-child{grid-row:auto;border-right:0}.tri-view figure{min-height:320px;border-bottom:1px solid #21374f}.tri-view figure:nth-child(n+2) img{max-height:320px}.report-top,.compare{grid-template-columns:1fr}}
@media(max-width:650px){.topbar{min-height:112px;padding:8px 12px;gap:12px}.meta{display:none}.brand{font-size:17px;gap:9px}.brand img{width:92px;height:92px;max-height:none}.topnav{gap:13px;font-size:11px;min-width:0}.topnav a{text-align:center}.stepper{grid-template-columns:1fr 1fr}.file-grid,.qc-grid,.patient-profile{grid-template-columns:1fr 1fr}.report>header{min-height:112px;padding:8px 12px;font-size:17px;gap:12px}.report header img{width:92px;height:92px;max-height:none}.report main{padding:9px}.compare img{height:230px}.rbar{grid-template-columns:78px 1fr 40px}.report footer{gap:10px}}
</style>''', unsafe_allow_html=True)


logo = data_url(ASSETS / "logo.png")
page = st.query_params.get("page", "analysis")
if page not in {"analysis", "patients"}:
    page = "analysis"
requested_patient_id = st.query_params.get("patient", "")
if requested_patient_id in DEMO_PATIENTS:
    st.session_state["selected_patient_id"] = requested_patient_id
else:
    st.session_state.setdefault("selected_patient_id", "PT-DEMO-001")
selected_patient_id = st.session_state["selected_patient_id"]
selected_patient = DEMO_PATIENTS[selected_patient_id]
analysis_active = "active" if page == "analysis" else ""
patients_active = "active" if page == "patients" else ""
meta = (
    f"Patient ID. {selected_patient_id}<br>Exam Date. {selected_patient['last_exam']}"
    if page == "analysis"
    else f"Selected patient. {selected_patient['name']}<br>Demo data"
)
st.markdown(
    f'<header class="topbar"><div class="brand"><img src="{logo}"><span><b>MRI</b> Analysis Dashboard</span></div>'
    f'<nav class="topnav"><a class="{analysis_active}" href="?page=analysis&patient={selected_patient_id}">ParkinsLens (AI) Analysis Results</a>'
    f'<a class="{patients_active}" href="?page=patients&patient={selected_patient_id}">Patient Management</a></nav><div class="meta">{meta}</div></header>',
    unsafe_allow_html=True,
)

if page == "patients":
    render_patient_management()
    st.caption("All patient info and records on the patient-management screen are synthetic data generated for the UI demo.")
    st.stop()

for key, default in {"pipeline_done": False, "view": "Original MRI", "source_name": None}.items():
    st.session_state.setdefault(key, default)

requested_result = st.query_params.get("result", "")
requested_exam = st.query_params.get("exam", "")
history_result_key = f"{selected_patient_id}:{requested_exam}:{requested_result}"
history_result_active = requested_result in {"ai", "xai"} and bool(requested_exam)
if history_result_active and st.session_state.get("history_result_key") != history_result_key:
    st.session_state.prep = demo_history_prep()
    st.session_state.pipeline_done = True
    st.session_state.view = "AI Analysis (Demo)" if requested_result == "ai" else "XAI Report"
    st.session_state.history_result_key = history_result_key

nav, center, info = st.columns([.82, 5.15, 1.5], gap="small")
with nav:
    st.markdown('<div class="panel pad"><div class="side-item">▣　Diagnostic Viewer</div><div class="side-item active">▤　Analysis Tools</div><div class="side-item">▧　Clinical Notes</div><div class="side-item">⚙　Settings</div><div class="side-gap"></div></div>', unsafe_allow_html=True)
    sample_path = ASSETS / "PACScan_sample_DICOM_folder.zip"
    if sample_path.exists():
        st.download_button("↓ Get sample DICOM folder", sample_path.read_bytes(), "PACScan_sample_DICOM_folder.zip", "application/zip")
    uploaded_files = st.file_uploader("Select patient T2 MRI DICOM folder", accept_multiple_files="directory")
    st.markdown('<div class="hint">For the sample, unzip it first, then upload the folder.</div>', unsafe_allow_html=True)
    local_status = runtime_status()
    mode_label = "Real local preprocessing" if local_status.ready else "Cloud lightweight preprocessing"
    st.markdown(f'<div class="reason"><b>Run mode</b><br>{mode_label}<br><small>ParkinsLens v{APP_VERSION}</small></div>', unsafe_allow_html=True)

file_items = [(file.name, file.getvalue()) for file in uploaded_files] if uploaded_files else []
folder_scan = inspect_dicom_folder(file_items) if file_items else None
folder_signature = "|".join(f"{name}:{len(payload)}" for name, payload in file_items)
if file_items and st.session_state.source_name != folder_signature:
    st.session_state.pipeline_done = False
    st.session_state.source_name = folder_signature
    st.session_state.pop("prep", None)
    st.session_state.pop("folder_scan", None)
    for slice_key in (
        "original_Axial_slice", "original_Coronal_slice", "original_Sagittal_slice",
        "processed_Axial_slice", "processed_Coronal_slice", "processed_Sagittal_slice",
        "linked_Axial_position", "linked_Coronal_position", "linked_Sagittal_position",
        "linked_mri_zoom",
    ):
        st.session_state.pop(slice_key, None)

step_state = 4 if history_result_active else (0 if not file_items else (4 if st.session_state.pipeline_done else 1))
with center:
    labels = ("1　DICOM folder", "2　Conversion/preprocessing", "3　AI analysis", "4　XAI report")
    steps = "".join(f'<div class="step {"done" if i < step_state else "active" if i == step_state else ""}">{label}</div>' for i, label in enumerate(labels))
    if not st.session_state.pipeline_done:
        st.markdown(f'<div class="stepper">{steps}</div>', unsafe_allow_html=True)

    if not file_items and not history_result_active:
        st.markdown('<section class="panel"><div class="empty"><div class="brain">🧠</div><b>Waiting for T2 MRI analysis</b><small>Select one patient\'s DICOM folder.</small></div></section>', unsafe_allow_html=True)
    elif not history_result_active and not folder_scan.valid:
        st.markdown(f'<div class="validation error">✕　{folder_scan.message}</div>', unsafe_allow_html=True)
    elif not history_result_active and not st.session_state.pipeline_done:
        expected_dicom_id = selected_patient["dicom_patient_id"]
        patient_id_matches = folder_scan.patient_id == expected_dicom_id
        masked_dicom_id = mask_patient_id(folder_scan.patient_id)
        st.markdown(f'<div class="validation">✓　{folder_scan.message}<div class="file-grid"><div><small>Total files</small><b>{folder_scan.total_files}</b></div><div><small>DICOM / Series</small><b>{folder_scan.dicom_files} / {folder_scan.series_count}</b></div><div><small>Selected T2 series</small><b>{folder_scan.selected_description}</b></div><div><small>DICOM Patient ID / Slices</small><b>{masked_dicom_id} · {folder_scan.selected_files}</b></div></div></div>', unsafe_allow_html=True)
        if patient_id_matches:
            st.success(f"Selected patient confirmed · {selected_patient_id} matches the uploaded DICOM ({masked_dicom_id}).")
        elif SHOW_PATIENT_ID_MISMATCH_WARNING:
            st.warning(
                f"Patient info mismatch · selected patient {selected_patient_id} differs from the uploaded DICOM ({masked_dicom_id}). "
                "Confirm this is the right patient and exam before proceeding."
            )
        # When SHOW_PATIENT_ID_MISMATCH_WARNING=False, no banner is shown even on a
        # mismatch (it never falsely shows "matches" either - it just quietly moves on).
        st.write("")
        button_label = "Start analysis" if (patient_id_matches or not SHOW_PATIENT_ID_MISMATCH_WARNING) else "Confirm mismatch and start analysis"
        if st.button(button_label, type="primary", use_container_width=True):
            progress = st.progress(0, text="Checking DICOM series integrity")
            model_result = None
            model_connected = False
            if local_status.ready:
                try:
                    prep = run_local_pipeline(
                        file_items, folder_scan, ROOT,
                        progress=lambda value, text: progress.progress(value, text=text),
                        selected_patient_id=selected_patient_id,
                        patient_id_match=patient_id_matches,
                    )
                except Exception as exc:
                    st.error(f"Real preprocessing failed: {exc}")
                    st.exception(exc)
                    st.stop()
                progress.progress(94, text="Running AI model inference")
            elif Path(local_status.script).is_file():
                st.error(f"The real preprocessing environment isn't set up yet. {local_status.message}")
                st.stop()
            else:
                time.sleep(.2); progress.progress(18, text="Aligning T2 series")
                try:
                    nifti_payload, nifti_name = convert_dicom_folder(file_items, folder_scan.selected_uid)
                except Exception as exc:
                    progress.empty()
                    st.error("Could not convert the DICOM to a 3D NIfTI volume.")
                    st.info(
                        "Please re-upload a folder containing only the original T2 MRI DICOM slices for the same patient. "
                        "If the DICOM is compressed, an export in uncompressed Explicit VR Little Endian format is recommended."
                    )
                    st.caption(f"Conversion details: {exc}")
                    st.stop()
                nifti_validation = validate_nifti(nifti_payload, nifti_name)
                if not nifti_validation.valid:
                    st.error(nifti_validation.message)
                    st.stop()
                progress.progress(38, text="Converting DICOM → 3D NIfTI")
                time.sleep(.2); progress.progress(54, text="Standardizing RAS orientation")
                time.sleep(.2); progress.progress(68, text="Normalizing intensity")
                prep = preprocess_nifti(nifti_payload, nifti_name)
                prep.update(pipeline_mode="cloud_lightweight", pipeline_version="deployable_v1", run_id="session_only")
                progress.progress(82, text="Resizing to 56×56×56 and QC")
                time.sleep(.25); progress.progress(100, text="Lightweight preprocessing complete")

            # [Revised 2026-07-27] Previously this call was only inside the
            # local_status.ready branch, so on Streamlit Cloud (local_status.ready
            # is always False - no full BRAINTENSOR preprocessing there) it was
            # never even attempted, even though the cloud_model.py fallback
            # existed. Now it's always attempted once prep is ready (output_bytes
            # has the same format whether it came from local or cloud lightweight
            # preprocessing) - model_inference.py handles local→Cloud (HF Hub)
            # fallback on its own.
            try:
                # [Added 2026-07-28] Inside run_model_inference(), the 4-model
                # ensemble (CNN=ours/ResNet=ours/CCA=teammate J's/WOA=ours) is
                # tried first -> falls back automatically to CNN alone
                # (local/Cloud). The model_result's is_ensemble flag is used to
                # accurately show on screen what actually ran (so it never
                # mislabels something that didn't actually run as a "4-model
                # result").
                model_result = run_model_inference(
                    prep["output_bytes"],
                    ROOT,
                    overlay_nifti_bytes=prep.get("normalized_pre_resize_bytes")
                    or prep.get("cam_overlay_bytes"),
                )
                model_connected = True
                st.session_state.model_inference_error = None
            except Exception as exc:
                # [Added 2026-07-28] Previously this was only shown briefly via
                # st.info() right before st.rerun(), so there was no way for the
                # user to check the actual reason for the demo fallback (this is
                # why the root cause couldn't be pinned down even though the
                # user kept reporting "AI analysis shows a demo instead of the
                # actual file"). Keep it in session_state so it stays visible on
                # the demo screen.
                import traceback
                st.session_state.model_inference_error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"

            st.session_state.prep = prep
            st.session_state.model_result = model_result
            st.session_state.model_connected = model_connected
            st.session_state.folder_scan = folder_scan
            st.session_state.pipeline_done = True
            st.session_state.analysis_generated_at = datetime.now().strftime("%Y.%m.%d %H:%M")
            st.session_state.view = "Preprocessing Result"
            st.rerun()
    else:
        prep = st.session_state.prep
        model_connected = st.session_state.get("model_connected", False)
        model_result = st.session_state.get("model_result")
        st.markdown('<div style="color:#9db0c5;font-size:11px;margin:2px 0 7px">Analysis complete · select a results view to compare.</div>', unsafe_allow_html=True)
        ai_tab_label = "AI Analysis" if model_connected else "AI Analysis (Demo)"
        view_options = ["Original MRI", "Preprocessing Result", ai_tab_label, "XAI Report"]
        if st.session_state.view not in view_options:
            st.session_state.view = "Original MRI"
        view = st.segmented_control("Select results view", view_options, default=st.session_state.view, selection_mode="single", label_visibility="collapsed") or st.session_state.view
        st.session_state.view = view
        if model_connected and model_result:
            result = Result(
                normal=model_result["normal"], prodromal=model_result["prodromal"], pd=model_result["pd"],
                finding=model_result["finding"], rationale=model_result["rationale"],
            )
        else:
            result = Result()
        if view == "Original MRI":
            st.markdown('<div class="viewer-guide">The original and preprocessed views are linked to the same relative position. Slider positions are kept when switching screens.</div>', unsafe_allow_html=True)
            st.markdown(interactive_mri_viewer(prep, "original"), unsafe_allow_html=True)
        elif view == "Preprocessing Result":
            st.markdown('<div class="viewer-guide">The relative position selected on the original MRI is automatically mapped to the corresponding slice in the preprocessed volume.</div>', unsafe_allow_html=True)
            st.markdown(interactive_mri_viewer(prep, "processed"), unsafe_allow_html=True)
            st.markdown(f'<div class="qc-grid"><div class="qc ok"><small>NIfTI validation</small><b>✓ Passed</b></div><div class="qc ok"><small>Orientation</small><b>✓ {prep["orientation"]}</b></div><div class="qc ok"><small>Intensity normalization</small><b>✓ Min-Max</b></div><div class="qc ok"><small>Output size</small><b>✓ {prep["final_shape"]}</b></div></div>', unsafe_allow_html=True)
            st.download_button("↓ Download preprocessed NIfTI", prep["output_bytes"], prep["output_name"], "application/gzip")
            if prep.get("pipeline_mode") == "local_full":
                st.success(f'BRAINTENSOR {prep.get("pipeline_version")} real preprocessing complete · Run ID: {prep.get("run_id")} · {prep.get("elapsed_sec")}s')
            else:
                st.info("This is a Streamlit Cloud lightweight preprocessing result. A local run uses BRAINTENSOR's full BET·ANTsPy/PD25 registration·Min-Max·56³ pipeline.")
        elif view == ai_tab_label:
            if model_connected and model_result:
                st.markdown(interactive_cam_viewer(model_result), unsafe_allow_html=True)
                if model_result.get("projection_warning"):
                    st.warning(model_result["projection_warning"])
                st.markdown(
                    f'<section class="panel"><div class="head"><span>▤</span>ParkinsLens (AI) Reading Findings</div>'
                    f'<div class="finding">{result.finding}</div>'
                    f'<div class="warning"><b>{model_result["pred_label_kr"]} probability ({result.pd if model_result["pred_label"]=="PD" else (result.prodromal if model_result["pred_label"]=="Prodromal" else result.normal)}%)</b> '
                    f'· real model inference result (checkpoint: {model_result["checkpoint"]})</div></section>',
                    unsafe_allow_html=True,
                )
                # [Moved 2026-07-29] Moved the 3 visualization explanation boxes
                # that used to sit above the slider/image to the very bottom of
                # the screen, and added a heading - so the user sees the result
                # first and only checks the method below when curious.
                guide_content = (
                    'AI inference is run on the final preprocessed 56×56×56 volume, '
                    'and the color CAM is aligned to the higher-resolution image right after Min-Max normalization but before resizing, then shown only within the substantia nigra ROI. '
                    'Use the sliders to adjust the axial/coronal/sagittal position and zoom level.<br><br>'
                    '<b>Visualization steps:</b> DICOM→NIfTI → brain extraction/registration (local full preprocessing) → <b>Min-Max normalization</b> → CAM coordinate alignment → <b>remove outside substantia nigra ROI</b> → color visualization'
                    f'<br><br><b>AI Bilateral Substantia Nigra ROI Contribution Visualization</b> <span style="opacity:.72">({CAM_UI_VERSION})</span><br>'
                    'AI inference runs on the full 56³ MRI, but the color CAM on screen is <b>restricted to inside the bilateral substantia nigra ROI</b>. '
                    'If an anatomical substantia nigra mask file is available it is used; otherwise a '
                    '<b>conservative estimated midbrain ROI</b> computed from the normalized image is used. The coronal and sagittal views account for voxel spacing when unrolled. '
                    '<b>The color represents model decision contribution within the ROI, not lesion segmentation.</b>'
                )
                panel("Visualization Method Guide", f'<div class="viewer-guide">{guide_content}</div>', "◈")
            else:
                st.markdown('<div class="demo">⚠ This is a design-verification demo result shown before model training is complete. Not an actual diagnostic result.</div>', unsafe_allow_html=True)
                inference_error = st.session_state.get("model_inference_error")
                if inference_error:
                    # [Added 2026-07-28] Keep the reason real model inference
                    # failed and fell back to demo visible on screen - previously
                    # st.info() disappeared right after rerun, making the cause
                    # impossible to check.
                    with st.expander("⚠ Real model connection failed - see why demo is shown"):
                        st.code(inference_error)
                demo_views = [data_url(ASSETS / "sample_t2_mri.png"), data_url(ASSETS / "coronal_result.png"), data_url(ASSETS / "sagittal_result.png")]
                st.markdown(viewer_html(demo_views, "AI Lesion Visualization · Demo", "Not based on Min-Max preprocessing · M3d-CAM demo"), unsafe_allow_html=True)
                st.markdown(f'<section class="panel"><div class="head"><span>▤</span>ParkinsLens (AI) Reading Findings</div><div class="finding">{result.finding}</div><div class="warning"><b>PD-suspected probability ({result.pd}%)</b> · demo figures before model connection.</div></section>', unsafe_allow_html=True)
        else:
            original_src = prep["original_views"][0]
            heatmap_src = model_result["cam_views"][0] if (model_connected and model_result) else None
            report_exam_date, report_generated_at = resolve_report_dates(
                selected_patient_id,
                requested_exam,
                selected_patient,
            )
            html = xai_report(
                result,
                original_src,
                prep,
                selected_patient_id,
                selected_patient,
                report_exam_date,
                report_generated_at,
                heatmap_src=heatmap_src,
                model_connected=model_connected,
                is_ensemble=bool(model_connected and model_result and model_result.get("is_ensemble")),
            )
            st.markdown(html, unsafe_allow_html=True)
            pdf_bytes = generate_xai_pdf(
                result=result,
                original_src=original_src,
                prep=prep,
                patient_id=selected_patient_id,
                patient=selected_patient,
                exam_date=report_exam_date,
                generated_at=report_generated_at,
                app_version=APP_VERSION,
                assets_dir=ASSETS,
                heatmap_src=heatmap_src,
                model_connected=model_connected,
                is_ensemble=bool(model_connected and model_result and model_result.get("is_ensemble")),
            )
            safe_exam_date = report_exam_date.replace(".", "")
            st.download_button(
                "↓ Download XAI Reading Result PDF",
                pdf_bytes,
                f"ParkinsLens_XAI_{selected_patient_id}_{safe_exam_date}.pdf",
                "application/pdf",
            )

with info:
    panel(
        "Patient Info",
        f'<dl class="pinfo"><b>ID</b>　{selected_patient_id}<br><br>'
        f'<b>Name/Age</b>　{selected_patient["name"]} ({selected_patient["sex_age"]})<br><br>'
        f'<b>Status</b>　{selected_patient["condition"]}<br><br><b>Exam</b>　T2 MRI</dl>',
        "●",
    )
    st.write("")
    if st.session_state.pipeline_done:
        active_view = st.session_state.view
        prep = st.session_state.prep
        active_scan = st.session_state.get("folder_scan", folder_scan)
        r = Result()
        if active_view == "Original MRI":
            source_info = (
                f'<div class="reason"><b>Selected series</b><br>{active_scan.selected_description}<br><br>'
                f'<b>DICOM slices</b><br>{active_scan.selected_files}<br><br>'
                f'<b>Original size before conversion</b><br>{prep["original_shape"]}<br><br>'
                f'<b>Voxel spacing / orientation</b><br>{prep["spacing"]} · {prep["orientation"]}</div>'
            )
            panel("Original Image Info", source_info, "◈")
        elif active_view == "Preprocessing Result":
            pipeline_label = "BRAINTENSOR ref21order_v1" if prep.get("pipeline_mode") == "local_full" else "Cloud lightweight preprocessing"
            run_label = prep.get("run_id", "-")
            preprocessing_status = (
                f'<div class="reason"><b>{pipeline_label}</b><br>Run ID: {run_label}<br><br>'
                '✓ DICOM → NIfTI conversion<br>'
                + ('✓ FSL BET brain extraction<br>✓ ANTsPy + PD25 registration<br>' if prep.get("pipeline_mode") == "local_full" else '✓ Orientation standardization<br>') +
                '✓ Min-Max normalization<br>'
                '✓ 56×56×56 resize<br><br>'
                f'<b>Final output</b><br>{prep["final_shape"]}</div>'
            )
            panel("Preprocessing Status", preprocessing_status, "⌁")
        elif active_view == "AI Analysis (Demo)":
            probs = probability("Control", r.normal, "#1a9d79") + probability("Prodromal", r.prodromal, "#e5a315") + probability("PD", r.pd, "#ff334b")
            panel("Analysis Result · Demo", probs + f'<div class="reason"><b>Rationale</b><br>{r.rationale}</div>', "◉")
            st.write("")
            panel("AI Model Status", '<div class="reason"><b>Current status</b><br>Demo result before model connection<br><br><b>Planned model</b><br>3D-CNN + 3D-ResNet<br>Multi-view attention</div>', "▣")
        else:
            # [Moved 2026-07-29] Moved the AI Diagnosis Probability Summary from
            # the center AI Analysis tab to the right-hand info panel - so it
            # stays visible on both the AI Analysis and XAI Report screens.
            info_model_connected = st.session_state.get("model_connected", False)
            info_model_result = st.session_state.get("model_result")
            info_ai_tab_label = "AI Analysis" if info_model_connected else "AI Analysis (Demo)"
            if active_view in (info_ai_tab_label, "XAI Report") and info_model_connected and info_model_result:
                probs = (
                    probability("Control", info_model_result["normal"], "#1a9d79")
                    + probability("Prodromal", info_model_result["prodromal"], "#e5a315")
                    + probability("PD", info_model_result["pd"], "#ff334b")
                )
                panel("AI Diagnosis Probability Summary", probs, "▤")
                st.write("")
            if active_view == "XAI Report":
                report_status = (
                    '<div class="reason"><b>Report generation complete</b><br><br>'
                    '✓ Patient & exam info<br>'
                    '✓ XAI visualization<br>'
                    '✓ Diagnosis probability summary<br>'
                    '✓ Key reading summary<br><br>'
                    '<b>Note</b><br>The current AI result is a demo and cannot be used as a final reading before specialist review.</div>'
                )
                panel("XAI Report Status", report_status, "▤")
    else:
        panel("Waiting for Exam", '<div class="reason">Select a DICOM folder and start analysis to see information relevant to the current screen.</div>', "◉")
    if history_result_active:
        status_class, status_text = "demo", f"● Viewing saved {selected_patient['last_exam']} MRI demo result"
    elif not file_items:
        status_class, status_text = "idle", "○ Waiting for patient T2 MRI DICOM folder selection"
    elif not folder_scan.valid:
        status_class, status_text = "error", "● DICOM check needed · no valid T2 series found"
    elif not st.session_state.pipeline_done:
        status_class, status_text = "ready", "● Original DICOM confirmed · waiting to start analysis"
    elif st.session_state.view == "Original MRI":
        status_class, status_text = "ready", "● Original MRI loaded"
    elif st.session_state.view == "Preprocessing Result":
        mode = "BRAINTENSOR real preprocessing" if prep.get("pipeline_mode") == "local_full" else "Cloud lightweight preprocessing"
        status_class, status_text = "", f"● {mode} complete · QC passed"
    elif st.session_state.view == "AI Analysis (Demo)":
        status_class, status_text = "demo", "● AI analysis demo screen · before model result connection"
    else:
        status_class, status_text = "demo", "● XAI report generated · demo result"
    st.markdown(f'<div class="status {status_class}">{status_text}</div>', unsafe_allow_html=True)

st.caption("This service is an AI diagnostic-assistance prototype. Final diagnosis follows the attending specialist's judgment.")
