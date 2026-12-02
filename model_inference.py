"""Local bridge from PACScan to the trained BRAINTENSOR Variant3 model.

Mirrors local_pipeline.py's sibling-repo discovery pattern (finding the
BRAINTENSOR checkout in the same parent folder and loading the actual
preprocessing script from there), reusing 09_Service/inference.py (checkpoint
loading + Grad-CAM) as-is - this keeps a single source of truth (BRAINTENSOR)
instead of duplicating that logic into PACScan.

[Prerequisite] Local execution only. Streamlit Community Cloud doesn't have
torch installed and the checkpoint (148MB) isn't in the repo either, so this
module always stays not-ready there - a Cloud deployment is separate work
(needs a checkpoint-hosting approach decided, and torch added to
requirements.txt).
"""

from __future__ import annotations

import base64
import gzip
import importlib.util
import io
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from PIL import Image

from xai_rendering import (
    render_bilateral_cam_insets_png,
    render_cam_overlay_png,
    restrict_cam_to_substantia_nigra,
)

from local_pipeline import _discover_braintensor_script


@dataclass(frozen=True)
class ModelInferenceStatus:
    ready: bool
    checkpoint: str
    message: str


CLASS_LABEL_KR = {"Control": "Normal", "Prodromal": "Prodromal", "PD": "Suspected Parkinson's Disease"}
CLASS_NAMES_ENSEMBLE = ["Control", "Prodromal", "PD"]

# [Not in the paper, PACScan's own decision] Reading-text templates per
# predicted class - fixed phrases mapped to the predicted class, not an
# actual LLM/RAG narrative. The probabilities/class are real model output;
# the UI must separately make clear that only this sentence is a template.
FINDING_TEMPLATES = {
    "Control": "No definite abnormal findings are observed in the basal ganglia structures, including the bilateral substantia nigra.",
    "Prodromal": "Mild signal changes are observed in the substantia nigra and adjacent basal ganglia regions, and the possibility of prodromal Parkinson's disease cannot be excluded.",
    "PD": "Significant volume loss and signal change findings are observed in the bilateral substantia nigra region.",
}


def _braintensor_root(app_root: Path | None = None) -> Path:
    script = _discover_braintensor_script(app_root)
    return script.parents[2]


def _has_torch() -> bool:
    return importlib.util.find_spec("torch") is not None


def _discover_checkpoint(braintensor_root: Path) -> Path | None:
    """If PACSCAN_BRAINTENSOR_CHECKPOINT doesn't specify a particular checkpoint,
    automatically picks the most recent (= best-so-far) one among
    checkpoints/ablation_variant3_*.pt by sorting the filenames (which include
    a timestamp) in reverse order."""
    configured = os.environ.get("PACSCAN_BRAINTENSOR_CHECKPOINT")
    if configured:
        path = Path(configured).expanduser()
        return path if path.is_file() else None
    ckpt_dir = braintensor_root / "03_Model_Training" / "checkpoints"
    if not ckpt_dir.is_dir():
        return None
    candidates = sorted(ckpt_dir.glob("ablation_variant3_*.pt"), reverse=True)
    return candidates[0] if candidates else None


def model_inference_status(app_root: Path | None = None) -> ModelInferenceStatus:
    root = _braintensor_root(app_root)
    ckpt = _discover_checkpoint(root)
    missing = []
    if not _has_torch():
        missing.append("torch (needs to be installed in the local Python environment)")
    if ckpt is None:
        missing.append("Variant3 checkpoint (BRAINTENSOR/03_Model_Training/checkpoints)")
    ready = not missing
    message = "Real model inference ready" if ready else "Missing requirements: " + ", ".join(missing)
    return ModelInferenceStatus(ready, str(ckpt) if ckpt else "", message)


_feature_module = None
_feature_module_root = None
_feature_models = None


def _load_feature_extraction_module(braintensor_root: Path):
    """[Added 2026-07-28] CCA/WOA ensemble prep step - dynamically loads
    04_Feature_Engineering/extract_features.py from its actual file location
    (same pattern as _load_inference_module). Must reuse this module's
    CNN_CKPT/RESNET_CKPT (hardcoded specific checkpoint filenames) as-is -
    since the CCA transformer was fit on those checkpoints' FC1/FC2/FC4
    feature distributions, using PACScan's own "auto-discover latest
    checkpoint" logic (_discover_checkpoint) instead would shift the CCA
    input distribution and become buggy. Must use exactly the checkpoint
    extract_features.py points to."""
    global _feature_module, _feature_module_root
    if _feature_module is not None and _feature_module_root == braintensor_root:
        return _feature_module
    script = braintensor_root / "04_Feature_Engineering" / "extract_features.py"
    spec = importlib.util.spec_from_file_location("braintensor_extract_features", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load the feature extraction code: {script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _feature_module = module
    _feature_module_root = braintensor_root
    return module


def extract_ensemble_features(nifti_bytes: bytes, app_root: Path | None = None) -> dict:
    """[Added 2026-07-28] Extracts CNN(Variant3)+ResNet features (FV-3/FV-4)
    from a single newly-uploaded patient volume - step 1 of CCA/WOA ensemble
    inference."""
    global _feature_models
    root = _braintensor_root(app_root)
    fe = _load_feature_extraction_module(root)
    if _feature_models is None:
        cnn, _ = fe.load_cnn()
        resnet, _ = fe.load_resnet()
        _feature_models = (cnn, resnet)
    cnn, resnet = _feature_models

    raw = gzip.decompress(nifti_bytes) if nifti_bytes[:2] == b"\x1f\x8b" else nifti_bytes
    img = nib.Nifti1Image.from_bytes(raw)
    volume = np.asarray(img.dataobj, dtype=np.float32)

    fv3, fv4 = fe.extract_single(cnn, resnet, volume, device=fe.device)
    return {"fv3": fv3, "fv4": fv4}


_ensemble_artifacts = None


def _load_ensemble_artifacts(braintensor_root: Path):
    """[Added 2026-07-28] Loads the saved artifacts for the 4-model ensemble
    (CNN=ours/ResNet=ours/CCA=teammate J's/WOA=ours) - the three artifacts
    (cca_transformer (J's IndependentPCARCCA) / woa_mask / final_classifier)
    produced by 04_Feature_Engineering/build_ensemble_J_cca.py. The
    cca_ridge_J module must be on sys.path for joblib to be able to
    deserialize IndependentPCARCCA (pickle references classes by their
    module path)."""
    global _ensemble_artifacts
    if _ensemble_artifacts is not None:
        return _ensemble_artifacts
    import joblib

    fe_dir = braintensor_root / "04_Feature_Engineering"
    if str(fe_dir) not in sys.path:
        sys.path.insert(0, str(fe_dir))
    cca = joblib.load(fe_dir / "ensemble_J_cca_transformer.joblib")
    mask = np.load(fe_dir / "ensemble_J_woa_mask.npy")
    clf = joblib.load(fe_dir / "ensemble_J_final_classifier.joblib")
    _ensemble_artifacts = (cca, mask, clf)
    return _ensemble_artifacts


def ensemble_status(app_root: Path | None = None) -> ModelInferenceStatus:
    """Checks whether the 4-model ensemble artifacts are ready (local only -
    these files only exist in the BRAINTENSOR checkout and aren't committed
    to git, so they aren't present on Cloud)."""
    root = _braintensor_root(app_root)
    fe_dir = root / "04_Feature_Engineering"
    required = ["ensemble_J_cca_transformer.joblib", "ensemble_J_woa_mask.npy", "ensemble_J_final_classifier.joblib"]
    missing = [name for name in required if not (fe_dir / name).is_file()]
    ready = not missing
    message = "Ensemble artifacts ready" if ready else f"Missing files: {', '.join(missing)}"
    return ModelInferenceStatus(ready, str(fe_dir), message)


def run_ensemble_inference(
    nifti_bytes: bytes, app_root: Path | None = None, overlay_nifti_bytes: bytes | None = None,
) -> dict:
    """[Added 2026-07-28] Final inference with the 4-model ensemble (CNN
    Variant3=ours, ResNet=ours, CCA=teammate J's, WOA=ours). The
    probabilities/predicted class use this ensemble classifier's result, and
    the M3d-CAM visualization just reuses the CNN(Variant3)'s own
    substantia-nigra-ROI-restricted CAM as-is (the ensemble classifier itself
    only looks at CCA-fused low-dimensional features, so there's no
    "this voxel matters" visualization that maps back to the original volume
    space - as is standard practice, the visual explanation comes from the
    CNN side while the final decision comes from the ensemble).

    [Local only] The ensemble artifacts only exist in the BRAINTENSOR
    checkout and aren't in git, so this doesn't work on Cloud - check with
    ensemble_status() first.
    """
    root = _braintensor_root(app_root)
    cca, mask, clf = _load_ensemble_artifacts(root)

    # Extract CNN (for M3d-CAM visualization) + fv3/fv4 (for ensemble input)
    # together - combines the logic of extract_ensemble_features() and
    # _run_local_inference() so inference doesn't run twice.
    local_status = model_inference_status(app_root)
    if not local_status.ready:
        raise RuntimeError(f"The local CNN model isn't ready: {local_status.message}")
    cnn_result = _run_local_inference(nifti_bytes, local_status, app_root, overlay_nifti_bytes)

    features = extract_ensemble_features(nifti_bytes, app_root)
    fv3, fv4 = features["fv3"].reshape(1, -1), features["fv4"].reshape(1, -1)
    z = cca.transform_fused(fv3, fv4, n_components=10, fusion="concat")
    probs = clf.predict_proba(z[:, mask])[0]
    pred_idx = int(np.argmax(probs))
    pred_label = CLASS_NAMES_ENSEMBLE[pred_idx]

    result = dict(cnn_result)  # visualization fields like cam_views/display_volume are reused as-is from the CNN result
    if pred_label != cnn_result.get("pred_label"):
        # If the ensemble's final prediction differs from the CNN-only
        # prediction, re-render with the same CAM/ROI so the per-class color
        # palette doesn't mismatch the actually-displayed label.
        spacing = tuple(result.get("display_spacing", (1.0, 1.0, 1.0)))
        floor = result.get("cam_floor", 0.0)
        result["cam_views"] = [
            _overlay_slice_png(result["display_volume"], result["display_cam"], axis=2, cam_floor=floor, voxel_spacing=spacing, class_label=pred_label),
            _overlay_slice_png(result["display_volume"], result["display_cam"], axis=1, cam_floor=floor, voxel_spacing=spacing, class_label=pred_label),
            _overlay_slice_png(result["display_volume"], result["display_cam"], axis=0, cam_floor=floor, voxel_spacing=spacing, class_label=pred_label),
        ]
    result.update({
        "normal": round(float(probs[0]) * 100),
        "prodromal": round(float(probs[1]) * 100),
        "pd": round(float(probs[2]) * 100),
        "pred_label": pred_label,
        "pred_label_kr": CLASS_LABEL_KR.get(pred_label, pred_label),
        "finding": FINDING_TEMPLATES.get(pred_label, FINDING_TEMPLATES["PD"]),
        "checkpoint": f"CNN({cnn_result['checkpoint']}) + ResNet(resnet3d_20260722_170643_acc54.3.pt) + CCA + WOA",
        "is_ensemble": True,
    })
    return result


_inference_module = None
_inference_module_root = None


def _load_inference_module(braintensor_root: Path):
    """Dynamically loads 09_Service/inference.py from its actual file
    location - since that file's own sys.path setup
    (02_Model_Definition/03_Model_Training/09_Service) is computed relative
    to its own __file__, this works correctly as-is inside the BRAINTENSOR
    checkout."""
    global _inference_module, _inference_module_root
    if _inference_module is not None and _inference_module_root == braintensor_root:
        return _inference_module
    script = braintensor_root / "09_Service" / "inference.py"
    spec = importlib.util.spec_from_file_location("braintensor_inference", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load the inference code: {script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _inference_module = module
    _inference_module_root = braintensor_root
    return module


def _jet_like(gray: np.ndarray) -> np.ndarray:
    """Same colormap as 09_Service/app.py - approximates blue->cyan->yellow->red."""
    gray = np.clip(gray, 0.0, 1.0)
    stops_t = np.array([0.0, 0.33, 0.66, 1.0])
    stops_c = np.array(
        [[30, 60, 220], [0, 200, 200], [255, 220, 0], [220, 30, 30]], dtype=np.float32
    )
    r = np.interp(gray, stops_t, stops_c[:, 0])
    g = np.interp(gray, stops_t, stops_c[:, 1])
    b = np.interp(gray, stops_t, stops_c[:, 2])
    return np.stack([r, g, b], axis=-1)


def _display_window_mri(plane: np.ndarray) -> np.ndarray:
    """MRI display-only robust windowing.

    This changes only the PNG visualization, never the tensor used for inference.
    Percentile windowing matches the original-MRI viewer much better than raw min/max,
    which was being dominated by a few very bright skull/background pixels and made the
    brain parenchyma look washed out / blurry.
    """
    plane = np.asarray(plane, dtype=np.float32)
    finite = plane[np.isfinite(plane)]
    if finite.size == 0:
        return np.zeros_like(plane, dtype=np.float32)

    # Prefer non-background voxels when enough are available. This keeps the black
    # background black while using the useful MRI intensity range for contrast.
    nonzero = finite[np.abs(finite) > 1e-8]
    sample = nonzero if nonzero.size >= 128 else finite
    lo, hi = np.percentile(sample, [1.0, 99.0])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(finite.min()), float(finite.max())
    if hi <= lo:
        return np.zeros_like(plane, dtype=np.float32)

    windowed = np.clip((plane - lo) / (hi - lo), 0.0, 1.0)
    # Very light display gamma only; no spatial sharpening/filtering is applied.
    # Keeping spatial pixels untouched is important for a medical-image overlay.
    return np.power(windowed, 0.92).astype(np.float32)


def _overlay_slice_png(
    volume: np.ndarray, cam: np.ndarray, axis: int, cam_alpha_max: float = 0.74,
    cam_floor: float = 0.0, index: int | None = None,
    voxel_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    class_label: str | None = None,
) -> str:
    return render_cam_overlay_png(
        volume, cam, axis, index=index, voxel_spacing=voxel_spacing,
        class_label=class_label, cam_alpha_max=cam_alpha_max, cam_floor=cam_floor,
    )


def _nifti_from_payload(payload: bytes) -> nib.Nifti1Image:
    """Read .nii/.nii.gz bytes without relying on a filename."""
    raw = gzip.decompress(payload) if payload[:2] == b"\x1f\x8b" else payload
    return nib.Nifti1Image.from_bytes(raw)


def _canonical_volume(payload: bytes) -> tuple[nib.Nifti1Image, np.ndarray]:
    img = nib.as_closest_canonical(_nifti_from_payload(payload))
    volume = np.asarray(img.dataobj, dtype=np.float32)
    volume = np.nan_to_num(volume, nan=0.0, posinf=0.0, neginf=0.0)
    return img, volume


def _resample_cam_by_affine(
    cam: np.ndarray,
    source_nifti_bytes: bytes,
    target_img: nib.Nifti1Image,
) -> np.ndarray:
    """Project model-space CAM to another NIfTI grid using physical coordinates."""
    source_img = _nifti_from_payload(source_nifti_bytes)
    cam_img = nib.Nifti1Image(np.asarray(cam, dtype=np.float32), source_img.affine, source_img.header.copy())
    mapped = resample_from_to(cam_img, (target_img.shape, target_img.affine), order=1)
    return np.clip(np.asarray(mapped.dataobj, dtype=np.float32), 0.0, 1.0)



def _discover_sn_mask_bytes(app_root: Path | None = None) -> tuple[bytes | None, str]:
    """Load an optional SN mask NIfTI for visualization.

    Priority: PACSCAN_SN_MASK environment variable, then assets/substantia_nigra_mask.nii.gz
    or assets/pd25_substantia_nigra_mask.nii.gz. The mask must be in the same physical
    coordinate system as the Min-Max pre-resize volume; otherwise omit it and use the
    clearly labelled estimated midbrain ROI fallback.
    """
    candidates: list[Path] = []
    configured = os.environ.get("PACSCAN_SN_MASK")
    if configured:
        candidates.append(Path(configured).expanduser())
    root = (app_root or Path(__file__).resolve().parent).resolve()
    candidates.extend([
        root / "assets" / "substantia_nigra_mask.nii.gz",
        root / "assets" / "pd25_substantia_nigra_mask.nii.gz",
        root / "assets" / "substantia_nigra_mask.nii",
    ])
    for path in candidates:
        if path.is_file():
            return path.read_bytes(), str(path)
    return None, ""


def _resample_binary_mask(mask_bytes: bytes | None, target_img: nib.Nifti1Image) -> np.ndarray | None:
    if not mask_bytes:
        return None
    try:
        mask_img = nib.as_closest_canonical(_nifti_from_payload(mask_bytes))
        mapped = resample_from_to(mask_img, (target_img.shape, target_img.affine), order=0)
        mask = np.asarray(mapped.dataobj, dtype=np.float32) > 0.5
        if int(mask.sum()) < 2:
            return None
        return mask
    except Exception:
        return None

def _apply_antspy_inverse_transforms(
    cam: np.ndarray,
    source_nifti_bytes: bytes,
    original_img: nib.Nifti1Image,
    inverse_transform_paths: list[str],
) -> np.ndarray:
    """Map atlas/preprocessed CAM back to the original DICOM-derived NIfTI space."""
    import ants

    source_img = _nifti_from_payload(source_nifti_bytes)
    cam_img = nib.Nifti1Image(np.asarray(cam, dtype=np.float32), source_img.affine, source_img.header.copy())
    with tempfile.TemporaryDirectory(prefix="pacscan_cam_inverse_") as temp_dir:
        temp = Path(temp_dir)
        fixed_path = temp / "original_canonical.nii.gz"
        cam_path = temp / "cam_model_space.nii.gz"
        nib.save(original_img, str(fixed_path))
        nib.save(cam_img, str(cam_path))
        fixed = ants.image_read(str(fixed_path))
        moving_cam = ants.image_read(str(cam_path))
        mapped = ants.apply_transforms(
            fixed=fixed,
            moving=moving_cam,
            transformlist=[str(Path(path)) for path in inverse_transform_paths],
            interpolator="linear",
        )
        mapped_arr = np.asarray(mapped.numpy(), dtype=np.float32)
    if mapped_arr.shape != original_img.shape:
        raise RuntimeError(
            f"Inverse-registration CAM shape mismatch: mapped={mapped_arr.shape}, original={original_img.shape}"
        )
    mapped_arr = np.clip(mapped_arr, 0.0, 1.0)
    if not np.isfinite(mapped_arr).any() or float(mapped_arr.max()) <= 1e-7:
        raise RuntimeError("CAM is empty after inverse registration.")
    return mapped_arr


def _register_reference_back_to_original(
    cam: np.ndarray,
    source_nifti_bytes: bytes,
    reference_nifti_bytes: bytes,
    original_img: nib.Nifti1Image,
) -> np.ndarray:
    """Fallback for local full preprocessing when saved inverse transforms are unavailable.

    The reference volume is the registration-space, pre-resize image. We first resample the
    56^3 CAM to that grid and then estimate an affine reference->original transform with ANTs.
    """
    import ants

    reference_img = _nifti_from_payload(reference_nifti_bytes)
    cam_reference = _resample_cam_by_affine(cam, source_nifti_bytes, reference_img)
    cam_reference_img = nib.Nifti1Image(
        cam_reference.astype(np.float32), reference_img.affine, reference_img.header.copy()
    )
    with tempfile.TemporaryDirectory(prefix="pacscan_cam_reregister_") as temp_dir:
        temp = Path(temp_dir)
        fixed_path = temp / "original_canonical.nii.gz"
        moving_path = temp / "registration_reference.nii.gz"
        cam_path = temp / "cam_reference.nii.gz"
        nib.save(original_img, str(fixed_path))
        nib.save(reference_img, str(moving_path))
        nib.save(cam_reference_img, str(cam_path))
        fixed = ants.image_read(str(fixed_path))
        moving = ants.image_read(str(moving_path))
        moving_cam = ants.image_read(str(cam_path))
        try:
            reg = ants.registration(
                fixed=fixed,
                moving=moving,
                type_of_transform="AffineFast",
                random_seed=42,
                verbose=False,
            )
        except Exception:
            reg = ants.registration(
                fixed=fixed,
                moving=moving,
                type_of_transform="Affine",
                random_seed=42,
                verbose=False,
            )
        mapped = ants.apply_transforms(
            fixed=fixed,
            moving=moving_cam,
            transformlist=reg["fwdtransforms"],
            interpolator="linear",
        )
        mapped_arr = np.asarray(mapped.numpy(), dtype=np.float32)
    mapped_arr = np.clip(mapped_arr, 0.0, 1.0)
    if mapped_arr.shape != original_img.shape or float(mapped_arr.max()) <= 1e-7:
        raise RuntimeError("Failed to produce a CAM re-registered to original space.")
    return mapped_arr


def _attach_original_dicom_overlay(
    model_result: dict,
    source_nifti_bytes: bytes,
    original_nifti_bytes: bytes | None,
    inverse_transform_paths: list[str] | None = None,
    reference_nifti_bytes: bytes | None = None,
) -> dict:
    """Replace the visualization background with the original DICOM-derived volume.

    Prediction still uses the preprocessed 56^3 input. Only the visualization is projected
    back to the original acquisition space.
    """
    if not original_nifti_bytes:
        return model_result

    original_img, original_volume = _canonical_volume(original_nifti_bytes)
    model_cam = np.asarray(model_result.get("display_cam_raw", model_result["display_cam"]), dtype=np.float32)
    projection_method = "nifti_affine"
    projection_warning = ""

    if inverse_transform_paths:
        try:
            original_cam = _apply_antspy_inverse_transforms(
                model_cam, source_nifti_bytes, original_img, inverse_transform_paths
            )
            projection_method = "antspy_saved_inverse"
        except Exception as exc:
            projection_warning = f"Failed to apply the saved ANTs inverse transform: {exc}"
            if reference_nifti_bytes:
                original_cam = _register_reference_back_to_original(
                    model_cam, source_nifti_bytes, reference_nifti_bytes, original_img
                )
                projection_method = "antspy_reregister_fallback"
            else:
                raise
    elif reference_nifti_bytes:
        # Local full preprocessing changed the coordinate system, so affine-only resize is unsafe.
        original_cam = _register_reference_back_to_original(
            model_cam, source_nifti_bytes, reference_nifti_bytes, original_img
        )
        projection_method = "antspy_reregister"
    else:
        # Cloud lightweight preprocessing only canonicalizes/resizes; physical coordinates are preserved.
        original_cam = _resample_cam_by_affine(model_cam, source_nifti_bytes, original_img)

    display_spacing = tuple(float(v) for v in original_img.header.get_zooms()[:3])
    focused_cam, sn_roi, focus_meta = restrict_cam_to_substantia_nigra(
        original_cam, original_volume, voxel_spacing=display_spacing
    )
    cam_floor = 0.0
    pred_label = model_result.get("pred_label")
    cam_views = [
        _overlay_slice_png(original_volume, focused_cam, axis=2, cam_floor=cam_floor, voxel_spacing=display_spacing, class_label=pred_label),
        _overlay_slice_png(original_volume, focused_cam, axis=1, cam_floor=cam_floor, voxel_spacing=display_spacing, class_label=pred_label),
        _overlay_slice_png(original_volume, focused_cam, axis=0, cam_floor=cam_floor, voxel_spacing=display_spacing, class_label=pred_label),
    ]
    model_result.update(
        display_volume=original_volume,
        display_cam=focused_cam,
        display_cam_raw=original_cam,
        display_roi=sn_roi,
        display_spacing=display_spacing,
        cam_focus=focus_meta,
        cam_floor=cam_floor,
        cam_views=cam_views,
        display_space="original_dicom",
        projection_method=projection_method,
        projection_warning=projection_warning,
        cam_render_mode="sn_roi_restricted_spacing_v6",
    )
    return model_result


def _run_local_inference(
    nifti_bytes: bytes, status: ModelInferenceStatus, app_root: Path | None = None,
    overlay_nifti_bytes: bytes | None = None,
) -> dict:
    root = _braintensor_root(app_root)

    import torch  # only needed when this function is actually called - importing
    # it at module top level would crash the whole app on torch-less environments
    # (app.py's other screens) too.
    from scipy.ndimage import zoom as _zoom

    inf = _load_inference_module(root)
    ckpt_path = Path(status.checkpoint)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, ckpt_meta = inf.load_model(ckpt_path.name, device=device)

    raw = gzip.decompress(nifti_bytes) if nifti_bytes[:2] == b"\x1f\x8b" else nifti_bytes
    img = nib.Nifti1Image.from_bytes(raw)
    volume = np.asarray(img.dataobj, dtype=np.float32)

    prediction = inf.predict_with_cam(model, volume, device=device)
    probs = prediction["probs"]
    cam = prediction["cam"]
    pred_label = prediction["pred_label"]

    # XAI background is the Min-Max-normalized volume immediately before resize.
    # Resample CAM by NIfTI physical coordinates, not only by array shape, so the 56^3 CAM
    # stays aligned with the higher-resolution pre-resize volume.
    display_volume = volume
    display_cam = cam
    display_img = img
    display_spacing = tuple(float(v) for v in img.header.get_zooms()[:3])
    display_space = "model_input_56"
    if overlay_nifti_bytes:
        overlay_raw = gzip.decompress(overlay_nifti_bytes) if overlay_nifti_bytes[:2] == b"\x1f\x8b" else overlay_nifti_bytes
        overlay_img = nib.as_closest_canonical(nib.Nifti1Image.from_bytes(overlay_raw))
        overlay_volume = np.asarray(overlay_img.dataobj, dtype=np.float32)
        overlay_volume = np.nan_to_num(overlay_volume, nan=0.0, posinf=0.0, neginf=0.0)

        cam_img = nib.Nifti1Image(cam.astype(np.float32), img.affine, img.header.copy())
        mapped_cam = resample_from_to(cam_img, (overlay_img.shape, overlay_img.affine), order=1)
        display_cam = np.clip(np.asarray(mapped_cam.dataobj, dtype=np.float32), 0.0, 1.0)
        display_volume = overlay_volume
        display_img = overlay_img
        display_spacing = tuple(float(v) for v in overlay_img.header.get_zooms()[:3])
        display_space = "minmax_pre_resize"

    # [Added 2026-07-28] Only emphasizes this volume CAM's top activations -
    # measurement showed this model's CAM has a median of 0.35~0.4 and
    # responds broadly across the whole brain, so painting it as-is made the
    # whole brain look colored and confused users (confirmed via screenshots/
    # feedback). Suppresses everything below roughly the 80th percentile to
    # near-invisible so only the relatively emphasized region stands out.
    raw_display_cam = np.asarray(display_cam, dtype=np.float32)
    sn_mask_bytes, sn_mask_path = _discover_sn_mask_bytes(app_root)
    supplied_sn_mask = _resample_binary_mask(sn_mask_bytes, display_img)
    display_cam, sn_roi, focus_meta = restrict_cam_to_substantia_nigra(
        raw_display_cam,
        display_volume,
        voxel_spacing=display_spacing,
        supplied_mask=supplied_sn_mask,
    )
    focus_meta["mask_path"] = sn_mask_path if supplied_sn_mask is not None else ""
    cam_floor = 0.0
    cam_views = [
        _overlay_slice_png(display_volume, display_cam, axis=2, cam_floor=cam_floor, voxel_spacing=display_spacing, class_label=pred_label),  # axial
        _overlay_slice_png(display_volume, display_cam, axis=1, cam_floor=cam_floor, voxel_spacing=display_spacing, class_label=pred_label),  # coronal
        _overlay_slice_png(display_volume, display_cam, axis=0, cam_floor=cam_floor, voxel_spacing=display_spacing, class_label=pred_label),  # sagittal
    ]

    return {
        "normal": round(probs["Control"] * 100),
        "prodromal": round(probs["Prodromal"] * 100),
        "pd": round(probs["PD"] * 100),
        "finding": FINDING_TEMPLATES.get(pred_label, FINDING_TEMPLATES["PD"]),
        "rationale": "Visualizes the M3d-CAM contribution restricted to within the substantia nigra ROI.",
        "pred_label": pred_label,
        "pred_label_kr": CLASS_LABEL_KR.get(pred_label, pred_label),
        "cam_views": cam_views,
        "checkpoint": ckpt_path.name,
        "test_accuracy": ckpt_meta.get("test_accuracy"),
        # [Added 2026-07-28] Also returns the raw arrays so the AI analysis
        # tab can attach position/zoom sliders - render_cam_overlay() uses
        # these to re-render other slices.
        "display_volume": display_volume,
        "display_cam": display_cam,
        "display_cam_raw": raw_display_cam,
        "display_roi": sn_roi,
        "display_spacing": display_spacing,
        "cam_focus": focus_meta,
        "cam_floor": cam_floor,
        "display_space": display_space,
        "projection_method": "nifti_affine_to_minmax_pre_resize" if overlay_nifti_bytes else "none",
        "cam_render_mode": "sn_roi_restricted_spacing_v6",
        "is_ensemble": False,
    }


def run_model_inference(
    nifti_bytes: bytes,
    app_root: Path | None = None,
    overlay_nifti_bytes: bytes | None = None,
    *,
    original_nifti_bytes: bytes | None = None,
    inverse_transform_paths: list[str] | None = None,
    reference_nifti_bytes: bytes | None = None,
) -> dict:
    """Run the trained model (or the 4-model ensemble, when its artifacts are
    available) and render CAM on the requested visualization volume.

    nifti_bytes:
        Preprocessed 56^3 model input.
    original_nifti_bytes:
        DICOM->NIfTI volume before BET/registration/normalization/resizing. When provided,
        CAM is projected back to this acquisition space for visualization.
    inverse_transform_paths:
        ANTs inverse transforms captured during the local full preprocessing registration.
    reference_nifti_bytes:
        Registration-space, pre-resize volume used only as a local fallback when exact saved
        inverse transforms are unavailable.
    overlay_nifti_bytes:
        Preferred visualization background: Min-Max-normalized NIfTI immediately before
        the final 56x56x56 resize. CAM is resampled into this volume's physical space.

    [Added 2026-07-28] On both local and Cloud, if the 4-model ensemble
    (CNN+ResNet+CCA(teammate J's)+WOA) artifacts are ready, prefer using them
    - app.py only needs to call this one function and doesn't need to care
    which combination of ensemble/solo, local/Cloud ran (the is_ensemble
    flag in the result is the only thing that tells you what actually ran).
    """
    local_status = model_inference_status(app_root)
    if local_status.ready:
        use_ensemble = ensemble_status(app_root).ready
        if use_ensemble:
            result = run_ensemble_inference(nifti_bytes, app_root, overlay_nifti_bytes=None)
        else:
            result = _run_local_inference(nifti_bytes, local_status, app_root, overlay_nifti_bytes=None)
        if original_nifti_bytes:
            return _attach_original_dicom_overlay(
                result,
                nifti_bytes,
                original_nifti_bytes,
                inverse_transform_paths=inverse_transform_paths,
                reference_nifti_bytes=reference_nifti_bytes,
            )
        if overlay_nifti_bytes:
            if use_ensemble:
                return run_ensemble_inference(nifti_bytes, app_root, overlay_nifti_bytes=overlay_nifti_bytes)
            return _run_local_inference(nifti_bytes, local_status, app_root, overlay_nifti_bytes)
        return result

    from cloud_model import cloud_model_status, cloud_ensemble_status, run_cloud_inference, run_cloud_ensemble_inference

    cloud_status = cloud_model_status()
    if cloud_status.ready:
        sn_mask_bytes, _sn_mask_path = _discover_sn_mask_bytes(app_root)
        use_cloud_ensemble = cloud_ensemble_status().ready
        if use_cloud_ensemble:
            result = run_cloud_ensemble_inference(nifti_bytes, None, sn_mask_nifti_bytes=sn_mask_bytes)
        else:
            result = run_cloud_inference(nifti_bytes, None, sn_mask_nifti_bytes=sn_mask_bytes)
        if original_nifti_bytes:
            return _attach_original_dicom_overlay(
                result,
                nifti_bytes,
                original_nifti_bytes,
                inverse_transform_paths=None,
                reference_nifti_bytes=None,
            )
        if overlay_nifti_bytes:
            if use_cloud_ensemble:
                return run_cloud_ensemble_inference(nifti_bytes, overlay_nifti_bytes, sn_mask_nifti_bytes=sn_mask_bytes)
            return run_cloud_inference(nifti_bytes, overlay_nifti_bytes, sn_mask_nifti_bytes=sn_mask_bytes)
        return result

    raise RuntimeError(f"Neither the local model ({local_status.message}) nor the Cloud model ({cloud_status.message}) is usable")



def render_cam_insets(model_result: dict) -> dict:
    """Return left/right substantia nigra inset images for the current model_result."""
    return render_bilateral_cam_insets_png(
        np.asarray(model_result["display_volume"], dtype=np.float32),
        np.asarray(model_result["display_cam"], dtype=np.float32),
        class_label=model_result.get("pred_label"),
    )

def render_cam_overlay(model_result: dict, axis: int, index: int) -> str:
    """[Added 2026-07-28] For the AI analysis tab's position slider -
    re-renders an arbitrary slice from the display_volume/display_cam that
    run_model_inference() returned. Works via this one function
    (model_inference.py's _overlay_slice_png) regardless of whether the
    local or Cloud path ran - the rendering logic itself is identical on both
    paths, so there's no need to separately call cloud_model."""
    return _overlay_slice_png(
        model_result["display_volume"], model_result["display_cam"], axis,
        cam_floor=model_result.get("cam_floor", 0.0), index=index,
        voxel_spacing=tuple(model_result.get("display_spacing", (1.0, 1.0, 1.0))),
        class_label=model_result.get("pred_label"),
    )
