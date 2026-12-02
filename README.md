# ParkinsLens Streamlit UI prototype

[한국어 README](README.ko.md)

A frontend prototype built on an early NeuroLens dashboard mockup, now unified
under the "ParkinsLens" brand. Deployed at: https://parkinslens.streamlit.app/

> **Related repository**: the full PPMI/MRI-based Parkinson's disease
> classification research and paper-reproduction pipeline (preprocessing,
> 3D-CNN/3D-ResNet training, CCA feature fusion, WOA feature selection,
> evaluation) lives in a separate repository:
> [`yjson0509maymay/BRAINTENSOR`](https://github.com/yjson0509maymay/BRAINTENSOR).
> This repo (PACScan) is only the demo/dashboard frontend that consumes the
> models and artifacts BRAINTENSOR produces.

```powershell
cd PACScan
python -m pip install -r requirements.txt
streamlit run app.py
```

Click **Get sample DICOM folder** on the left to download and unzip a sample,
select the unzipped folder under **Select patient T2 MRI DICOM folder**, then
click **Start analysis**.

DICOMs in the folder are grouped by `SeriesInstanceUID`, and the T2 series is
auto-selected from `SeriesDescription`/`ProtocolName`. A single run performs
DICOM→3D NIfTI conversion, NIfTI validation, RAS orientation standardization,
nonzero-voxel min-max normalization, and 56³ resizing. After completion you
can freely switch between the `Original MRI`, `Preprocessing result`,
`AI analysis`, and `XAI report` views.

The Streamlit Cloud version uses only the Python-only-deployable stages of the
BRAINTENSOR pipeline. The local version directly imports
`preparing_ref21order_v1.py` from a sibling BRAINTENSOR checkout and runs
FSL BET → ANTsPy/PD25 registration → min-max normalization → 56³ resizing.
N4 bias correction is not used. AI analysis figures are a demo placeholder
until model training is complete.

It currently uses demo probabilities and reading text. Model integration only
requires replacing the return value of the `infer()` function.

## Running real local preprocessing

Place the two repos side by side under the same parent folder. At runtime,
PACScan automatically looks for the sibling folder's
`BRAINTENSOR/01_Preprocessing/scripts/preparing_ref21order_v1.py`.

```text
<workspace>/
├─ PACScan/
└─ BRAINTENSOR/
```

On a new machine, PACScan's setup script can prepare both repos and the
Python dependencies:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_local.ps1 -WorkspaceRoot <workspace>
```

```powershell
python -m pip install -r requirements-local.txt
streamlit run app.py
```

The default paths can be overridden with the following environment variables:

- `PACSCAN_BRAINTENSOR_SCRIPT`: path to the BRAINTENSOR v1 script
- `PACSCAN_PD25_ATLAS`: path to the PD25 atlas NIfTI
- `PACSCAN_WSL_DISTRO`: the WSL distro with FSL installed (default `Ubuntu-24.04`)

Run results and per-stage timings are automatically saved under
`results/runs/<run_id>/`. Medical images and per-patient run records are
excluded from GitHub uploads via `.gitignore`.
