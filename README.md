# Blender Fuse

Pipeline for tissue order parameter (ψₙ) analysis, Fourier intensity, PIV integration, and related visualizations from H5 segmentation data.

## Requirements

- Python 3.9+
- See `pyproject.toml` or install with: `pip install -e .`

## Setup

1. Clone this repo (or copy the `blender-fuse-package` folder to your desired location).
2. Install dependencies:
   ```bash
   pip install -e .
   ```
3. Put your data in a folder and set paths at the top of `code_2.py`:
   - `folder_path`: directory containing H5 segmentation files (e.g. `cmp_1_1_T0001_Simple Segmentation.h5`)
   - `piv_storage`: path to PIVlab MATLAB file (optional if not using PIV)

## Usage

- **Main pipeline:** Run `python code_2.py` (edit `start_t`, `end_t`, and other parameters in the file as needed).
- **PIV static frames:** `create_piv_static_frames.py`
- **ANOVA / stats:** `test_anova_simple.py`

## Outputs

The pipeline writes ψₙ images, histograms, smoothed ψₙ, Fourier intensity maps, ROI outputs, and optional videos under subfolders of `folder_path` (e.g. `image/`, `list/`).

## License

[Add your license here.]
