# SQuID Protocol

**SQuID** (Segmentation and Quantification of small volumes from Imaging Data) is a Python pipeline for isolating and quantifying small 3D volumes (e.g. osteocyte lacunae) from tomographic scan data. All thresholds are derived entirely from each specimen's own distribution, with no external reference values required.

This repository contains `SQuID_Core.py`, the core data-pruning and quantification script described in the associated manuscript (citation below).

## Requirements

- Python 3
- NumPy
- pandas
- SciPy
- Matplotlib

Install with:

```
pip install numpy pandas scipy matplotlib
```

## Input

A raw scalar CSV exported from particle/object analysis of a segmented tomographic scan (e.g. a connected-components analysis in Dragonfly ORS), containing at minimum a Volume, Aspect Ratio, and Sphericity column for each segmented element.

## Usage

Open `SQuID_Core.py` and set the four configuration variables at the top of the file:

```python
CSV_INPUT     = r"path/to/your/scalar_export.csv"
SPECIES_NAME  = "Species_name"
OUTPUT_DIR    = r"path/to/output/folder"
VOXEL_SIZE_UM = 0.70
```

Then run:

```
python SQuID_Core.py
```

No further user interaction is required. The script:

1. Loads and cleans the CSV, excluding sub-resolution particles (< 3 voxels)
2. Detects the noise/signal valley via adaptive KDE valley detection
3. Computes signal-anchored adaptive quartile filters (Tukey conventions)
4. Applies the filters and writes the final curated population

## Output

For each run, three files are written to `OUTPUT_DIR`:

- `SQuID_<species>_filtered.csv` — the final, curated population
- `SQuID_<species>_core.png` — a three-panel diagnostic figure (KDE valley, final volume distribution, volume × sphericity coloured by aspect ratio)
- `SQuID_<species>_run_metadata.json` — a JSON sidecar recording every parameter and result of the run

**Note on the metadata JSON:** the `input_csv` field records the local file path used when the script was run on your machine. If you plan to share this JSON file publicly, check this field first and redact it if it discloses information you don't want to share (e.g. your local folder structure).

## Citation

If you use this script, please cite:

> [Full citation to be added on publication]

## License

[Add a license — see the GitHub repository setup for a license chooser]
