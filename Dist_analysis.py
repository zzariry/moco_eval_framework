"""Analyse the deformation fields of the elastic registrations.

Reads the ANTs fields deformation_field/*_1Warp.nii.gz written by
pineapple_process.py and the brain mask of the reference scan.
Writes in data_dir/Distortion_analysis/, for each subject:
  - links to the fields and a copy of the mask;
  - the maps of the Jacobian determinant, and histograms of the field;
  - deformation_field_masked_<subject>.csv, with the values inside the mask;
and deformation_fields_masked.xlsx, with one sheet per subject.
The subject name is the last part of the session folder name (after the last "_").

Run after pineapple_process.py: python Dist_analysis.py
"""

import logging
import os
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk

from config import load_config

logging.basicConfig(format="%(asctime)s | %(module)s - %(funcName)s - (Process Details : (%(process)d, %(processName)s)\nLog Info : %(message)s\n",
                    datefmt="%Y/%m/%d - %H:%M:%S",
                    level=logging.INFO)


def compute_jacobian(field_path):
    """Return the Jacobian determinant map of a displacement field, with the voxel size in mm."""
    field = sitk.ReadImage(str(field_path), sitk.sitkVectorFloat64)
    jacobian_filter = sitk.DisplacementFieldJacobianDeterminantFilter()
    jacobian_filter.SetUseImageSpacing(True)
    return jacobian_filter.Execute(field)


def plot_histogram(data, filename):
    """Save the histogram of the values in a PNG file."""
    plt.figure(figsize=(10, 6))
    plt.hist(data, bins=128, color='skyblue', edgecolor='black')
    plt.title('Histogram of Deformation Field Norms')
    plt.xlabel('Norm Value')
    plt.ylabel('Frequency')
    plt.savefig(filename, dpi=300)
    plt.close()


def collect_fields(session_dir, output_dir):
    """Link the fields of a session in the folder of the subject, and copy the mask of the reference."""
    subject = session_dir.name.split("_")[-1]
    fields = list(session_dir.rglob("*/pineapple_data/*_mprage_fatnav_*/deformation_field/*_1Warp.nii.gz"))

    subject_dir = output_dir / subject
    subject_dir.mkdir(parents=True, exist_ok=True)

    for field in fields:
        scan_dir = field.parent.parent
        movement = scan_dir.name.split('_')[-1]
        link = subject_dir / f"Warpfield_{subject}_{movement}.nii.gz"
        if not link.exists():
            os.symlink(field, link)

        if movement == "ref":
            mask = next(scan_dir.rglob("**/*_mask.nii.gz"), None)
            mask_copy = subject_dir / f"mask_{subject}.nii.gz"
            if mask and not mask_copy.exists():
                shutil.copy(mask, mask_copy)


def analyse_field(field_path, mask, subject_dir):
    """Write the Jacobian map and the histograms of a field; return its values inside the mask."""
    name = field_path.name.split("_")[-1].replace("".join(field_path.suffixes), "")

    jacobian_path = str(subject_dir / f"jacobian_{name}.nii.gz")
    sitk.WriteImage(compute_jacobian(field_path), jacobian_path)

    field = nib.load(field_path).get_fdata()[mask > 0]
    jacobian = nib.load(jacobian_path).get_fdata()[mask > 0]
    norm = np.linalg.norm(field, axis=-1)

    plot_histogram(norm, subject_dir / f"histogram_{name}.png")
    axes_dir = subject_dir / "directional_histograms"
    axes_dir.mkdir(exist_ok=True)
    for i, axis in enumerate("xyz"):
        plot_histogram(np.abs(field[..., i]), axes_dir / f"histogram_{axis}_{name}.png")

    # The "thresh" values are numbers of voxels
    return name, {
        "mean": np.mean(norm),
        "std": np.std(norm),
        "max": np.max(norm),
        "min": np.min(norm),
        "thresh_0.4mm": np.count_nonzero(norm > 0.4),
        "thresh_0.5mm": np.count_nonzero(norm > 0.5),
        "pix_nb": len(norm),
        "mean_jc": np.mean(jacobian),
        "std_jc": np.std(jacobian),
        "thresh_compres": np.count_nonzero(jacobian < 0.95),
        "thresh_expans": np.count_nonzero(jacobian > 1.05),
    }


def analyse_subject(subject_dir, fields):
    """Return the table of a subject; compute it and write the .csv file if it is absent."""
    subject = subject_dir.name
    mask = nib.load(subject_dir / f"mask_{subject}.nii.gz").get_fdata()
    csv_path = subject_dir / f"deformation_field_masked_{subject}.csv"

    if csv_path.exists():
        logging.info(f"Results for {subject} already exist, loading from CSV...")
        return pd.read_csv(csv_path, index_col=0)

    logging.info(f"Processing {subject}...")
    results = dict(analyse_field(field, mask, subject_dir) for field in fields)
    table = pd.DataFrame.from_dict(results, orient='index')
    table.to_csv(csv_path)
    return table


def main():
    """Collect the fields of all sessions, analyse them and group the tables."""
    config = load_config()
    data_dir = Path(config.data_dir)
    output_dir = data_dir / "Distortion_analysis"
    skipped = ["fig_data", "Distortion_analysis"] + config.excluded_sessions

    for session_dir in data_dir.iterdir():
        if session_dir.is_dir() and session_dir.name not in skipped:
            collect_fields(session_dir, output_dir)

    tables = {}
    for subject_dir in output_dir.iterdir():
        if not subject_dir.is_dir():
            continue
        fields = list(subject_dir.glob("Warpfield_*.nii.gz"))
        if not fields:
            continue
        tables[subject_dir.name] = analyse_subject(subject_dir, fields)
        logging.info(f"Processed {subject_dir.name}: {len(fields)} deformation fields found, results saved to CSV.")

    with pd.ExcelWriter(output_dir / "deformation_fields_masked.xlsx") as writer:
        for subject, table in tables.items():
            table.to_excel(writer, sheet_name=subject)

    print("all_results", tables)


if __name__ == "__main__":
    main()
