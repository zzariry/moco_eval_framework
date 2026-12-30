"""Compute image metrics between each image of a session and the reference image.

Reads the images *woN4.nii of <session>/scans/withcoilcorr/nifti_to_compare/. They
must be registered to the reference, with the skull removed. The reference is
the image whose name contains "ref_Tcl".
Writes metrics_withSynch_<session>_woN4.xlsx in withcoilcorr/.

Started by pineapple_process.py. Run alone: python metric_assess_withSynch.py -i session_01
"""

import argparse
import os
from glob import glob

import cv2
import nibabel as nib
import numpy as np
import openpyxl
from skimage.metrics import (normalized_mutual_information, normalized_root_mse, peak_signal_noise_ratio,
                             structural_similarity)

from config import load_config

DATA_RANGE = 255.


def laplacian_variance(volume):
    """Return the variance of the Laplacian of a volume (focus measure)."""
    return np.std(cv2.Laplacian(volume, cv2.CV_64F)) ** 2


def scale_slice(image):
    """Scale an image linearly to 0-255; an image of zeros is returned unchanged."""
    minimum, maximum = np.min(image), np.max(image)
    if minimum == maximum == 0:
        return image
    factor = DATA_RANGE / (maximum - minimum)
    offset = - factor * minimum
    return (1.0 * image) * factor + offset


def scale_slices(volume):
    """Scale each slice of the first axis separately."""
    scaled = np.zeros(volume.shape)
    for i in range(volume.shape[0]):
        scaled[i, :, :] = scale_slice(volume[i, :, :])
    return scaled


def load_volumes(folder):
    """Load the images *woN4.nii of a folder; return a dictionary {name: volume}."""
    volumes = {}
    try:
        for path in glob(os.path.join(folder, "*woN4.nii")):
            name = os.path.basename(path).partition('.')[0]
            image = nib.load(path)
            volumes[name] = None    # stops the script later if the values cannot be read
            volumes[name] = image.get_fdata()
            print("\nVolume: ", name, " loaded !")
    except OSError:
        print("Could not load the image to process.")
    return volumes


def compute_metrics(reference, volume):
    """Return the metrics in the order of the table columns."""
    return [
        round(laplacian_variance(volume), 5),
        round(peak_signal_noise_ratio(reference, volume, data_range=DATA_RANGE), 5),
        round(normalized_root_mse(reference, volume), 5),
        round(structural_similarity(reference, volume, gaussian_weights=True, sigma=1.5,
                                    use_sample_covariance=False, data_range=DATA_RANGE), 5),
        round(normalized_mutual_information(reference, volume), 5),
    ]


def process_session(session):
    """Compute the metrics of all images of a session and write the table."""
    coilcorr_dir = os.path.join(load_config().data_dir, session, "scans", "withcoilcorr")
    volumes = load_volumes(os.path.join(coilcorr_dir, "nifti_to_compare"))

    # Put the reference in first position
    names = sorted(volumes, reverse=True)
    reference_index = next((i for i, name in enumerate(names) if "ref_Tcl" in name), None)
    names[0], names[reference_index] = names[reference_index], names[0]

    for name in names:
        volumes[name] = scale_slices(volumes[name])
        print(f"Max/min of volume {name} : {np.max(volumes[names[0]])}/{np.min(volumes[names[0]])}\n")

    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.append(["Movement", "focus_measure", "peak_snr", "rmse", "ssim", "Norm_Mutual_Info."])
    for name in names:
        print(f"Working on {name}\n")
        sheet.append([name.partition('_brain')[0]] + compute_metrics(volumes[names[0]], volumes[name]))

    # Set the width of each column from its longest cell
    for column in sheet.columns:
        max_length = max(len(str(cell.value)) for cell in column)
        sheet.column_dimensions[column[0].column_letter].width = (max_length + 2) * 1.

    workbook.save(os.path.join(coilcorr_dir, f"metrics_withSynch_{session}_woN4.xlsx"))


def main():
    """Read the session name in the command line and compute its metrics."""
    parser = argparse.ArgumentParser(description="Image metrics of a session, relative to the reference image.")
    parser.add_argument('-i', metavar='session', dest='session', type=str, help='name of the session folder')
    process_session(parser.parse_args().session)


if __name__ == "__main__":
    main()
