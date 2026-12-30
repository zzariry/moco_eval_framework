"""Standard deviation of three consecutive FatNav estimates, for each head position.

Reads, in each scan folder of pineapple_data/, the poses of the FatNavs without
the neck: nav_rotTrans_wn_minus1.txt, nav_rotTrans_wn.txt, nav_rotTrans_wn_plus1.txt.
Writes fnav_precision.xlsx in data_dir, with one sheet per session.
The sessions are those of fatnav_precision_sessions in config.json.

Run after pineapple_process.py: python groupe_fnav_est.py
"""

import os
from glob import glob

import numpy as np
import openpyxl

from config import load_config

HEADER = ["Movement", "Var"] + [f"Std_ddof{ddof}_{kind}{axis}" for ddof in (0, 1)
                                for kind in ("rot", "trans") for axis in "XYZ"]
POSE_FILES = ("nav_rotTrans_wn_minus1.txt", "nav_rotTrans_wn.txt", "nav_rotTrans_wn_plus1.txt")


def fill_sheet(sheet, scan_dirs):
    """Add one row per scan folder: head position, number of estimates, standard deviations."""
    sheet.append(HEADER)
    for scan_dir in scan_dirs:
        movement = os.path.basename(scan_dir).split("_")[-1]
        poses = np.array([np.loadtxt(os.path.join(scan_dir, name)) for name in POSE_FILES])
        sheet.append([movement, len(POSE_FILES)]
                     + list(np.std(poses, axis=0, ddof=0)) + list(np.std(poses, axis=0, ddof=1)))


def main():
    """Create the workbook."""
    config = load_config()
    workbook = openpyxl.Workbook()
    workbook.remove(workbook.active)

    for session in config.fatnav_precision_sessions:
        scan_dirs = glob(os.path.join(config.data_dir, session, "scans", "withcoilcorr",
                                      "pineapple_data", "*fatnav*"))
        fill_sheet(workbook.create_sheet(title=session), scan_dirs)

    workbook.save(os.path.join(config.data_dir, "fnav_precision.xlsx"))


if __name__ == "__main__":
    main()
