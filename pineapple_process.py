"""Process all sessions: tracker (Tcl), FatNav and image registration estimates.

For each session folder of data_dir, the script:
  1. sorts the scans and reconstructs the FatNavs and the MPRAGE images;
  2. computes the head pose given by the tracker for each head position;
  3. registers the MPRAGE images and the FatNavs to the reference position;
  4. writes the tables that compare the estimates;
  5. for sessions with three "fNav" scans, reconstructs these scans with motion
     correction, registers the images and starts the image metrics.
At the end, the tables of all sessions are grouped in single workbooks.

Each step is done only if its output file is absent.
Paths and session lists come from config.json (see config.py).

Run: python pineapple_process.py
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import time
from glob import glob

import h5py
import numpy as np
import openpyxl
import twixtools
from scipy.spatial.transform import Rotation as R

from config import load_config

logging.basicConfig(format="%(asctime)s | %(module)s - %(funcName)s - (Process Details : (%(process)d, %(processName)s)\nLog Info : %(message)s\n",
                    datefmt="%Y/%m/%d - %H:%M:%S",
                    level=logging.INFO)

CONFIG = load_config()

# Folders of data_dir that are not sessions
OTHER_FOLDERS = ("fig_data", "Distortion_analysis", "Grad_nonlinearity", ".vscode")

# FatNav number 56 is used, with the next one (57) and the previous one (55)
NAV_NUMBERS = {"": "056", "_plus1": "057", "_minus1": "055"}
NAV_SUFFIXES = tuple(NAV_NUMBERS)

# FatNav estimate written in the tables: "single", FatNav number 56, the closest to the
# k-space center (used in the article), or "average", mean of the three FatNavs
NAV_POSE_FILE = {"single": "nav_rotTrans", "average": "nav_avg_rotTrans"}[CONFIG.fatnav_estimate]

# Number of tracker samples, around the k-space center, used for the precision
PRECISION_WINDOWS = (10, 20, 150)

# Boxes given to fslroi: xmin xsize ymin ysize zmin zsize
BOX_WITHOUT_NECK = "0 44 0 64 26 40"
BOX_WITHOUT_NECK_OCCIPUT = "0 -1 15 50 26 40"
BOX_WITHOUT_OCCIPUT = "0 -1 15 50 0 -1"     # for images already cropped at the neck

FREESURFER_SETUP = (f"export FREESURFER_HOME={CONFIG.freesurfer_home}; "
                    "source $FREESURFER_HOME/SetUpFreeSurfer.sh; ")


@dataclass
class Session:
    """Name and folders of one session."""
    name: str

    def __post_init__(self):
        self.scans_dir = os.path.join(CONFIG.data_dir, self.name, "scans")
        self.coilcorr_dir = os.path.join(self.scans_dir, "withcoilcorr")
        self.pineapple_dir = os.path.join(self.coilcorr_dir, "pineapple_data")
        self.raw_dir = os.path.join(CONFIG.rawdata_dir, self.name)
        self.scratch_dir = os.path.join(CONFIG.scratch_dir, self.name)


def movement_name(scan):
    """Return the head position from a scan folder name (NN_mprage_fatnav_<position>)."""
    return scan.partition("fatnav_")[-1]


# ----------------------------------------------------------------------------
# Small file helpers
# ----------------------------------------------------------------------------

def make_dir(path):
    """Create a folder if it is absent."""
    if not os.path.isdir(path):
        os.mkdir(path)


def copy_if_absent(source, destination):
    """Copy a file if the destination is absent."""
    if not os.path.isfile(destination):
        shutil.copy(source, destination)


def remove_if_present(path):
    """Remove a file if it exists."""
    if os.path.isfile(path):
        os.remove(path)


def read_lines(path):
    """Return the lines of a text file, with their end-of-line characters."""
    with open(path, 'r') as f:
        return f.readlines()


def read_tracker_matrix(path):
    """Read a 4x4 matrix written by write_matrix with one space between values."""
    return np.asarray([row.split(' ')[:-1] for row in read_lines(path)], dtype=np.float64)


def read_nav_matrix(path):
    """Read a 4x4 matrix with two spaces between values (format of register_navs.m)."""
    return np.asarray([row.partition('\n')[0].split('  ') for row in read_lines(path)], dtype=np.float64)


def read_lta_matrix(path):
    """Read the 4x4 matrix of a FreeSurfer .lta file (lines 9 to 12)."""
    return np.asarray([line.split(' ')[:-1] for line in read_lines(path)[8:12]], dtype=np.float64)


def matrix_to_text(matrix, separator):
    """Return a matrix as text, one row per line."""
    return " \n".join([separator.join(line) for line in matrix.astype(np.str_)]) + " \n"


def write_matrix(path, matrix, separator):
    """Write a matrix in a text file."""
    with open(path, 'w') as f:
        f.write(matrix_to_text(matrix, separator))


def write_vector(path, vector):
    """Write the values of a vector on one line."""
    with open(path, 'w') as f:
        f.write(" ".join(vector.astype(np.str_)))


def read_vector(path):
    """Read the first line of a text file as a list of numbers."""
    with open(path) as f:
        return np.asarray(f.readline().split(' '), dtype=np.float64).tolist()


def write_lta(template_path, matrix_path, output_path):
    """Write a .lta file: the template, with its matrix replaced by the one of a text file."""
    lta_lines = read_lines(template_path)
    lta_lines[8:12] = read_lines(matrix_path)
    with open(output_path, "w") as f:
        f.writelines(lta_lines)


def matrix_to_pose(matrix):
    """Return [rotX, rotY, rotZ, transX, transY, transZ] of a 4x4 matrix, rotations in degrees."""
    rotations = R.from_matrix(matrix[:3, :3]).as_euler('xyz', degrees=True)
    return np.append(rotations, matrix[:3, 3])


def autofit_xlsx(sheet):
    """Set the width of each column from its longest cell."""
    for column in sheet.columns:
        max_length = max(len(str(cell.value)) for cell in column)
        sheet.column_dimensions[column[0].column_letter].width = (max_length + 2) * 1.


# ----------------------------------------------------------------------------
# Command lines of the external programs
# ----------------------------------------------------------------------------

def run_command(command, log_path=None, mode='w', **options):
    """Run a bash command; its messages go to log_path, or are not shown if log_path is None."""
    if log_path is None:
        subprocess.run(command, shell=True, executable="/bin/bash",
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, **options)
    else:
        with open(log_path, mode) as log_file:
            subprocess.run(command, shell=True, executable="/bin/bash",
                           stdout=log_file, stderr=log_file, **options)


def robust_register_command(moving, reference, lta):
    """FreeSurfer rigid registration; writes the .lta file."""
    return f"mri_robust_register --mov {moving} --dst {reference} --lta {lta} --iscale --satit "


def apply_lta_command(lta, image, output):
    """Apply a .lta file to an image with cubic interpolation."""
    return f"mri_convert -rt cubic -at {lta} {image} {output} "


def skull_strip_command(image, output):
    """Skull stripping with FSL bet, then decompression; writes output and its mask."""
    return f"bet {image} {output}.gz -f 0.2 -R -B -v && gzip -fd {output}.gz & "


def crop_command(image, box):
    """Crop an image in place with fslroi."""
    return f"fslroi {image} {image} {box} && gzip -fd {image}.gz"


def ismrmrd_command(folder, raw_file, output_name, measurement, end):
    """Conversion of one measurement of a Siemens raw file to the ISMRMRD format."""
    return (f"{CONFIG.siemens_to_ismrmrd} -f {raw_file} -o {os.path.join(folder, output_name)} "
            f"-z {measurement} "
            f"--user-stylesheet {os.path.join(folder, 'config/IsmrmrdParameterMap_Siemens.xsl')} "
            f"--user-map {os.path.join(folder, 'config/IsmrmrdParameterMap_Siemens.xml')} {end} ")


# In the MATLAB commands, the spaces at the start of the lines are part of the command.

def reconstruct_navs_command(folder):
    """MATLAB command: reconstruct the FatNavs of all scans of a folder."""
    return f"""{CONFIG.matlab} -nosoftwareopengl -nodisplay -r \\
                "addpath('{CONFIG.retromocobox_dir}/'); \\
                    try, reconstruct_nav('{folder}/'); \\
                        catch ME, disp(ME.message); \\
                            end ; \\
                                exit; wait ;" \\
                                """


def register_navs_command(folder):
    """MATLAB command: run register_navs.m on a folder of FatNavs."""
    return f"""{CONFIG.matlab} -nosoftwareopengl -nodisplay -r \\
                "try, register_navs('{folder}/'); \\
                catch ME, disp(ME.message); \\
                end ; \\
                exit; wait ;" \\
                """


def redo_registration_command(function, navs_dir, folder):
    """MATLAB command: register the cropped FatNavs of a whole scan."""
    return f"""{CONFIG.matlab} -nosoftwareopengl -nodisplay -r \\
                "try, {function}('{navs_dir}/', '{folder}'); \\
                    catch ME, disp(ME.message); \\
                        end ; \\
                            exit; wait ;" \\
                                """


# ----------------------------------------------------------------------------
# Tracker (Tcl) log files
# ----------------------------------------------------------------------------

def milliseconds_to_time(milliseconds):
    """Convert a time in ms to [hours, minutes, seconds, ms]."""
    seconds, ms = divmod(milliseconds, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return np.asarray([hours, minutes, seconds, ms], dtype=np.int32)


def text_to_time(text):
    """Convert a text HH:MM:SS:mmm to [hours, minutes, seconds, ms]."""
    assert (text != '')
    return np.asarray([text[0:2], text[3:5], text[6:8], text[9:12]], dtype=np.uint32)


def read_table(path, header_lines):
    """Read a text file without its header; return the list of values of each line."""
    with open(path) as file:
        return [line.split() for line in file.read().splitlines()[header_lines:]]


def read_tracker_log(log_dir):
    """Read the tracker files: poses (*_POA.tsp), alignment (*_ALN.tsa) and times (*_TIM.tst).

    Returns the poses (4 x 4 x samples), their frame numbers, the alignment
    matrix, the times and their frame numbers.
    """
    for filename in os.listdir(log_dir):
        path = os.path.join(log_dir, filename)

        if filename.endswith('_POA.tsp'):
            values = np.asarray(read_table(path, 11), dtype=np.float32)
            poses = values[..., 1:-1].reshape((-1, 4, 4)).transpose((1, 2, 0))
            pose_frames = values[..., 0].astype(np.uint32)
            logging.info("\n\nMatrix transf. file loaded \n")

        elif filename.endswith('_ALN.tsa'):
            alignment = np.asarray(read_table(path, 16)[:4], dtype=np.float32)
            logging.info("Align matrix file loaded ! ")

        elif filename.endswith('_TIM.tst'):
            rows = np.asarray(read_table(path, 11))
            times = np.asarray([time(*text_to_time(row[2])) for row in rows])
            time_frames = np.asarray([row[0].astype(np.uint32) for row in rows])
            logging.info('Tcl Time file loaded, shape: %d \n', int(len(times)))

    assert not (poses is None and alignment is None and times is None), \
        ("No matrix transf. file found ! ")

    return poses, pose_frames, alignment, times, time_frames


def load_tracker_data(log_dir):
    """Read the tracker log; keep the times of the frames that have a pose.

    Returns the poses, the alignment matrix (with X and Z axes inverted) and the times.
    """
    assert os.path.isdir(log_dir), ("Tcl log dir not found !")

    poses, pose_frames, alignment, times, time_frames = read_tracker_log(log_dir)
    pose_frames = np.int_(pose_frames)
    time_frames = np.int_(time_frames)

    common = np.empty(0, dtype=np.int32)
    k, i = 0, 0
    while i < len(pose_frames):
        if pose_frames[i] == time_frames[k]:
            common = np.append(common, k)
            i += 1
        k += 1

    return poses, np.diag([-1, 1, -1, 1]) @ alignment, times[common]


def tracker_poses_at_center(scan_dir, poses, alignment, times, window):
    """Return the poses (samples x 6) of the `window` samples around the k-space center.

    The poses are expressed in the scanner axes with the alignment matrix.
    Reads KspaceCenter_time.txt.
    """
    with open(os.path.join(scan_dir, "KspaceCenter_time.txt"), 'r') as f:
        center_time = time.fromisoformat(f.readline())

    center = next(i for i in range(len(times)) if center_time <= times[i])
    selected = np.moveaxis(poses[..., center - window // 2:center + window // 2], -1, 0)
    matrices = np.asarray([alignment @ pose @ np.linalg.inv(alignment) for pose in selected])

    rotations = R.from_matrix(matrices[:, :3, :3]).as_euler('xyz', degrees=True)
    return np.append(rotations, matrices[:, :3, 3], axis=1)


# ----------------------------------------------------------------------------
# Step 1: sort the scans, reconstruct the FatNavs and the MPRAGE images
# ----------------------------------------------------------------------------

def sort_by_coil_correction(session):
    """Move the scan folders to wocoilcorr/ and withcoilcorr/ (one scan out of two)."""
    scans_dir = session.scans_dir
    if glob(os.path.join(scans_dir, "*coilcorr")):
        return

    folders = [name.partition('_') for name in os.listdir(scans_dir)]
    assert len(folders) % 2 == 0, ("we must have an even number of folders")
    folders.sort()

    for first, destination in enumerate(("wocoilcorr", "withcoilcorr")):
        os.mkdir(os.path.join(scans_dir, destination))
        for parts in folders[first::2]:
            name = ''.join(parts)
            shutil.move(os.path.join(scans_dir, name), os.path.join(scans_dir, destination, name))


def group_pineapple_scans(session):
    """Move the "fatnav" scans of withcoilcorr/ to pineapple_data/."""
    if glob(session.pineapple_dir):
        return

    os.mkdir(session.pineapple_dir)
    for path in glob(os.path.join(session.coilcorr_dir, "*fatnav*")):
        shutil.move(path, os.path.join(session.pineapple_dir, os.path.basename(path)))


def prepare_scratch_folders(session, raw_files):
    """Create one scratch folder per scan, with a link to its raw file."""
    if os.path.isdir(session.scratch_dir):
        return

    os.mkdir(session.scratch_dir)
    fnav_files = glob(os.path.join(session.raw_dir, "*fNav_*"))
    for files, prefix in ((raw_files, "fatnav_"), (fnav_files, "mprage_")):
        for file in files:
            scan_dir = os.path.join(session.scratch_dir, file.partition(".")[0].partition(prefix)[-1])
            if not os.path.isdir(scan_dir):
                os.mkdir(scan_dir)
                os.symlink(file, os.path.join(scan_dir, os.path.basename(file)))


def reconstruct_navs(session):
    """Reconstruct the FatNavs of all scans with MATLAB (writes fatnavs_MID*/ folders)."""
    # The scratch folder also contains two log files
    if len(glob(os.path.join(session.scratch_dir, "*", "fatnavs_MID*"))) \
            != len(glob(os.path.join(session.scratch_dir, "*"))) - 2:
        run_command(reconstruct_navs_command(session.scratch_dir),
                    os.path.join(session.scratch_dir, "navrecon_log.txt"), 'a', check=True)


def pineapple_scratch_folders(session):
    """Return the scratch folders of the scans, without the fNav scans."""
    folders = [os.path.join(session.scratch_dir, name) for name in os.listdir(session.scratch_dir)]
    return [folder for folder in folders if os.path.isdir(folder) and "fNav" not in folder]


def reconstruct_mprage(session):
    """Convert the raw files and reconstruct the MPRAGE images (Reco*.nii) in the scratch folders."""
    ismrmrd_cmd = ""
    recon_cmd = ""
    recon_number = 1

    for folder in pineapple_scratch_folders(session):
        logging.info(f"working on {session.name}-{os.path.basename(folder)}")

        if not os.path.isdir(os.path.join(folder, "Tcl_log")):
            os.symlink(glob(os.path.join(session.raw_dir, "*2nd"))[0], os.path.join(folder, "Tcl_log"))

        try:
            shutil.copy(os.path.join(CONFIG.scratch_dir, "Recon_MoCo_pineapple.py"),
                        os.path.join(folder, "Recon_MoCo_pineapple.py"))
        except shutil.SameFileError:
            pass

        if not os.path.isdir(os.path.join(folder, "config")):
            os.symlink(os.path.join(CONFIG.scratch_dir, "config"), os.path.join(folder, "config"))

        raw_file = glob(os.path.join(folder, "*dat"))[0]

        if len(glob(os.path.join(folder, "Reco*nii"))) >= 3 and len(glob(os.path.join(folder, "*.csv"))) >= 2:
            continue

        for output_name, measurement in (("Im_noise.h5", 1), ("Im_data.h5", 2)):
            if not os.path.isfile(os.path.join(folder, output_name)):
                ismrmrd_cmd += ismrmrd_command(folder, raw_file, output_name, measurement, "&")

        logging.info(f"running reconstruction on: {folder}")
        recon_cmd += f"cd {folder} && {CONFIG.python_reconstruction} Recon_MoCo_pineapple.py "
        # Two reconstructions at the same time
        recon_cmd += "& wait ;  " if recon_number % 2 == 0 else "& "
        recon_number += 1

    log_path = os.path.join(session.scratch_dir, "recon_log.txt")
    if ismrmrd_cmd:
        run_command(ismrmrd_cmd + " wait", log_path, 'a', check=True)
    if recon_cmd:
        run_command(recon_cmd + " wait", log_path, 'a', check=True)


def free_scratch_space(session):
    """Remove the ISMRMRD files of the scratch folders that contain exactly one Reco*.nii."""
    for folder in pineapple_scratch_folders(session):
        if len(glob(os.path.join(folder, "Reco*nii"))) == 1:
            remove_if_present(os.path.join(folder, "Im_noise.h5"))
            remove_if_present(os.path.join(folder, "Im_data.h5"))


def copy_reconstructed_mprage(session):
    """Copy Reco_Tcl.nii from scratch to each scan folder, as mprage_<position>.nii."""
    for scan in os.listdir(session.pineapple_dir):
        scan_dir = os.path.join(session.pineapple_dir, scan)
        if os.path.isdir(scan_dir) and "mprage_fatnav" in scan:
            image = os.path.join(scan_dir, f"mprage_{movement_name(scan)}.nii")
            if not os.path.isfile(image):
                reconstructed = os.path.join(session.scratch_dir, movement_name(scan), 'Reco_Tcl.nii')
                assert os.path.isfile(reconstructed), (f"{reconstructed} not reconstructed !")
                shutil.copy(reconstructed, image)


def create_nav_folders(session):
    """Create the FatNav folders and the link to the tracker log in pineapple_data/."""
    for folder in ("Navs", "Navs_wo_neck", "Navs_wo_neckoccp"):
        for suffix in NAV_SUFFIXES:
            make_dir(os.path.join(session.pineapple_dir, folder + suffix))

    if not os.path.isdir(os.path.join(session.pineapple_dir, "Tcl_log")):
        os.symlink(glob(os.path.join(session.raw_dir, "*2nd"))[0], os.path.join(session.pineapple_dir, "Tcl_log"))


# ----------------------------------------------------------------------------
# Step 2: tracker estimates
# ----------------------------------------------------------------------------

def link_raw_file(session, scan, raw_files):
    """Create in the scan folder a link to its raw file (.dat)."""
    scan_name = scan.partition("_")[-1]
    raw_file = next(file for file in raw_files if scan_name in file)
    link = os.path.join(session.pineapple_dir, scan, scan_name + ".dat")
    if not os.path.isfile(link):
        os.symlink(raw_file, link)


def copy_navs(session, scan):
    """Copy the FatNavs 56, 57 and 55 to the scan folder and to Navs, Navs_plus1 and Navs_minus1."""
    movement = movement_name(scan)
    navs_dir = glob(os.path.join(session.scratch_dir, movement, "fatnavs_*"))[0]

    for suffix, number in NAV_NUMBERS.items():
        copy_if_absent(os.path.join(navs_dir, f"eachFatNav_{number}.nii"),
                       os.path.join(session.pineapple_dir, scan, f"nav_{movement}{suffix}.nii"))
    for suffix in NAV_SUFFIXES:
        copy_if_absent(os.path.join(session.pineapple_dir, scan, f"nav_{movement}{suffix}.nii"),
                       os.path.join(session.pineapple_dir, "Navs" + suffix, f"nav_{movement}.nii"))


def write_kspace_center_time(session, scan):
    """Read in the raw file the time of the k-space center line; write KspaceCenter_time.txt."""
    scan_dir = os.path.join(session.pineapple_dir, scan)
    output = os.path.join(scan_dir, "KspaceCenter_time.txt")
    if os.path.isfile(output):
        return

    image_data = twixtools.map_twix(os.path.join(scan_dir, scan.partition("_")[2] + ".dat"))[-1]['image']
    center_line = image_data.kspace_center_lin
    center_partition = image_data.kspace_center_par
    timestamp = next(mdb for mdb in image_data.mdb_list
                     if mdb.cPar == center_partition and mdb.cLin == center_line).mdh.TimeStamp

    # The time stamp unit is 2.5 ms
    center_time = time(*milliseconds_to_time(timestamp * 2.5))
    with open(output, 'w') as f:
        f.write(str(center_time))


def write_tracker_pose(session, scan):
    """Average 10 tracker poses around the k-space center.

    Writes tcl_Mat_base.txt (matrix) and tcl_rotTrans_base.txt (rotations and translations).
    """
    scan_dir = os.path.join(session.pineapple_dir, scan)
    matrix_path = os.path.join(scan_dir, "tcl_Mat_base.txt")
    pose_path = os.path.join(scan_dir, "tcl_rotTrans_base.txt")
    if os.path.isfile(matrix_path) and os.path.isfile(pose_path):
        return

    tracker_data = load_tracker_data(os.path.join(session.pineapple_dir, "Tcl_log"))
    mean_pose = np.mean(tracker_poses_at_center(scan_dir, *tracker_data, window=10), axis=0)

    matrix = np.eye(4)
    matrix[:3, :3] = R.from_euler('xyz', mean_pose[:3], degrees=True).as_matrix()
    matrix[:3, 3] = mean_pose[3:]

    write_matrix(matrix_path, matrix, " ")
    write_vector(pose_path, mean_pose)


def write_tracker_precision(session, scan):
    """Write the standard deviation of the tracker poses around the k-space center.

    One file per number of samples and per ddof: tcl_rotTrans_std_<samples>_ddof<0 or 1>.txt.
    """
    scan_dir = os.path.join(session.pineapple_dir, scan)
    outputs = {(window, ddof): os.path.join(scan_dir, f"tcl_rotTrans_std_{window}_ddof{ddof}.txt")
               for window in PRECISION_WINDOWS for ddof in (0, 1)}
    if all(os.path.isfile(path) for path in outputs.values()):
        return

    tracker_data = load_tracker_data(os.path.join(session.pineapple_dir, "Tcl_log"))
    for window in PRECISION_WINDOWS:
        poses = tracker_poses_at_center(scan_dir, *tracker_data, window=window)
        for ddof in (0, 1):
            write_vector(outputs[window, ddof], np.std(poses, axis=0, ddof=ddof))


def write_precision_table(session, scans):
    """Group the standard deviations of the session in Tcl_precision_<session>.xlsx."""
    xlsx_path = os.path.join(session.pineapple_dir, f"Tcl_precision_{session.name}.xlsx")
    if os.path.isfile(xlsx_path):
        return

    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "Tcl_Precision"
    sheet.append(["Movement", "Var"] + [f"Std_ddof{ddof}_{kind}{axis}" for ddof in (0, 1)
                                        for kind in ("rot", "trans") for axis in "XYZ"])

    for scan in scans:
        for window in PRECISION_WINDOWS:
            values = [np.loadtxt(os.path.join(session.pineapple_dir, scan, f"tcl_rotTrans_std_{window}_ddof{ddof}.txt"))
                      for ddof in (0, 1)]
            sheet.append([scan.partition("_")[-1], window] + list(values[0]) + list(values[1]))

    autofit_xlsx(sheet)
    workbook.save(xlsx_path)


def write_relative_tracker_pose(session, scan, reference_matrix):
    """Express the tracker pose relative to the reference position (tcl_Mat.txt, tcl_rotTrans.txt)."""
    scan_dir = os.path.join(session.pineapple_dir, scan)
    matrix_path = os.path.join(scan_dir, "tcl_Mat.txt")
    pose_path = os.path.join(scan_dir, "tcl_rotTrans.txt")
    if os.path.isfile(pose_path) and os.path.isfile(matrix_path):
        return

    matrix = read_tracker_matrix(os.path.join(scan_dir, 'tcl_Mat_base.txt')) @ np.linalg.inv(reference_matrix)
    write_matrix(matrix_path, matrix, " ")
    write_vector(pose_path, matrix_to_pose(matrix))


# ----------------------------------------------------------------------------
# Step 3a: registration of the MPRAGE images
# ----------------------------------------------------------------------------

def mprage_skull_strip_command(scan_dir, movement):
    """Command that writes brain_mprage_<position>.nii; empty if the file exists."""
    brain = os.path.join(scan_dir, f"brain_mprage_{movement}.nii")
    if os.path.isfile(brain):
        return ""
    return skull_strip_command(os.path.join(scan_dir, f"mprage_{movement}.nii"), brain)


def mprage_registration_command(scan_dir, reference_dir, movement):
    """Command that writes freesurfer_reg.lta and mprage2ref_<position>.nii; empty if the image exists."""
    registered = os.path.join(scan_dir, f"mprage2ref_{movement}.nii")
    if os.path.isfile(registered):
        return ""
    lta = os.path.join(scan_dir, "freesurfer_reg.lta")
    return (robust_register_command(os.path.join(scan_dir, f"brain_mprage_{movement}.nii"),
                                    os.path.join(reference_dir, "brain_mprage_ref.nii"), lta)
            + "&& " + apply_lta_command(lta, os.path.join(scan_dir, f"mprage_{movement}.nii"), registered) + "& ")


def deformation_command(scan_dir, reference_dir, movement):
    """Commands of the elastic registration, written in deformation_field/.

    In order: ANTs registration to the reference, conversion of the affine
    transform to text, extraction of its rigid part, inverse rigid transform of the
    warped image, and FreeSurfer registration of the result to the reference.
    Each command is included only if its output is absent.
    """
    field_dir = os.path.join(scan_dir, "deformation_field")
    make_dir(field_dir)

    reference = os.path.join(reference_dir, "mprage_ref.nii")
    prefix = os.path.join(field_dir, "deform_")
    affine = os.path.join(field_dir, "RigidAffine.txt")
    rigid = os.path.join(field_dir, "Rigid_only.txt")
    corrected = os.path.join(field_dir, f"defcorr_{movement}.nii")
    registered = os.path.join(field_dir, f"mprage2ref_defcorrected_{movement}.nii")
    command = ""

    if not glob(prefix + "*"):
        command += (f"nice antsRegistrationSyN.sh -d 3 -f {reference} "
                    f"-m {os.path.join(scan_dir, f'mprage_{movement}.nii')} "
                    f"-x {os.path.join(reference_dir, 'brain_mprage_ref_mask.nii.gz')} "
                    f"-o {prefix} -t s -n 6 ; ")

    if not os.path.isfile(affine):
        command += f"ConvertTransformFile 3 {prefix}0GenericAffine.mat {affine} ; "

    if not os.path.isfile(rigid):
        script = os.path.join(field_dir, "Extract_rigid_comp.py")
        command += f"cp {os.path.join(CONFIG.scripts_dir, 'Extract_rigid_comp.py')} {script} ; "
        command += f"{CONFIG.python_reconstruction} {script} ; "

    if not os.path.isfile(corrected):
        command += (f"antsApplyTransforms -d 3 -i {prefix}Warped.nii.gz -o {corrected} "
                    f"-r {reference} -t [{rigid}, 1] -n BSpline ; ")

    if not os.path.isfile(registered):
        lta = os.path.join(field_dir, "freesurfer_reg.lta")
        command += FREESURFER_SETUP
        command += robust_register_command(corrected, reference, lta) + "; "
        command += apply_lta_command(lta, corrected, registered) + "; "

    return command


def run_deformation_commands(commands):
    """Run the commands of deformation_command, at most 7 at the same time; errors are logged."""
    if not commands:
        return
    with ThreadPoolExecutor(max_workers=min(7, len(commands))) as executor:
        futures = [executor.submit(run_command, command, check=True) for command in commands]
        for future in futures:
            try:
                future.result()
            except subprocess.CalledProcessError as e:
                logging.error(f"Error in ants registration: {e}")


def register_mprage(session, scans, reference_dir):
    """Write the relative tracker poses, then register all MPRAGE images to the reference."""
    reference_matrix = read_tracker_matrix(os.path.join(reference_dir, 'tcl_Mat_base.txt'))
    bet_cmd = ""
    registration_cmd = ""
    deformation_cmds = []

    for scan in scans:
        scan_dir = os.path.join(session.pineapple_dir, scan)
        movement = movement_name(scan)
        write_relative_tracker_pose(session, scan, reference_matrix)
        bet_cmd += mprage_skull_strip_command(scan_dir, movement)
        registration_cmd += mprage_registration_command(scan_dir, reference_dir, movement)
        deformation_cmds.append(deformation_command(scan_dir, reference_dir, movement))

    if bet_cmd:
        run_command(bet_cmd + " wait; ", os.path.join(session.pineapple_dir, "bet_log.txt"), check=True)
    if registration_cmd:
        run_command(FREESURFER_SETUP + registration_cmd + " wait; ",
                    os.path.join(session.pineapple_dir, "registration_log.txt"), check=True)
    run_deformation_commands(deformation_cmds)


# ----------------------------------------------------------------------------
# Step 3b: registration of the FatNavs
# ----------------------------------------------------------------------------

def navs_registered(navs_dir):
    """True if the folder has the 21 expected files: 7 images with 2 text files each."""
    return len(glob(os.path.join(navs_dir, "*"))) >= 21


def copy_nav_images(source_dir, destination_dir):
    """Copy the images nav_*.nii that are absent from the destination."""
    for image in glob(os.path.join(source_dir, "nav_*.nii")):
        copy_if_absent(image, os.path.join(destination_dir, os.path.basename(image)))


def create_template_lta(navs_dir):
    """Register nav_ref.nii to itself, to get a .lta file used as a template."""
    template = os.path.join(navs_dir, "freesurfer_reg.lta")
    if not os.path.isfile(template):
        reference = os.path.join(navs_dir, "nav_ref.nii")
        run_command(FREESURFER_SETUP + robust_register_command(reference, reference, template), check=True)


def transform_nav_command(matrix_path, navs_dir):
    """Write the .lta file of a matrix mtx_nav_*.txt; return the command that applies it in place."""
    name = os.path.basename(matrix_path).partition('.')[0]
    lta = os.path.join(navs_dir, name + ".lta")
    image = os.path.join(navs_dir, name.partition('_')[-1] + ".nii")
    write_lta(os.path.join(navs_dir, "freesurfer_reg.lta"), matrix_path, lta)
    return apply_lta_command(lta, image, image) + "& "


def transform_navs(matrix_dir, navs_dir):
    """Apply the matrices mtx_nav_*.txt of matrix_dir to the images of navs_dir."""
    command = FREESURFER_SETUP
    for matrix_path in glob(os.path.join(matrix_dir, "mtx_nav_*.txt")):
        command += transform_nav_command(matrix_path, navs_dir)
    run_command(command + " wait", check=True)


def remove_lta_files(navs_dir):
    """Remove the .lta files of a folder."""
    for path in glob(os.path.join(navs_dir, "*.lta")):
        os.remove(path)


def register_navs(session, navs_dir, mode):
    """Run register_navs.m on a folder (writes mtx_nav_*.txt and rotTrans_nav_*.txt)."""
    run_command(register_navs_command(navs_dir),
                os.path.join(session.pineapple_dir, "navreg_log.txt"), mode, check=True)


def register_navs_second_iteration(session, first_dir, navs_dir):
    """Second registration of the full FatNavs, after applying the first one.

    The matrices written in navs_dir are the product of both registrations.
    """
    make_dir(navs_dir)
    if navs_registered(navs_dir):
        return

    copy_nav_images(first_dir, navs_dir)
    create_template_lta(navs_dir)
    transform_navs(first_dir, navs_dir)
    register_navs(session, navs_dir, 'a')

    command = FREESURFER_SETUP
    for matrix_path in glob(os.path.join(navs_dir, "mtx_nav_*.txt")):
        first_matrix = read_nav_matrix(os.path.join(first_dir, os.path.basename(matrix_path)))
        write_matrix(matrix_path, read_nav_matrix(matrix_path) @ first_matrix, "  ")
        command += transform_nav_command(matrix_path, navs_dir)
    run_command(command + " wait", os.path.join(session.pineapple_dir, "registration_log.txt"), 'a', check=True)

    remove_lta_files(navs_dir)


def register_cropped_navs(session, first_dir, navs_dir, box):
    """Registration of the cropped FatNavs, after applying the first registration.

    The matrices written in navs_dir are those of the second registration only.
    """
    if navs_registered(navs_dir):
        return

    copy_nav_images(first_dir, navs_dir)
    create_template_lta(navs_dir)
    transform_navs(first_dir, navs_dir)
    remove_lta_files(navs_dir)

    for image in glob(os.path.join(navs_dir, "nav_*.nii")):
        subprocess.run(crop_command(image, box), shell=True, executable="/bin/bash")

    register_navs(session, navs_dir, 'a')


def register_all_navs(session):
    """Run the four FatNav registrations for each of the three FatNavs."""
    for suffix in NAV_SUFFIXES:
        first_dir = os.path.join(session.pineapple_dir, "Navs" + suffix)
        if not navs_registered(first_dir):
            register_navs(session, first_dir, 'w')

        register_navs_second_iteration(session, first_dir,
                                       os.path.join(session.pineapple_dir, "Navs_iter" + suffix))
        register_cropped_navs(session, first_dir,
                              os.path.join(session.pineapple_dir, "Navs_wo_neck" + suffix), BOX_WITHOUT_NECK)
        register_cropped_navs(session, first_dir,
                              os.path.join(session.pineapple_dir, "Navs_wo_neckoccp" + suffix),
                              BOX_WITHOUT_NECK_OCCIPUT)


def write_nav_pose(scan_dir, matrix_name, end):
    """Write the pose (nav_rotTrans<end>.txt) and the .lta file (nav_reg<end>.lta) of a FatNav matrix."""
    matrix_path = os.path.join(scan_dir, matrix_name)

    pose_path = os.path.join(scan_dir, f"nav_rotTrans{end}.txt")
    if not os.path.isfile(pose_path):
        write_vector(pose_path, matrix_to_pose(read_nav_matrix(matrix_path)))

    lta_path = os.path.join(scan_dir, f"nav_reg{end}.lta")
    if not os.path.isfile(lta_path):
        write_lta(os.path.join(scan_dir, "freesurfer_reg.lta"), matrix_path, lta_path)


def write_nav_estimates(session, scan):
    """Write in the scan folder the matrices, poses and .lta files of the FatNavs.

    Names: no mask letter for the full FatNav (two iterations), _wn without
    the neck, _wno without the neck and the occipital part.
    """
    scan_dir = os.path.join(session.pineapple_dir, scan)
    matrix_file = f"mtx_nav_{movement_name(scan)}.txt"

    for suffix in NAV_SUFFIXES:
        first_matrix = os.path.join(scan_dir, f"nav_Mat{suffix}.txt")
        copy_if_absent(os.path.join(session.pineapple_dir, "Navs" + suffix, matrix_file), first_matrix)
        copy_if_absent(os.path.join(session.pineapple_dir, "Navs_iter" + suffix, matrix_file),
                       os.path.join(scan_dir, f"nav_Mat_iter{suffix}.txt"))
        write_nav_pose(scan_dir, f"nav_Mat_iter{suffix}.txt", suffix)

        for mask, folder in (("_wn", "Navs_wo_neck"), ("_wno", "Navs_wo_neckoccp")):
            matrix_path = os.path.join(scan_dir, f"nav_Mat{mask}{suffix}.txt")
            if not os.path.isfile(matrix_path):
                second_matrix = read_nav_matrix(os.path.join(session.pineapple_dir, folder + suffix, matrix_file))
                write_matrix(matrix_path, second_matrix @ read_nav_matrix(first_matrix), "  ")
            write_nav_pose(scan_dir, f"nav_Mat{mask}{suffix}.txt", mask + suffix)


def write_average_nav_poses(scan_dir):
    """Average the poses of the three FatNavs (nav_avg_rotTrans.txt, _wn and _wno)."""
    for mask in ("", "_wn", "_wno"):
        output = os.path.join(scan_dir, f"nav_avg_rotTrans{mask}.txt")
        if not os.path.isfile(output):
            poses = [read_vector(os.path.join(scan_dir, f"nav_rotTrans{mask}{suffix}.txt"))
                     for suffix in NAV_SUFFIXES]
            write_vector(output, np.mean(poses, axis=0))


# ----------------------------------------------------------------------------
# Step 4: images moved with each estimate, and tables of the session
# ----------------------------------------------------------------------------

def write_freesurfer_poses(scan_dir):
    """Write the poses of the FreeSurfer registrations (freesurfer_rotTrans.txt, fscorr_rotTrans.txt)."""
    for folder, output_name in ((scan_dir, "freesurfer_rotTrans.txt"),
                                (os.path.join(scan_dir, "deformation_field"), "fscorr_rotTrans.txt")):
        output = os.path.join(folder, output_name)
        if not os.path.isfile(output):
            write_vector(output, matrix_to_pose(read_lta_matrix(os.path.join(folder, "freesurfer_reg.lta"))))


def apply_estimates_command(scan_dir, movement):
    """Commands that move the MPRAGE image with the FatNav and tracker estimates."""
    command = ""
    for lta_name, label in (("nav_reg", "nav"), ("nav_reg_wn", "nav_wn"),
                            ("nav_reg_wno", "nav_wno"), ("tcl_reg", "tcl")):
        output = os.path.join(scan_dir, f"mprage2ref_{label}_{movement}.nii")
        if not os.path.isfile(output):
            command += apply_lta_command(os.path.join(scan_dir, lta_name + ".lta"),
                                         os.path.join(scan_dir, f"mprage_{movement}.nii"), output) + "& "
    return command


def write_estimates(session, scans):
    """Write all poses in the scan folders, then move the MPRAGE images with them."""
    command = ""
    for scan in scans:
        scan_dir = os.path.join(session.pineapple_dir, scan)
        write_nav_estimates(session, scan)
        write_average_nav_poses(scan_dir)
        write_freesurfer_poses(scan_dir)

        tracker_lta = os.path.join(scan_dir, "tcl_reg.lta")
        if not os.path.isfile(tracker_lta):
            write_lta(os.path.join(scan_dir, "freesurfer_reg.lta"), os.path.join(scan_dir, "tcl_Mat.txt"), tracker_lta)

        command += apply_estimates_command(scan_dir, movement_name(scan))

    if command:
        run_command(FREESURFER_SETUP + command + " wait")


def write_comparison_table(session, scans, xlsx_name, estimates):
    """Write a table with one row per head position and, for each axis, one column per estimate.

    estimates: list of (column label, name of the pose file).
    """
    xlsx_path = os.path.join(session.pineapple_dir, xlsx_name)
    if os.path.isfile(xlsx_path):
        return

    workbook = openpyxl.Workbook()
    sheet = workbook.active
    axes = ("Rx", "Ry", "Rz", "Tx", "Ty", "Tz")
    sheet.append(["Mouvement"] + [axis for axis in axes for _ in estimates])
    sheet.append([" "] + [label for label, _ in estimates] * len(axes))

    for scan in scans:
        poses = [read_vector(os.path.join(session.pineapple_dir, scan, file)) for _, file in estimates]
        sheet.append([movement_name(scan)] + [value for values in zip(*poses) for value in values])

    autofit_xlsx(sheet)
    workbook.save(xlsx_path)


# ----------------------------------------------------------------------------
# Step 5: fNav scans, reconstructed with motion correction
# ----------------------------------------------------------------------------

def read_motion_matrices(pattern, group):
    """Read the matrices of a motion parameter file (.mat, HDF5)."""
    with h5py.File(glob(pattern)[0], 'r') as f:
        return np.array(f[group]['mats'])


def register_cropped_series(folder, source_dir, source_motion, navs_name, lta_name, box, function, output_name):
    """Crop all FatNavs of a scan and register them again.

    source_dir, source_motion: FatNavs and motion file of the previous registration.
    navs_name, lta_name: folders for the cropped FatNavs and the .lta files.
    function: MATLAB function that writes output_name, the new motion file.
    The matrices of output_name are then multiplied by those of source_motion.
    """
    navs_dir = os.path.join(folder, navs_name)
    lta_dir = os.path.join(folder, lta_name)
    make_dir(navs_dir)
    make_dir(lta_dir)

    # One .lta file per FatNav
    if len(glob(os.path.join(lta_dir, "mtx_*lta"))) < 143:
        template = os.path.join(lta_dir, "freesurfer_reg.lta")
        if not os.path.isfile(template):
            reference = os.path.join(source_dir, "eachFatNav_056.nii")
            subprocess.run(FREESURFER_SETUP + robust_register_command(reference, reference, template),
                           shell=True, check=True, executable="/bin/bash")

        matrices = read_motion_matrices(source_motion, 'MPos_cent')
        template_lines = read_lines(template)
        for i, matrix in enumerate(matrices, start=1):
            lta_lines = template_lines.copy()
            lta_lines[8:12] = [matrix_to_text(matrix.T, "  ")]
            with open(os.path.join(lta_dir, f"mtx_{i:03d}.lta"), 'w') as f:
                f.writelines(lta_lines)

    # Apply the previous registration, then crop
    if len(glob(os.path.join(navs_dir, "eachFatNav_*"))) < 143:
        transform_cmd = FREESURFER_SETUP
        crop_cmd = ""
        for i in range(1, len(read_motion_matrices(source_motion, 'MPos_cent')) + 1):
            image = os.path.join(navs_dir, f"eachFatNav_{i:03d}.nii")
            transform_cmd += apply_lta_command(os.path.join(lta_dir, f"mtx_{i:03d}.lta"),
                                               os.path.join(source_dir, f"eachFatNav_{i:03d}.nii"), image) + "& "
            crop_cmd += crop_command(image, box) + " & "
        subprocess.run(transform_cmd + " wait", shell=True, check=True, executable="/bin/bash")
        subprocess.run(crop_cmd + " wait", shell=True, check=True, executable="/bin/bash")

    # Register, then combine with the previous registration
    output_motion = os.path.join(folder, output_name)
    if not os.path.isfile(output_motion):
        subprocess.run(redo_registration_command(function, navs_dir, folder),
                       shell=True, check=True, executable="/bin/bash")

        first_run = {group: read_motion_matrices(source_motion, group) for group in ('MPos', 'MPos_cent')}
        with h5py.File(output_motion, 'r+') as f:
            for group, first in first_run.items():
                second = np.array(f[group]['mats'])
                f[group]['mats'][...] = np.array([(second[i].T @ first[i].T).T for i in range(first.shape[0])])


def prepare_fnav_folder(session, folder):
    """Add to a scratch folder the tracker log, the reconstruction script and its settings."""
    if not os.path.isdir(os.path.join(folder, "Tcl_log")):
        # The log folder of these scans has the same name, without the final "_2nd"
        os.symlink(glob(os.path.join(session.raw_dir, "*2nd"))[0][:-4], os.path.join(folder, "Tcl_log"))
    copy_if_absent(os.path.join(CONFIG.scratch_dir, "Recon_MoCo.py"), os.path.join(folder, "Recon_MoCo.py"))
    if not os.path.isdir(os.path.join(folder, "config")):
        os.symlink(os.path.join(CONFIG.scratch_dir, "config"), os.path.join(folder, "config"))


def reconstruct_fnav_scan(folder):
    """Reconstruct the six images (Reco*.nii) of an fNav scan, then N4 correction and skull stripping."""
    raw_file = glob(os.path.join(folder, "*dat"))[0]
    images = os.path.join(folder, "Reco*nii")

    ismrmrd_cmd = ""
    for output_name, measurement in (("Im_noise.h5", 1), ("Im_data.h5", 2)):
        if not os.path.isfile(os.path.join(folder, output_name)) and len(glob(images)) < 6:
            ismrmrd_cmd += ismrmrd_command(folder, raw_file, output_name, measurement, ";")

    with open(os.path.join(folder, "recon_log.txt"), 'a') as log_file:
        if ismrmrd_cmd:
            subprocess.run(ismrmrd_cmd, shell=True, check=True, stdout=log_file, stderr=log_file,
                           executable="/bin/bash")
        if len(glob(images)) < 6:
            logging.info(f"reconstruction running on: {folder}")
            subprocess.run(f"cd {folder} ; {CONFIG.python_reconstruction} Recon_MoCo.py ",
                           shell=True, stdout=log_file, stderr=log_file, executable="/bin/bash")

    if len(glob(images)) == 6:
        remove_if_present(os.path.join(folder, "Im_noise.h5"))
        remove_if_present(os.path.join(folder, "Im_data.h5"))

    n4_cmd = ""
    for image in glob(images):
        output = os.path.join(folder, "N4_" + os.path.basename(image))
        if not os.path.isfile(output):
            n4_cmd += f"N4BiasFieldCorrection -d 3 -i {image} -b [2x2x2,3] -o {output} & "
    if n4_cmd:
        run_command(n4_cmd + " wait")

    bet_cmd = ""
    for image in glob(os.path.join(folder, "N4*nii")):
        brain = os.path.join(folder, "brain_" + image.partition("N4_Reco_")[-1])
        if not os.path.isfile(brain):
            bet_cmd += skull_strip_command(image, brain)
    if bet_cmd:
        run_command(bet_cmd + " wait", os.path.join(folder, "bet_log.txt"), check=True)


def copy_fnav_images(session, folder):
    """Copy the images of a scratch folder to the scan folder of the same name."""
    for name in os.listdir(session.coilcorr_dir):
        scan_dir = os.path.join(session.coilcorr_dir, name)
        if os.path.isdir(scan_dir) and os.path.basename(folder) in name:
            for image in glob(os.path.join(folder, "*nii*")):
                copy_if_absent(image, os.path.join(scan_dir, os.path.basename(image)))


def process_fnav_scan(session, folder):
    """Register the cropped FatNavs of an fNav scan and reconstruct its images."""
    logging.info(f"working on {session.name}-{os.path.basename(folder)}")
    prepare_fnav_folder(session, folder)

    navs_dir = glob(os.path.join(folder, "fatnavs_MID*"))[0]
    register_cropped_series(folder, navs_dir, os.path.join(folder, "motion_parameters_spm_MID*mat"),
                            "fatnavs_wo_neck", "tmp_fatnavs_reg", BOX_WITHOUT_NECK,
                            "redo_spm_reg_wn", "motion_parameters_spm_woneck.mat")
    register_cropped_series(folder, os.path.join(folder, "fatnavs_wo_neck"),
                            os.path.join(folder, "motion_parameters_spm_woneck.mat"),
                            "fatnavs_wo_neckoccip", "tmp_fatnavs_reg_wno", BOX_WITHOUT_OCCIPUT,
                            "redo_spm_reg_wno", "motion_parameters_spm_woneckoccip.mat")

    reconstruct_fnav_scan(folder)
    copy_fnav_images(session, folder)


def register_fnav_images(session):
    """Register the images of the fNav scans to the reference and apply the reference brain mask.

    Writes <image>_brain_N4.nii (images with N4 correction) and <image>_brain_woN4.nii (without).
    """
    reference = glob(os.path.join(session.coilcorr_dir, "*ref", "brain_Tcl.nii"))[0]
    reference_mask = reference.partition('.')[0] + "_mask.nii.gz"
    command = ""

    for name in os.listdir(session.coilcorr_dir):
        if "fNav" not in name:
            continue
        logging.info(f"working on {name}")
        scan_dir = os.path.join(session.coilcorr_dir, name)

        for brain in glob(os.path.join(scan_dir, "brain*nii")):
            image_name = os.path.basename(brain).partition("brain_")[-1]
            output = os.path.join(scan_dir, image_name.partition(".")[0])
            lta = output + "_reg.lta"

            for label, prefix in (("N4", "N4_Reco_"), ("woN4", "Reco_")):
                if os.path.isfile(f"{output}_brain_{label}.nii"):
                    continue
                if not os.path.isfile(lta):
                    command += robust_register_command(brain, reference, lta) + "&& "
                registered = f"{output}_reg2ref_{label}.nii"
                command += apply_lta_command(lta, os.path.join(scan_dir, prefix + image_name), registered) + "&& "
                command += (f"fslmaths {registered} -mul {reference_mask}  {output}_brain_{label}.nii.gz && "
                            f"gzip -fd {output}_brain_{label}.nii.gz & ")

    if command:
        run_command(FREESURFER_SETUP + command + " wait",
                    os.path.join(session.coilcorr_dir, "processing_log.txt"), check=True)


def link_images_to_compare(session):
    """Create in nifti_to_compare/ the links to the images <image>_brain_woN4.nii."""
    compare_dir = os.path.join(session.coilcorr_dir, "nifti_to_compare")
    make_dir(compare_dir)
    if len(glob(os.path.join(compare_dir, "*.nii"))) == 18:
        return
    for image in glob(os.path.join(session.coilcorr_dir, "*mprage*/*_brain_woN4.nii")):
        scan = os.path.dirname(image).partition("fNav_")[-1]
        link = os.path.join(compare_dir, scan + "_" + os.path.basename(image))
        if not os.path.isfile(link):
            os.symlink(image, link)


def compute_metrics(session):
    """Run metric_assess_withSynch.py (writes metrics_withSynch_<session>_woN4.xlsx)."""
    if os.path.isfile(os.path.join(session.coilcorr_dir, f"metrics_withSynch_{session.name}_woN4.xlsx")):
        return
    logging.info(f"Running metrics computation on {session.name}")
    run_command(f"{CONFIG.python_metrics} {os.path.join(CONFIG.scripts_dir, 'metric_assess_withSynch.py')} "
                f"-i {session.name} &  wait ",
                os.path.join(session.coilcorr_dir, "metrics_computation_log.txt"), check=True)


def process_fnav_scans(session):
    """Process the three fNav scans of a session; nothing is done if there are not three."""
    if len(glob(os.path.join(session.coilcorr_dir, "*fNav*"))) != 3:
        logging.info(f"No 4 mvts exp. data for {session.name}")
        return
    for folder in glob(os.path.join(session.scratch_dir, "fNav*")):
        process_fnav_scan(session, folder)
    register_fnav_images(session)
    link_images_to_compare(session)
    compute_metrics(session)


# ----------------------------------------------------------------------------
# All sessions
# ----------------------------------------------------------------------------

def process_session(session):
    """Run all steps on one session."""
    sort_by_coil_correction(session)
    group_pineapple_scans(session)

    raw_files = glob(os.path.join(session.raw_dir, "*fatnav*"))
    prepare_scratch_folders(session, raw_files)
    reconstruct_navs(session)
    reconstruct_mprage(session)
    free_scratch_space(session)
    copy_reconstructed_mprage(session)
    create_nav_folders(session)

    reference_dir = glob(session.pineapple_dir + "/*ref")[0]
    scans = [name for name in os.listdir(session.pineapple_dir) if "mprage" in name]
    for scan in scans:
        link_raw_file(session, scan, raw_files)
        copy_navs(session, scan)
        write_kspace_center_time(session, scan)
        write_tracker_pose(session, scan)
        write_tracker_precision(session, scan)
    write_precision_table(session, scans)

    register_mprage(session, scans, reference_dir)
    register_all_navs(session)
    write_estimates(session, scans)

    write_comparison_table(session, scans, session.name + ".xlsx",
                           [("freesurfer", "freesurfer_rotTrans.txt"),
                            ("tcl", "tcl_rotTrans.txt"),
                            ("nav", NAV_POSE_FILE + "_wn.txt")])
    write_comparison_table(session, scans, session.name + "_navcomp.xlsx",
                           [("freesurfer", "freesurfer_rotTrans.txt"),
                            ("nav", NAV_POSE_FILE + ".txt"),
                            ("nav_wn", NAV_POSE_FILE + "_wn.txt"),
                            ("nav_wno", NAV_POSE_FILE + "_wno.txt")])

    process_fnav_scans(session)


def combine_workbooks(files, prefix, suffix, output_name):
    """Copy the first sheet of each workbook to one workbook, one sheet per file.

    The sheet name is the file name without extension, prefix and suffix.
    """
    combined = openpyxl.Workbook()
    combined.remove(combined.active)
    for file in files:
        sheet_name = os.path.basename(file).partition('.')[0].removeprefix(prefix).removesuffix(suffix)
        sheet = combined.create_sheet(title=sheet_name)
        for row in openpyxl.load_workbook(file).worksheets[0].iter_rows(values_only=True):
            sheet.append(row)
        autofit_xlsx(sheet)
    combined.save(os.path.join(CONFIG.data_dir, output_name))
    combined.close()


def combine_all_sessions():
    """Write in data_dir the four workbooks that group the tables of all sessions."""
    coilcorr_dirs = os.path.join(CONFIG.data_dir, "*", "scans", "withcoilcorr")
    pineapple_dirs = os.path.join(coilcorr_dirs, "pineapple_data")

    combine_workbooks(glob(os.path.join(coilcorr_dirs, "metrics_withSynch_*_woN4.xlsx")),
                      "metrics_withSynch_", "_woN4", "metrics_TclasRef_woN4.xlsx")

    tables = [file for file in glob(os.path.join(pineapple_dirs, CONFIG.session_table_pattern))
              if "fs_rotTrans_voxsize" not in file]
    combine_workbooks([file for file in tables if "_navcomp" in file], "", "", "pineapple_data_navcomp.xlsx")
    combine_workbooks([file for file in tables if "_navcomp" not in file], "", "", "pineapple_data.xlsx")

    logging.info("All done !")

    combine_workbooks(glob(os.path.join(pineapple_dirs, "Tcl_precision_*.xlsx")),
                      "Tcl_precision_", "", "Tcl_precision.xlsx")


def main():
    """Process each session of data_dir, then group the tables."""
    for name in os.listdir(CONFIG.data_dir):
        if not os.path.isdir(os.path.join(CONFIG.data_dir, name)) \
                or name in OTHER_FOLDERS or name in CONFIG.excluded_sessions:
            continue
        logging.info(f"working on {name}")
        process_session(Session(name))

    combine_all_sessions()


if __name__ == "__main__":
    main()
