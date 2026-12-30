# Head motion estimates: markerless optical tracker and fat navigators

Processing scripts of the article published in *NMR in Biomedicine* (2026),
DOI: [10.1002/nbm.70368](https://doi.org/10.1002/nbm.70368).

For each head position, the scripts compute rotations and translations relative
to a reference position from three sources:

- the markerless optical tracker (`tcl` in the file names);
- the fat navigators, or FatNavs (`nav`), registered with SPM;
- the registration of the MPRAGE images with FreeSurfer (`freesurfer`).

They also reconstruct the scans named `fNav` and compute image metrics on them.

The FatNavs are reconstructed and registered with the MATLAB toolbox
[retroMoCoBox](https://github.com/dgallichan/retroMoCoBox) of Daniel Gallichan,
with a few changes (see [FatNav reconstruction](#fatnav-reconstruction)).

`Recon_MoCo.py` and `Recon_MoCo_pineapple.py` are the reconstruction scripts used
for the article, kept here to reproduce its results. For new work, use the library
[mocokit](https://github.com/zzariry/pyMocoKit), an improved and wider version.

## Scripts, in order of use

| Order | Script | Role |
|---|---|---|
| 1 | `pineapple_process.py` | Processes all sessions, writes the tables of each session and the grouped tables |
| - | `Recon_MoCo_pineapple.py` | Called by script 1: reconstructs the MPRAGE images of the head positions |
| - | `Recon_MoCo.py` | Called by script 1: reconstructs the `fNav` scans with motion correction |
| - | `matlab/reconstruct_nav.m` | Called by script 1: reconstructs the FatNavs with retroMoCoBox |
| - | `matlab/register_navs.m` | Called by script 1: registers the FatNavs of a folder with SPM |
| - | `matlab/redo_spm_reg_wn.m`, `matlab/redo_spm_reg_wno.m` | Called by script 1: register the cropped FatNavs of a whole scan with SPM |
| - | `Extract_rigid_comp.py` | Called by script 1: rigid part of an ANTs transform |
| - | `metric_assess_withSynch.py` | Called by script 1: image metrics of one session |
| 2 | `groupe_fnav_est.py` | Standard deviation of the estimates of three consecutive FatNavs |
| 3 | `Dist_analysis.py` | Values of the deformation fields inside the brain mask |

Scripts 2 and 3 use the results of script 1 and do not depend on each other.
`config.py` reads the settings.

## FatNav reconstruction

The code that reconstructs the FatNavs is not copied here: it belongs to
retroMoCoBox (D. Gallichan, GNU GPL v3). To install the version used for the
article:

```bash
git clone https://github.com/dgallichan/retroMoCoBox.git
cd retroMoCoBox
git checkout bf4d31b11b28cd602c5fda35577c49496b2a5da8
git apply /path/to/these/scripts/matlab/retroMoCoBox_changes.patch
```

The patch contains our changes: an option to stop after the FatNavs, a shift and
an in-plane rotation of the FatNav images, and the phase oversampling. The
toolbox also needs:

- the Michigan Image Reconstruction Toolbox (MIRT), in the folder `irt` of retroMoCoBox;
- the version of `mapVBVD` that reads FatNavs, in the folder `mapVBVD_20160905`
  of retroMoCoBox. It is not public: ask the author of retroMoCoBox.

Please cite: D. Gallichan, J. P. Marques, R. Gruetter, "Retrospective correction of
involuntary microscopic head movement using highly accelerated fat image navigators
(3D FatNavs) at 7T", Magnetic Resonance in Medicine 75 (2016): 1030-1039.

## Settings

Copy `config.example.json` to `config.json` and fill it in. Another file can be
given with the environment variable `PROCESSING_CONFIG`.

| Key | Content |
|---|---|
| `data_dir` | Folder with one folder per session; the results are written there |
| `rawdata_dir` | Folder with one folder of raw files per session, with the same names |
| `scratch_dir` | Working folder for the reconstructions |
| `scripts_dir` | Folder of these scripts |
| `retromocobox_dir` | Folder of retroMoCoBox, with the patch |
| `matlab`, `siemens_to_ismrmrd` | Paths of these programs |
| `freesurfer_home` | FreeSurfer folder |
| `python_reconstruction`, `python_metrics` | Python programs that run the reconstruction scripts and the metrics script |
| `excluded_sessions` | Session folders to skip |
| `fatnav_precision_sessions` | Sessions used by `groupe_fnav_est.py` |
| `fatnav_estimate` | FatNav estimate written in the tables: `single` or `average` (see [FatNav estimate](#fatnav-estimate)) |
| `session_table_pattern` | Pattern of the names of the session tables (`<session>.xlsx`), used to group them |

## Inputs

- `data_dir/<session>/scans/`: one folder per scan, named `NN_<name>`. The
  scans come in pairs; after sorting by number, the first of each pair goes to
  `wocoilcorr/` and the second to `withcoilcorr/`.
- Scans named `NN_mprage_fatnav_<position>`, with the positions `ref`, `2right`,
  `2up`, `2left`, `4right`, `4up` and `4left`. They are moved to
  `withcoilcorr/pineapple_data/`.
- Scans named `NN_mprage_fNav_<name>`, one of them being `ref`. This part runs
  only if the session has three of them.
- `rawdata_dir/<session>/`: Siemens raw files (`.dat`) whose names contain the
  scan name, and two folders of tracker logs, `<log>` and `<log>_2nd`. The
  `fatnav` scans use `<log>_2nd` and the `fNav` scans use `<log>`. A log folder
  contains the files `*_POA.tsp` (poses), `*_ALN.tsa` (alignment matrix) and
  `*_TIM.tst` (times).
- `scratch_dir`: the scripts `Recon_MoCo_pineapple.py` and `Recon_MoCo.py`, and the
  folder `config/` with `IsmrmrdParameterMap_Siemens.xsl` and
  `IsmrmrdParameterMap_Siemens.xml`.

Before the first run, copy `Recon_MoCo_pineapple.py` and `Recon_MoCo.py` to
`scratch_dir`, and add the folder `matlab/` to the MATLAB path.

## Steps of `pineapple_process.py`

A step is done only if its output file is absent.

1. Sort the scan folders. Reconstruct the FatNavs (MATLAB) and the MPRAGE images.
2. Find the time of the k-space center line in the raw file. Average 10 tracker
   poses around this time, and express them relative to the reference position.
   Compute the standard deviation over 10, 20 and 150 poses.
3. Remove the skull (FSL `bet`) and register the MPRAGE images to the reference
   (FreeSurfer). Compute the deformation fields (ANTs).
4. Register FatNavs 56, 57 (`_plus1`) and 55 (`_minus1`) to those of the
   reference position: full images in two iterations, images cropped at the neck
   (`_wn`), and images cropped at the neck and the occipital part (`_wno`).
   Average the estimates of the three FatNavs.
5. Write the tables of the session.
6. For the `fNav` scans: register the cropped FatNavs of the whole scan,
   reconstruct the images, apply the N4 correction, remove the skull, register the
   images to the reference and compute the metrics.
7. Group the tables of all sessions.

## FatNav estimate

- `single`: the FatNav closest to the k-space center (number 56). This is the
  estimate used in the article.
- `average`: the mean of the estimates of three consecutive FatNavs (55, 56 and 57).

Both are computed at each run; the setting `fatnav_estimate` only selects the one
written in the tables of the sessions. To change it, delete `<session>.xlsx` and
`<session>_navcomp.xlsx` first, because existing tables are not written again.

FatNav translations are given around the center of the volume.

## Tables

Rotations are in degrees. In the comparison tables, each axis
(`Rx`, `Ry`, `Rz`, `Tx`, `Ty`, `Tz`) has one column per estimate.

| File | Content |
|---|---|
| `<session>.xlsx` | Per head position: `freesurfer`, `tcl` and `nav` (FatNavs cropped at the neck) |
| `<session>_navcomp.xlsx` | Per head position: `freesurfer`, `nav` (full FatNavs), `nav_wn` and `nav_wno` |
| `Tcl_precision_<session>.xlsx` | Per head position and number of poses (`Var`): standard deviation of the tracker poses, with `ddof` 0 and 1 |
| `metrics_withSynch_<session>_woN4.xlsx` | Per image, relative to the image `ref_Tcl`: variance of the Laplacian, peak signal-to-noise ratio, normalized root mean square error, structural similarity, normalized mutual information |
| `pineapple_data.xlsx`, `pineapple_data_navcomp.xlsx`, `Tcl_precision.xlsx`, `metrics_TclasRef_woN4.xlsx` | The tables above for all sessions, one sheet per session |
| `fnav_precision.xlsx` | Per head position: standard deviation of the three FatNav estimates (cropped at the neck), with `ddof` 0 and 1; one sheet per session |
| `Distortion_analysis/<subject>/deformation_field_masked_<subject>.csv` | Per head position, inside the brain mask: mean, standard deviation, maximum and minimum of the norm of the field; number of voxels above 0.4 and 0.5 mm; number of voxels; mean and standard deviation of the Jacobian determinant; number of voxels below 0.95 and above 1.05 |
| `Distortion_analysis/deformation_fields_masked.xlsx` | The `.csv` tables, one sheet per subject |

The first four files are written in `withcoilcorr/pineapple_data/`, except the
metrics table, written in `withcoilcorr/`. The others are written in `data_dir`.

## Software

- Python 3.9 or later, with the packages of `requirements.txt`
- For the two reconstruction scripts, a separate environment with an NVIDIA GPU:
  `cupy`, `h5py`, `ismrmrd`, `ismrmrd-python-tools`, `matplotlib`, `nibabel`, `numba`, `numpy`,
  `pygrappa`, `scipy`, `sigpy`, `torch`, `torchkbnufft`, `tqdm`
- MATLAB, with SPM12, retroMoCoBox and the folder `matlab/` on its path
- FreeSurfer (`mri_robust_register`, `mri_convert`); the original paths pointed to version 6.0.0
- FSL (`bet`, `fslroi`, `fslmaths`)
- ANTs (`antsRegistrationSyN.sh`, `ConvertTransformFile`, `antsApplyTransforms`, `N4BiasFieldCorrection`)
- `siemens_to_ismrmrd`
- `bash`, `gzip`, `nice`

The FSL and ANTs programs are called by name and must be on the `PATH`.

## Run

```bash
python pineapple_process.py
python groupe_fnav_est.py
python Dist_analysis.py
```

## License

The Python scripts are distributed under the MIT License (`LICENSE`). The gridding
functions of the two reconstruction scripts are adapted from SigPy (BSD 3-Clause,
`THIRD_PARTY_LICENSES.txt`). The files of `matlab/` are adapted from or made for
retroMoCoBox and are distributed under the GNU GPL v3 (`matlab/LICENSE`).

## Contact

For questions, contact the corresponding author of the article or:

