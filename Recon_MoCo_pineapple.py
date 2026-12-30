"""Reconstruction and motion correction of the MPRAGE images of the head positions.

Started by pineapple_process.py in the folder of the scan. The settings are in main(), at the end.
This is the version used for the article, kept for the reproduction of its results.
An improved and wider version is the library mocokit: https://github.com/zzariry/pyMocoKit

The gridding and interpolation functions are adapted from SigPy (BSD 3-Clause, see THIRD_PARTY_LICENSES.txt).
"""

import argparse
import os
os.system('export CUDA_VISIBLE_DEVICES=0')
os.environ['PYDEVD_WARN_SLOW_RESOLVE_TIMEOUT'] = '60'
import gc 

import h5py
import ismrmrd
import ismrmrd.xsd

import math
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import interp1d, griddata, RBFInterpolator
from scipy import signal
import numpy as np
from numpy.fft import fftn, ifftn, fftshift, ifftshift

import csv
np.set_printoptions(precision=6, suppress=True)

from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

from time import time
from datetime import datetime

import numba as nb
import torch
torch.__version__
import torchkbnufft
from pygrappa import mdgrappa

# from tensorflow_mri import reconstruct_pf
# from sigpy.mri import get_cov, whiten
from ismrmrdtools.coils import calculate_prewhitening, apply_prewhitening
import sigpy as sg
import cupy as cp
from cupyx.scipy.fft import fftshift as cfftshift, ifftshift as cifftshift, fftn as cfftn, ifftn as cifftn

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import SubplotSpec

import nibabel as nib

import logging

logging.basicConfig(format="Working on: {} | %(asctime)s | %(module)s - %(funcName)s - (Process Details : (%(process)d, %(processName)s)\nLog Info : %(message)s\n".format(os.path.basename(os.getcwd())),
                    datefmt="%Y/%m/%d - %H:%M:%S",
                    level=logging.INFO)

#datefmt="%d-%B,%Y %I:%M:%S %p"
DESCRIPTION = """
  Version 19th October 2022 - by Z.Z :
  Script to correct motion correction\n\n .
  Used with gadgetron - Ismrmrd file needed in input
  Tcl_dir : need ALN matrix + Timefile + POA file.

  Example : python Moco_Galichan_like.py -i Im_data.h5 -d Tcl_dir -o Im_MoCo.h5
  """


global moco_sys 
moco_sys = {}

def buildArgsParser():

    pars = argparse.ArgumentParser(description=DESCRIPTION,
                                  formatter_class=argparse.RawTextHelpFormatter)

    pars.add_argument('-i', action='store', metavar='Input file', dest='inputData', type=str,
                    help='Path of the input diffusion volume.')

    pars.add_argument('-o', action='store', metavar='Output file', dest='outputData', type=str,
                    help='Path for output')
    
    pars.add_argument('-tcl', action='store', metavar='Output file', dest='Moco', type=str,
                    help='Moco using TCL (1/0) - must specify TCL dir')
    
    pars.add_argument('-td', action='store', metavar='Tcl dir name', dest='Tcl_dir', type=str,
                    help='Path to the TCL dir for motions')
    
    # pars.add_argument('-orig', action='store', metavar='Output file', dest='noMoco', type=str,
    #                 help='output original image (1/0)')
    
    pars.add_argument('-nav', action='store', metavar='Output file', dest='NavMoco', type=str,
                    help='Moco using nav (1/0) - must specify .mat matrix file path')
    
    pars.add_argument('-nd', action='store', metavar='Tcl dir name', dest='Nav_dir', type=str,
                    help='Path to the nav (.mat) path for motions')
    return pars

def file_info(filename):
    data = h5py.File(filename, 'r')
    m_keys = list(data.keys())
    data.close()
    return m_keys

def fill_acq_parameters_(m_line, m_scan_counter):
    coils, nkx = m_line.data.shape
    acq = ismrmrd.Acquisition()
    acq.resize(nkx, coils)
    acq.version = m_line.version
    acq.available_channels = coils
    # print(nkx)
    acq.center_sample = m_line.center_sample #int(nkx//2)
    acq.position = m_line.position
    acq.read_dir = m_line.read_dir
    acq.phase_dir = m_line.phase_dir
    acq.slice_dir = m_line.slice_dir
    acq.patient_table_position = m_line.patient_table_position
    acq.flags = m_line.flags  # copy the flag
    acq.measurement_uid = m_line.measurement_uid
    acq.scan_counter = m_scan_counter
    acq.acquisition_time_stamp = m_line.acquisition_time_stamp
    acq.physiology_time_stamp = m_line.physiology_time_stamp
    acq.channel_mask = m_line.channel_mask
    acq.encoding_space_ref = m_line.encoding_space_ref
    acq.sample_time_us = m_line.sample_time_us
    acq.idx.kspace_encode_step_1 = m_line.idx.kspace_encode_step_1
    acq.idx.kspace_encode_step_2 = m_line.idx.kspace_encode_step_2
    acq.idx.average = m_line.idx.average
    acq.idx.slice = m_line.idx.slice
    acq.idx.contrast = m_line.idx.contrast
    acq.idx.phase = m_line.idx.phase
    acq.idx.repetition = m_line.idx.repetition
    acq.idx.set = m_line.idx.set
    acq.idx.segment = m_line.idx.segment
    acq.idx.user = m_line.idx.user
    acq.user_int = m_line.user_int
    acq.user_float = m_line.user_float
    return acq

def fill_acq_parameters(m_line, m_scan_counter, nx, coils, nx_cent):

    if not (nx and coils):
        coils, nx = m_line.data.shape
    acq = ismrmrd.Acquisition()
    acq.resize(nx, coils)
    acq.version = m_line.version
    acq.available_channels = coils
    # print(nkx)
    if not nx_cent:
        acq.center_sample = m_line.center_sample
    else:
        acq.center_sample = nx_cent
    acq.position = m_line.position
    acq.read_dir = m_line.read_dir
    acq.phase_dir = m_line.phase_dir
    acq.slice_dir = m_line.slice_dir
    acq.patient_table_position = m_line.patient_table_position
    acq.flags = m_line.flags  # copy the flag
    acq.measurement_uid = m_line.measurement_uid
    acq.scan_counter = m_scan_counter
    acq.acquisition_time_stamp = m_line.acquisition_time_stamp
    acq.physiology_time_stamp = m_line.physiology_time_stamp
    acq.channel_mask = m_line.channel_mask
    acq.encoding_space_ref = m_line.encoding_space_ref
    acq.sample_time_us = m_line.sample_time_us
    acq.idx.kspace_encode_step_1 = m_line.idx.kspace_encode_step_1
    acq.idx.kspace_encode_step_2 = m_line.idx.kspace_encode_step_2
    acq.idx.average = m_line.idx.average
    acq.idx.slice = m_line.idx.slice
    acq.idx.contrast = m_line.idx.contrast
    acq.idx.phase = m_line.idx.phase
    acq.idx.repetition = m_line.idx.repetition
    acq.idx.set = m_line.idx.set
    acq.idx.segment = m_line.idx.segment
    acq.idx.user = m_line.idx.user
    acq.user_int = m_line.user_int
    acq.user_float = m_line.user_float
    return acq

def file_reader(filename, path):
    with open(os.path.join(path, filename)) as file:
        m_reader = file.read().splitlines()
        file.close()
    return m_reader

def time_str2int(mstr) :
    assert (mstr != '')
    return np.asarray([mstr[0:2], mstr[3:5], mstr[6:8], mstr[9:12]], dtype=np.uint32)

def Read_Tcllog(Tcl_dir):

    for filename in os.listdir(Tcl_dir):

        # reading Transf matrix
        if filename.endswith('_POA.tsp'):
            m_reader    = file_reader(filename, Tcl_dir)[11:]
            tmp         = np.asarray([raw.split() for raw in m_reader], dtype=np.float32)
            A_vector    = tmp[..., 1:-1].reshape((-1, 4, 4)).transpose((1,2,0))
            idx_Avector = tmp[..., 0].astype(np.uint32)

            logging.info("\n\nMatrix transf. file loaded \n")

        # Reading ALN Matrix
        elif filename.endswith('_ALN.tsa'):
            m_reader    = file_reader(filename, Tcl_dir)[16:]
            Align_mat   = np.asarray([raw.split() 
                                      for raw in (m_reader[:4] if len(m_reader)>4 else m_reader)], 
                                      dtype=np.float32)
            logging.info("Align matrix file loaded ! ")

        # Read time file
        elif filename.endswith('_TIM.tst'):
            
            m_reader                = file_reader(filename, Tcl_dir)[11:]
            idx_Tcltime, Tcl_time   = zip(
                *map(lambda x: 
                        [x[0].astype(np.uint32), datetime(1, 1, 1, *time_str2int(x[2])).time()], 
                        np.asarray([raw.split() for raw in m_reader], )))

            Tcl_time    = np.asarray(Tcl_time)
            idx_Tcltime = np.asarray(idx_Tcltime)
            
            logging.info('Tcl Time file loaded, shape: %d \n', int(len(Tcl_time)))

        elif filename.endswith('tcl-mri_time_ms.txt'):
            with open(os.path.join(Tcl_dir,'tcl-mri_time_ms.txt' )) as timediff_file:
                time_diff = float(timediff_file.readline()[:-1])

    assert not (A_vector is None and Align_mat is None and Tcl_time is None), \
        ("No matrix transf. file found ! ")

    return A_vector, idx_Avector, Align_mat, Tcl_time, idx_Tcltime, time_diff

@nb.njit
def duration(timestamp):
  ms    = timestamp
  s, ms = divmod(ms, 1000)
  m, s  = divmod(s, 60)
  h, m  = divmod(m, 60)
  return np.asarray([h, m, s, ms], dtype=np.int32)

def to_msec(time_obj, toint_=True):
  if toint_:
      return [((tmp.hour*6e1 + tmp.minute)*6e1 + tmp.second)*1e3 \
        + tmp.microsecond for tmp in time_obj] #*1e-3 for ms
  else:
      return np.int_([((time_obj.hour*6e1 + time_obj.minute)*6e1 \
        + time_obj.second)*1e3 + time_obj.microsecond]) #*1e-3 for ms

def moveFrame(inMats, applyMat, indexs):
    # nT = len(indexs)
    outMats = np.empty((4, 4, 0))
    idx = 0
    for iT in indexs:
        outMats = np.insert(
            outMats, idx, (applyMat @ inMats[:, :, iT] @ np.linalg.inv(applyMat)), axis=2)
        idx += 1
    return outMats

def interpol_(list1, list2):  # Tcl, MPR en ms
    idx1 = 0
    idx2 = 0
    indexs = []
    diff_idx = []
    assert list2[-1] <= list1[-1], ("Error: intersection not possible !")

    while idx2 < len(list2):
        if abs(list2[idx2]-list1[idx1]) <= abs(list2[idx2]-list1[idx1+1]):
            indexs.append(idx1)
            diff_idx.append(abs(list2[idx2]-list1[idx1]))
            idx2 += 1
        else:
            idx1 += 1

    assert len(indexs) == len(list2), ("Error: nb of index not consistent !")

    if len(indexs) > 1:
        print("Interp end ! len idx: ", len(
            indexs), "list: ", len(list2), "\n")
        return indexs, diff_idx
    else:
        logging.info("Interp done !")
        return indexs[0]

def optimise_interp(index, idx_diff):
    index_op = index[:]
    idx = 0
    tmp = []

    assert len(index_op) == len(
        idx_diff), ('Error: Different list shape found, no optimization possible !')
    while idx < len(index_op):
        if index_op[idx] is not None:
            tmp = [id for id, el in enumerate(index_op) if el == index_op[idx]]
            if len(tmp) > 1:
                idx_dt = [idx_diff[i] for i in tmp]
                min_ = [id for id, el in enumerate(idx_dt) if el == min(idx_dt)]

                for i in range(len(tmp)):
                    tmp1 = [tmp[i] for i in min_]
                    if tmp[i] not in tmp1:
                        index_op[tmp[i]] = None
        idx += 1
    
    return index_op

def recentre_affmats(fitMat, kspaceCentre):
    nV = fitMat.shape[2]
    mat_center = fitMat[:, :, kspaceCentre].copy()
    for iV in range(nV):
        fitMat[:, :, iV] = fitMat[:, :, iV] @ np.linalg.inv(mat_center)
    return fitMat

def mgrid_motion(Lin, Par, rotTrans, ix, iy, Ry: int, Rz: int):
    """
    Griding data from rotTrans=f(Lin,Par) to a new matrix (ix,iy)\n
    A linear interpolation is made, other kernels will be implemented !\n
    The shape of Par, Lin and rotTrans should be the same.\n
    Ry : int = accel factor in phase direction (y)\n
    Rz : int = accel factor in slice direction (z)\n\n
    --> (other accel factor will be implemented if needed).\n
    """
    from scipy.special import logsumexp

    my_grid = np.zeros((ix.shape[0], iy.shape[1]))
    idx = 0
    Par = np.int_(Par)
    Lin = np.int_(Lin)
    tmp1 = 0

    while idx < len(Par):
        my_grid[Lin[idx], Par[idx]] = rotTrans[idx]
        # Interp. for iPAT in phase direction
        # Regularization added taking in account the prior before Lin[idx]-Ry or Par[idx]-Rz
        if Ry > 1:
            if Lin[idx] - Ry >= 0:
                tmp = (my_grid[Lin[idx], Par[idx]] -
                        my_grid[Lin[idx]-Ry, Par[idx]])/Ry
                if idx == 0 and tmp1 == 0:
                    tmp1 = tmp  # to be safe from errors

                for i in range(1, Ry):
                    if int(my_grid[Lin[idx] - Ry+i, Par[idx]]) == 0:
                        
                        my_grid[Lin[idx]-Ry+i, Par[idx]] = my_grid[Lin[idx]-Ry+i-1, Par[idx]] \
                            + abs(logsumexp(tmp/tmp1))*tmp1 + \
                            (1-abs(logsumexp(tmp/tmp1)))*tmp

                tmp1 = tmp
            else:
                tmp = my_grid[Lin[idx], Par[idx]]/Ry
                tmp1 = tmp
                first = 0

                for i in range(1, Ry):
                    if idx-Ry+i >= 0:
                        if int(my_grid[Lin[idx]-Ry+i, Par[idx]]) == 0:
                            my_grid[Lin[idx]-Ry+i, Par[idx]] = first + tmp
                            first = my_grid[Lin[idx]-Ry+i, Par[idx]]

        # Interp. for iPAT in slice direction
        if Rz > 1:
            if idx - Rz >= 0:
                tmp = (my_grid[Lin[idx], Par[idx]] -
                        my_grid[Lin[idx], Par[idx]-Rz])/Rz
                if idx == 0 and tmp1 == 0:
                    tmp1 = tmp  # to be safe from errors
                for i in range(1, Rz):
                    if int(my_grid[Lin[idx], Par[idx]-Rz+i]) == 0:
                        my_grid[Lin[idx], Par[idx]-Rz+i] = my_grid[Lin[idx], Par[idx]-Rz+i-1] \
                            + abs(logsumexp(tmp/tmp1))*tmp1 + \
                            (1-abs(logsumexp(tmp/tmp1)))*tmp

                tmp1 = tmp
            else:
                tmp = my_grid[Lin[idx], Par[idx]]/Rz
                tmp1 = tmp
                first = 0

                for i in range(1, Rz):
                    if int(idx-Rz+i) >= 0:
                        if int(my_grid[Lin[idx], Par[idx]-Rz+i]) == 0:
                            my_grid[Lin[idx], Par[idx]-Rz+i] = first + tmp
                            first = my_grid[Lin[idx], Par[idx]-Rz+i]
        idx += 1

    # Handling last elements interp in the case of no iPAT

    if int(Lin[idx-1]) != ix.shape[0]-1:
        missing = ix.shape[0] - int(Lin[idx-1])

        for i in range(1, missing):

            for idx1 in range(my_grid.shape[1]):

                tmp = (my_grid[Lin[idx-1]+i-1, Par[idx1-1]] -
                        my_grid[Lin[idx-1]+i-2, Par[idx1-1]])/(missing-1)
                
                tmp1 = (my_grid[Lin[idx-1]+i-2, Par[idx1-1]] -
                        my_grid[Lin[idx-1]+i-3, Par[idx1-1]])/(missing-1)

                if my_grid[Lin[idx-1]+i, Par[idx1-1]] == 0:
                    my_grid[Lin[idx-1]+i, Par[idx1-1]] = my_grid[Lin[idx-1]+i-1, Par[idx1-1]] \
                        + abs(logsumexp(tmp/tmp1))*tmp1 + \
                        (1-abs(logsumexp(tmp/tmp1)))*tmp

    if int(Par[idx-1]) != iy.shape[1]-1:
        missing = iy.shape[1] - int(Par[idx-1])

        for i in range(1, missing):

            for idx1 in range(my_grid.shape[0]):
                tmp = (my_grid[Lin[idx1-1], Par[idx-1]+i-1] -
                        my_grid[Lin[idx1-1], Par[idx-1]+i-2])/(missing-1)
                
                tmp1 = (my_grid[Lin[idx1-1], Par[idx-1]+i-2] -
                        my_grid[Lin[idx1-1], Par[idx-1]+i-3])/(missing-1)
                
                if my_grid[Lin[idx1-1], Par[idx-1]+i] == 0:
                    my_grid[Lin[idx1-1], Par[idx-1]+i] = my_grid[Lin[idx1-1], Par[idx-1]+i-1] \
                        + abs(logsumexp(tmp/tmp1))*tmp1 + \
                        (1-abs(logsumexp(tmp/tmp1)))*tmp

    return my_grid

def reader_mat(Nav_file, ref_line):
    mreader=None
    try:
        for filename in os.listdir(os.getcwd()):
            # reading Transf matrix
            if Nav_file in filename and filename.endswith('.mat'):
                with h5py.File(filename, 'r') as file:
                    if ref_line == 'center' :
                        mreader = np.array(file['MPos_cent']['mats'])
                    elif ref_line == 'start' :
                        mreader = np.array(file['MPos']['mats'])
                    #print(mreader.shape)

        return mreader #fitpars #fitpars_cent
    except:
        logging.error("No matlab file found")

def init_worker(mdata, _mri_op, _mri_op_):
    # Using a dictionary is not strictly necessary. You can also
    # use global variables.
    global shared_data, mri_op, mri_op_

    shared_data = mdata
    mri_op = _mri_op
    mri_op_ = _mri_op_

def process_nav(vox_fitMat, 
                eHrps,
                Arps,
                alignDim,
                m_header, 
                var, 
                rotMatDisplacement_voxels, 
                hostVoxDim_mm, 
                thisRot,
                C_lines, 
                iMPR_kspaceCentre,
                outputDir):
    
    global moco_sys
    this_fitMat_mm  = np.zeros(vox_fitMat.shape)

    for i in range(vox_fitMat.shape[2]):
        vox_fitMat[:3, 3, i]    = np.divide(vox_fitMat[:3, 3, i], hostVoxDim_mm)
        thisRotMat              = vox_fitMat[:3, :3, i]
        thisRotMatDisplacement  = rotMatDisplacement_voxels - (thisRotMat @ rotMatDisplacement_voxels)
        this_fitMat_mm[:3, :3, i]   = thisRotMat
        this_fitMat_mm[:3, 3, i]    = thisRotMatDisplacement + vox_fitMat[:3, 3, i]
        this_fitMat_mm[:3, 3, i]    = np.multiply(this_fitMat_mm[:3, 3, i], hostVoxDim_mm) #put transl into mm

    theseDisplacements  = np.squeeze(this_fitMat_mm[:3, 3, :])

    newDisplacements            = thisRot @ theseDisplacements
    this_fitMat_mm[:3, 3, :]    = newDisplacements
    # this_fitMat_mm[3,3, :]      = 1
    logging.info("Nav motion array shape: {}".format(this_fitMat_mm.shape))

    rotTrans            = np.zeros((6, this_fitMat_mm.shape[2]))
    rotTrans[:3, :]     = (R.from_matrix(np.moveaxis(this_fitMat_mm, -1, 0)[:, :3, :3])).as_euler('xyz', degrees=False).T
    rotTrans[3:, :]     = np.squeeze(this_fitMat_mm[:3, 3, :])
    
    first_col           = rotTrans[:, 0][:, None]
    avg_adjacent_cols   = (rotTrans[:, :-1] + rotTrans[:, 1:])/2
    newRotTrans         = np.concatenate([first_col, avg_adjacent_cols], axis=1)

    this_fitMat_mm               = np.zeros(this_fitMat_mm.shape)
    this_fitMat_mm[3, 3, :]      = 1
    this_fitMat_mm[:3, 3, :]     = newRotTrans[3:, :]
    this_fitMat_mm[:3, :3, :]    = np.moveaxis(np.array(R.from_euler('xyz', newRotTrans[:3, ...].T, degrees=False).as_matrix()), 0, -1)

    if moco_sys[var]['plot_curve']:
        vlist_x = np.arange(this_fitMat_mm.shape[2],)*m_header.sequenceParameters.TR[0]*1e-3

        plot_curves(this_fitMat_mm, vlist_x, C_lines, outputDir, var)
        
    # Grid for missing lines due to iPAT
    if max(Arps) != 1:

        rotTrans        = np.zeros((6, this_fitMat_mm.shape[2]))
        rotTrans[:3, :] = (R.from_matrix(np.moveaxis(this_fitMat_mm, -1, 0)[:, :3, :3])).as_euler('xyz', degrees=False).T
        rotTrans[3:, :] = np.squeeze(this_fitMat_mm[:3, 3, :])
        dst_p           = np.arange(eHrps[alignDim])

        filled_matrix   = np.transpose([griddata(iSamp, rotTrans[iP, :] , dst_p, method='cubic', fill_value=0,) \
            for iP in range(6)], (1,0))

        if np.max(iSamp) < np.max(dst_p):
            for i in range(np.max(iSamp)+1, np.max(dst_p)+1):
                filled_matrix[i, ...] = filled_matrix[np.max(iSamp), ...]

        if np.min(iSamp) > np.min(dst_p):
            for i in range(np.min(dst_p), np.min(iSamp)+1):
                filled_matrix[i, ...] = filled_matrix[np.min(iSamp), ...]

        # startIndex      = iSamp[0]
        # if startIndex > 0:
        #     filled_matrix[:startIndex-1, :] = np.repeat(filled_matrix[startIndex, :], startIndex)\
        #         .reshape((startIndex, filled_matrix.shape[1]), order='F')

        # endIndex        = iSamp[-1]
        # if endIndex < eHrps[alignDim]-1:
        #     filled_matrix[endIndex+1:, :]   = np.repeat(filled_matrix[endIndex, :], eHrps[alignDim]-endIndex-1)\
        #         .reshape((eHrps[alignDim]-endIndex-1, filled_matrix.shape[1]), order='F')

        fitMats_mm_toApply_NavMOCO              = np.zeros((eHrps[1],4,4))
        fitMats_mm_toApply_NavMOCO[:, :3, 3]    = filled_matrix[:, 3:]
        fitMats_mm_toApply_NavMOCO[:, :3, :3]   = np.array([R.from_euler('xyz', filled_matrix[i, :3], degrees=False).as_matrix() for i in range(filled_matrix.shape[0])])
        fitMats_mm_toApply_NavMOCO[:, 3, 3]     = 1

    else:
        fitMats_mm_toApply_NavMOCO              = this_fitMat_mm
        fitMats_mm_toApply_NavMOCO[:, 3, 3]     = 1
        
    # if ref_line == 'center':
    #     fitMats_mm_toApply_NavMOCO  = np.moveaxis(recentre_affmats(
    #         np.moveaxis(fitMats_mm_toApply_NavMOCO, 0, -1), Lin[iMPR_kspaceCentre]), -1, 0)
    # elif ref_line == 'start':
    #     fitMats_mm_toApply_NavMOCO  = np.moveaxis(recentre_affmats(
    #         np.moveaxis(fitMats_mm_toApply_NavMOCO, 0, -1), 0), -1, 0)
        
    del this_fitMat_mm
    fitMats_mm_toApply_NavMOCO          = np.repeat(fitMats_mm_toApply_NavMOCO, eHrps[2], axis=0).reshape((eHrps[1], eHrps[2], 4, 4), order='C')
    
    logging.info("{} - Rot/Trans array prepared - shape = {}".format(moco_sys[var]['name'], fitMats_mm_toApply_NavMOCO.shape))
    moco_sys[var].update({'Mat2Apply': fitMats_mm_toApply_NavMOCO})

def rotmat2vec(POA, CST=None):
    if np.all(CST != None):
        A = CST @ np.linalg.inv(POA) @ np.linalg.inv(CST)
        #return Tx, Ty, Tz, Rx, Ry, Rz
        return [A[0,3], A[1,3], A[2,3], \
            math.degrees(-math.atan2(A[1,2], A[1,1])), \
                math.degrees(-math.atan2(A[2,0], A[0,0])),\
                    math.degrees(math.asin(A[1,0]))]
    
    else: 
        A = POA
        return [A[0,3], A[1,3], A[2,3], \
            math.degrees(-math.atan2(A[1,2], A[1,1])), \
                math.degrees(-math.atan2(A[2,0], A[0,0])),\
                    math.degrees(math.asin(A[1,0]))] ## on Y axis , i added - to A[2,0] to match direction ! i have to check it !)

def is_flag_set(flag1, flag2):
            return bool(flag1 & (1 << (flag2 - 1)))

def full_extent(ax, pady=-0.0, padx=-0.0):
    from matplotlib.transforms import Bbox
    """Get the full extent of an axes, including axes labels, tick labels, and
    titles."""
    # For text objects, we need to draw the figure first, otherwise the extents
    # are undefined.
    ax.figure.canvas.draw()
    items = ax.get_xticklabels() + ax.get_yticklabels() 
    #items += [ax, ax.title]
    bbox = Bbox.union([item.get_window_extent() for item in items] )
    
    return bbox.expanded(1.0 + padx, 1.0 + pady)   

def gridding(input, coord, shape, kernel="kaiser_bessel", width=2, param=1, xp=cp):

    ndim = coord.shape[-1]
    batch_size = 1
    pts_shape = coord.shape[:-1]
    npts = np.prod(pts_shape)

    isreal = np.issubdtype(input.dtype, np.floating)

    input = input.reshape([batch_size, npts])
    coord = coord.reshape([npts, ndim])
    output = xp.zeros([batch_size] + list(shape[-ndim:]), dtype=input.dtype)

    if np.isscalar(param):
        param = xp.array([param] * ndim, coord.dtype)
    else:
        param = xp.array(param, coord.dtype)

    if np.isscalar(width):
        width = xp.array([width] * ndim, coord.dtype)
    else:
        width = xp.array(width, coord.dtype)

    if xp == np:
        _gridding[kernel](output, input, coord, width, param)
    else:  # pragma: no cover
        if isreal:
            _gridding_cuda[kernel](
                input, coord, width, param, output, size=npts
            )
        else:
            _gridding_cuda_complex[kernel](
                input, coord, width, param, output, size=npts
            )

    return output.reshape(shape)

def interpolate(input, coord, kernel="kaiser_bessel", width=2, param=1):

    ndim = coord.shape[-1]
    batch_size = 1
    pts_shape = coord.shape[:-1]
    npts = np.prod(pts_shape)

    xp = cp

    input = input.reshape([batch_size] + list(input.shape[-ndim:]))
    coord = coord.reshape([npts, ndim])
    output = xp.zeros([batch_size, npts], dtype=input.dtype)

    if np.isscalar(param):
        param = xp.array([param] * ndim, coord.dtype)
    else:
        param = xp.array(param, coord.dtype)

    if np.isscalar(width):
        width = xp.array([width] * ndim, coord.dtype)
    else:
        width = xp.array(width, coord.dtype)

    if xp == np:
        _interpolate[kernel](output, input, coord, width, param)
    else:  # pragma: no cover
        _interpolate_cuda[kernel](
            input, coord, width, param, output, size=npts
        )

    return output

@nb.jit(nopython=True, cache=True)  # pragma: no cover
def _kaiser_bessel_kernel(x, beta):
    if abs(x) > 1:
        return 0

    x = beta * (1 - x**2) ** 0.5
    t = x / 3.75
    if x < 3.75:
        return (
            1
            + 3.5156229 * t**2
            + 3.0899424 * t**4
            + 1.2067492 * t**6
            + 0.2659732 * t**8
            + 0.0360768 * t**10
            + 0.0045813 * t**12
        )
    else:
        return (
            x**-0.5
            * np.exp(x)
            * (
                0.39894228
                + 0.01328592 * t**-1
                + 0.00225319 * t**-2
                - 0.00157565 * t**-3
                + 0.00916281 * t**-4
                - 0.02057706 * t**-5
                + 0.02635537 * t**-6
                - 0.01647633 * t**-7
                + 0.00392377 * t**-8
            )
        )
    
def _get_interpolate(kernel):
    kernel = _kaiser_bessel_kernel

    @nb.jit(nopython=True)  # pragma: no cover
    def _interpolate3(output, input, coord, width, param):
        batch_size, nz, ny, nx = input.shape
        npts = coord.shape[0]

        for i in range(npts):
            kx, ky, kz = coord[i, -1], coord[i, -2], coord[i, -3]

            x0, y0, z0 = (
                np.ceil(kx - width[-1] / 2),
                np.ceil(ky - width[-2] / 2),
                np.ceil(kz - width[-3] / 2),
            )

            x1, y1, z1 = (
                np.floor(kx + width[-1] / 2),
                np.floor(ky + width[-2] / 2),
                np.floor(kz + width[-3] / 2),
            )

            for z in range(z0, z1 + 1):
                wz = kernel((z - kz) / (width[-3] / 2), param[-3])

                for y in range(y0, y1 + 1):
                    wy = wz * kernel((y - ky) / (width[-2] / 2), param[-2])

                    for x in range(x0, x1 + 1):
                        w = wy * kernel((x - kx) / (width[-1] / 2), param[-1])

                        for b in range(batch_size):
                            output[b, i] += (
                                w * input[b, z % nz, y % ny, x % nx]
                            )

        return output

    return _interpolate3

def _get_gridding(kernel):
    kernel = _kaiser_bessel_kernel

    #@nb.jit(nopython=True)  # pragma: no cover
    def _gridding3(output, input, coord, width, param):
        _, nz, ny, nx = output.shape
        npts = coord.shape[0]

        for i in range(npts):
            kx, ky, kz = coord[i, -1], coord[i, -2], coord[i, -3]

            x0, y0, z0 = (
                int(np.ceil(kx - width[-1] / 2)),
                int(np.ceil(ky - width[-2] / 2)),
                int(np.ceil(kz - width[-3] / 2)),
            )

            x1, y1, z1 = (
                int(np.floor(kx + width[-1] / 2)),
                int(np.floor(ky + width[-2] / 2)),
                int(np.floor(kz + width[-3] / 2)),
            )

            for z in range(z0, z1 + 1):
                wz = kernel((z - kz) / (width[-3] / 2), param[-3])

                for y in range(y0, y1 + 1):
                    wy = wz * kernel((y - ky) / (width[-2] / 2), param[-2])

                    for x in range(x0, x1 + 1):
                        w = wy * kernel((x - kx) / (width[-1] / 2), param[-1])

                        output[:, z % nz, y % ny, x % nx] += (w * input[:, i])

        return output

    return _gridding3


_interpolate = {}
_gridding = {}
_interpolate["kaiser_bessel"] = _get_interpolate("kaiser_bessel")
_gridding["kaiser_bessel"] = _get_gridding("kaiser_bessel")

_kaiser_bessel_kernel_cuda = """
__device__ inline S kernel(S x, S beta) {
    if (fabsf(x) > 1)
        return 0;

    x = beta * sqrt(1 - x * x);
    S t = x / 3.75;
    S t2 = t * t;
    S t4 = t2 * t2;
    S t6 = t4 * t2;
    S t8 = t6 * t2;
    if (x < 3.75) {
        S t10 = t8 * t2;
        S t12 = t10 * t2;
        return 1 + 3.5156229 * t2 + 3.0899424 * t4 +
            1.2067492 * t6 + 0.2659732 * t8 +
            0.0360768 * t10 + 0.0045813 * t12;
    } else {
        S t3 = t * t2;
        S t5 = t3 * t2;
        S t7 = t5 * t2;

        return exp(x) / sqrt(x) * (
            0.39894228 + 0.01328592 / t +
            0.00225319 / t2 - 0.00157565 / t3 +
            0.00916281 / t4 - 0.02057706 / t5 +
            0.02635537 / t6 - 0.01647633 / t7 +
            0.00392377 / t8);
    }
}
"""

mod_cuda = """
__device__ inline int mod(int x, int n) {
    return (x % n + n) % n;
}
"""

def _get_interpolate_cuda(kernel):
    kernel = _kaiser_bessel_kernel_cuda
    
    _interpolate3_cuda = cp.ElementwiseKernel(
        "raw T input, raw S coord, raw S width, raw S param",
        "raw T output",
        """
        const int ndim = 3;
        const int batch_size = input.shape()[0];
        const int nz = input.shape()[1];
        const int ny = input.shape()[2];
        const int nx = input.shape()[3];

        const int coordz_idx[] = {i, 0};
        const S kz = coord[coordz_idx];
        const int coordy_idx[] = {i, 1};
        const S ky = coord[coordy_idx];
        const int coordx_idx[] = {i, 2};
        const S kx = coord[coordx_idx];

        const int x0 = ceil(kx - width[ndim - 1] / 2.0);
        const int y0 = ceil(ky - width[ndim - 2] / 2.0);
        const int z0 = ceil(kz - width[ndim - 3] / 2.0);

        const int x1 = floor(kx + width[ndim - 1] / 2.0);
        const int y1 = floor(ky + width[ndim - 2] / 2.0);
        const int z1 = floor(kz + width[ndim - 3] / 2.0);

        for (int z = z0; z < z1 + 1; z++) {
            const S wz = kernel(
                ((S) z - kz) / (width[ndim - 3] / 2.0),
                param[ndim - 3]);
            for (int y = y0; y < y1 + 1; y++) {
                const S wy = wz * kernel(
                    ((S) y - ky) / (width[ndim - 2] / 2.0),
                    param[ndim - 2]);
                for (int x = x0; x < x1 + 1; x++) {
                    const S w = wy * kernel(
                        ((S) x - kx) / (width[ndim - 1] / 2.0),
                        param[ndim - 1]);
                    for (int b = 0; b < batch_size; b++) {
                        const int input_idx[] = {b, mod(z, nz), mod(y, ny),
                            mod(x, nx)};
                        const T v = (T) w * input[input_idx];
                        const int output_idx[] = {b, i};
                        output[output_idx] += v;
                    }
                }
            }
        }
        """,
        name="interpolate3",
        preamble=kernel + mod_cuda,
        reduce_dims=False,
    )

    return _interpolate3_cuda

def _get_gridding_cuda(kernel):
    kernel = _kaiser_bessel_kernel_cuda

    _gridding3_cuda = cp.ElementwiseKernel(
        "raw T input, raw S coord, raw S width, raw S param",
        "raw T output",
        """
        const int ndim = 3;
        const int batch_size = output.shape()[0];
        const int nz = output.shape()[1];
        const int ny = output.shape()[2];
        const int nx = output.shape()[3];

        const int coordz_idx[] = {i, 0};
        const S kz = coord[coordz_idx];
        const int coordy_idx[] = {i, 1};
        const S ky = coord[coordy_idx];
        const int coordx_idx[] = {i, 2};
        const S kx = coord[coordx_idx];

        const int x0 = ceil(kx - width[ndim - 1] / 2.0);
        const int y0 = ceil(ky - width[ndim - 2] / 2.0);
        const int z0 = ceil(kz - width[ndim - 3] / 2.0);

        const int x1 = floor(kx + width[ndim - 1] / 2.0);
        const int y1 = floor(ky + width[ndim - 2] / 2.0);
        const int z1 = floor(kz + width[ndim - 3] / 2.0);

        for (int z = z0; z < z1 + 1; z++) {
            const S wz = kernel(
                ((S) z - kz) / (width[ndim - 3] / 2.0),
                param[ndim - 3]);
            for (int y = y0; y < y1 + 1; y++) {
                const S wy = wz * kernel(
                    ((S) y - ky) / (width[ndim - 2] / 2.0),
                    param[ndim - 2]);
                for (int x = x0; x < x1 + 1; x++) {
                    const S w = wy * kernel(
                        ((S) x - kx) / (width[ndim - 1] / 2.0),
                        param[ndim - 1]);
                    for (int b = 0; b < batch_size; b++) {
                        const int input_idx[] = {b, i};
                        const T v = (T) w * input[input_idx];
                        const int output_idx[] = {
                            b, mod(z, nz), mod(y, ny), mod(x, nx)};
                        atomicAdd(&output[output_idx], v);
                    }
                }
            }
        }
        """,
        name="gridding3",
        preamble=kernel + mod_cuda,
        reduce_dims=False,
    )

    return _gridding3_cuda

def _get_gridding_cuda_complex(kernel):
    kernel = _kaiser_bessel_kernel_cuda

    _gridding3_cuda_complex = cp.ElementwiseKernel(
        "raw T input, raw S coord, raw S width, raw S param",
        "raw T output",
        """
        const int ndim = 3;
        const int batch_size = output.shape()[0];
        const int nz = output.shape()[1];
        const int ny = output.shape()[2];
        const int nx = output.shape()[3];

        const int coordz_idx[] = {i, 0};
        const S kz = coord[coordz_idx];
        const int coordy_idx[] = {i, 1};
        const S ky = coord[coordy_idx];
        const int coordx_idx[] = {i, 2};
        const S kx = coord[coordx_idx];

        const int x0 = ceil(kx - width[ndim - 1] / 2.0);
        const int y0 = ceil(ky - width[ndim - 2] / 2.0);
        const int z0 = ceil(kz - width[ndim - 3] / 2.0);

        const int x1 = floor(kx + width[ndim - 1] / 2.0);
        const int y1 = floor(ky + width[ndim - 2] / 2.0);
        const int z1 = floor(kz + width[ndim - 3] / 2.0);

        for (int z = z0; z < z1 + 1; z++) {
            const S wz = kernel(((S) z - kz) / (width[ndim - 3] / 2.0), param[ndim - 3]);

            for (int y = y0; y < y1 + 1; y++) {
                const S wy = wz * kernel(((S) y - ky) / (width[ndim - 2] / 2.0), param[ndim - 2]);

                for (int x = x0; x < x1 + 1; x++) {
                    const S w = wy * kernel(((S) x - kx) / (width[ndim - 1] / 2.0), param[ndim - 1]);

                    const int input_idx[] = {0, i};
                    const T v = (T) w * input[input_idx];

                    const int output_idx[] = {0, mod(z, nz), mod(y, ny), mod(x, nx)};

                    atomicAdd(reinterpret_cast<T::value_type*>(&(output[output_idx])), v.real());
                    atomicAdd(reinterpret_cast<T::value_type*>(&(output[output_idx])) + 1, v.imag());
                    
                }
            }
        }
        """,
        name="gridding3_complex",
        preamble=kernel + mod_cuda,
        reduce_dims=False,
    )

    return _gridding3_cuda_complex

_interpolate_cuda = {}
_gridding_cuda = {}
_gridding_cuda_complex = {}

_interpolate_cuda["kaiser_bessel"] = _get_interpolate_cuda("kaiser_bessel")
_gridding_cuda["kaiser_bessel"] = _get_gridding_cuda("kaiser_bessel")
_gridding_cuda_complex["kaiser_bessel"] = _get_gridding_cuda_complex("kaiser_bessel")


#######################
def correct_kspace_torch(
        data : np.ndarray,
        fitMats_mm_toApply : np.ndarray, 
        eHrps : np.ndarray,
        kspaceCenter_rps: np.ndarray,
        hostVoxDim_mm : np.ndarray,
        nC : int,
        oversamp=None, 
        width=None, 
        xp=cp,
        device : str = 'cuda:0',
        ) -> np.ndarray:
    """ Correct Translation and rotation on Fourier Space \n
    data: 3D/4D array containing [raw, (coils), line, slice], dtype must be np.complex64 
    fitMats_mm_toApply:
    kx, ky, kz:
    Lin_, Par_:
    eHrps:
    hostVoxDim_mm:
    nC: for debug
    omega_uniform: 
    device: cuda:0\n
    """

    if data.ndim == 3:
        #assert (data.shape == eHrps).all(), ('data shape don\'t match eHrps')
        data = data[:, np.newaxis, ...]
    elif data.ndim == 4: 
        #assert (data[:, 0, ...].shape == eHrps).all(), ('data shape don\'t match eHrps')
        pass
    else:
        raise ValueError("Only 3D data are handled (+ 1D for coils) !")

    ndim = len(eHrps)
    D_rps = np.asarray(data[:, 0, ...].shape, dtype=np.uint16)
    
    # kz, ky, kx = np.meshgrid(*[
    #     np.linspace(start=-2*(kspaceCenter_rps[d])/eHrps[d]/hostVoxDim_mm[d], 
    #                 stop=2*(D_rps[d]-kspaceCenter_rps[d])/eHrps[d]/hostVoxDim_mm[d], 
    #                 num=D_rps[d], dtype=np.single) 
    #                     for d in range(ndim)], indexing="ij", )

    kx, ky, kz = np.indices(D_rps, np.single)-kspaceCenter_rps[:, None, None, None]

    kx = 2*kx/eHrps[0]/hostVoxDim_mm[0]
    ky = 2*ky/eHrps[1]/hostVoxDim_mm[1]
    kz = 2*kz/eHrps[2]/hostVoxDim_mm[2]
    
    #omega_uniform       = torch.from_numpy(om_uniform.T).to('cuda:0')

    Lin_, Par_ = map(lambda x: x.ravel(order='C'), 
                     np.meshgrid(*[np.arange(D_rps[d], dtype=np.int16) for d in range(1, ndim)], indexing="ij"))    
    
    ## All good, lets go 
    t0 = time()

    nkx = kx.copy()
    nky = ky.copy()
    nkz = kz.copy()

    t0 = time()
    logging.info("Computing Phase Translation and applying to kspace ...")
    PhaseTranslation = np.empty_like(data[:, 0, ...],)

    for step_y, step_z in zip(Lin_, Par_):

        newVec = np.array(fitMats_mm_toApply[step_y, step_z, :3, :3] @\
            [kz[:, step_y, step_z], ky[:, step_y, step_z], kx[:, step_y, step_z]]).T 

        nkz[:, step_y, step_z] = newVec[:, 0]
        nky[:, step_y, step_z] = newVec[:, 1]
        nkx[:, step_y, step_z] = newVec[:, 2]

        PhaseTranslation[..., step_y, step_z] = np.exp(-1j*np.pi*(
            fitMats_mm_toApply[step_y, step_z, 0, 3]*kz[:, step_y, step_z] +
            fitMats_mm_toApply[step_y, step_z, 1, 3]*ky[:, step_y, step_z] +
            fitMats_mm_toApply[step_y, step_z, 2, 3]*kx[:, step_y, step_z]))
        
    ## Apply PhaseTranslation on data
    ## TODO: Check the order of x dim data!

    data = np.einsum('icjk, ijk -> icjk', data[::-1, ...], PhaseTranslation)

    logging.info("Phase Translation applied, duration = %d secondes", (time()-t0))

    del PhaseTranslation, kx, ky, kz

    logging.info("Preparing interpolation modules  ...")

    ### Initiate interpolation operators
    adjnufft = torchkbnufft.KbNufftAdjoint(eHrps, eHrps*2, n_shift=kspaceCenter_rps, device=device, )

    ### Create grid coords
    om_nonuniform       = np.hstack([f.reshape((-1, 1), order="C") for f in [nkx*hostVoxDim_mm[0], 
                                                                             nky*hostVoxDim_mm[1], 
                                                                             nkz*hostVoxDim_mm[2]]])*np.pi
    
    omega_nonuniform    = torch.from_numpy(om_nonuniform.T).to(device)

    del om_nonuniform, nkx, nky, nkz

    ## Density compensation
    logging.info("Computing density compensation fonction ...")

    dcf = torchkbnufft.calc_density_compensation_function(omega_nonuniform, 
                                                          eHrps,
                                                          num_iterations=11,
                                                          grid_size=eHrps*2, 
                                                          numpoints=6, 
                                                          n_shift=kspaceCenter_rps, ).to('cpu').numpy()
    
    ## Regriding kspace on all coils - loop on coils to avoid out of memory error on gpu when data are too big
    ## TODO : Try to handle this

    logging.info("Start regriding on each coil kspace ")
    for iC in tqdm(range(nC), desc="Working on coils", ascii=False, total=nC):

        tmp = torch.squeeze(
            adjnufft(
                torch.from_numpy(
                    data[:, iC, ...].flatten()[np.newaxis, np.newaxis, ...]*dcf)
                    .to(device), 
                    omega_nonuniform, 
                    norm="ortho")
                    )
        
        data[:, iC, ...] = tmp.to('cpu').numpy()

        ## Clear unused data allocation in GPU
        gc.collect()
        torch.cuda.caching_allocator_delete(0)
        torch.cuda.empty_cache()
        #torch.cuda.memory_usage(0)

    logging.info('Motion correction done, total duration = %d', (time()-t0))
    return data

def _scale_coord(coord, shape, oversamp, ksp_center):
    ndim = coord.shape[-1]
    output = coord.copy()
    for i in range(-ndim, 0):
        scale = math.ceil(oversamp * shape[i]) / shape[i]
        # shift = ceil(oversamp * shape[i]) // 2
        shift = math.ceil(ksp_center[i]*oversamp)
        output[..., i] *= scale
        output[..., i] += shift

    return output


def _get_oversamp_shape(shape, ndim, oversamp):
    return list(shape)[:-ndim] + [math.ceil(oversamp * i) for i in shape[-ndim:]]

def range_scale(coord, min_dst, max_dst, min_src, max_src):
    return ((max_dst - min_dst) * ((coord - min_src)/ (max_src - min_src))) + min_dst


def correct_kspace(
        data : np.ndarray,
        fitMats_mm_toApply : np.ndarray, 
        eHrps : np.ndarray,
        kspaceCenter_rps: np.ndarray,
        hostVoxDim_mm : np.ndarray,
        nC : int,
        xp = cp,
        device : str = 'cuda:0',
        ) -> np.ndarray:
    """ Correct Translation and rotation on Fourier Space \n
    data: 3D/4D array containing [raw, (coils), line, slice], dtype must be np.complex64 
    fitMats_mm_toApply:
    kx, ky, kz:
    Lin_, Par_:
    eHrps:
    hostVoxDim_mm:
    nC: for debug
    omega_uniform: 
    device: cuda:0\n
    """

    if data.ndim == 3:
        #assert (data.shape == eHrps).all(), ('data shape don\'t match eHrps')
        data = data[:, np.newaxis, ...]
    elif data.ndim == 4: 
        #assert (data[:, 0, ...].shape == eHrps).all(), ('data shape don\'t match eHrps')
        pass
    else:
        raise ValueError("Only 3D data are handled (+ 1D for coils) !")

    ndim = len(eHrps)
    D_rps = np.asarray(data[:, 0, ...].shape, dtype=np.uint16)
    
    kx, ky, kz = np.indices(D_rps, np.single)-kspaceCenter_rps[:, None, None, None]

    # om_uniform       = xp.hstack([f.reshape((-1, 1), order="C") for f in [kx, ky, kz]])

    kx = 2*kx/eHrps[0]/hostVoxDim_mm[0]
    ky = 2*ky/eHrps[1]/hostVoxDim_mm[1]
    kz = 2*kz/eHrps[2]/hostVoxDim_mm[2]

    Lin_, Par_ = map(lambda x: x.ravel(order='C'), 
                     np.meshgrid(*[np.arange(D_rps[d], dtype=np.int16) for d in range(1, ndim)], indexing="ij"))    
    
    ## All good, lets go 
    t0 = time()

    nkx = kx.copy()
    nky = ky.copy()
    nkz = kz.copy()

    t0 = time()
    logging.info("Computing Phase Translation and applying to kspace ...")

    PhaseTranslation = np.empty_like(data[:, 0, ...],)

    for step_y, step_z in zip(Lin_, Par_):

        newVec = np.array(fitMats_mm_toApply[step_y, step_z, :3, :3] @\
            [kz[:, step_y, step_z], ky[:, step_y, step_z], kx[:, step_y, step_z]]).T 

        nkz[:, step_y, step_z] = newVec[:, 0]
        nky[:, step_y, step_z] = newVec[:, 1]
        nkx[:, step_y, step_z] = newVec[:, 2]

        PhaseTranslation[..., step_y, step_z] = np.exp(-1j*np.pi*(
            fitMats_mm_toApply[step_y, step_z, 0, 3]*kz[:, step_y, step_z] +
            fitMats_mm_toApply[step_y, step_z, 1, 3]*ky[:, step_y, step_z] +
            fitMats_mm_toApply[step_y, step_z, 2, 3]*kx[:, step_y, step_z]))
        
    ## Apply PhaseTranslation on data
    ## TODO: Check the order of x dim data!

    data = np.einsum('icjk, ijk -> icjk', data[::-1, ...], PhaseTranslation)

    logging.info("Phase Translation applied, duration = %d secondes", (time()-t0))

    #del PhaseTranslation, kx, ky, kz

    logging.info("Preparing interpolation modules  ...")

    ### Create grid coords
    om_nonuniform       = xp.hstack([f.reshape((-1, 1), order="C") for f in [nkx*hostVoxDim_mm[0]*eHrps[0]/2, 
                                                                             nky*hostVoxDim_mm[1]*eHrps[1]/2, 
                                                                             nkz*hostVoxDim_mm[2]*eHrps[2]/2]])
    del nkx, nky, nkz

    ## Regriding kspace on all coils - loop on coils to avoid out of memory error on gpu when data are too big
    oversamp    = 2
    width       = 6
    beta        = np.pi * (((width / oversamp) * (oversamp - 0.5)) ** 2 - 0.8) ** 0.5
    
    os_shape      = _get_oversamp_shape(eHrps, ndim, oversamp)
    
    om_nonuniform = _scale_coord(om_nonuniform, eHrps, oversamp, kspaceCenter_rps)
    # om_uniform    = _scale_coord(om_uniform, eHrps, oversamp, kspaceCenter_rps)

    ## Density compensation
    logging.info("Computing density compensation fonction ...")

    dcf     = gridding(xp.ones(eHrps, xp.float32), om_nonuniform, os_shape, kernel='kaiser_bessel', width=width, param=beta).get()
    #dcf     = (dcf[::2, ::2, ::2] + dcf[1::2, 1::2, 1::2]) / 2

    dcf     = xp.asarray(np.divide(np.ones_like(dcf), np.abs(dcf), out=np.ones_like(dcf), where=np.abs(dcf)!=0, ))

    logging.info("Start regriding on each coil kspace ")

    for iC in tqdm(range(nC), desc="Working on coils", ascii=False, total=nC):

        tmp     = xp.asarray(data[:, iC, ...])
        tmp     = gridding(tmp, om_nonuniform, os_shape, kernel="kaiser_bessel", width=width, param=beta)
        tmp     *= dcf
        
        #TODO: Check if PF filling using pocs work correctly !? 
        # if (pf_factor != 1.).any():
        #     tmp = tfmri.reconstruct_pf(tmp, pf_factor, return_kspace=True, method="pocs",)
        
        tmp     /= width**ndim
        tmp     = sg.ifft(tmp, norm='ortho', axes=range(ndim), center=True)
        tmp     = sg.util.resize(tmp, eHrps)
        tmp     *= sg.util.prod(os_shape[-ndim:]) / sg.util.prod(eHrps[-ndim:]) ** 0.5

        tmp     = _apodize(tmp, ndim, oversamp, width, beta, xp)
        
        data[:, iC, ...] = tmp.get()

        del tmp
        cp._default_memory_pool.free_all_blocks()

    logging.info('Motion correction done, total duration = %d', (time()-t0))
    return data

def create_subtitle(fig: plt.Figure, grid: SubplotSpec, title: str):
    "Sign sets of subplots with title"
    row = fig.add_subplot(grid)
    
    # the '\n' is important
    row.set_title(f'{title}\n', fontweight='semibold', fontsize=15 )
    # hide subplot
    row.set_frame_on(False)
    row.axis('off')

def plot_kspace(uncorr_data : np.ndarray, 
                corr_data : np.ndarray, 
                kspPos : int,
                outputDir: str) -> None :
    
    mcmap = plt.cm.gray
    grid = plt.GridSpec(2, 3)
    
    ### Save ksp ###
    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(14, 12),)
    fig.set_size_inches(25.60, 14.40)
    
    ax = axes.ravel()
    for mtitle, i in zip(['YZ', 'XZ', 'XY']*2, np.arange(6)):
        #ax[i] = fig.add_subplot(2, 3, i+1)
        ax[i].set_title("Plotting {}".format(mtitle))
        if i > 2:
            ax[i].imshow(
                np.absolute(
                    ifftshift(fftn(fftshift(corr_data), norm='ortho'))
                            .take(kspPos[i-3], axis=(i-3))), 
                cmap=mcmap)
        else:
            ax[i].imshow(
                np.absolute(uncorr_data.take(kspPos[i], axis=i)), 
                cmap=mcmap)
    
    create_subtitle(fig, grid[0, :], 'Uncorrected')
    create_subtitle(fig, grid[1, :], 'Corrected')
    fig.tight_layout()
    fig.savefig(outputDir+"_kspaces.png")

    ### Save images ###
    grid    = plt.GridSpec(2, 3)
    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(14, 12))
    fig.set_size_inches(25.60, 14.40)
    
    ax = axes.ravel()
    for mtitle, i in zip(['YZ', 'XZ', 'XY']*2, np.arange(6)):
        # ax[i] = fig.add_subplot(2, 3, i+1)
        ax[i].set_title("Plotting {}".format(mtitle))
        if i > 2:
            ax[i].imshow(
                np.absolute(corr_data.take(kspPos[i-3], axis=(i-3))), 
                    cmap=mcmap)
        else:
            ax[i].imshow(
                np.absolute
                (ifftshift(ifftn(fftshift(uncorr_data), norm='ortho'))
                    .take(kspPos[i], axis=i)), 
                    cmap=mcmap)
        
    create_subtitle(fig, grid[0, :], 'Corrected')
    create_subtitle(fig, grid[1, :], 'Uncorrected')
    fig.tight_layout()
    fig.savefig(outputDir+"_images.png")

    if 0:
        matplotlib.use('TkAgg') ## interactive mode
        plt.tight_layout()
        plt.show()
        plt.pause(1)

def plot_curves(this_fitMat_mm  : np.ndarray, 
                list_x          : np.ndarray, 
                C_lines         : np.ndarray, 
                outputDir       : str, 
                sys_name        : str ):
    
    global moco_sys

    Tx, Ty, Tz, Rx, Ry, Rz  = np.transpose(np.array([rotmat2vec(mat) 
                                                    for mat in np.transpose(this_fitMat_mm, (2,0,1))]))
    
    with open('{}_curves.csv'.format(sys_name), 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Time (sec)", "Rx", "Ry", "Rz", "Tx", "Ty", "Tz"])
        writer.writerows([[t, rx-Rx[0], ry-Ry[0], rz-Rz[0], tx-Tx[0], ty-Ty[0], tz-Tz[0]] for t, rx, ry, rz, tx, ty, tz in zip(list_x, Rx, Ry, Rz, Tx, Ty, Tz)])

    ### Compute motion score ###
    Radius  = 70 # mm
    Mosco   = np.zeros(1)
    for i in range(1, this_fitMat_mm.shape[2]):
        Mat     = this_fitMat_mm[..., i] @ np.linalg.inv(this_fitMat_mm[..., i-1]) - np.eye(4)

        Mosco   = np.append(Mosco, 
                            math.sqrt(((Radius**2)*1/5)*np.trace(Mat[:3, :3].T@Mat[:3, :3]) \
                                        + Mat[:3, 3].T@Mat[:3, 3]))
        
    #####################################################

    YminR = np.min(np.array([np.min(Rx-Rx[0]), np.min(Ry-Ry[0]), np.min(Rz-Rz[0])]))
    YminT = np.min(np.array([np.min(Tx-Tx[0]), np.min(Ty-Ty[0]), np.min(Tz-Tz[0])]))
    YmaxR = np.max(np.array([np.max(Rx-Rx[0]), np.max(Ry-Ry[0]), np.max(Rz-Rz[0])])) 
    YmaxT = np.max(np.array([np.max(Tx-Tx[0]), np.max(Ty-Ty[0]), np.max(Tz-Tz[0])]))

    MoscoR   = ((Mosco - np.min(Mosco))/(np.max(Mosco)-np.min(Mosco)))*(YmaxR-0) + 0
    MoscoT   = ((Mosco - np.min(Mosco))/(np.max(Mosco)-np.min(Mosco)))*(YmaxT-0) + 0

    fig = plt.figure()
    fig.set_size_inches(25.60, 14.40)

    ax1 = fig.add_subplot(3,1,1, 
                          xlabel=' ', 
                          ylabel='Rotation (Degree)', 
                          title='3D motion curve - {}'.format(sys_name), 
                          facecolor='white')
    
    ax1.plot(list_x, Rx-Rx[0], label='Rx')
    ax1.plot(list_x, Ry-Ry[0], label='Ry')
    ax1.plot(list_x, Rz-Rz[0], label='Rz')
    ax1.fill_between(list_x, MoscoR, label='Motion_score', alpha=0.4, color='grey')
    ax1.fill_between(C_lines, YminR, YmaxR, alpha=1)
    
    #ax1.set_yscale(10)
    ax1.grid()
    ax1.legend()
    for tmp in ax1.get_xticklabels()+ax1.get_yticklabels():
        tmp.set_fontsize(16)
    ax1.autoscale(True, 'both', True)
    
    ax2 = fig.add_subplot(3,1,2, 
                          xlabel=' ', 
                          ylabel='Translation (mm)', 
                          title='3D motion curve - {}'.format(sys_name))

    ax2.plot(list_x, Tx-Tx[0], label='Tx')
    ax2.plot(list_x, Ty-Ty[0], label='Ty')
    ax2.plot(list_x, Tz-Tz[0], label='Tz')
    ax2.fill_between(list_x, MoscoT, label='Motion_score', alpha=0.4, color='grey')
    ax2.fill_between(C_lines, YminT, YmaxT, alpha=1)
    #ax2.set_yscale(10)
    ax2.grid()
    ax2.legend()
    for tmp in ax2.get_xticklabels()+ax2.get_yticklabels():
        tmp.set_fontsize(16)
    ax2.autoscale(True, 'both', True)
    
    ax3 = fig.add_subplot(3,1,3, 
                          xlabel=' ', 
                          ylabel='Motion score', 
                          title='Motion score - {}'.format(sys_name))

    ax3.plot(list_x, Mosco, label='mm')
    ax3.grid()

    ax3.autoscale(True, 'both', True)

    ## Save
    extent = full_extent(ax1).transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(outputDir+'Rot_{}.png'.format(sys_name), bbox_inches=extent)
    extent = full_extent(ax2).transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(outputDir+'Trans_{}.png'.format(sys_name), bbox_inches=extent)
    extent = full_extent(ax3).transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(outputDir+'{}_Motion_score.png'.format(sys_name), bbox_inches=extent)

    to_exp = {
        'YminR': YminR, 'YminT': YminT, 'YmaxR':YmaxR, 'YmaxT': YmaxT, 
        'list_x': list_x, 
        'Rx': Rx, 'Ry': Ry, 'Rz': Rz,
        'Tx': Tx, 'Ty': Ty, 'Tz': Tz }
    
    moco_sys[sys_name].update(to_exp)

def saveImage(data, affinematrix, path, ): 
    '''A nibabel function to save images)''' 
    img_out = nib.Nifti1Image(data, affinematrix, )
    img_out.set_sform(affinematrix, code="scanner")
    img_out.set_qform(affinematrix, code="scanner")
    # img_out.header.set_dim_info()
    img_out.header.set_xyzt_units("mm", "sec")

    nib.save(img_out, path)

def scalingArray(dataIn, minIm, maxIm):
    '''A function for the scaling and the casting of 3D'''
 
    m = maxIm - minIm
    scalingFactor = 4095. / m
    b  = - scalingFactor*minIm
    dataScaled = (1.0*dataIn)*scalingFactor + b 
    dataOut = np.float32(dataScaled.copy())

    return dataOut

def _apodize(input, ndim, oversamp, width, beta, xp):
    
    for a in range(-ndim, 0):
        i = input.shape[a]
        os_i = math.ceil(oversamp * i)
        idx = xp.arange(i, dtype=input.dtype)

        # Calculate apodization
        apod = (
            beta**2 - (np.pi * width * (idx - i // 2) / os_i) ** 2
        ) ** 0.5
        apod /= xp.sinh(apod)
        input *= apod.reshape([i] + [1] * (-a - 1))

    return input

def run_io_tasks_in_parallel(tasks):
    with ThreadPoolExecutor() as executor:
        running_tasks = [executor.submit(task) for task in tasks]
        for running_task in running_tasks:
            running_task.result()      

def save_kspace_(data, var, outputDir, m_dataset, m_header, NAcq):
    ## Saving kspace data - hdf5 format
    #TODO: optimize data save or implemente POCS and save nifti

    global moco_sys 
    d_shape = data[:, 0, ...].shape  

    Lin_, Par_ = map(lambda x: x.ravel(order='C'), 
                     np.meshgrid(*[np.arange(d_shape[d], dtype=np.int16) for d in range(1, len(d_shape))], indexing="ij"))
    
    logging.info("saving data - correctedData_{}.h5".format(moco_sys[var]["name"]))

    m_dset = ismrmrd.Dataset(outputDir+"correctedData_{}.h5".format(moco_sys[var]["name"]), "dataset", create_if_needed=True)

    m_dset.write_xml_header(ismrmrd.xsd.ToXML(m_header, 'utf-8'))

    line_ = m_dataset.read_acquisition(10)

    for i in tqdm(range(0, len(Lin_)), ascii=True, desc="Progress "):
        #m_counter_im += 1
        if i == 0:
            m_acq_im = fill_acq_parameters(m_dataset.read_acquisition(1), i+1)
        elif i == len(Lin_)-1:
            m_acq_im = fill_acq_parameters(m_dataset.read_acquisition(NAcq-1), i+1)
        else:
            m_acq_im = fill_acq_parameters(line_, i+1)
        m_acq_im.idx.kspace_encode_step_1 = Lin_[i]
        m_acq_im.idx.kspace_encode_step_2 = Par_[i]
        m_acq_im.data[:] = (data[:, :, Lin_[i], Par_[i]].T)
        m_dset.append_acquisition(m_acq_im)
        
    m_dset.close()

def save_kspace(data, var, outputDir, m_dataset, m_header, idx_first_data, idx_last_data, eHrps, nC, Nx_cent):
    ## Saving kspace data - hdf5 format
    #TODO: optimize data save or implemente POCS and save nifti

    global moco_sys 
    d_shape = data[:, 0, ...].shape  

    Lin_, Par_ = map(lambda x: x.ravel(order='C'), 
                     np.meshgrid(*[np.arange(d_shape[d], dtype=np.int16) for d in range(1, len(d_shape))], indexing="ij"))
    
    logging.info("saving data - correctedData_{}.h5".format(moco_sys[var]["name"]))

    m_dset = ismrmrd.Dataset(outputDir+"correctedData_{}.h5".format(moco_sys[var]["name"]), "dataset", create_if_needed=True)

    m_dset.write_xml_header(ismrmrd.xsd.ToXML(m_header, 'utf-8'))

    line_ = m_dataset.read_acquisition(idx_first_data+1)

    for i in tqdm(range(0, len(Lin_)), ascii=True, desc="Progress "):
        #m_counter_im += 1
        if i == 0:
            m_acq_im = fill_acq_parameters(m_dataset.read_acquisition(idx_first_data), i+1, eHrps[0], nC, Nx_cent)
        elif i == len(Lin_)-1:
            m_acq_im = fill_acq_parameters(m_dataset.read_acquisition(idx_last_data), i+1, eHrps[0], nC, Nx_cent)
        else:
            m_acq_im = fill_acq_parameters(line_, i+1, eHrps[0], nC, Nx_cent)
        m_acq_im.idx.kspace_encode_step_1 = Lin_[i]
        m_acq_im.idx.kspace_encode_step_2 = Par_[i]
        m_acq_im.data[:] = (data[:, :, Lin_[i], Par_[i]].T)
        m_dset.append_acquisition(m_acq_im)
        
    m_dset.close()

def whiten_(ksp, cov):
    """Whitens k-space measurements.

    Args:
        ksp (array): k-space measurements of shape [num_coils, ...]
        cov (array): num_coils x num_coils covariance matrix.

    Returns:
        array: whitened k-space array.

    """
    num_coils = ksp.shape[0]

    x = cp.asarray(ksp.reshape([num_coils, -1]))
    L = cp.linalg.cholesky(cov)
    # L = np.linalg.cholesky(cov)
    x_w = cp.linalg.solve(L, x)
    #x_w = np.linalg.solve(L, x)
    ksp_w = x_w.reshape(ksp.shape)

    return ksp_w

def remove_ro_oversampling_gpu(data, chunk_size=5000):
    save_shape = list(data.shape)

    # Reshape data for processing
    data = data.reshape([data.shape[0], -1])

    # Compute the number of chunks
    num_chunks = (data.shape[1] + chunk_size - 1) // chunk_size 
    new_nx = data.shape[0] >> 1

    result = []

    for i in range(num_chunks):
        start = i * chunk_size
        end = min((i + 1) * chunk_size, data.shape[1])
        
        # Convert chunk to CuPy array
        data_chunk = cp.array(data[:, start:end])
        
        # Perform FFT operations with shift and cropping
        data_chunk = cifftshift(cifftn(cfftshift(data_chunk), axes=(0,)))
        data_chunk = data_chunk[(0 + (new_nx >> 1)):(new_nx + (new_nx >> 1)), ...]
        data_chunk = cifftshift(cfftn(cfftshift(data_chunk), axes=(0,)))
        
        # Convert CuPy array back to NumPy array and store the result
        result.append(cp.asnumpy(data_chunk))
        
        # Clear the memory for the current chunk
        del data_chunk
        cp._default_memory_pool.free_all_blocks()
    
    # Combine all chunks into the final result
    data = np.concatenate(result, axis=1)

    # Update shape
    save_shape[0] = new_nx

    return data.reshape(save_shape)

def remove_ro_oversampling(data,):
    save_shape  = list(data.shape)

    # Reshape data for processing
    data        = data.reshape([data.shape[0], -1])
    new_nx      = data.shape[0]>>1
    
    # Perform FFT operations with shift and cropping
    data = ifftshift(ifftn(fftshift(data), axes=(0, )))
    data = data[(0 + (new_nx>>1)):(new_nx + (new_nx>>1)), ...]
    data = ifftshift(fftn(fftshift(data), axes=(0, )))

    # Update shape
    save_shape[0] = new_nx

    #Reshape the data and return ...
    return data.reshape((save_shape))

##########
def Moco(pathH5 : str,
         outputDir : str, 
         Tcl : bool=False,
         Tcl_dir : str=None, 
         NavMOCO : bool=False,
         Nav_file : str=None, 
         NavMOCO_1mm : bool=False, 
         Nav_1mm_dir: str=None, 
         noMOCO : bool=True,
         ref_line : str='center',
         only_curves: bool=False,
         _debug_ : bool= False):
    """
    """
    global moco_sys

    smooth_Tcl = False

    if Tcl:
        moco_sys['Tcl']         = {'name': 'Tcl', 'plot_curve': True, 'data_dir': Tcl_dir}
        smooth_Tcl = False

    if smooth_Tcl:
        moco_sys['smooth_Tcl']  = {'name': 'smooth_Tcl', 'plot_curve': True, 'data_dir': None}

    if noMOCO:
        moco_sys['noMoco']      = {'name': 'noMoco', 'plot_curve': False, 'data_dir': None}

    if NavMOCO:
        moco_sys['Nav']         = {'name': 'Nav', 'plot_curve': True, 'data_dir': Nav_file}

    if NavMOCO_1mm:
        moco_sys['Nav_1mm']     = {'name': 'Nav_1mm', 'plot_curve': True, 'data_dir': Nav_1mm_dir}

    ######
    

    print('\n')
    logging.info("Motion correction mode used : %s", ', '.join(moco_sys.keys()))

    ## Read header and extract data needed for reconstruction
    m_dataset   = ismrmrd.Dataset(pathH5, file_info(pathH5)[0])
    m_header    = ismrmrd.xsd.CreateFromDocument(m_dataset.read_xml_header())
    enc         = m_header.encoding[0]
    
    #NAcq        = int(m_dataset.number_of_acquisitions())

    eNx     = int(enc.encodedSpace.matrixSize.x)
    eNy     = int(enc.encodedSpace.matrixSize.y) #int(enc.encodingLimits.kspace_encoding_step_1.maximum)+1
    eNz     = int(enc.encodedSpace.matrixSize.z) #int(enc.encodingLimits.kspace_encoding_step_2.maximum)+1
    eHrps   = np.array([eNx//2, eNy, eNz], dtype=np.uint32)
    
    rNx     = int(enc.reconSpace.matrixSize.x)
    rNy     = int(enc.reconSpace.matrixSize.y)
    rNz     = int(enc.reconSpace.matrixSize.z)
    rHrps   = np.array([rNx, rNy, rNz])

    rFOVx   = enc.reconSpace.fieldOfView_mm.x
    rFOVy   = enc.reconSpace.fieldOfView_mm.y
    rFOVz   = enc.reconSpace.fieldOfView_mm.z
    rFOVrps = np.array([rFOVx, rFOVy, rFOVz])

    nC = m_header.acquisitionSystemInformation.receiverChannels

    #########################################################
    ## Preparing to read kspace data
    global t_MPR, t_Map, Lin, Par, iSamp

    iSamp   = np.empty(0, dtype=np.int16)

    ## Load Header
    line_header = m_dataset._dataset['data'][:]['head'][:]

    ## Read flags
    flags       = np.asarray([line_header[i][1] for i in range(len(line_header))], dtype=np.uint32)
    if is_flag_set(flags[0], ismrmrd.ACQ_IS_NOISE_MEASUREMENT):
        start = 1
    else:
        start = 0

    ## Get data idx 
    data_idx    = np.asarray([not is_flag_set(flags[i], ismrmrd.ACQ_IS_NAVIGATION_DATA)
                            for i in range(len(line_header))], )
    ## Get y and z axis indexes for data and nav / nav_acs
    Lin, Par    = np.asarray([[col[0], col[1]] for col in [line_header[i][-3] 
                            for i in range(start, len(line_header)) if data_idx[i]]]).T
    
    ## Create timestamp grid
    t_Map       = np.zeros((eHrps[1], eHrps[2]))
    t_Map[Lin, Par] = np.asarray([line_header[i][4] for i in range(start, len(line_header)) if data_idx[i]])
    
    ## Create list of timestamp on datetime format
    t_MPR       = np.asarray([datetime(1, 1, 1, *duration(line_header[i][4]*2.5)).time() 
                                for i in range(start, len(line_header)) if data_idx[i]])
    
    # ts_MPR     = np.asarray([line_header[i][4]*2.5
    #                             for i in range(start, len(line_header)) if data_idx[i]])
    ts_MPR          = np.int_(to_msec(t_MPR))
    

    idx_first_data = next(i for i in range(start, len(data_idx)) if data_idx[i])
    # idx_last_data  = next(reversed([i for i in range(start, len(data_idx)) if data_idx[i]]))

    eNx_         = line_header[idx_first_data][6]
    # Nx_cent     = line_header[idx_first_data][12]

    #TODO: Implement PF handler !
    pf_factor   = np.asarray([1., 1., 1.], dtype=np.float32)

    ## Get back full kspace shape !
    if (pf_factor != 1.).any():
        eHrps = np.round(eHrps/pf_factor,).astype(np.uint32)

    ## Get iSamp for later interpolation
    iSamp = np.unique(Lin,)

    # For noise adjusting
    data_dwell_time = line_header[idx_first_data][0]

    del line_header

    ## Get and buffer kspace
    if os.path.exists(outputDir+'filled_ksp.npy'):
        logging.info("Filled data found in processing folder ! will use it instead of redoing Grappa !\n")

        filled_ksp = np.load('filled_ksp.npy',)

    else:
        logging.info("Reading kspace data !\n")
        
        data_set    = np.ascontiguousarray(np.zeros((eHrps[0]*2, nC, *eHrps[1:]), dtype=np.complex64))
        
        ##TODO: setup nav reconstruction - Get Nav idx if exist
        # Nav_acs_idx = np.asarray([is_flag_set(flags[i], ismrmrd.ACQ_IS_PARALLEL_CALIBRATION) 
        #                             & (is_flag_set(flags[i], ismrmrd.ACQ_IS_NAVIGATION_DATA))
        #                         for i in range(len(line_header))], )

        # Nav_idx     = np.asarray([is_flag_set(flags[i], ismrmrd.ACQ_IS_NAVIGATION_DATA) 
        #                             & (not is_flag_set(flags[i], ismrmrd.ACQ_IS_PARALLEL_CALIBRATION))
        #                         for i in range(len(line_header))], )

        ## Get y and z axis indexes for nav / nav_acs
        
        # nLin, nPar    = np.asarray([[col[0], col[1]] for col in [line_header[i][-3] 
        #                                                        for i in range(len(line_header)) if Nav_idx[i]]]).T
        # naLin, naPar    = np.asarray([[col[0], col[1]] for col in [line_header[i][-3] 
        #                                                        for i in range(len(line_header)) if Nav_acs_idx[i]]]).T
        
        ## Get kspace raws        
        tmp         = m_dataset._dataset['data'][:]['data']

        # Nav_ksp     = np.asarray([tmp[i].view(np.complex64).reshape(nC, -1)
        #                           for i in range(len(tmp)) if Nav_idx[i]]).transpose((2,1,0))
        
        # Nav_acs     = np.asarray([tmp[i].view(np.complex64).reshape(nC, -1)
        #                           for i in range(len(tmp)) if Nav_acs_idx[i]]).transpose((2,1,0))
        # Nav_acs     = Nav_acs.reshape((Nav_acs.shape[0], Nav_acs.shape[1], len(np.unique(naLin)), len(np.unique(naPar))))

        tmp         = np.asarray([tmp[i].view(np.complex64).reshape(nC, -1) 
                                    for i in range(start, len(tmp)) if data_idx[i]],).transpose((2,1,0))
                
        assert np.all(Lin < data_set.shape[-2]), ("Y indexes dont match data shape")
        assert np.all(Par < data_set.shape[-1]), ("Z indexes dont match data shape")

        data_set[np.arange(eNx-eNx_, eNx)[:, None, None], np.arange(nC)[:, None], Lin, Par] = tmp

        ## Remove Siemens RO oversampling
        logging.info("Removing RO oversampling")

        data_set = remove_ro_oversampling_gpu(data_set, chunk_size=10000)

        logging.info("Kspace data loaded - shape {}".format(data_set.shape))
        
        ## Clear memory
        del tmp

        ## Noise prewhitening
        if os.path.exists(outputDir+'Im_noise.h5'):

            logging.info("Noise data found for noise prewhitening !\n")
            m_noise     = ismrmrd.Dataset('Im_noise.h5', file_info('Im_noise.h5')[0])
            noise_header= m_noise._dataset['data'][:]['head'][:]
            tmp         = m_noise._dataset['data'][:]['data']
            m_noise.close()

            nflags      = np.asarray([noise_header[i][1] for i in range(len(noise_header))], dtype=np.uint32)
            noise_idx   = [is_flag_set(nflags[i], ismrmrd.ACQ_IS_NOISE_MEASUREMENT) for i in range(len(nflags))]

            noise       = np.asarray([tmp[i].view(np.complex64).reshape(nC, -1) 
                                            for i in range(0, len(tmp)) if noise_idx[i]],).transpose((1, 2, 0))
            
            noise_dwell_time = noise_header[next(i for i in range(0, len(noise_idx)) if noise_idx[i])][0]

            try:
                noise_bandwidth = m_header.acquisitionSystemInformation.relativeReceiverNoiseBandwidth
            except:
                noise_bandwidth = 0.793
            
            scale_factor    = data_dwell_time * noise_bandwidth / noise_dwell_time
            noise_ws        = calculate_prewhitening(noise, scale_factor=scale_factor)
            data_set        = apply_prewhitening(data_set.transpose((1,0,2,3)), noise_ws).transpose((1,0,2,3)).astype(np.complex64)

            del noise_header, tmp, nflags, noise_idx, noise, noise_ws
        else:
            logging.info("Noise data not found for noise prewhitening ...\n")

    # Handling the acquisition orientation
    alignDim        = []
    permutedimss    = []

    if m_header.userParameters.userParameterDouble[-1].name == 'InPlaneRot':
        dInPlaneRot = m_header.userParameters.userParameterDouble[-1].value
    else:
        dInPlaneRot = 0 
        logging.info("InPlaneRot not Found ---> Using 0 instead !")
    
    sNormal         = m_dataset.read_acquisition(idx_first_data).slice_dir  # [dSag, dCor, dTra]
    allNormals      = np.array([sNormal[1], sNormal[2], sNormal[0]])  # dCor, dTra, dSag

    baseOrientation = np.argmax(allNormals)
    match baseOrientation:
        case 0:  # Coronal
            thisRot             = R.from_euler('xyz', [math.acos(allNormals[0]), 0, 0], degrees=False).as_matrix().T
            alignDim            = [0, 1] ## TODO: Check if correct
            if abs(dInPlaneRot*180/math.pi) < 45:
                permutedimss    = [1, 2, 0]
            else:
                permutedimss    = [0, 2, 1]
            logging.info("Slice orientation: Coronal")

        case 1:  # Trans
            thisRot             = R.from_euler('xyz', [math.acos(allNormals[1]), 0, 0], degrees=False).as_matrix().T
            alignDim            = [0, 1] ## TODO: Check if correct
            if abs(dInPlaneRot*180/math.pi) < 45:
                permutedimss    = [0, 1, 2]
            else:
                permutedimss    = [1, 0, 2]
            logging.info("Slice orientation: Transversal")

        case 2:  # Sag
            thisRot             = R.from_euler('xyz', [dInPlaneRot*180/math.pi, 0, 0], degrees=True).as_matrix().T ## must be xzy: rot around x(RL) slice, then freq is z(SI), y(AP) as phase
            alignDim            = [0, 1] ## Supposed correct - Gallichan
            if abs(dInPlaneRot*180/math.pi) < 45:
                permutedimss    = [2, 1, 0]
            else:
                permutedimss    = [2, 0, 1]
            logging.info("Slice orientation: Sagittal")

    alignDim = permutedimss[1]

    ## Acquition Parameters
    
    hostVoxDim_mm = np.divide(rFOVrps, rHrps)
    
    Arps = np.array([1, int(enc.parallelImaging.accelerationFactor.kspace_encoding_step_1), 
                     int(enc.parallelImaging.accelerationFactor.kspace_encoding_step_2)])
    # if eHrps[0] != enc.encodedSpace.matrixSize.x :
    #     rFOVrps = eHrps * hostVoxDim_mm

    kspaceCenter_rps = np.array([eHrps[0]//2, #m_dataset.read_acquisition(1).center_sample
                        enc.encodingLimits.kspace_encoding_step_1.center,
                        enc.encodingLimits.kspace_encoding_step_2.center])
    
    swapDims_rps = [1, 0, 0]
    #kspCent = kspaceCenter_rps.copy()
    # for iD in range(3):
    #     if swapDims_rps[iD]:
    #         kspaceCenter_rps[iD] = eHrps[iD] - kspaceCenter_rps[iD]

    rotMatDisplacement_mm       = np.asarray(m_dataset.read_acquisition(idx_first_data).position, dtype=np.float32)
    # inverse Trans Z sign -> why ?
    rotMatDisplacement_mm[2]    = -rotMatDisplacement_mm[2] 
    rotMatDisplacement_voxels   = np.divide(rotMatDisplacement_mm, hostVoxDim_mm)


    ## Updating some header variable for the hdf5 that will be saved
    save_kspace = False
    if save_kspace:
         
        ## For Parallel imaging (Grappa) -->
        m_header.encoding[0].parallelImaging.accelerationFactor.kspace_encoding_step_1  = 1
        m_header.encoding[0].parallelImaging.accelerationFactor.kspace_encoding_step_2  = 1
        m_header.encoding[0].encodingLimits.kspace_encoding_step_1.maximum              = eHrps[1]-1
        m_header.encoding[0].encodingLimits.kspace_encoding_step_2.maximum              = eHrps[2]-1

        ## For asymmetric echo
        if m_header.encoding[0].encodedSpace.matrixSize.x != int(enc.reconSpace.matrixSize.x):
            m_header.encoding[0].encodedSpace.matrixSize.x = int(enc.reconSpace.matrixSize.x)
            m_header.encoding[0].encodedSpace.fieldOfView_mm.x = int(enc.reconSpace.fieldOfView_mm.x)

    ### Read data in parallel

    t_kspaceCentre  = duration(t_Map[kspaceCenter_rps[1]-1, kspaceCenter_rps[2]]*2.5)
    t_kspaceCentre  = datetime(
        1, 1, 1, t_kspaceCentre[0], t_kspaceCentre[1], t_kspaceCentre[2], t_kspaceCentre[3]).time()

    iMPR_kspaceCentre = round(interpol_(ts_MPR, to_msec(t_kspaceCentre, False)))
    #interp1d(ts_MPR, np.arange(len(ts_MPR)),  kind='nearest', )(to_msec(t_kspaceCentre, False))
    #################   
    t0_acq  = m_dataset.read_acquisition(idx_first_data).getHead().__getattribute__('acquisition_time_stamp')*2.5
    t_cent  = (to_msec(t_kspaceCentre, False)- t0_acq)*1e-3
    C_lines = np.arange(t_cent, t_cent+2)

    assert alignDim, ("Error: TCL recon code not yet able to handle slice orientation")

    #TODO : Create nifti pos mat correctly
    Pos_mat         = np.diag([*hostVoxDim_mm[permutedimss]]+[1.])
    Pos_mat[:3, :3] = thisRot.T
    Pos_mat[:3, 3]  = -rotMatDisplacement_mm

    maffine         = np.eye(4)
    maffine[:3,3]   = (-rHrps[permutedimss].astype(int)//2)+1

    Pos_mat = Pos_mat@maffine

    moco_task = []
    if Tcl:

        def process_tcl_data():
            global moco_sys, t_MPR
            A_vector, idx_Avector, TS_alignMat, t_TCL, idx_tTcl, time_diff = Read_Tcllog(Tcl_dir)
            logging.info("TCL data shape = {} \nCalibration Matrix found:\n{}".format(A_vector.shape[2], TS_alignMat))
            
            # be sure that acquisition time is included in the tcl time table
            acq_start   = t_MPR[0]
            acq_end     = t_MPR[-1]
            Ttime_start = t_TCL[0]
            Ttime_end   = t_TCL[-1]
            logging.info("\nTCL time range: {} -> {} \nMRI time range: {} -> {}"
                         .format(Ttime_start, Ttime_end, acq_start, acq_end))

            assert acq_start > Ttime_start and acq_end < Ttime_end, \
                ("Error: TCL log data does not appear to span the timing of the MRI data")

            ## To be sure that time and A_vector element match
            idx_Avector     = np.int_(idx_Avector)
            idx_tTcl        = np.int_(idx_tTcl)
            cross_idx       = np.empty(0, dtype=np.int32)
            k, i            = 0, 0

            while i < len(idx_Avector) :
                if idx_Avector[i] == idx_tTcl[k] :
                    cross_idx = np.append(cross_idx, k)
                    k+=1
                    i+=1
                else : k+=1

            tt_TCL = t_TCL[cross_idx]

            if not _debug_ :
                del idx_Avector, idx_tTcl, cross_idx

            #################################################################################
            # Data loaded (TCL and MRI raw data) -> move to processing
            #################################################################################
            ix, iy      = np.meshgrid(np.arange(eHrps[1]), np.arange(eHrps[2]), indexing='ij')

            ts_TCL      = np.int_(to_msec(tt_TCL)) - int(time_diff)

            iTCL_MPR    = np.int_(interp1d(ts_TCL, np.arange(len(ts_TCL)),  kind='nearest', fill_value='extrapolate')(ts_MPR))

            # _ , diff_idx    = interpol_(ts_TCL, ts_MPR)
            # iTCL_MPR_op     = optimise_interp(iTCL_MPR, diff_idx)
            # iTCL_MPR_save   = iTCL_MPR
            # iTCL_MPR = [e for e in iTCL_MPR_op if e is not None]
            # tt = iTCL_MPR_op[np.where(np.any(iTCL_MPR_op!=None))]
            # fg=np.where(iTCL_MPR_op != None, iTCL_MPR_op, iTCL_MPR_op)
            
            TS_offsetMat        = np.diag([-1, 1, -1, 1])
            TSoffset_Tsalign    = TS_offsetMat@TS_alignMat
            this_fitMat         = moveFrame(A_vector, TSoffset_Tsalign, iTCL_MPR)

            if not _debug_ : 
                del tt_TCL, A_vector

            # this_fitMat         = recentre_affmats(this_fitMat, iMPR_kspaceCentre)
            vox_fitMat              = this_fitMat.copy()
            new_fitMat              = np.zeros(vox_fitMat.shape)

            for i in range(vox_fitMat.shape[2]):
                vox_fitMat[:3, 3, i]    = np.divide(vox_fitMat[:3, 3, i], hostVoxDim_mm)
                thisRotMat              = vox_fitMat[:3, :3, i]
                thisRotMatDisplacement  = rotMatDisplacement_voxels - (thisRotMat @ rotMatDisplacement_voxels)
                new_fitMat[:3, :3, i]   = thisRotMat
                new_fitMat[:3, 3, i]    = thisRotMatDisplacement + vox_fitMat[:3, 3, i]
                new_fitMat[:3, 3, i]    = np.multiply(new_fitMat[:3, 3, i], hostVoxDim_mm)

            this_fitMat_mm      = new_fitMat.copy()
            theseDisplacements  = np.squeeze(this_fitMat_mm[:3, 3, :])

            del this_fitMat, new_fitMat, vox_fitMat

            newDisplacements            = thisRot @ theseDisplacements
            this_fitMat_mm[:3, 3, :]    = newDisplacements
            this_fitMat_mm[3,3, :]      = 1

            if smooth_Tcl:
                moco_sys['smooth_Tcl'].update({'Mat2Apply': this_fitMat_mm})

                global save_iTCL_MPR, save_ts_TCL
                save_iTCL_MPR   = iTCL_MPR.copy()
                save_ts_TCL     = ts_TCL.copy()

            if moco_sys['Tcl']['plot_curve']:
                ## Extract index of element w/o duplicate
                i       = 0
                idx_    = np.empty(0, dtype=np.int16)
                while i < len(iTCL_MPR):
                    tmp     = np.where(iTCL_MPR[i]==iTCL_MPR)
                    i       = np.max(tmp)+1
                    idx_    = np.append(idx_, np.min(tmp))

                list_x  = ts_TCL[np.unique(iTCL_MPR)]*1e-3 - ts_TCL[iTCL_MPR[0]]*1e-3
                ##############################################

                plot_curves(this_fitMat_mm[..., idx_], list_x, C_lines, outputDir, 'Tcl')
                logging.info("TCL curves saved !")
                del iTCL_MPR, ts_TCL

            if ref_line     == 'center':
                this_fitMat_mm = recentre_affmats(this_fitMat_mm, iMPR_kspaceCentre)
            elif ref_line   == 'start':
                this_fitMat_mm = recentre_affmats(this_fitMat_mm, 0)
            
            # Grid for missing lines due to iPAT
            if max(Arps) != 1:

                rotTrans = np.zeros((6, this_fitMat_mm.shape[2]))
                rotTrans[:3, :] = (R.from_matrix(np.transpose(this_fitMat_mm, (2,0,1))[:,:3,:3])).as_euler('xyz', degrees=False).T
                rotTrans[3:, :] = np.squeeze(this_fitMat_mm[:3, 3, :])
                
                src_p = np.stack((Lin, Par)).T

                filled_matrix   = np.transpose([griddata(src_p, rotTrans[iP,:], (ix, iy), method='cubic', fill_value=0,) \
                    for iP in range(6)], (1,2,0))

                ## Handle border values
                if np.max(src_p[:, 0]) < np.max(ix):
                    for i in range(np.max(src_p[:, 0])+1, np.max(ix)+1):
                        filled_matrix[i, ...] = filled_matrix[np.max(src_p[:, 0]), ...]

                if np.min(src_p[:, 0]) > np.min(ix):
                    for i in range(np.min(ix), np.min(src_p[:, 0])+1):
                        filled_matrix[i, ...] = filled_matrix[np.min(src_p[:, 0]), ...]

                if np.max(src_p[:, 1]) < np.max(iy):
                    for i in range(np.max(src_p[:, 1])+1, np.max(iy)+1):
                        filled_matrix[:, i, :] = filled_matrix[:, np.max(src_p[:, 1]), :]

                if np.min(src_p[:, 1]) > np.min(iy):
                    for i in range(np.min(iy), np.min(src_p[:, 1])+1):
                        filled_matrix[i, ...] = filled_matrix[np.min(src_p[:, 1]), ...]

                fitMats_mm_toApply_TCL                  = np.zeros((eHrps[1], eHrps[2],4,4))
                fitMats_mm_toApply_TCL[:, :, :3, 3]     = filled_matrix[:, :, 3:]
                fitMats_mm_toApply_TCL[:, :, :3, :3]    = np.array([R.from_euler('xyz', filled_matrix[i,:,:3],degrees=False).as_matrix() for i in range(filled_matrix.shape[0])])
                fitMats_mm_toApply_TCL[:, :, 3, 3]      = 1

                # rotTrans_matrix = np.zeros((eHrps[1],eHrps[2],6))
                
                # for i in range(len(Lin)):
                #     rotTrans_matrix[Lin[i], Par[i], :] = rotTrans[:,i]

                # filled_matrix   = np.transpose([mdgrappa(rotTrans_matrix[:,:,i],) for i in range(6)],(1,2,0))
                
                ########
            else:
                fitMats_mm_toApply_TCL = this_fitMat_mm
                fitMats_mm_toApply_TCL[3, 3, :] = 1
            
            logging.info("TCL - Motion estimation prepared, final shape = {}".format(fitMats_mm_toApply_TCL.shape))
            moco_sys['Tcl'].update({'Mat2Apply': fitMats_mm_toApply_TCL})

        moco_task += [process_tcl_data]

    if NavMOCO:

        def process_nav_data():

            this_fitMat = reader_mat(Nav_file, ref_line)
            vox_fitMat  = np.transpose(this_fitMat, (2,1,0))
            process_nav(vox_fitMat, eHrps, Arps, alignDim, m_header, 'Nav', 
                        rotMatDisplacement_voxels, hostVoxDim_mm, thisRot, 
                        C_lines, iMPR_kspaceCentre, outputDir)

        moco_task += [process_nav_data]

    if NavMOCO_1mm:

        def process_nav1mm_data():

            global fitMats_mm_toApply_Nav1mmMOCO
            vox_fitMat  = np.zeros((4, 4, 191))

            for file in os.listdir(Nav_1mm_dir):
                if ".lta" in file :

                    with open(Nav_1mm_dir+file, 'r') as f:

                        vox_fitMat[..., int(file[-7:-4])-1] = np.asarray(
                            [el.strip().split(' ') for el in f.readlines()[8:12]], dtype=np.float32)

            process_nav(vox_fitMat, eHrps, Arps, alignDim, m_header, 'Nav_1mm', 
                        rotMatDisplacement_voxels, hostVoxDim_mm, thisRot, 
                        C_lines, iMPR_kspaceCentre, outputDir)
            
        moco_task += [process_nav1mm_data]

    if noMOCO :
        m_mat = np.eye(4)
        #m_mat[:3, :3] = R.from_euler('xyz', [0, 0, 8], True).as_matrix()

        moco_sys['noMoco'].update({'Mat2Apply': 
                                   np.repeat(m_mat, eHrps[1]*eHrps[2]).reshape((eHrps[1], eHrps[2], 4, 4), order='F')})
        
        logging.info("NoMoco - Identity array of shape {} created ! ".format(moco_sys['noMoco']['Mat2Apply'].shape))

    run_io_tasks_in_parallel(moco_task)
    
    if smooth_Tcl:
        
        global save_iTCL_MPR, save_ts_TCL
        this_fitMat_mm = moco_sys['smooth_Tcl']['Mat2Apply'].copy()

        ## Preparing Butterworth filter parameters
        fs = 1/(25*1e-3)  # Sampling frequency 25 ms --> Hz
        fc = 0.1  # Cut-off frequency - Hz
        w  = fc / (fs/2) # Normalize the frequency
        forder = 4
        b, a = signal.butter(forder, w, 'low')

        ## applying Low pass butterworth filter
        Tx, Ty, Tz, Rx, Ry, Rz = map(
            lambda x: signal.filtfilt(b, a, x), 
            [*this_fitMat_mm[:3, 3, ...]] + \
                [*R.from_matrix(this_fitMat_mm[:3, :3, ...].transpose((2,0,1))).as_euler('xyz', ).T])
        
        this_fitMat_mm[:3, 3, ...]  = [Tx, Ty, Tz]
        this_fitMat_mm[:3, :3, ...] = R.from_euler('xyz', np.array([Rx, Ry, Rz]).T,).as_matrix().transpose((1,2,0))
        del Tx, Ty, Tz, Rx, Ry, Rz

        if moco_sys['smooth_Tcl']['plot_curve']:
            ## Extract index of element w/o duplicate
            i       = 0
            idx_    = np.empty(0, dtype=np.int16)
            while i < len(save_iTCL_MPR):
                tmp     = np.where(save_iTCL_MPR[i]==save_iTCL_MPR)
                i       = np.max(tmp)+1
                idx_    = np.append(idx_, np.min(tmp))

            list_x  = save_ts_TCL[np.unique(save_iTCL_MPR)]*1e-3 - save_ts_TCL[save_iTCL_MPR[0]]*1e-3
            ##############################################

            plot_curves(this_fitMat_mm[..., idx_], list_x, C_lines, outputDir, 'smooth_Tcl')
            logging.info("smooth_TCL curves saved !")
            del save_iTCL_MPR, save_ts_TCL

        if ref_line     == 'center':
            this_fitMat_mm = recentre_affmats(this_fitMat_mm, iMPR_kspaceCentre)
        elif ref_line   == 'start':
            this_fitMat_mm = recentre_affmats(this_fitMat_mm, 0)

        # Grid for missing lines due to iPAT
        ix, iy      = np.meshgrid(np.arange(eHrps[1]), np.arange(eHrps[2]), indexing='ij')
        if max(Arps) != 1:

            rotTrans = np.zeros((6, this_fitMat_mm.shape[2]))
            rotTrans[:3, :] = (R.from_matrix(np.transpose(this_fitMat_mm, (2,0,1))[:,:3,:3])).as_euler('xyz', degrees=False).T
            rotTrans[3:, :] = np.squeeze(this_fitMat_mm[:3, 3, :])
            
            src_p = np.stack((Lin, Par)).T

            filled_matrix   = np.transpose([griddata(src_p, rotTrans[iP,:] , (ix, iy), method='cubic', fill_value=0,) \
                for iP in range(6)], (1,2,0))
            
                            ## Handle border values
            if np.max(src_p[:, 0]) < np.max(ix):
                for i in range(np.max(src_p[:, 0])+1, np.max(ix)+1):
                    filled_matrix[i, ...] = filled_matrix[np.max(src_p[:, 0]), ...]

            if np.min(src_p[:, 0]) > np.min(ix):
                for i in range(np.min(ix), np.min(src_p[:, 0])+1):
                    filled_matrix[i, ...] = filled_matrix[np.min(src_p[:, 0]), ...]

            if np.max(src_p[:, 1]) < np.max(iy):
                for i in range(np.max(src_p[:, 1])+1, np.max(iy)+1):
                    filled_matrix[:, i, :] = filled_matrix[:, np.max(src_p[:, 1]), :]

            if np.min(src_p[:, 1]) > np.min(iy):
                for i in range(np.min(iy), np.min(src_p[:, 1])+1):
                    filled_matrix[i, ...] = filled_matrix[np.min(src_p[:, 1]), ...]

            fitMats_mm_toApply_sTCL = np.zeros((eHrps[1],eHrps[2],4,4))
            fitMats_mm_toApply_sTCL[:, :, :3, 3] = filled_matrix[:, :, 3:]
            fitMats_mm_toApply_sTCL[:, :, :3, :3] = np.array([R.from_euler('xyz', filled_matrix[i,:,:3],degrees=False).as_matrix() for i in range(filled_matrix.shape[0])])
            fitMats_mm_toApply_sTCL[:, :, 3, 3] = 1

        else:
            fitMats_mm_toApply_sTCL = this_fitMat_mm
            fitMats_mm_toApply_sTCL[3, 3, :] = 1
        
        logging.info("smooth_Tcl - Motion estimation prepared, final shape = {}".format(fitMats_mm_toApply_sTCL.shape))
        moco_sys['smooth_Tcl'].update({'Mat2Apply': fitMats_mm_toApply_sTCL})

        ## CLear memory
        del fitMats_mm_toApply_sTCL, this_fitMat_mm, filled_matrix, rotTrans


    ##############
    if (len(moco_sys) == 2 and 'noMoco' not in moco_sys.keys()) or len(moco_sys) > 2:
        
        yminR = np.min([moco_sys[var]['YminR'] for var in moco_sys.keys() if var != 'noMoco'])
        ymaxR = np.max([moco_sys[var]['YmaxR'] for var in moco_sys.keys() if var != 'noMoco'])
        yminT = np.min([moco_sys[var]['YminT'] for var in moco_sys.keys() if var != 'noMoco'])
        ymaxT = np.max([moco_sys[var]['YmaxT'] for var in moco_sys.keys() if var != 'noMoco'])

        fig = plt.figure()
        fig.set_size_inches(25.60,14.40)

        ax1 = fig.add_subplot(2,1,1, xlabel=' ', ylabel='Rotation X (Degree)', title='3D motion curve ', facecolor='whitesmoke')
        [ax1.plot(moco_sys[var]['list_x'], 
                  moco_sys[var]['Rx']-moco_sys[var]['Rx'][0], 
                  label='{}_Rx'.format(moco_sys[var]['name'])) 
                  for var in moco_sys.keys() if var != 'noMoco']
        
        ax1.fill_between(C_lines, yminR, ymaxR, alpha=1)
        
        #ax1.set_yscale(10)
        ax1.grid()
        ax1.legend()
        for tmp in ax1.get_xticklabels()+ax1.get_yticklabels():
            tmp.set_fontsize(16)
        ax1.autoscale(True, 'both', True)
        
        ax2 = fig.add_subplot(2,1,2, xlabel=' ', ylabel='Translation X (mm)', title='3D motion curve ')
        [ax2.plot(moco_sys[var]['list_x'], 
                  moco_sys[var]['Tx']-moco_sys[var]['Tx'][0], 
                  label='{}_Tx'.format(moco_sys[var]['name'])) 
                  for var in moco_sys.keys() if var != 'noMoco']

        ax2.fill_between(C_lines, yminT, ymaxT, alpha=1)
        #ax2.set_yscale(10)
        ax2.grid()
        ax2.legend()
        for tmp in ax2.get_xticklabels()+ax2.get_yticklabels():
            tmp.set_fontsize(16)
        ax2.autoscale(True, 'both', True)
        
        ## Save
        extent = full_extent(ax1).transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(outputDir+'RotX_combined.png', bbox_inches=extent)
        extent = full_extent(ax2).transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(outputDir+'TransX_combined.png', bbox_inches=extent)

        ###################################
        ######################################################

        fig = plt.figure()
        fig.set_size_inches(25.60,14.40)

        ax1 = fig.add_subplot(2,1,1, xlabel=' ', ylabel='Rotation Y (Degree)', title='3D motion curve ', facecolor='whitesmoke')
        [ax1.plot(moco_sys[var]['list_x'], 
                  moco_sys[var]['Ry']-moco_sys[var]['Ry'][0], 
                  label='{}_Ry'.format(moco_sys[var]['name'])) 
                  for var in moco_sys.keys() if var != 'noMoco']

        ax1.fill_between(C_lines, yminR, ymaxR, alpha=1)
        
        #ax1.set_yscale(10)
        ax1.grid()
        ax1.legend()
        for tmp in ax1.get_xticklabels()+ax1.get_yticklabels():
            tmp.set_fontsize(16)
        ax1.autoscale(True, 'both', True)
        
        ax2 = fig.add_subplot(2,1,2, xlabel=' ', ylabel='Translation Y (mm)', title='3D motion curve ')
        [ax2.plot(moco_sys[var]['list_x'], 
                  moco_sys[var]['Ty']-moco_sys[var]['Ty'][0], 
                  label='{}_Ty'.format(moco_sys[var]['name'])) 
                  for var in moco_sys.keys() if var != 'noMoco']

        ax2.fill_between(C_lines, yminT, ymaxT, alpha=1)
        #ax2.set_yscale(10)
        ax2.grid()
        ax2.legend()
        for tmp in ax2.get_xticklabels()+ax2.get_yticklabels():
            tmp.set_fontsize(16)
        ax2.autoscale(True, 'both', True)
        
        ## Save
        extent = full_extent(ax1).transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(outputDir+'RotY_combined.png', bbox_inches=extent)
        extent = full_extent(ax2).transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(outputDir+'TransY_combined.png', bbox_inches=extent)

        #####################################
        #######################################################
        fig = plt.figure()
        fig.set_size_inches(25.60,14.40)

        ax1 = fig.add_subplot(2,1,1, xlabel=' ', ylabel='Rotation Z (Degree)', title='3D motion curve ', facecolor='whitesmoke')
        [ax1.plot(moco_sys[var]['list_x'], 
                  moco_sys[var]['Rz']-moco_sys[var]['Rz'][0], 
                  label='{}_Rz'.format(moco_sys[var]['name'])) 
                  for var in moco_sys.keys() if var != 'noMoco']

        ax1.fill_between(C_lines, yminR, ymaxR, alpha=1)
        
        #ax1.set_yscale(10)
        ax1.grid()
        ax1.legend()
        for tmp in ax1.get_xticklabels()+ax1.get_yticklabels():
            tmp.set_fontsize(16)
        ax1.autoscale(True, 'both', True)
        
        ax2 = fig.add_subplot(2,1,2, xlabel=' ', ylabel='Translation Z (mm)', title='3D motion curve ')
        [ax2.plot(moco_sys[var]['list_x'], 
                  moco_sys[var]['Tz']-moco_sys[var]['Tz'][0], 
                  label='{}_Tz'.format(moco_sys[var]['name'])) 
                  for var in moco_sys.keys() if var != 'noMoco']    

        ax2.fill_between(C_lines, yminT, ymaxT, alpha=1)
        #ax2.set_yscale(10)
        ax2.grid()
        ax2.legend()
        for tmp in ax2.get_xticklabels()+ax2.get_yticklabels():
            tmp.set_fontsize(16)
        ax2.autoscale(True, 'both', True)
        
        ## Save
        extent = full_extent(ax1).transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(outputDir+'RotZ_combined.png', bbox_inches=extent)
        extent = full_extent(ax2).transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(outputDir+'TransZ_combined.png', bbox_inches=extent)
        
        ################
    
    if only_curves:
        logging.info("Curves saved !")
        os._exit(0)

    #### Do Grappa if filled_ksp not found
    if max(Arps)!=1 and not os.path.exists(outputDir+'filled_ksp.npy') :

        logging.info("Parallel imaging found in at least one encoding direction\nGrappa will be used to fill 0 kspace elements !")
        ## Do Grappa on 0 elements

        # Load
        Kern_Ws = None
        if os.path.exists(outputDir+'Ipat_kernel_ws.npy'):
            Kern_Ws = np.load('Ipat_kernel_ws.npy', allow_pickle='TRUE').item()
        
        filled_ksp, Kern_Ws  = mdgrappa(kspace=data_set, kernel_size=(3, 3, 3), coil_axis=1, ctrs=kspaceCenter_rps, ret_weights=True, weights=Kern_Ws)
        filled_ksp = filled_ksp.astype(np.complex64)

        if not os.path.exists(outputDir+'Ipat_kernel_ws.npy'):
            logging.info("Grappa kernel weights will be saved as Ipat_kernel_ws.npy")
            np.save('Ipat_kernel_ws.npy', Kern_Ws)

        if not os.path.exists(outputDir+'filled_ksp.npy'):
            logging.info("Filled kspace will be saved as filled_ksp.npy")
            np.save('filled_ksp.npy', filled_ksp)

        #########################
        del data_set

    for var in moco_sys.keys() :
        
        logging.info("Correcting kspace using {} !".format(moco_sys[var]["name"]))
        
        corrected_im = correct_kspace_torch(filled_ksp, moco_sys[var]['Mat2Apply'], 
                                    eHrps, kspaceCenter_rps, hostVoxDim_mm, nC, xp=cp, )
        
        if 1: #_debug_:
            iC = 4
            plot_kspace(filled_ksp[:, iC, ...], corrected_im[:, iC, ...], [170, 90, 90], outputDir+moco_sys[var]["name"])

        if 0:
            # plt.ion()
            iC = 0
            fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(10, 6))
            ax = axes.ravel()
            
            ax[0].imshow(np.absolute(corrected_im[170, iC, :, :]), cmap=plt.cm.gray)
            ax[1].imshow(np.absolute(corrected_im[:, iC, 90, :]), cmap=plt.cm.gray)
            ax[2].imshow(np.absolute(corrected_im[:, iC, :, 90]), cmap=plt.cm.gray)
            
            ax[3].imshow(np.absolute(corrected_im[170, iC, :, :]), cmap=plt.cm.gray)
            ax[4].imshow(np.absolute(corrected_im[:, iC, 90, :]), cmap=plt.cm.gray)
            ax[5].imshow(np.absolute(corrected_im[:, iC, :, 90]), cmap=plt.cm.gray)

            ax[0].set_title('YZ')
            ax[1].set_title('XZ')
            ax[2].set_title('XY')

            plt.tight_layout()
            plt.show()
            plt.pause(1)
        
        Coils_im    = np.sqrt(np.sum(np.abs(corrected_im * np.conj(corrected_im)), axis=1, keepdims=False))
        img         = scalingArray(Coils_im, np.min(Coils_im), np.max(Coils_im))
        
        img = sg.resize(img, rHrps)
        
        saveImage(img.transpose(permutedimss), Pos_mat, outputDir+f"""Reco_{moco_sys[var]["name"]}.nii""")
        
        del corrected_im

    logging.info("See you soon ... ! ")

    os._exit(0)

  

def main():

    _debug_ = True

    if not _debug_ :
        parser = buildArgsParser()
        args = parser.parse_args()

        noMoco = True
        Tcl = False
        NavMoco = False
        NavMoco_1mm = False
        tcl_dir = None
        nav_dir = None

        if args.inputData is None:
            parser.error('You must specify input data')
        elif args.inputData is not None:
            if not os.path.exists(args.inputData) :
                parser.error('Input data not found ! Please enter full path ...')
        # elif args.outputData is None:
        #     parser.error('You must specify output data path')
        elif args.Moco and not args.Tcl_dir:
            parser.error('-tcl option choosed ! You must specify Tcl dir')
        elif args.NavMoco and not args.Nav_dir:
            parser.error('-nav option choosed ! You must specify Nav.mat path')
        
        else:  # elif (args.outputData is not None) and (args.Tcl_dir is not None):
            if args.outputData is None : 
                e = 1
                while e <= len(args.inputData):
                    if args.inputData[-e] == "/":
                        break
                    e+=1
                outputDir = args.inputData[:len(args.inputData)-e+1]
            else : 
                assert os.path.exists(args.outputData) , ("output folder {} not found ! ",args.outputData)
                outputDir = args.outputData

            if args.Moco == '1' : 
                Tcl = True
                if "/" not in args.Tcl_dir and os.path.exists(outputDir + args.Tcl_dir): 
                    tcl_dir = outputDir + args.Tcl_dir
                else : 
                    assert os.path.exists(args.Tcl_dir) , ("Tcl folder not found in ",args.Tcl_dir)
                    tcl_dir = args.Tcl_dir

            if args.NavMoco == '1' : 
                NavMoco = True
                if "/" not in args.Nav_dir and os.path.exists(outputDir + args.Nav_dir): 
                    nav_dir = outputDir + args.Nav_dir
                else : 
                    assert os.path.exists(args.Nav_dir) , ("Nav file not found in ",args.Nav_dir)
                    nav_dir = args.Nav_dir

            Moco(args.inputData, outputDir, tcl_dir, nav_dir, Tcl=Tcl, noMOCO=noMoco, NavMOCO=NavMoco, _debug_= _debug_)
    
    else :
        Moco("Im_data.h5", 
             "",  
             Tcl=False, 
             Tcl_dir="Tcl_log/", 
             NavMOCO=False, 
             Nav_file="motion_parameters_spm_MID",
             NavMOCO_1mm=False, 
             Nav_1mm_dir="./fatnavs_1mm_reg/",
             noMOCO=True,
             ref_line='center',
             only_curves=False,
             _debug_= _debug_)

if __name__ == "__main__":
    main()
