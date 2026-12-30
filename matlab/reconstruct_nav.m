function reconstruct_nav(mpath)
% Reconstruct the FatNavs of all scans of a folder with retroMoCoBox (D. Gallichan).
%
% mpath: folder with one folder per scan, with a final '/'. Each scan folder
%        contains the Siemens raw file (.dat). Scans already done are skipped.
% Writes, in each scan folder, the FatNav images (fatnavs_*) and the motion
% parameters (motion_parameters_spm_*).
%
% Adapted from run_SiemensMP2RAGErecon.m of retroMoCoBox (GNU GPL v3).
% Needs retroMoCoBox with retroMoCoBox_changes.patch, SPM12 and MIRT (see README.md).

    files = dir(mpath);
    rawDataFile = {};
    idx = 1;
    
    go_to_next = false;
    
    for dirn = 1:length(files)
        if files(dirn).name ~= '.'
            dirname = dir([mpath, files(dirn).name]);
            
            for l = 1:length(dirname)
                if contains(dirname(l).name, 'fatnavs_') || contains(dirname(l).name, 'motion_parameters_spm_')
                    go_to_next = true;
                    continue
                end
                if contains(dirname(l).name, '.dat')
                    filename = dirname(l).name;
                end
            end
            
            if go_to_next
                go_to_next = false;
                continue
            end
            tmp = files(dirn).name+"/"+filename;
            rawDataFile(idx)=cellstr([mpath+ tmp]);
            idx = idx+1;
        end
    end
    
    % retroMoCoBox (its folder is added to the path by pineapple_process.py)
    retroMoCoPath = fileparts(which('addRetroMoCoBoxToPath'));
    run([retroMoCoPath '/addRetroMoCoBoxToPath.m'])

    % SPM12 must be on the MATLAB path

    % And the Michigan Image Reconstruction Toolbox (MIRT) (http://web.eecs.umich.edu/~fessler/code/) for the NUFFT
    run([retroMoCoPath '/irt/setup.m'])

    % Set the resolution of the FatNavs that were used (default is 2 for 7T and 4 for 3T)
    FatNavRes_mm = 4;

    %% Fastest option: if you have loads of RAM (tested with 12 CPUs and 96 Gb of RAM on both 1 mm and 600 um data)
    
    for d = 1:length(rawDataFile)
        disp(rawDataFile{d})
        reconstructSiemensMP2RAGEwithFatNavs(rawDataFile{d},'FatNavRes_mm',FatNavRes_mm,'bGRAPPAinRAM',1,'bKeepReconInRAM',1,'bFullParforRecon',1, 'onlyFatnavs', 1);
    end
end
