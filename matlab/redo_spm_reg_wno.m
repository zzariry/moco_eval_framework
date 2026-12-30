function redo_spm_reg_wno(fatnavdir, outRoot)
% Register with SPM the FatNavs of a whole scan, cropped at the neck and the occipital part.
%
% fatnavdir: folder of the images eachFatNav_*, with a final '/'.
% Writes outRoot/motion_parameters_spm_woneckoccip.mat.
%
% Adapted from processFatNavs_GRAPPA4x4.m of retroMoCoBox (GNU GPL v3).

%% Do registration with SPM
files_name = dir(fullfile(fatnavdir, 'eachFatNav_*'));
nT = length(files_name);

for iV = 1:nT
    V(iV) = spm_vol_nifti([fatnavdir files_name(iV).name]);
end

alignpars = struct('quality',1,'fwhm',3,'sep',2,'rtm',0,'wrap',[0 1 0]);
disp('...............')
disp(['Aligning ' num2str(nT) ' FatNavs using SPM'])

% PPos = spm_realign(V,alignpars);
PPos = spm12_realign_parfor(V,alignpars);
disp(['Done!'])

disp('...............')
MPos = get_spm_affmats(PPos);

fitpars = MPos.pars(1:6,:);
% fitpars(1:3,:) = fitpars(1:3,:)*FatNavRes_mm; % put into mm <-- now already in mm
fitpars(4:6,:) = fitpars(4:6,:)*180/pi;

MPos_cent = get_spm_affmats(PPos,round(nT/2+1));

fitpars_cent = MPos_cent.pars(1:6,:);
% fitpars_cent(1:3,:) = fitpars_cent(1:3,:)*FatNavRes_mm; % put into mm <-- now already in mm
fitpars_cent(4:6,:) = fitpars_cent(4:6,:)*180/pi;

save([outRoot '/motion_parameters_spm_woneckoccip.mat'],'MPos','fitpars','MPos_cent','fitpars_cent'); 

end

