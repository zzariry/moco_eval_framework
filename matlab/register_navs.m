function register_navs(Path_)
% Register the seven FatNav images of a folder to the first one (nav_ref.nii).
%
% Path_: folder of the images, with a final '/'.
% Reads:  nav_ref.nii, nav_2right.nii, nav_2up.nii, nav_2left.nii,
%         nav_4right.nii, nav_4up.nii, nav_4left.nii
% Writes: mtx_nav_<position>.txt, the 4x4 matrix;
%         rotTrans_nav_<position>.txt, three rotations and three translations.
%
% Uses SPM12 and the functions of retroMoCoBox (D. Gallichan), which must be on the MATLAB path.
% Distributed under the GNU GPL v3, like retroMoCoBox (see LICENSE in this folder).

    Names = ["nav_ref.nii" , "nav_2right.nii" , "nav_2up.nii", "nav_2left.nii", "nav_4right.nii" , "nav_4up.nii", "nav_4left.nii" ];

    nT=length(Names);

    for iV = 1:nT
        V(iV) = spm_vol_nifti([Path_ convertStringsToChars(Names(iV))]);
    end

    % Realignment to the first image
    alignpars = struct('quality',1,'fwhm',3,'sep',2,'rtm',0,'wrap',[0 1 0]);

    PPos = spm12_realign_parfor(V,alignpars);
    MPos = get_spm_affmats(PPos);

    % Write the results
    for iV = 1:nT
        name = convertStringsToChars(Names(iV));
        fileID = fopen([Path_ 'mtx_' name(1:end-4) '.txt'], 'w');
        fprintf(fileID, '%f  %f  %f  %f\n%f  %f  %f  %f\n%f  %f  %f  %f\n%f  %f  %f  %f\n', MPos.mats(:,:,iV).');

        fileID = fopen([Path_ 'rotTrans_' name(1:end-4) '.txt'], 'w');
        tmp = MPos.mats(:, :, iV)
        rotTrans = rotmat2euler(tmp);
        rotTrans(4:6,:) = squeeze(tmp(1:3,4));
        fprintf(fileID, '%f %f %f %f %f %f ', rotTrans );

    end
end
