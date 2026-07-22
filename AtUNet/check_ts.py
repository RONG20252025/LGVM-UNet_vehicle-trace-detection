import os
import glob

base = 'data/nii'
for split in ['train', 'val', 'validation', 'test']:
    path = os.path.join(base, split)
    if os.path.exists(path):
        imgs = glob.glob(os.path.join(path, '*_img.nii.gz'))
        masks = glob.glob(os.path.join(path, '*_mask.nii.gz'))
        all_files = os.listdir(path)
        print(f"{split}: total={len(all_files)}, imgs={len(imgs)}, masks={len(masks)}")
