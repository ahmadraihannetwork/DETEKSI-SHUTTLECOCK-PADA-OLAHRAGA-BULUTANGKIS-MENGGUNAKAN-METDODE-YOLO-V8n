from PIL import Image
import numpy as np
import os

# Path ke folder mask
folders = ["dataset8/train/labels", "dataset8/valid/labels"]
nc = 6  # jumlah kelas

for folder in folders:
    for filename in os.listdir(folder):
        if filename.endswith(".png"):
            path = os.path.join(folder, filename)
            im = Image.open(path)
            
            # Konversi ke mode L (grayscale) jika belum
            if im.mode != 'L':
                im = im.convert('L')
            
            # Pastikan semua nilai pixel <= nc-1
            mask_np = np.array(im)
            mask_np[mask_np >= nc] = 0  # pixel > max class jadi 0
            im_fixed = Image.fromarray(mask_np.astype(np.uint8))
            
            # Simpan kembali
            im_fixed.save(path)

            # Cek unique values
            unique = np.unique(mask_np)
            print(f"{filename} | mode={im_fixed.mode} | unique={unique}")
