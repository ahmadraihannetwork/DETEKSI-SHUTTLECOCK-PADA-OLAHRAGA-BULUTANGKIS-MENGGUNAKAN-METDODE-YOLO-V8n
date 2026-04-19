import json
import os
import cv2
import numpy as np
from tqdm import tqdm

# --- CONFIG ---
dataset_root = "dataset8"  # folder dataset8
splits = ["train", "valid", "test"]  # folder splits
class_names = ["court", "frontcourt", "midcourt-down", "midcourt-up",
               "rearcourt-down", "rearcourt-up", "sideline-left", "sideline-right"]
num_classes = len(class_names)

# --- Fungsi konversi COCO JSON ke mask PNG ---
def coco_to_mask(json_file, img_dir, mask_dir, class_names):
    os.makedirs(mask_dir, exist_ok=True)
    
    with open(json_file, "r") as f:
        coco = json.load(f)
    
    # Mapping kategori COCO ke class index
    # Jika nama kategori di JSON tidak ada di class_names, akan diabaikan
    name2idx = {name: i for i, name in enumerate(class_names)}
    cat2class = {cat['id']: name2idx.get(cat['name'], -1) for cat in coco['categories']}
    
    # Mapping image_id ke filename
    id2file = {img['id']: img['file_name'] for img in coco['images']}
    
    # Mapping image_id ke annotations
    from collections import defaultdict
    img2anns = defaultdict(list)
    for ann in coco['annotations']:
        img2anns[ann['image_id']].append(ann)
    
    # Loop semua gambar
    for img_id, anns in tqdm(img2anns.items(), desc="Processing images"):
        filename = id2file[img_id]
        img_path = os.path.join(img_dir, filename)
        
        if not os.path.exists(img_path):
            print(f"[WARNING] Image not found: {img_path}")
            continue
        
        img = cv2.imread(img_path)
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        
        for ann in anns:
            cls_id = cat2class.get(ann['category_id'], -1)
            if cls_id == -1:
                continue  # skip kategori tidak dikenali
            
            if 'segmentation' in ann:
                seg = ann['segmentation']
                if isinstance(seg, list):
                    # Polygon segmentation
                    for poly in seg:
                        pts = np.array(poly).reshape((-1, 2))
                        pts = pts.astype(np.int32)
                        cv2.fillPoly(mask, [pts], cls_id+1)
                elif isinstance(seg, dict) and 'counts' in seg:
                    # RLE segmentation
                    import pycocotools.mask as maskUtils
                    rle = seg
                    m = maskUtils.decode(rle)
                    mask[m > 0] = cls_id+1
            elif 'bbox' in ann:
                # fallback jika hanya ada bbox [x,y,width,height]
                x, y, bw, bh = map(int, ann['bbox'])
                x2 = min(x + bw, w)
                y2 = min(y + bh, h)
                mask[y:y2, x:x2] = cls_id+1
        
        # Save mask
        mask_filename = os.path.splitext(filename)[0] + ".png"
        cv2.imwrite(os.path.join(mask_dir, mask_filename), mask)

# --- MAIN ---
if __name__ == "__main__":
    for split in splits:
        print(f"\n--- Processing split: {split} ---")
        img_dir = os.path.join(dataset_root, split)
        mask_dir = os.path.join(dataset_root, split, "masks")
        json_file = os.path.join(dataset_root, split, f"_annotations.coco.json")
        
        if not os.path.exists(json_file):
            print(f"[SKIP] JSON file not found: {json_file}")
            continue
        
        coco_to_mask(json_file, img_dir, mask_dir, class_names)

    print("\n=== Conversion completed ===")
