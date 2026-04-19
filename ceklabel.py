import os
from collections import Counter

def count_labels(folder):
    label_folder = os.path.join("final_dataset", "labels", folder)
    counter = Counter()
    total_boxes = 0

    for file in os.listdir(label_folder):
        if not file.endswith(".txt"):
            continue
        with open(os.path.join(label_folder, file), "r") as f:
            for line in f:
                cls = line.strip().split()[0]
                counter[int(cls)] += 1
                total_boxes += 1

    print(f"\n📁 Folder: {folder}")
    print(f"Total boxes: {total_boxes}")
    for k in sorted(counter.keys()):
        print(f"Class {k}: {counter[k]} labels ({counter[k]/total_boxes:.2%})")

count_labels("train")
count_labels("val")
