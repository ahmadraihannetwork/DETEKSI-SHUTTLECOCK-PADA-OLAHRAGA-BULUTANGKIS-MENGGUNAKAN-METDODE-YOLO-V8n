import os

val_lbl_dir = "final_dataset/labels/val"
val_img_dir = "final_dataset/images/val"

removed = 0
for file in os.listdir(val_lbl_dir):
    if not file.endswith(".txt"):
        continue

    path = os.path.join(val_lbl_dir, file)
    with open(path, "r") as f:
        lines = f.readlines()

    classes = set(int(line.strip().split()[0]) for line in lines)
    if classes == {1}:  # hanya court
        os.remove(path)
        img_name = file.replace(".txt", ".jpg")
        for ext in [".jpg", ".png", ".jpeg"]:
            img_path = os.path.join(val_img_dir, file.replace(".txt", ext))
            if os.path.exists(img_path):
                os.remove(img_path)
        removed += 1

print(f"🗑️ Total file court-only dihapus dari val: {removed}")
