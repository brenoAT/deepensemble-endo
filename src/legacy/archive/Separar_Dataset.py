import os
import shutil
import random

def split_dataset_by_folders(
    source_dir,
    output_dir,
    train_size=0.8,
    val_size=0.1,
    test_size=0.1,
    seed=42
):
    random.seed(seed)

    classes = os.listdir(source_dir)

    for class_name in classes:
        class_path = os.path.join(source_dir, class_name)

        if not os.path.isdir(class_path):
            continue

        images = [
            os.path.join(class_path, f)
            for f in os.listdir(class_path)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]

        random.shuffle(images)

        total = len(images)
        train_end = int(train_size * total)
        val_end = train_end + int(val_size * total)

        splits = {
            'train': images[:train_end],
            'val': images[train_end:val_end],
            'test': images[val_end:]
        }

        for split, imgs in splits.items():
            split_class_dir = os.path.join(output_dir, split, class_name)
            os.makedirs(split_class_dir, exist_ok=True)

            for img_path in imgs:
                filename = os.path.basename(img_path)
                dst = os.path.join(split_class_dir, filename)
                shutil.copy(img_path, dst)


source_dir = "Dataset"
output_dir = "Dataset_Split"

split_dataset_by_folders(source_dir, output_dir)

print("✅ Dataset separado por classe em treino, validação e teste!")
