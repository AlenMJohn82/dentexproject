import json
import os
import shutil
import random
import argparse
from pathlib import Path

# YOLO class mapping:
# 0: Impacted, 1: Caries, 2: Periapical Lesion, 3: Deep Caries

def convert(json_path, img_dir, output_dir, val_split=0.2):
    print("Loading JSON...")
    with open(json_path, 'r') as f:
        data = json.load(f)

    images = {img['id']: img for img in data['images']}

    # Group annotations by image_id
    img_to_anns = {img_id: [] for img_id in images.keys()}
    for ann in data['annotations']:
        img_id = ann['image_id']
        img_to_anns[img_id].append(ann)

    # Create splits
    image_ids = list(images.keys())
    random.shuffle(image_ids)
    num_val = int(len(image_ids) * val_split)
    val_ids = set(image_ids[:num_val])
    train_ids = set(image_ids[num_val:])

    print(f"Total images: {len(image_ids)}")
    print(f"Train split: {len(train_ids)}")
    print(f"Val split: {len(val_ids)}")

    # Create output directories
    for split in ['train', 'val']:
        os.makedirs(os.path.join(output_dir, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'labels', split), exist_ok=True)

    missing_images = 0

    for img_id in image_ids:
        img_info = images[img_id]
        img_name = img_info['file_name']
        img_w = img_info['width']
        img_h = img_info['height']

        split = 'val' if img_id in val_ids else 'train'

        src_img_path = os.path.join(img_dir, img_name)
        if not os.path.exists(src_img_path):
            missing_images += 1
            continue

        dst_img_path = os.path.join(output_dir, 'images', split, img_name)
        shutil.copy2(src_img_path, dst_img_path)

        label_name = os.path.splitext(img_name)[0] + '.txt'
        label_path = os.path.join(output_dir, 'labels', split, label_name)

        # Write annotations
        with open(label_path, 'w') as f:
            for ann in img_to_anns[img_id]:
                # COCO bbox: [x_min, y_min, width, height]
                x_min, y_min, bw, bh = ann['bbox']

                # YOLO format: class x_center y_center width height (normalized)
                x_center = (x_min + bw / 2.0) / img_w
                y_center = (y_min + bh / 2.0) / img_h
                norm_w = bw / img_w
                norm_h = bh / img_h

                # Extract disease category
                cat_id = ann['category_id_3']

                f.write(f"{cat_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}\n")

    print(f"Conversion complete. Missing images skipped: {missing_images}")

    # Auto-generate data.yaml
    yaml_path = os.path.join(output_dir, 'data.yaml')
    with open(yaml_path, 'w') as f:
        f.write(f"path: {os.path.abspath(output_dir)}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n\n")
        f.write("names:\n")
        f.write("  0: Impacted\n")
        f.write("  1: Caries\n")
        f.write("  2: Periapical Lesion\n")
        f.write("  3: Deep Caries\n")
    print(f"data.yaml written to: {yaml_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Convert DENTEX COCO annotations to YOLO format")
    parser.add_argument('--json', required=True,
                        help="Path to the DENTEX annotation JSON file "
                             "(e.g., training_data/quadrant-enumeration-disease/train_quadrant_enumeration_disease.json)")
    parser.add_argument('--img-dir', required=True,
                        help="Path to the folder containing X-ray images")
    parser.add_argument('--output-dir', default='yolo_dataset',
                        help="Output directory for converted YOLO dataset (default: yolo_dataset)")
    parser.add_argument('--val-split', type=float, default=0.2,
                        help="Fraction of data to use for validation (default: 0.2)")
    args = parser.parse_args()

    convert(
        json_path=args.json,
        img_dir=args.img_dir,
        output_dir=args.output_dir,
        val_split=args.val_split
    )
