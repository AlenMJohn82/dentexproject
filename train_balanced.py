from ultralytics import YOLO
import argparse
import os

def main(data_yaml, project, name):
    # Use YOLOv8m for better capacity with small medical lesions
    model = YOLO("yolov8m.pt")

    results = model.train(
        data=data_yaml,
        epochs=300,             # Longer training for full convergence
        patience=50,            # Early stopping patience
        imgsz=1024,             # Higher resolution to see tiny lesions
        batch=8,                # Smaller batch to fit larger image + model in memory
        hsv_h=0.015,            # Hue augmentation
        hsv_s=0.7,              # Saturation augmentation
        hsv_v=0.4,              # Value/Brightness augmentation (important for X-rays)
        degrees=10.0,           # Slight rotation
        translate=0.1,          # Image translation
        scale=0.5,              # Image scaling
        shear=2.0,              # Slight shear
        perspective=0.0005,     # Tiny perspective change
        flipud=0.0,             # Do NOT flip up-down (teeth have fixed top/bottom)
        fliplr=0.5,             # Flip left-right (left/right dental arches are symmetric)
        mosaic=1.0,             # Mosaic augmentation
        mixup=0.2,              # Mix images to smooth class distribution imbalance
        copy_paste=0.2,         # Copy small lesions and paste to other images
        project=project,
        name=name
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Optimized YOLOv8m training on DENTEX dataset (300 epochs, 1024px)"
    )
    parser.add_argument('--data', default='yolo_dataset/data.yaml',
                        help="Path to data.yaml (default: yolo_dataset/data.yaml)")
    parser.add_argument('--project', default='yolo_runs',
                        help="Project directory for run outputs (default: yolo_runs)")
    parser.add_argument('--name', default='dentex_balanced_m',
                        help="Run name (default: dentex_balanced_m)")
    args = parser.parse_args()

    main(
        data_yaml=os.path.abspath(args.data),
        project=os.path.abspath(args.project),
        name=args.name
    )
