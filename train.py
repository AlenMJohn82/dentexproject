from ultralytics import YOLO
import argparse
import os

def main(data_yaml, project, name):
    # Load a pre-trained YOLOv8 nano model (baseline)
    model = YOLO("yolov8n.pt")

    results = model.train(
        data=data_yaml,
        epochs=50,
        imgsz=640,
        batch=16,
        project=project,
        name=name
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Baseline YOLOv8n training on DENTEX dataset")
    parser.add_argument('--data', default='yolo_dataset/data.yaml',
                        help="Path to data.yaml (default: yolo_dataset/data.yaml)")
    parser.add_argument('--project', default='yolo_runs',
                        help="Project directory for run outputs (default: yolo_runs)")
    parser.add_argument('--name', default='dentex_baseline',
                        help="Run name (default: dentex_baseline)")
    args = parser.parse_args()

    main(
        data_yaml=os.path.abspath(args.data),
        project=os.path.abspath(args.project),
        name=args.name
    )
