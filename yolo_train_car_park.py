# train_with_yaml.py
from ultralytics import YOLO
import os

def train_model():
    """Train YOLOv8 using the data.yaml configuration"""
    
    # Load pre-trained model
    model = YOLO('yolov8n.pt')
    
    # Train using the data.yaml config
    results = model.train(
        data='car_park_new/data.yaml',  # Point to your config file
        epochs=50,
        imgsz=640,
        batch=4,
        name='malaria_detector',
        augment=True,
        patience=100
    )
    
    print("✅ Training completed!")
    print(f"Model saved at: runs/detect/P_detector3/weights/best.pt")

    model = YOLO("runs/detect/P_detector/weights/best.pt")
    model.export(format="ncnn")

if __name__ == '__main__':
    # Verify data.yaml exists
    if not os.path.exists('car_park_new/data.yaml'):
        print("❌ Error: data/data.yaml not found!")
        print("Run: python scripts/create_data_yaml.py first")
    else:
        train_model()
