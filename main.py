import cv2
import torch
from ultralytics import YOLO

print("✅ OpenCV version:", cv2.__version__)
print("✅ Torch version:", torch.__version__)
print("✅ CUDA available:", torch.cuda.is_available())

# Quick YOLO test
model = YOLO("yolov8n.pt")  # nano model
results = model("https://ultralytics.com/images/bus.jpg")  # test on sample image
results.show()
