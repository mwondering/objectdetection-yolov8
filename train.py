from ultralytics import YOLO

# Load a model
model = YOLO("yolov8n.pt")  # load a pretrained model (recommended for training)

# Train the model
# data="VOC.yaml" uses the standard VOC dataset and handles automatic download
results = model.train(data="VOC.yaml", epochs=100, imgsz=640)
