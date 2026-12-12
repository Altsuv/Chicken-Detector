from ultralytics import YOLO
model = YOLO("YOLO26n-seg.yaml")
model = YOLO("YOLO26n-seg.pt")
model = YOLO("yolo26n-seg.yaml").load("yolo26n-seg.pt")

results = model.train(data="Chicken Detector/fragmentchickenpics/Segmchicken.yaml", epochs=100, imgsz=640, batch=8, workers=2, device="cuda", close_mosaic=10)