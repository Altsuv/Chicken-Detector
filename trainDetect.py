from ultralytics import YOLO
model = YOLO("YOLO26m.yaml")
model = YOLO("YOLO26m.pt")
model = YOLO("yolo26m.yaml").load("yolo26m.pt")

results = model.train(data="Chicken Detector/spicychickenpics/chicken.yaml", epochs=100, imgsz=640, batch=8, workers=2, device="cuda", close_mosaic=10)
