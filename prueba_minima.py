from ultralytics import YOLO
modelo = YOLO("yolov8x-pose.pt")
modelo("Captura.png", save=True)
