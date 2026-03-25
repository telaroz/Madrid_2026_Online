"""
train_yolo_football.py — Descarga dataset de Roboflow y entrena YOLOn (nano)
para detección de objetos en fútbol.

Pasos:
  1. Descarga el dataset desde Roboflow en formato yolo26
  2. Entrena un modelo YOLO11n (nano) con el dataset descargado
  3. Guarda los resultados en runs/detect/football_train/
"""

import os
from multiprocessing import freeze_support


def main():
    # ── Paso 1: Descargar dataset de Roboflow ─────────────────────────────────
    print("=" * 60)
    print("PASO 1: Descargando dataset de Roboflow...")
    print("=" * 60)

    from roboflow import Roboflow

    rf = Roboflow(api_key="FXIeXnNL8ev041P7TS0S")
    project = rf.workspace("madrid-zcslf").project("football-players-detection-3zvbc-keb4z")
    version = project.version(1)
    dataset = version.download("yolov11")

    print(f"\nDataset descargado en: {dataset.location}")

    # ── Paso 2: Entrenar modelo YOLO nano ─────────────────────────────────────
    print("\n" + "=" * 60)
    print("PASO 2: Entrenando modelo YOLO11n (nano)...")
    print("=" * 60)

    from ultralytics import YOLO

    # Usar el data.yaml del dataset descargado
    data_yaml = os.path.join(dataset.location, "data.yaml")
    print(f"Archivo de configuración: {data_yaml}")

    # Cargar modelo YOLO11 nano pre-entrenado
    model = YOLO("yolo26l.pt")

    # Entrenar
    results = model.train(
        data=data_yaml,
        epochs=100,
        imgsz=640,
        batch=16,
        name="football_train",
        patience=10,
        device=0,
        workers=2,
        verbose=True,
    )

    print("\n" + "=" * 60)
    print("ENTRENAMIENTO COMPLETADO")
    print(f"Resultados en: runs/detect/football_train/")
    print(f"Mejor modelo : runs/detect/football_train/weights/best.pt")
    print("=" * 60)

    # ── Paso 3: Validar el modelo entrenado ───────────────────────────────────
    print("\n" + "=" * 60)
    print("PASO 3: Validando modelo...")
    print("=" * 60)

    metrics = model.val()
    print(f"\nmAP50   : {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    freeze_support()
    main()
