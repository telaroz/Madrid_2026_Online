"""
train_yolo_field_keypoints.py — Descarga dataset de Roboflow (puntos clave
del campo de fútbol) y entrena un modelo YOLO26 pose para detectarlos.

El dataset "football-field-detection" tiene 1 clase ("pitch") con 32 keypoints
que representan las intersecciones y puntos clave de las líneas del campo.

Formato de anotación (YOLOv8-pose, compatible con YOLO26-pose):
  class_id cx cy w h  kp1_x kp1_y kp1_vis  kp2_x kp2_y kp2_vis  ...  kp32_x kp32_y kp32_vis

Esto es idéntico al formato que espera YOLO26 para tareas de pose/keypoint.
"""

import os
from multiprocessing import freeze_support


def main():
    # ── Paso 1: Descargar dataset de Roboflow ─────────────────────────────────
    print("=" * 60)
    print("PASO 1: Descargando dataset de keypoints de campo...")
    print("=" * 60)

    from roboflow import Roboflow

    rf = Roboflow(api_key="FXIeXnNL8ev041P7TS0S")
    project = rf.workspace("madrid-zcslf").project(
        "football-field-detection-f07vi-wjrar"
    )
    version = project.version(1)

    # Formato yolov8 = mismo formato keypoint que usa YOLO26-pose
    dataset = version.download("yolov8")
    print(f"\nDataset descargado en: {dataset.location}")

    # ── Paso 2: Verificar data.yaml ───────────────────────────────────────────
    data_yaml = os.path.join(dataset.location, "data.yaml")
    print(f"Archivo de configuración: {data_yaml}")

    # Leer y mostrar configuración
    with open(data_yaml, "r") as f:
        print("\n--- data.yaml ---")
        print(f.read())
        print("-----------------")

    # ── Paso 3: Entrenar modelo YOLO26 pose ───────────────────────────────────
    print("\n" + "=" * 60)
    print("PASO 2: Entrenando modelo YOLO26n-pose para keypoints de campo...")
    print("=" * 60)

    from ultralytics import YOLO

    # Cargar modelo YOLO26 nano pose pre-entrenado
    # yolo26n-pose.pt entrena más rápido; usa yolo26l-pose.pt para más precisión
    model = YOLO("yolo26n-pose.pt")

    results = model.train(
        data=data_yaml,
        epochs=25,
        imgsz=640,
        batch=16,
        name="field_keypoints_train",
        patience=10,
        device=0,
        workers=2,
        verbose=True,
    )

    print("\n" + "=" * 60)
    print("ENTRENAMIENTO COMPLETADO")
    print(f"Resultados en: runs/pose/field_keypoints_train/")
    print(f"Mejor modelo : runs/pose/field_keypoints_train/weights/best.pt")
    print("=" * 60)


if __name__ == "__main__":
    freeze_support()
    main()
