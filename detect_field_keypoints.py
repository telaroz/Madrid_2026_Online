"""
detect_field_keypoints.py — Detectar puntos clave del campo de fútbol en un
video usando un modelo YOLO26-pose entrenado con keypoints del campo.

Este script es independiente: solo dibuja los 32 keypoints del campo sobre
cada frame del video de entrada.

Uso:
    python detect_field_keypoints.py

Requiere haber entrenado previamente con train_yolo_field_keypoints.py
(o ajustar KEYPOINT_MODEL_PATH al modelo correcto).
"""

from ultralytics import YOLO
import cv2
import numpy as np

# ─── Configuración ────────────────────────────────────────────────────────────
KEYPOINT_MODEL_PATH = r"field_keypoints_train\weights\best.pt"
VIDEO_PATH = "corto_futbol.mp4"
OUTPUT_PATH = "corto_futbol_keypoints.mp4"
CONF_THRESH = 0.30

# Estilo visual de los keypoints
KP_RADIUS = 6
KP_COLOR  = (0, 255, 255)     # Amarillo (BGR)
KP_COLOR_INVISIBLE = (0, 0, 200)  # Rojo oscuro para keypoints de baja confianza
CONF_KP_THRESH = 0.3          # Confianza mínima para dibujar un keypoint
# ──────────────────────────────────────────────────────────────────────────────


def draw_keypoints(frame, keypoints, conf_kps=None):
    """Dibuja los keypoints sobre el frame (solo puntos, sin líneas)."""
    n_kps = keypoints.shape[0]

    for idx in range(n_kps):
        x, y = int(keypoints[idx][0]), int(keypoints[idx][1])
        if x == 0 and y == 0:
            continue

        conf = conf_kps[idx] if conf_kps is not None else 1.0
        if conf < CONF_KP_THRESH:
            color = KP_COLOR_INVISIBLE
        else:
            color = KP_COLOR

        cv2.circle(frame, (x, y), KP_RADIUS, color, -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), KP_RADIUS, (0, 0, 0), 1, cv2.LINE_AA)

        # Etiqueta con índice del keypoint
        cv2.putText(frame, str(idx), (x + 8, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    model = YOLO(KEYPOINT_MODEL_PATH)
    print(f"Modelo cargado: {KEYPOINT_MODEL_PATH}")
    print(f"Clases: {model.names}")

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Error: no se pudo abrir {VIDEO_PATH}")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {w}x{h} @ {fps:.1f} fps — {total} frames")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (w, h))

    frame_num = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_num += 1

        results = model.predict(frame, conf=CONF_THRESH, verbose=False)[0]

        # YOLO pose devuelve keypoints en results.keypoints
        if results.keypoints is not None and len(results.keypoints) > 0:
            for kp_data in results.keypoints:
                # kp_data.xy  → (N, 32, 2)  coordenadas x,y
                # kp_data.conf → (N, 32)    confianza por keypoint
                kps = kp_data.xy[0].cpu().numpy() if len(kp_data.xy.shape) == 3 else kp_data.xy.cpu().numpy()
                confs = kp_data.conf[0].cpu().numpy() if kp_data.conf is not None and len(kp_data.conf.shape) == 2 else None
                draw_keypoints(frame, kps, confs)

        out.write(frame)

        if frame_num % 50 == 0 or frame_num == total:
            print(f"  Frame {frame_num}/{total}")

    cap.release()
    out.release()
    print(f"\nVideo con keypoints del campo guardado en: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
