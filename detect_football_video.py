"""
detect_football_video.py — Visualizar detecciones del modelo YOLO entrenado
sobre el video corto_futbol.mp4, diferenciando equipos (blanco vs verde)
y dibujando los puntos clave del campo de fútbol.

Combina dos modelos:
  1. Detección de objetos (jugadores, balón, árbitro, portero)
  2. Detección de keypoints del campo (32 puntos clave del terreno)
"""

from ultralytics import YOLO
import cv2
import numpy as np

# ─── Configuración ────────────────────────────────────────────────────────────
MODEL_PATH = r"modelos_entrenados/modelo_deteccion_grande.pt"
KEYPOINT_MODEL_PATH = r"modelos_entrenados/modelo_de_pose_campo_grande.pt"  # Modelo de keypoints del campo
VIDEO_PATH = "corto_futbol.mp4"
OUTPUT_PATH = "corto_futbol_equipos_con_puntos_clave.mp4"
CONF_THRESH = 0.30
KP_CONF_THRESH = 0.30     # Confianza mínima para detección del campo

# --- Umbrales para detección de BLANCO (HSV) ---
#   Camiseta blanca ≈ RGB(230,230,235) → HSV bajo S, alto V
SAT_THRESHOLD = 50       # Saturación máxima para considerar píxel blanco
VAL_THRESHOLD = 170      # Brillo mínimo para considerar píxel blanco
WHITE_PCT_THRESH = 15.0  # % mínimo de píxeles blancos → equipo blanco

# --- Umbrales para detección de VERDE NEÓN (HSV) ---
#   Camiseta verde neón ≈ RGB(140,230,80) → HSV H≈45, S alto, V alto
#   El césped tiene H similar pero MENOR saturación y brillo que la camiseta neón
GREEN_HUE_LOW  = 35      # Hue mínimo (escala 0-179)
GREEN_HUE_HIGH = 70      # Hue máximo (no tan amplio, camiseta neón es ~45-55)
GREEN_SAT_MIN  = 80      # Saturación mínima ALTA → separa neón del césped
GREEN_VAL_MIN  = 150     # Brillo mínimo ALTO → solo el verde brillante neón
GREEN_PCT_THRESH = 10.0  # % mínimo de verde neón (bajo porque bbox tiene césped)

# Porcentaje de recorte interior del bbox para analizar solo la zona central
# (reduce el césped de fondo capturado en los bordes del bounding box)
BBOX_CROP_RATIO = 0.20   # Recorta 20% de cada borde

# Colores BGR para dibujar
COLOR_WHITE_TEAM = (255, 255, 255)   # Blanco
COLOR_GREEN_TEAM = (0, 200, 0)       # Verde
COLOR_BALL       = (0, 165, 255)     # Naranja
COLOR_GOALKEEPER = (0, 255, 255)     # Amarillo
COLOR_REFEREE    = (255, 0, 255)     # Magenta

# --- Estilo visual de keypoints del campo ---
KP_RADIUS = 6
KP_COLOR  = (0, 255, 255)            # Amarillo para keypoints visibles
KP_COLOR_LOW = (0, 0, 200)           # Rojo oscuro para baja confianza
CONF_KP_DRAW = 0.3                   # Confianza mínima para dibujar un keypoint
# ──────────────────────────────────────────────────────────────────────────────


def color_percentages(frame, x1, y1, x2, y2):
    """Calcula el % de píxeles blancos y verdes neón en la zona central del bbox."""
    # Recortar la zona central para reducir césped de fondo
    bw = x2 - x1
    bh = y2 - y1
    cx1 = x1 + int(bw * BBOX_CROP_RATIO)
    cx2 = x2 - int(bw * BBOX_CROP_RATIO)
    cy1 = y1 + int(bh * BBOX_CROP_RATIO)
    cy2 = y2 - int(bh * BBOX_CROP_RATIO)

    roi = frame[cy1:cy2, cx1:cx2]
    if roi.size == 0:
        return 0.0, 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    total_pixels = hsv.shape[0] * hsv.shape[1]

    # Blanco: saturación baja + brillo alto  (camiseta blanca RGB≈230,230,235)
    white_mask = (hsv[:, :, 1] < SAT_THRESHOLD) & (hsv[:, :, 2] > VAL_THRESHOLD)
    white_pct = float(np.count_nonzero(white_mask)) / total_pixels * 100.0

    # Verde neón: H 35-70, S>=80, V>=150  (camiseta neón RGB≈140,230,80)
    # Esto descarta el césped que tiene S~60-80 y V~100-140
    green_mask = (
        (hsv[:, :, 0] >= GREEN_HUE_LOW) &
        (hsv[:, :, 0] <= GREEN_HUE_HIGH) &
        (hsv[:, :, 1] >= GREEN_SAT_MIN) &
        (hsv[:, :, 2] >= GREEN_VAL_MIN)
    )
    green_pct = float(np.count_nonzero(green_mask)) / total_pixels * 100.0

    return white_pct, green_pct


def draw_box(frame, x1, y1, x2, y2, color, label, conf):
    """Dibuja un recuadro con etiqueta sobre el frame."""
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    text = f"{label} {conf:.0%}"
    font_scale = 0.28
    thickness = 1
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
    cv2.putText(frame, text, (x1 + 2, y1 - 3),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)


def draw_field_keypoints(frame, keypoints, conf_kps=None):
    """Dibuja los keypoints del campo sobre el frame (solo puntos, sin líneas)."""
    n_kps = keypoints.shape[0]

    for idx in range(n_kps):
        x, y = int(keypoints[idx][0]), int(keypoints[idx][1])
        if x == 0 and y == 0:
            continue
        conf = conf_kps[idx] if conf_kps is not None else 1.0
        if conf < CONF_KP_DRAW:
            continue
        color = KP_COLOR if conf >= CONF_KP_DRAW else KP_COLOR_LOW
        cv2.circle(frame, (x, y), KP_RADIUS, color, -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), KP_RADIUS, (0, 0, 0), 1, cv2.LINE_AA)


def main():
    # Cargar modelo de detección de objetos
    model = YOLO(MODEL_PATH)
    class_names = model.names  # {0:'ball', 1:'goalkeeper', 2:'player', 3:'referee'}
    print(f"Modelo de objetos cargado: {MODEL_PATH}")
    print(f"Clases: {class_names}")

    # Cargar modelo de keypoints del campo (si existe)
    import os
    kp_model = None
    if os.path.exists(KEYPOINT_MODEL_PATH):
        kp_model = YOLO(KEYPOINT_MODEL_PATH)
        print(f"Modelo de keypoints cargado: {KEYPOINT_MODEL_PATH}")
    else:
        print(f"AVISO: No se encontró {KEYPOINT_MODEL_PATH}")
        print("  Ejecuta primero: python train_yolo_field_keypoints.py")
        print("  El video se generará solo con detección de objetos.\n")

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

        # ── Inferencia de AMBOS modelos antes de dibujar ──────────────────
        # Se ejecutan primero las predicciones sobre el frame original,
        # para que los keypoints no contaminen la detección de objetos.
        results = model.predict(frame, conf=CONF_THRESH, verbose=False)[0]

        kp_detections = []
        if kp_model is not None:
            kp_results = kp_model.predict(frame, conf=KP_CONF_THRESH, verbose=False)[0]
            if kp_results.keypoints is not None and len(kp_results.keypoints) > 0:
                for kp_data in kp_results.keypoints:
                    kps = kp_data.xy[0].cpu().numpy() if len(kp_data.xy.shape) == 3 else kp_data.xy.cpu().numpy()
                    confs = kp_data.conf[0].cpu().numpy() if kp_data.conf is not None and len(kp_data.conf.shape) == 2 else None
                    kp_detections.append((kps, confs))

        # ── Dibujar: primero keypoints (debajo), luego objetos (encima) ──
        for kps, confs in kp_detections:
            draw_field_keypoints(frame, kps, confs)

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            cls_name = class_names[cls_id]

            if cls_name == "player":
                w_pct, g_pct = color_percentages(frame, x1, y1, x2, y2)
                # Prioridad 1: si verde >= 85% → equipo verde
                if g_pct >= GREEN_PCT_THRESH:
                    color = COLOR_GREEN_TEAM
                    label = f"Verde ({g_pct:.0f}%g {w_pct:.0f}%w)"
                # Prioridad 2: si blanco >= 15% → equipo blanco
                elif w_pct >= WHITE_PCT_THRESH:
                    color = COLOR_WHITE_TEAM
                    label = f"Blanco ({w_pct:.0f}%w {g_pct:.0f}%g)"
                else:
                    color = (200, 200, 200)
                    label = f"Jugador ({w_pct:.0f}%w {g_pct:.0f}%g)"
            elif cls_name == "ball":
                color = COLOR_BALL
                label = "Balon"
            elif cls_name == "goalkeeper":
                color = COLOR_GOALKEEPER
                label = "Portero"
            elif cls_name == "referee":
                color = COLOR_REFEREE
                label = "Arbitro"
            else:
                color = (200, 200, 200)
                label = cls_name

            draw_box(frame, x1, y1, x2, y2, color, label, conf)

        out.write(frame)

        if frame_num % 50 == 0 or frame_num == total:
            print(f"  Frame {frame_num}/{total}")

    cap.release()
    out.release()
    print(f"\nVideo con equipos diferenciados guardado en: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
