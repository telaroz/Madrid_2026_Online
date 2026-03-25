"""
detect_football_2d.py — Detección de objetos + homografía del campo de fútbol.

Genera:
  1. Video lado a lado: original con detecciones (izq) + vista 2D del campo (der)
  2. CSV con tracking frame a frame de cada objeto detectado.

Usa:
  - Modelo YOLO de detección de objetos (jugadores, balón, árbitro, portero)
  - Modelo YOLO pose para keypoints del campo (32 puntos)
  - Paquete `sports` de Roboflow para homografía y dibujo del campo 2D
  - Tracking nativo de YOLO (BoT-SORT) para IDs persistentes

Ejecución:
    python detect_football_2d.py
"""

import os
import csv
import numpy as np
import cv2
from ultralytics import YOLO
import supervision as sv
from sports.configs.soccer import SoccerPitchConfiguration
from sports.annotators.soccer import draw_pitch, draw_points_on_pitch
from sports.common.view import ViewTransformer

# ─── Configuración ────────────────────────────────────────────────────────────
MODEL_PATH = r"modelos_entrenados/modelo_deteccion_grande.pt"
KEYPOINT_MODEL_PATH = r"modelos_entrenados/modelo_de_pose_campo_grande.pt"
VIDEO_PATH = "video_manuel.mp4"
OUTPUT_PATH = "video_manuel_2d.mp4"
CSV_PATH = "tracking_data.csv"
CONF_THRESH = 0.30
KP_CONF_THRESH = 0.30

# --- Umbrales para clasificación de equipo (HSV) ---
SAT_THRESHOLD = 50
VAL_THRESHOLD = 170
WHITE_PCT_THRESH = 15.0

GREEN_HUE_LOW = 35
GREEN_HUE_HIGH = 70
GREEN_SAT_MIN = 80
GREEN_VAL_MIN = 150
GREEN_PCT_THRESH = 10.0

BBOX_CROP_RATIO = 0.20

# --- Colores BGR para dibujar ---
COLOR_WHITE_TEAM = (255, 255, 255)
COLOR_GREEN_TEAM = (0, 200, 0)
COLOR_BALL = (0, 165, 255)
COLOR_GOALKEEPER = (0, 255, 255)
COLOR_REFEREE = (255, 0, 255)

# Colores supervision.Color para el campo 2D
SV_COLOR_WHITE = sv.Color.from_rgb_tuple((255, 255, 255))
SV_COLOR_GREEN = sv.Color.from_rgb_tuple((0, 200, 0))
SV_COLOR_BALL = sv.Color.from_rgb_tuple((0, 165, 255))
SV_COLOR_GOALKEEPER = sv.Color.from_rgb_tuple((0, 255, 255))
SV_COLOR_REFEREE = sv.Color.from_rgb_tuple((255, 0, 255))
SV_COLOR_UNKNOWN = sv.Color.from_rgb_tuple((200, 200, 200))

# Keypoints del campo
KP_RADIUS = 4
KP_COLOR = (0, 255, 255)
CONF_KP_DRAW = 0.3

# Escala del campo 2D
PITCH_SCALE = 0.1
PITCH_PADDING = 50

# Dimensiones reales del campo (para expresar compacidad en metros)
FIELD_LENGTH_METERS = 105.0  # eje X: longitud del campo
FIELD_WIDTH_METERS  = 68.0   # eje Y: ancho del campo

# ─── Mapping: Roboflow keypoint index → SoccerPitchConfiguration vertex index ─
# Verificado mediante simetría flip_idx: kp_i mapea directamente a config vertex i
# (el índice del keypoint en el dataset == el índice del vértice en la config)
ROBOFLOW_TO_CONFIG = list(range(32))  # Identidad: kp_i → vertex i
# ──────────────────────────────────────────────────────────────────────────────


def color_percentages(frame, x1, y1, x2, y2):
    """Calcula el % de píxeles blancos y verdes neón en la zona central del bbox."""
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

    white_mask = (hsv[:, :, 1] < SAT_THRESHOLD) & (hsv[:, :, 2] > VAL_THRESHOLD)
    white_pct = float(np.count_nonzero(white_mask)) / total_pixels * 100.0

    green_mask = (
        (hsv[:, :, 0] >= GREEN_HUE_LOW)
        & (hsv[:, :, 0] <= GREEN_HUE_HIGH)
        & (hsv[:, :, 1] >= GREEN_SAT_MIN)
        & (hsv[:, :, 2] >= GREEN_VAL_MIN)
    )
    green_pct = float(np.count_nonzero(green_mask)) / total_pixels * 100.0

    return white_pct, green_pct


def classify_team(frame, x1, y1, x2, y2):
    """Clasifica un jugador como 'blanco', 'verde' o 'desconocido'."""
    w_pct, g_pct = color_percentages(frame, x1, y1, x2, y2)
    if g_pct >= GREEN_PCT_THRESH:
        return "verde", COLOR_GREEN_TEAM, SV_COLOR_GREEN, w_pct, g_pct
    elif w_pct >= WHITE_PCT_THRESH:
        return "blanco", COLOR_WHITE_TEAM, SV_COLOR_WHITE, w_pct, g_pct
    else:
        return "desconocido", (200, 200, 200), SV_COLOR_UNKNOWN, w_pct, g_pct


def draw_box(frame, x1, y1, x2, y2, color, label, conf):
    """Dibuja un recuadro con etiqueta (tamaño reducido)."""
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    text = f"{label} {conf:.0%}"
    font_scale = 0.28
    thickness = 1
    (tw, th), _ = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
    cv2.putText(
        frame,
        text,
        (x1 + 2, y1 - 3),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (0, 0, 0),
        thickness,
        cv2.LINE_AA,
    )


def draw_field_keypoints(frame, keypoints, conf_kps=None):
    """Dibuja los keypoints del campo sobre el frame."""
    n_kps = keypoints.shape[0]
    for idx in range(n_kps):
        x, y = int(keypoints[idx][0]), int(keypoints[idx][1])
        if x == 0 and y == 0:
            continue
        conf = conf_kps[idx] if conf_kps is not None else 1.0
        if conf < CONF_KP_DRAW:
            continue
        cv2.circle(frame, (x, y), KP_RADIUS, KP_COLOR, -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), KP_RADIUS, (0, 0, 0), 1, cv2.LINE_AA)


def build_view_transformer(keypoints, conf_kps, config):
    """
    Construye un ViewTransformer a partir de los keypoints detectados.
    Solo usa keypoints con confianza suficiente.
    Retorna (ViewTransformer, éxito) o (None, False) si no hay suficientes puntos.
    """
    src_points = []
    dst_points = []

    n_kps = keypoints.shape[0]
    for kp_idx in range(min(n_kps, 32)):
        x, y = float(keypoints[kp_idx][0]), float(keypoints[kp_idx][1])
        if x == 0 and y == 0:
            continue
        conf = conf_kps[kp_idx] if conf_kps is not None else 1.0
        if conf < CONF_KP_DRAW:
            continue

        config_idx = ROBOFLOW_TO_CONFIG[kp_idx]
        pitch_x, pitch_y = config.vertices[config_idx]

        src_points.append([x, y])
        dst_points.append([pitch_x, pitch_y])

    if len(src_points) < 4:
        return None, False

    src = np.array(src_points, dtype=np.float32)
    dst = np.array(dst_points, dtype=np.float32)

    try:
        transformer = ViewTransformer(source=src, target=dst)
        return transformer, True
    except Exception:
        return None, False


def get_foot_points(boxes_xyxy):
    """Obtiene el punto inferior central de cada bounding box (posición del pie)."""
    foot_points = []
    for box in boxes_xyxy:
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2
        foot_points.append([cx, y2])
    return np.array(foot_points, dtype=np.float32)


def draw_compactness_on_pitch(pitch_frame, team_pitch_x, pitch_config, compactness_cum):
    """
    Por cada equipo (verde/blanco), dibuja en el campo 2D:
      - Dos líneas verticales paralelas a la línea de fondo:
          la del jugador más atrasado (min X) y la del más adelantado (max X).
      - Texto con la compacidad del fotograma en metros.
      - Texto con el promedio acumulado en metros.

    Solo se muestran equipos con al menos 2 jugadores detectados en ese frame.
    compactness_cum se modifica in-place para acumular el promedio.
    """
    teams_info = [
        ("verde",  (0, 210, 0),     (0, 255, 100)),   # (team, line_bgr, text_bgr)
        ("blanco", (180, 180, 180), (230, 230, 230)),
    ]
    y_offset = 18

    for team_name, line_color, text_color in teams_info:
        positions = team_pitch_x.get(team_name, [])
        if len(positions) < 2:
            continue

        min_x = min(positions)
        max_x = max(positions)

        # Convertir coordenadas del campo a píxeles del campo 2D
        px_min = int(min_x * PITCH_SCALE + PITCH_PADDING)
        px_max = int(max_x * PITCH_SCALE + PITCH_PADDING)
        top_y  = PITCH_PADDING
        bot_y  = int(pitch_config.width * PITCH_SCALE + PITCH_PADDING)

        # Líneas: borde negro grueso + color fino encima
        cv2.line(pitch_frame, (px_min, top_y), (px_min, bot_y), (0, 0, 0), 3)
        cv2.line(pitch_frame, (px_max, top_y), (px_max, bot_y), (0, 0, 0), 3)
        cv2.line(pitch_frame, (px_min, top_y), (px_min, bot_y), line_color, 2)
        cv2.line(pitch_frame, (px_max, top_y), (px_max, bot_y), line_color, 2)

        # Compacidad en metros (fracción de la longitud real del campo)
        compactness_m = (max_x - min_x) / pitch_config.length * FIELD_LENGTH_METERS

        # Actualizar promedio acumulado
        compactness_cum[team_name]["sum"]   += compactness_m
        compactness_cum[team_name]["count"] += 1
        cum_avg_m = (
            compactness_cum[team_name]["sum"]
            / compactness_cum[team_name]["count"]
        )

        # Texto con fondo oscuro para legibilidad
        team_label = "Verde" if team_name == "verde" else "Blanco"
        text = f"[{team_label}] compac: {compactness_m:.1f}m | prom: {cum_avg_m:.1f}m"
        fs = 0.38
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        cv2.rectangle(
            pitch_frame,
            (4, y_offset - th - 3),
            (4 + tw + 6, y_offset + 3),
            (20, 20, 20),
            -1,
        )
        cv2.putText(
            pitch_frame, text, (7, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX, fs, text_color, 1, cv2.LINE_AA,
        )
        y_offset += th + 10


def main():
    # ── Cargar modelos ────────────────────────────────────────────────────
    model = YOLO(MODEL_PATH)
    class_names = model.names
    print(f"Modelo de objetos: {MODEL_PATH}")
    print(f"Clases: {class_names}")

    kp_model = None
    if os.path.exists(KEYPOINT_MODEL_PATH):
        kp_model = YOLO(KEYPOINT_MODEL_PATH)
        print(f"Modelo de keypoints: {KEYPOINT_MODEL_PATH}")
    else:
        print(f"AVISO: No se encontró {KEYPOINT_MODEL_PATH}")
        print("  El video se generará sin vista 2D.\n")

    # ── Configuración del campo ───────────────────────────────────────────
    pitch_config = SoccerPitchConfiguration()

    # Generar imagen base del campo 2D
    pitch_2d_base = draw_pitch(
        config=pitch_config,
        padding=PITCH_PADDING,
        scale=PITCH_SCALE,
    )
    pitch_h, pitch_w = pitch_2d_base.shape[:2]
    print(f"Campo 2D: {pitch_w}x{pitch_h}")

    # No se necesita tracker externo — se usa model.track() de YOLO

    # ── Abrir video ───────────────────────────────────────────────────────
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Error: no se pudo abrir {VIDEO_PATH}")
        return

    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {vid_w}x{vid_h} @ {fps:.1f} fps — {total} frames")

    # Escalar el campo 2D para que tenga la misma altura que el video
    scale_factor = vid_h / pitch_h
    scaled_pitch_w = int(pitch_w * scale_factor)
    scaled_pitch_h = vid_h

    # Video de salida: original + campo 2D lado a lado
    out_w = vid_w + scaled_pitch_w
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (out_w, vid_h))

    # ── CSV de tracking ───────────────────────────────────────────────────
    csv_file = open(CSV_PATH, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(
        [
            "frame",
            "tracker_id",
            "class",
            "team",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
            "foot_x",
            "foot_y",
            "pitch_x",
            "pitch_y",
        ]
    )

    print(f"\nProcesando {total} frames...")
    print(f"  Video salida: {OUTPUT_PATH} ({out_w}x{vid_h})")
    print(f"  CSV salida:   {CSV_PATH}")

    # Acumuladores para el promedio de compacidad a lo largo del tiempo
    compactness_cum = {
        "verde":  {"sum": 0.0, "count": 0},
        "blanco": {"sum": 0.0, "count": 0},
    }

    frame_num = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_num += 1

        # ── Inferencia: detección con tracking nativo de YOLO ──────────
        det_results = model.track(
            frame, conf=CONF_THRESH, persist=True, verbose=False
        )[0]

        kp_detections = []
        if kp_model is not None:
            kp_results = kp_model.predict(
                frame, conf=KP_CONF_THRESH, verbose=False
            )[0]
            if kp_results.keypoints is not None and len(kp_results.keypoints) > 0:
                for kp_data in kp_results.keypoints:
                    kps = (
                        kp_data.xy[0].cpu().numpy()
                        if len(kp_data.xy.shape) == 3
                        else kp_data.xy.cpu().numpy()
                    )
                    confs = (
                        kp_data.conf[0].cpu().numpy()
                        if kp_data.conf is not None
                        and len(kp_data.conf.shape) == 2
                        else None
                    )
                    kp_detections.append((kps, confs))

        # ── Construir homografía ──────────────────────────────────────
        transformer = None
        if kp_detections:
            kps, confs = kp_detections[0]  # Usar la primera detección de campo
            transformer, ok_tf = build_view_transformer(kps, confs, pitch_config)

        # ── Procesar detecciones YOLO directamente ────────────────────
        annotated = frame.copy()

        # Dibujar keypoints del campo
        for kps, confs in kp_detections:
            draw_field_keypoints(annotated, kps, confs)

        # Listas para el campo 2D
        pitch_points_list = []
        pitch_colors_list = []

        # Posiciones X en el campo por equipo (excluye porteros) — para compacidad
        team_pitch_x = {"verde": [], "blanco": []}

        # Obtener boxes directamente del modelo YOLO
        boxes = det_results.boxes
        if boxes is not None and len(boxes) > 0:
            boxes_xyxy = boxes.xyxy.cpu().numpy()
            foot_pts = get_foot_points(boxes_xyxy)

            # Transformar pies al campo 2D
            pitch_coords = None
            if transformer is not None and len(foot_pts) > 0:
                try:
                    pitch_coords = transformer.transform_points(foot_pts)
                except Exception:
                    pitch_coords = None

            for i in range(len(boxes)):
                x1, y1, x2, y2 = map(int, boxes.xyxy[i].cpu().numpy())
                conf = float(boxes.conf[i])
                cls_id = int(boxes.cls[i])
                # Tracker ID nativo de YOLO (model.track con persist=True)
                tracker_id = int(boxes.id[i]) if boxes.id is not None else -1
                cls_name = class_names.get(cls_id, "unknown")

                team = ""
                sv_color = SV_COLOR_UNKNOWN

                if cls_name == "player":
                    team, color, sv_color, w_pct, g_pct = classify_team(
                        frame, x1, y1, x2, y2
                    )
                    label = f"#{tracker_id} {team.capitalize()}"
                elif cls_name == "ball":
                    color = COLOR_BALL
                    sv_color = SV_COLOR_BALL
                    team = "balon"
                    label = "Balon"
                elif cls_name == "goalkeeper":
                    color = COLOR_GOALKEEPER
                    sv_color = SV_COLOR_GOALKEEPER
                    team = "portero"
                    label = f"#{tracker_id} Portero"
                elif cls_name == "referee":
                    color = COLOR_REFEREE
                    sv_color = SV_COLOR_REFEREE
                    team = "arbitro"
                    label = f"#{tracker_id} Arbitro"
                else:
                    color = (200, 200, 200)
                    label = cls_name

                draw_box(annotated, x1, y1, x2, y2, color, label, conf)

                # Coordenadas en el campo 2D
                px, py = -1.0, -1.0
                if pitch_coords is not None and i < len(pitch_coords):
                    px, py = float(pitch_coords[i][0]), float(pitch_coords[i][1])
                    if 0 <= px <= pitch_config.length and 0 <= py <= pitch_config.width:
                        pitch_points_list.append([px, py])
                        pitch_colors_list.append(sv_color)
                        # Recopilar para compacidad (solo jugadores, no porteros)
                        if cls_name == "player" and team in ("verde", "blanco"):
                            team_pitch_x[team].append(px)

                # Punto del pie
                fx, fy = float(foot_pts[i][0]), float(foot_pts[i][1])

                # Escribir al CSV
                csv_writer.writerow(
                    [
                        frame_num,
                        tracker_id,
                        cls_name,
                        team,
                        f"{conf:.3f}",
                        x1,
                        y1,
                        x2,
                        y2,
                        f"{fx:.1f}",
                        f"{fy:.1f}",
                        f"{px:.1f}",
                        f"{py:.1f}",
                    ]
                )

        # ── Dibujar campo 2D ─────────────────────────────────────────
        pitch_frame = pitch_2d_base.copy()

        if pitch_points_list:
            # Dibujar cada punto con su color
            for pt, clr in zip(pitch_points_list, pitch_colors_list):
                pitch_frame = draw_points_on_pitch(
                    config=pitch_config,
                    xy=np.array([pt], dtype=np.float32),
                    face_color=clr,
                    edge_color=sv.Color.from_rgb_tuple((0, 0, 0)),
                    radius=8,
                    thickness=2,
                    padding=PITCH_PADDING,
                    scale=PITCH_SCALE,
                    pitch=pitch_frame,
                )

        # Compacidad táctica por equipo
        draw_compactness_on_pitch(
            pitch_frame, team_pitch_x, pitch_config, compactness_cum
        )

        # Escalar campo 2D al tamaño del video
        pitch_resized = cv2.resize(pitch_frame, (scaled_pitch_w, scaled_pitch_h))

        # Componer lado a lado
        side_by_side = np.zeros((vid_h, out_w, 3), dtype=np.uint8)
        side_by_side[:, :vid_w] = annotated
        side_by_side[:, vid_w:] = pitch_resized

        out.write(side_by_side)

        if frame_num % 50 == 0 or frame_num == total:
            print(f"  Frame {frame_num}/{total}")

    cap.release()
    out.release()
    csv_file.close()
    print(f"\nVideo lado a lado guardado en: {OUTPUT_PATH}")
    print(f"Datos de tracking guardados en: {CSV_PATH}")


if __name__ == "__main__":
    main()
