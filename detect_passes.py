"""
detect_passes.py — Detección de pases y pierna utilizada.

Lógica:
  1. Se usa el modelo de detección (con tracking) para obtener posiciones
     de jugadores y balón en cada frame.
  2. Para cada jugador se mantiene una máquina de estados:
       idle  →  contact  →  pass
     - "contact": la distancia entre el centro del balón y el pie
       (centro inferior del bbox del jugador) es < CONTACT_THRESH_PX.
     - "pass": el jugador estaba en contacto y el balón se aleja
       superando PASS_THRESH_PX. Eso es un pase.
  3. En el momento de pase, se usa el modelo de pose (yolov8-pose, COCO 17 kp)
     para determinar cuál tobillo estaba más cerca del balón → esa pierna
     fue la que pateó.
  4. La anotación se muestra sobre el jugador durante PASS_DISPLAY_FRAMES.

Ejecución:
    python detect_passes.py
"""

import os
import math
import numpy as np
import cv2
from ultralytics import YOLO

# ─── Configuración ─────────────────────────────────────────────────────────────
DETECTION_MODEL_PATH = r"modelos_entrenados/modelo_deteccion_grande.pt"
POSE_MODEL_PATH      = r"yolo26x-pose.pt"   # COCO 17 keypoints (tobillo idx 15,16)
VIDEO_PATH           = "corto_futbol.mp4"
OUTPUT_PATH          = "corto_futbol_pases.mp4"

CONF_THRESH          = 0.30
POSE_CONF_THRESH     = 0.30

# ── Umbrales de pase (píxeles en imagen) ──────────────────────────────────────
# Distancia del centro del balón al pie del jugador para "contacto"
CONTACT_THRESH_PX = 90
# Distancia a la que el balón ya se considera "lejos" después del contacto
PASS_THRESH_PX    = 120
# Mínimo de frames en contacto para que cuente como intención real (evita falsos)
MIN_CONTACT_FRAMES = 2
# Cuántos frames se mantiene visible la anotación del pase
PASS_DISPLAY_FRAMES = 90
# Cooldown mínimo en frames entre pases del mismo jugador (evita dobles)
PASS_COOLDOWN_FRAMES = 30

# ── Índices COCO der tobillos ─────────────────────────────────────────────────
# COCO keypoints:
#   11: cadera_izq  12: cadera_der
#   13: rodilla_izq 14: rodilla_der
#   15: tobillo_izq 16: tobillo_der
LEFT_ANKLE_IDX  = 15
RIGHT_ANKLE_IDX = 16
KP_CONF_MIN     = 0.15   # confianza mínima para usar un keypoint de tobillo

# ── Colores BGR ────────────────────────────────────────────────────────────────
COLOR_BALL         = (0, 165, 255)    # naranja
COLOR_CONTACT_RING = (0, 255, 255)    # amarillo  — cuando hay contacto
COLOR_PASS_BOX     = (255, 180, 0)    # azul claro — etiqueta de pase
COLOR_ANKLE_USED   = (0, 80, 255)     # rojo       — tobillo que pateó
COLOR_ANKLE_OTHER  = (200, 200, 200)  # gris       — otro tobillo

# ── Esqueleto COCO-17 ─────────────────────────────────────────────────────────
# Pares de keypoints que forman los huesos del esqueleto:
# 0:nariz  1:ojo_izq  2:ojo_der  3:oreja_izq  4:oreja_der
# 5:hombro_izq  6:hombro_der  7:codo_izq  8:codo_der
# 9:mano_izq  10:mano_der  11:cadera_izq  12:cadera_der
# 13:rodilla_izq  14:rodilla_der  15:tobillo_izq  16:tobillo_der
SKELETON_CONNECTIONS = [
    (5, 6),   # hombros
    (5, 7),   (7, 9),    # brazo izq
    (6, 8),   (8, 10),   # brazo der
    (5, 11),  (6, 12),   # tronco
    (11, 12),            # caderas
    (11, 13), (13, 15),  # pierna izq
    (12, 14), (14, 16),  # pierna der
    (0, 5),   (0, 6),    # cuello
]

# ── Color de equipo ────────────────────────────────────────────────────────────
SAT_THRESHOLD   = 50
VAL_THRESHOLD   = 170
WHITE_PCT_THRESH = 15.0
GREEN_HUE_LOW   = 35
GREEN_HUE_HIGH  = 70
GREEN_SAT_MIN   = 80
GREEN_VAL_MIN   = 150
GREEN_PCT_THRESH = 10.0
BBOX_CROP_RATIO  = 0.20

COLOR_WHITE_TEAM = (230, 230, 230)
COLOR_GREEN_TEAM = (0, 210, 0)
COLOR_UNKNOWN    = (160, 160, 160)


# ─── Helpers de color ──────────────────────────────────────────────────────────

def color_percentages(frame, x1, y1, x2, y2):
    bw, bh = x2 - x1, y2 - y1
    cx1 = x1 + int(bw * BBOX_CROP_RATIO)
    cx2 = x2 - int(bw * BBOX_CROP_RATIO)
    cy1 = y1 + int(bh * BBOX_CROP_RATIO)
    cy2 = y2 - int(bh * BBOX_CROP_RATIO)
    roi = frame[cy1:cy2, cx1:cx2]
    if roi.size == 0:
        return 0.0, 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    n = hsv.shape[0] * hsv.shape[1]
    w = float(np.count_nonzero(
        (hsv[:, :, 1] < SAT_THRESHOLD) & (hsv[:, :, 2] > VAL_THRESHOLD)
    )) / n * 100.0
    g = float(np.count_nonzero(
        (hsv[:, :, 0] >= GREEN_HUE_LOW) & (hsv[:, :, 0] <= GREEN_HUE_HIGH)
        & (hsv[:, :, 1] >= GREEN_SAT_MIN) & (hsv[:, :, 2] >= GREEN_VAL_MIN)
    )) / n * 100.0
    return w, g


def classify_team(frame, x1, y1, x2, y2):
    w, g = color_percentages(frame, x1, y1, x2, y2)
    if g >= GREEN_PCT_THRESH:
        return "Verde",  COLOR_GREEN_TEAM
    if w >= WHITE_PCT_THRESH:
        return "Blanco", COLOR_WHITE_TEAM
    return "?", COLOR_UNKNOWN


# ─── Helpers de geometría ──────────────────────────────────────────────────────

def bbox_foot(x1, y1, x2, y2):
    """Centro inferior del bounding box (posición del pie)."""
    return ((x1 + x2) / 2.0, float(y2))


def bbox_center(x1, y1, x2, y2):
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def dist2d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def iou(a, b):
    """IoU entre dos cajas [x1,y1,x2,y2]."""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    if inter == 0:
        return 0.0
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


# ─── Dibujo ────────────────────────────────────────────────────────────────────

def draw_box_labeled(frame, x1, y1, x2, y2, color, label, conf):
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    text = f"{label} {conf:.0%}"
    fs, th_line = 0.30, 1
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th_line)
    cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
    cv2.putText(frame, text, (x1 + 2, y1 - 3),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th_line, cv2.LINE_AA)


def draw_pass_annotation(frame, x1, y1, x2, y2, leg_str, team_color):
    """
    Dibuja encima del bbox una etiqueta destacada con la pierna usada.
    Background llamativo para distinguirlo de la etiqueta normal.
    """
    label = f"PASE  {leg_str}"
    fs, th_line = 0.48, 1
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th_line)
    pad = 5
    bx1 = x1
    by1 = y1 - th - pad * 2 - 20   # encima del bbox, con espacio
    bx2 = bx1 + tw + pad * 2
    by2 = by1 + th + pad * 2
    # Marco exterior negro
    cv2.rectangle(frame, (bx1 - 1, by1 - 1), (bx2 + 1, by2 + 1), (0, 0, 0), -1)
    # Fondo con color del equipo
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), team_color, -1)
    cv2.putText(frame, label, (bx1 + pad, by2 - pad),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th_line + 1, cv2.LINE_AA)


def draw_pose_skeleton(frame, kps, confs, team_color, kicking_leg=None):
    """
    Dibuja el esqueleto COCO-17 completo sobre el frame.
    kps   : ndarray (17, 2)
    confs : ndarray (17,)
    team_color : color BGR del equipo (para las conexiones del cuerpo)
    kicking_leg: 'Izquierda' / 'Derecha' / None  — colorea la pierna que pateó
    """
    if kps is None or len(kps) < 17:
        return

    KP_R      = 4           # radio de keypoints normales
    ANKLE_R   = 7           # radio de tobillos
    BONE_T    = 2           # grosor de hueso normal
    LEG_T     = 3           # grosor de pierna activa
    CONF_MIN  = 0.15

    # Índices de pierna izquierda y derecha (para colorear)
    left_leg_kps  = {11, 13, 15}
    right_leg_kps = {12, 14, 16}
    left_leg_bones  = [(11, 13), (13, 15)]
    right_leg_bones = [(12, 14), (14, 16)]

    kick_left  = (kicking_leg == "Izquierda")
    kick_right = (kicking_leg == "Derecha")

    # ── Huesos ────────────────────────────────────────────────────────────
    for i, j in SKELETON_CONNECTIONS:
        if i >= len(kps) or j >= len(kps):
            continue
        ci = float(confs[i]) if confs is not None else 1.0
        cj = float(confs[j]) if confs is not None else 1.0
        if ci < CONF_MIN or cj < CONF_MIN:
            continue
        xi, yi = int(kps[i][0]), int(kps[i][1])
        xj, yj = int(kps[j][0]), int(kps[j][1])
        if (xi, yi) == (0, 0) or (xj, yj) == (0, 0):
            continue

        # Color y grosor del hueso
        is_left_bone  = (i, j) in left_leg_bones  or (j, i) in left_leg_bones
        is_right_bone = (i, j) in right_leg_bones or (j, i) in right_leg_bones

        if kick_left and is_left_bone:
            bone_color = COLOR_ANKLE_USED
            bone_t     = LEG_T
        elif kick_right and is_right_bone:
            bone_color = COLOR_ANKLE_USED
            bone_t     = LEG_T
        else:
            bone_color = team_color
            bone_t     = BONE_T

        # Contorno negro para legibilidad
        cv2.line(frame, (xi, yi), (xj, yj), (0, 0, 0), bone_t + 2, cv2.LINE_AA)
        cv2.line(frame, (xi, yi), (xj, yj), bone_color, bone_t, cv2.LINE_AA)

    # ── Puntos ────────────────────────────────────────────────────────────
    for idx in range(min(17, len(kps))):
        c = float(confs[idx]) if confs is not None else 1.0
        if c < CONF_MIN:
            continue
        x, y = int(kps[idx][0]), int(kps[idx][1])
        if (x, y) == (0, 0):
            continue

        is_ankle = idx in (LEFT_ANKLE_IDX, RIGHT_ANKLE_IDX)
        r = ANKLE_R if is_ankle else KP_R

        # Color del punto
        if idx in left_leg_kps and kick_left:
            pt_color = COLOR_ANKLE_USED
        elif idx in right_leg_kps and kick_right:
            pt_color = COLOR_ANKLE_USED
        else:
            pt_color = team_color

        cv2.circle(frame, (x, y), r + 1, (0, 0, 0), -1)
        cv2.circle(frame, (x, y), r, pt_color, -1)


def draw_ankle_markers(frame, ankle_l, ankle_r, kicking_leg, conf_l, conf_r):
    """
    Dibuja puntos en los tobillos con indicación de cuál pateó.
    ankle_l / ankle_r: (x, y) o None si no disponible.
    """
    for ankle, conf, side in [
        (ankle_l, conf_l, "I"),
        (ankle_r, conf_r, "D"),
    ]:
        if ankle is None or conf < KP_CONF_MIN:
            continue
        ax, ay = int(ankle[0]), int(ankle[1])
        is_kicking = (
            (side == "I" and kicking_leg == "Izquierda")
            or (side == "D" and kicking_leg == "Derecha")
        )
        color = COLOR_ANKLE_USED if is_kicking else COLOR_ANKLE_OTHER
        r = 7 if is_kicking else 4
        cv2.circle(frame, (ax, ay), r, (0, 0, 0), -1)
        cv2.circle(frame, (ax, ay), r - 1, color, -1)
        if is_kicking:
            cv2.putText(frame, side, (ax + 8, ay + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)


# ─── Correspondencia pose → jugador ───────────────────────────────────────────

def match_pose_to_player(pose_result, player_box):
    """
    Dado el Result del modelo de pose para un frame (contiene todas las personas)
    y el bbox de un jugador, devuelve los keypoints COCO del esqueleto con
    mayor IoU con el bbox del jugador.
    Retorna (keypoints_xy [17,2], confidences [17]) o (None, None).
    """
    if pose_result is None:
        return None, None
    if pose_result.boxes is None or len(pose_result.boxes) == 0:
        return None, None
    if pose_result.keypoints is None:
        return None, None

    best_iou   = 0.25   # umbral mínimo de IoU
    best_kps   = None
    best_confs = None

    n_persons = len(pose_result.boxes)
    for idx in range(n_persons):
        pb      = pose_result.boxes.xyxy[idx].cpu().numpy()   # [x1,y1,x2,y2]
        overlap = iou(player_box, pb)
        if overlap <= best_iou:
            continue

        kps_data = pose_result.keypoints
        xy   = kps_data.xy
        conf = kps_data.conf
        if xy is None or len(xy) <= idx:
            continue

        xy_np   = xy[idx].cpu().numpy()     # (17, 2)
        if conf is not None and len(conf) > idx:
            conf_np = conf[idx].cpu().numpy()   # (17,)
        else:
            conf_np = np.ones(17, dtype=np.float32)

        best_iou   = overlap
        best_kps   = xy_np
        best_confs = conf_np

    return best_kps, best_confs


def determine_kicking_leg(kps, confs, ball_pos):
    """
    Compara la distancia del tobillo izq (15) y der (16) al balón.
    Devuelve ("Izquierda", ankle_l, ankle_r) o ("Derecha", ...) o ("?", ...).
    """
    ankle_l = ankle_r = None
    conf_l = conf_r = 0.0

    if kps is not None and len(kps) > 16:
        ankle_l = tuple(kps[LEFT_ANKLE_IDX])
        ankle_r = tuple(kps[RIGHT_ANKLE_IDX])
        if confs is not None and len(confs) > 16:
            conf_l = float(confs[LEFT_ANKLE_IDX])
            conf_r = float(confs[RIGHT_ANKLE_IDX])

    valid_l = ankle_l is not None and conf_l >= KP_CONF_MIN
    valid_r = ankle_r is not None and conf_r >= KP_CONF_MIN

    if not valid_l and not valid_r:
        return "?", ankle_l, ankle_r, conf_l, conf_r

    dl = dist2d(ankle_l, ball_pos) if valid_l else float("inf")
    dr = dist2d(ankle_r, ball_pos) if valid_r else float("inf")

    leg = "Izquierda" if dl <= dr else "Derecha"
    return leg, ankle_l, ankle_r, conf_l, conf_r


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Cargar modelos
    det_model  = YOLO(DETECTION_MODEL_PATH)
    pose_model = YOLO(POSE_MODEL_PATH)
    class_names = det_model.names
    print(f"Detección: {DETECTION_MODEL_PATH}")
    print(f"Pose:      {POSE_MODEL_PATH}")
    print(f"Clases:    {class_names}")

    # Abrir video
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Error: no se pudo abrir {VIDEO_PATH}")
        return

    vid_w  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {vid_w}x{vid_h} @ {fps:.1f} fps — {total} frames")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (vid_w, vid_h))

    # ── Estado por jugador (tracker_id) ──────────────────────────────────────
    # pass_state[tid] = {
    #   in_contact      : bool
    #   contact_frames  : int      — frames consecutivos en contacto
    #   contact_ball_pos: (x,y)    — posición del balón al inicio del contacto
    #   last_ball_pos   : (x,y)    — última posición de balón mientras en contacto
    #   last_kps        : array    — keypoints de pose en el último frame de contacto
    #   last_confs      : array    — confianzas de pose
    #   pass_display    : int      — countdown para mostrar etiqueta
    #   pass_leg        : str      — "Izquierda" / "Derecha" / "?"
    #   pass_ankle_l    : tuple    — tobillo izq en momento del pase
    #   pass_ankle_r    : tuple
    #   pass_ankle_cl   : float
    #   pass_ankle_cr   : float
    #   last_pass_frame : int      — frame del último pase detectado
    #   team            : str
    #   team_color      : bgr
    # }
    pass_state = {}

    total_passes = 0
    frame_num    = 0

    print(f"\nProcesando {total} frames...")
    print(f"  Salida: {OUTPUT_PATH}")
    print(f"  CONTACT_THRESH={CONTACT_THRESH_PX}px  PASS_THRESH={PASS_THRESH_PX}px\n")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_num += 1

        # ── 1. Detección con tracking ────────────────────────────────────────
        det_res = det_model.track(
            frame, conf=CONF_THRESH, persist=True, verbose=False
        )[0]

        # ── 2. Pose sobre el frame completo ─────────────────────────────────
        # predict() devuelve lista con un Result que contiene todas las personas
        pose_res      = pose_model.predict(
            frame, conf=POSE_CONF_THRESH, verbose=False
        )
        pose_result   = pose_res[0] if pose_res else None

        # ── 3. Extraer balón y jugadores ────────────────────────────────────
        ball_pos   = None
        ball_box   = None
        players    = []   # lista de dicts

        boxes = det_res.boxes
        if boxes is not None and len(boxes) > 0:
            for i in range(len(boxes)):
                x1, y1, x2, y2 = map(int, boxes.xyxy[i].cpu().numpy())
                conf     = float(boxes.conf[i])
                cls_id   = int(boxes.cls[i])
                tid      = int(boxes.id[i]) if boxes.id is not None else -1
                cls_name = class_names.get(cls_id, "unknown")

                if cls_name == "ball":
                    ball_pos = bbox_center(x1, y1, x2, y2)
                    ball_box = (x1, y1, x2, y2)
                elif cls_name in ("player", "goalkeeper"):
                    team, t_color = classify_team(frame, x1, y1, x2, y2)
                    players.append({
                        "tid": tid, "cls": cls_name,
                        "box": (x1, y1, x2, y2),
                        "foot": bbox_foot(x1, y1, x2, y2),
                        "conf": conf,
                        "team": team, "color": t_color,
                    })

        # ── 4. Máquina de estados por jugador ────────────────────────────────
        seen_tids = set()
        for p in players:
            tid = p["tid"]
            if tid == -1:
                continue
            seen_tids.add(tid)

            if tid not in pass_state:
                pass_state[tid] = {
                    "in_contact":       False,
                    "contact_frames":   0,
                    "contact_ball_pos": None,
                    "last_ball_pos":    None,
                    "last_kps":         None,
                    "last_confs":       None,
                    "live_kps":         None,
                    "live_confs":       None,
                    "pass_display":     0,
                    "pass_leg":         "?",
                    "pass_ankle_l":     None,
                    "pass_ankle_r":     None,
                    "pass_ankle_cl":    0.0,
                    "pass_ankle_cr":    0.0,
                    "last_pass_frame":  -999,
                    "team":             p["team"],
                    "team_color":       p["color"],
                }
            st = pass_state[tid]

            # Actualizar equipo si cambió (el clasificador puede variar)
            st["team"]       = p["team"]
            st["team_color"] = p["color"]

            # Distancia del balón al pie del jugador
            if ball_pos is not None:
                d_to_ball = dist2d(p["foot"], ball_pos)
            else:
                d_to_ball = float("inf")

            # Obtener pose del jugador en este frame
            best_kps, best_confs = match_pose_to_player(pose_result, p["box"])

            in_contact_now = (ball_pos is not None) and (d_to_ball < CONTACT_THRESH_PX)

            if in_contact_now:
                if not st["in_contact"]:
                    # Inicio de contacto
                    st["in_contact"]       = True
                    st["contact_frames"]   = 1
                    st["contact_ball_pos"] = ball_pos
                else:
                    st["contact_frames"] += 1
                st["last_ball_pos"] = ball_pos
                if best_kps is not None:
                    st["last_kps"]   = best_kps
                    st["last_confs"] = best_confs
                # Actualizar pose viva siempre (para dibujar en tiempo real)
                st["live_kps"]   = best_kps
                st["live_confs"] = best_confs

            else:
                if st["in_contact"]:
                    # Transición: estaba en contacto → ahora no
                    d_away = dist2d(p["foot"], ball_pos) if ball_pos else float("inf")
                    cooldown_ok = (frame_num - st["last_pass_frame"]) >= PASS_COOLDOWN_FRAMES

                    if (
                        d_away >= PASS_THRESH_PX
                        and st["contact_frames"] >= MIN_CONTACT_FRAMES
                        and cooldown_ok
                    ):
                        # ¡PASE DETECTADO!
                        total_passes += 1
                        ref_ball = st["last_ball_pos"] or ball_pos or (0, 0)
                        leg, a_l, a_r, c_l, c_r = determine_kicking_leg(
                            st["last_kps"], st["last_confs"], ref_ball
                        )
                        st["pass_leg"]       = leg
                        st["pass_ankle_l"]   = a_l
                        st["pass_ankle_r"]   = a_r
                        st["pass_ankle_cl"]  = c_l
                        st["pass_ankle_cr"]  = c_r
                        st["pass_display"]   = PASS_DISPLAY_FRAMES
                        st["last_pass_frame"] = frame_num
                        print(f"  Frame {frame_num:4d} | Pase #{total_passes} "
                              f"Jugador #{tid} ({p['team']}) → pierna {leg}")

                st["in_contact"]     = False
                st["contact_frames"] = 0

            if st["pass_display"] > 0:
                st["pass_display"] -= 1

        # ── 5. Dibujar ───────────────────────────────────────────────────────
        annotated = frame.copy()

        # Balón
        if ball_box is not None:
            bx1, by1, bx2, by2 = ball_box
            cv2.circle(
                annotated,
                (int((bx1+bx2)/2), int((by1+by2)/2)),
                max(4, (bx2-bx1)//2),
                COLOR_BALL, 2,
            )

        # Jugadores
        for p in players:
            tid = p["tid"]
            x1, y1, x2, y2 = p["box"]
            label = f"#{tid} {p['team']}" if tid != -1 else p["team"]

            # Pose de todos los jugadores (se dibuja antes del bbox para que quede detrás)
            kps, confs = match_pose_to_player(pose_result, p["box"])
            # Si el jugador acaba de hacer un pase mostramos la pierna destacada
            kicking = None
            if tid in pass_state and pass_state[tid]["pass_display"] > 0:
                kicking = pass_state[tid]["pass_leg"]
            draw_pose_skeleton(annotated, kps, confs, p["color"], kicking_leg=kicking)

            draw_box_labeled(annotated, x1, y1, x2, y2, p["color"], label, p["conf"])

            # Anillo de contacto (si el balón está cerca ahora mismo)
            if ball_pos is not None and dist2d(p["foot"], ball_pos) < CONTACT_THRESH_PX:
                fx, fy = int(p["foot"][0]), int(p["foot"][1])
                cv2.circle(annotated, (fx, fy), CONTACT_THRESH_PX,
                           COLOR_CONTACT_RING, 2, cv2.LINE_AA)

            # Anotación de pase activa
            if tid in pass_state and pass_state[tid]["pass_display"] > 0:
                st = pass_state[tid]
                draw_pass_annotation(
                    annotated, x1, y1, x2, y2, st["pass_leg"], p["color"]
                )
                draw_ankle_markers(
                    annotated,
                    st["pass_ankle_l"], st["pass_ankle_r"],
                    st["pass_leg"],
                    st["pass_ankle_cl"], st["pass_ankle_cr"],
                )

        # Contador global de pases (esquina superior izquierda)
        info_text = f"Pases detectados: {total_passes}"
        cv2.rectangle(annotated, (4, 4), (280, 30), (20, 20, 20), -1)
        cv2.putText(annotated, info_text, (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        out.write(annotated)

        if frame_num % 50 == 0 or frame_num == total:
            print(f"  Frame {frame_num}/{total}")
            # Diagnóstico: distancia mínima balón → jugador
            if ball_pos is not None and players:
                min_d = min(dist2d(p["foot"], ball_pos) for p in players)
                print(f"    [diag] dist_min_balon_jugador={min_d:.1f}px")

    cap.release()
    out.release()
    print(f"\nTotal pases detectados: {total_passes}")
    print(f"Video guardado en: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
