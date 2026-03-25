"""
Contador de Sentadillas con Detección de Pose (YOLOv8 Pose + OpenCV)
====================================================================
- Sentadilla normal: ángulo cadera-rodilla-tobillo < 90°
- Sentadilla profunda: ángulo cadera-rodilla-tobillo < 70°

Controles:
  q / ESC  → Salir
  r        → Reiniciar contadores
  l        → Cambiar pierna analizada (izquierda / derecha)
"""

import cv2
import math
import numpy as np
from ultralytics import YOLO

# ─── Configuración de umbrales ───────────────────────────────────────────────
ANGLE_SQUAT = 90       # Ángulo para considerar sentadilla normal
ANGLE_DEEP  = 70       # Ángulo para considerar sentadilla profunda
ANGLE_UP    = 160      # Ángulo para considerar que la persona está de pie

# ─── YOLO Pose ───────────────────────────────────────────────────────────────
# El modelo yolov8n-pose.pt se descarga automáticamente la primera vez
model = YOLO("yolov8n-pose.pt")

# ─── Índices de keypoints YOLO COCO Pose ─────────────────────────────────────
# 0:nose 1:left_eye 2:right_eye 3:left_ear 4:right_ear
# 5:left_shoulder 6:right_shoulder 7:left_elbow 8:right_elbow
# 9:left_wrist 10:right_wrist 11:left_hip 12:right_hip
# 13:left_knee 14:right_knee 15:left_ankle 16:right_ankle
LEFT_HIP, LEFT_KNEE, LEFT_ANKLE   = 11, 13, 15
RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE = 12, 14, 16

# Conexiones del esqueleto para dibujar
SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),           # Cara
    (5, 6),                                     # Hombros
    (5, 7), (7, 9), (6, 8), (8, 10),           # Brazos
    (5, 11), (6, 12),                           # Torso
    (11, 12),                                   # Caderas
    (11, 13), (13, 15), (12, 14), (14, 16),    # Piernas
]


def calculate_angle(a, b, c):
    """
    Calcula el ángulo en el punto b formado por los puntos a-b-c.
    a = cadera, b = rodilla, c = tobillo/pie
    Retorna el ángulo en grados.
    """
    a = np.array(a, dtype=np.float64)
    b = np.array(b, dtype=np.float64)
    c = np.array(c, dtype=np.float64)

    ba = a - b
    bc = c - b

    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    cosine = np.clip(cosine, -1.0, 1.0)
    angle  = math.degrees(math.acos(cosine))
    return angle


def draw_dashboard(frame, angle, squats, deep_squats, stage, use_left, fps):
    """Dibuja el panel de información sobre el frame."""
    h, w = frame.shape[:2]

    # Panel semitransparente
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (340, 260), (40, 40, 40), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Título
    cv2.putText(frame, "SQUAT COUNTER", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

    # Pierna activa
    leg_txt = "Pierna: IZQUIERDA" if use_left else "Pierna: DERECHA"
    cv2.putText(frame, leg_txt, (15, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    # Ángulo actual
    angle_color = (0, 255, 0) if angle > ANGLE_SQUAT else (0, 165, 255) if angle > ANGLE_DEEP else (0, 0, 255)
    cv2.putText(frame, f"Angulo: {angle:.1f} deg", (15, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, angle_color, 2)

    # Estado
    stage_color = (0, 255, 0) if stage == "UP" else (0, 165, 255) if stage == "SQUAT" else (0, 0, 255)
    cv2.putText(frame, f"Estado: {stage}", (15, 135),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, stage_color, 2)

    # Contadores
    cv2.putText(frame, f"Sentadillas:  {squats}", (15, 175),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"Profundas:    {deep_squats}", (15, 210),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 100, 255), 2)

    # FPS
    cv2.putText(frame, f"FPS: {fps:.0f}", (15, 245),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    # Barra de ángulo visual (parte inferior)
    bar_y = h - 40
    bar_w = w - 40
    bar_fill = int(np.clip(angle / 180, 0, 1) * bar_w)
    cv2.rectangle(frame, (20, bar_y), (20 + bar_w, bar_y + 20), (60, 60, 60), -1)
    cv2.rectangle(frame, (20, bar_y), (20 + bar_fill, bar_y + 20), angle_color, -1)

    # Marcas de umbral en la barra
    mark_squat = int((ANGLE_SQUAT / 180) * bar_w) + 20
    mark_deep  = int((ANGLE_DEEP  / 180) * bar_w) + 20
    cv2.line(frame, (mark_squat, bar_y - 5), (mark_squat, bar_y + 25), (0, 165, 255), 2)
    cv2.line(frame, (mark_deep, bar_y - 5),  (mark_deep, bar_y + 25),  (0, 0, 255), 2)
    cv2.putText(frame, f"{ANGLE_SQUAT}", (mark_squat - 10, bar_y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 165, 255), 1)
    cv2.putText(frame, f"{ANGLE_DEEP}", (mark_deep - 10, bar_y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)

    # Instrucciones (esquina inferior derecha)
    cv2.putText(frame, "q:Salir  r:Reset  l:Pierna", (w - 300, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)


def draw_skeleton(frame, keypoints, active_leg_indices, conf_threshold=0.5):
    """Dibuja el esqueleto completo y resalta la pierna activa."""
    kps = keypoints  # shape: (17, 3)  → x, y, conf

    # Dibujar conexiones del esqueleto
    for i, j in SKELETON:
        if kps[i][2] > conf_threshold and kps[j][2] > conf_threshold:
            pt1 = (int(kps[i][0]), int(kps[i][1]))
            pt2 = (int(kps[j][0]), int(kps[j][1]))
            cv2.line(frame, pt1, pt2, (245, 66, 230), 2)

    # Dibujar todos los keypoints
    for idx, kp in enumerate(kps):
        if kp[2] > conf_threshold:
            cv2.circle(frame, (int(kp[0]), int(kp[1])), 4, (245, 117, 66), -1)

    # Resaltar la pierna activa (cadera, rodilla, tobillo)
    hip_idx, knee_idx, ankle_idx = active_leg_indices
    pts = []
    for idx in [hip_idx, knee_idx, ankle_idx]:
        if kps[idx][2] > conf_threshold:
            pt = (int(kps[idx][0]), int(kps[idx][1]))
            pts.append(pt)
            cv2.circle(frame, pt, 8, (0, 255, 255), -1)
            cv2.circle(frame, pt, 10, (255, 255, 255), 2)

    # Líneas de la pierna activa
    if len(pts) >= 2:
        cv2.line(frame, pts[0], pts[1], (0, 255, 255), 3)
    if len(pts) >= 3:
        cv2.line(frame, pts[1], pts[2], (0, 255, 255), 3)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: No se pudo abrir la cámara web.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # ─── Estado ──────────────────────────────────────────────────────────
    squats      = 0
    deep_squats = 0
    stage       = "UP"           # UP → SQUAT → DEEP → (sube) → UP
    was_deep    = False          # Flag para saber si la sentadilla fue profunda
    use_left    = True           # Pierna a analizar
    prev_time   = cv2.getTickCount()
    CONF_THRESHOLD = 0.5         # Confianza mínima de keypoint

    print("Contador de sentadillas iniciado. Presiona 'q' para salir.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)  # Efecto espejo
        h, w = frame.shape[:2]

        # ─── Inferencia YOLO Pose ────────────────────────────────────────
        results = model(frame, verbose=False)

        angle = 180.0  # Valor por defecto (de pie)

        if results and results[0].keypoints is not None:
            keypoints_data = results[0].keypoints.data  # (N, 17, 3)

            if keypoints_data.shape[0] > 0:
                # Tomar la persona con mayor área de bounding box
                if results[0].boxes is not None and len(results[0].boxes) > 0:
                    areas = results[0].boxes.xywh[:, 2] * results[0].boxes.xywh[:, 3]
                    best_idx = int(areas.argmax())
                else:
                    best_idx = 0

                kps = keypoints_data[best_idx].cpu().numpy()  # (17, 3)

                # Seleccionar pierna
                if use_left:
                    hip_idx, knee_idx, ankle_idx = LEFT_HIP, LEFT_KNEE, LEFT_ANKLE
                else:
                    hip_idx, knee_idx, ankle_idx = RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE

                hip_kp   = kps[hip_idx]
                knee_kp  = kps[knee_idx]
                ankle_kp = kps[ankle_idx]

                # Solo calcular si los 3 puntos tienen confianza suficiente
                if (hip_kp[2] > CONF_THRESHOLD and
                    knee_kp[2] > CONF_THRESHOLD and
                    ankle_kp[2] > CONF_THRESHOLD):

                    hip   = (hip_kp[0], hip_kp[1])
                    knee  = (knee_kp[0], knee_kp[1])
                    ankle = (ankle_kp[0], ankle_kp[1])

                    # Calcular ángulo cadera-rodilla-tobillo
                    angle = calculate_angle(hip, knee, ankle)

                    # Mostrar ángulo junto a la rodilla
                    cv2.putText(frame, f"{angle:.0f} deg",
                                (int(knee[0]) + 15, int(knee[1]) - 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                # ─── Máquina de estados para contar sentadillas ──────────
                if stage == "UP" and angle < ANGLE_SQUAT:
                    stage = "SQUAT"
                    was_deep = False

                if stage == "SQUAT" and angle < ANGLE_DEEP:
                    stage = "DEEP"
                    was_deep = True

                if stage == "DEEP" and angle >= ANGLE_DEEP:
                    stage = "SQUAT"

                if (stage == "SQUAT" or stage == "DEEP") and angle > ANGLE_UP:
                    # Se levantó → contar
                    squats += 1
                    if was_deep:
                        deep_squats += 1
                    stage = "UP"
                    was_deep = False

                # ─── Dibujar esqueleto ───────────────────────────────────
                draw_skeleton(frame, kps,
                              (hip_idx, knee_idx, ankle_idx), CONF_THRESHOLD)

        # ─── FPS ─────────────────────────────────────────────────────────
        curr_time = cv2.getTickCount()
        fps = cv2.getTickFrequency() / (curr_time - prev_time + 1e-6)
        prev_time = curr_time

        # ─── Dashboard ──────────────────────────────────────────────────
        draw_dashboard(frame, angle, squats, deep_squats, stage, use_left, fps)

        cv2.imshow("Squat Counter - YOLO Pose", frame)

        # ─── Controles de teclado ────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):       # q o ESC → salir
            break
        elif key == ord('r'):            # r → reiniciar contadores
            squats, deep_squats = 0, 0
            stage = "UP"
            was_deep = False
            print("Contadores reiniciados.")
        elif key == ord('l'):            # l → cambiar pierna
            use_left = not use_left
            print(f"Pierna: {'IZQUIERDA' if use_left else 'DERECHA'}")

    # ─── Limpieza ────────────────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    print(f"\nResultados finales:")
    print(f"  Sentadillas totales: {squats}")
    print(f"  Sentadillas profundas: {deep_squats}")


if __name__ == "__main__":
    main()
