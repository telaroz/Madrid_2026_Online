"""
Contador de Sentadillas con Detección de Pose (YOLOv8 Pose + OpenCV)
====================================================================
Usa el modelo de pose de YOLO para detectar los puntos clave del cuerpo
a través de la cámara web y cuenta sentadillas en tiempo real.

Lógica de conteo:
  - Sentadilla normal:   ángulo cadera-rodilla-tobillo < 90°
  - Sentadilla profunda: ángulo cadera-rodilla-tobillo < 70°
  - Se cuenta al volver a ponerse de pie (ángulo > 160°)

Controles:
  q / ESC  → Salir
  r        → Reiniciar contadores
  l        → Cambiar pierna analizada (izquierda ↔ derecha)
"""

import cv2 # OpenCV para captura de video y dibujo
import math
import numpy as np
from ultralytics import YOLO

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURACIÓN
# ═══════════════════════════════════════════════════════════════════════════════

# Umbrales de ángulo (en grados)
ANGULO_SENTADILLA = 90   # Por debajo de este valor se considera sentadilla normal
ANGULO_PROFUNDA   = 70   # Por debajo de este valor se considera sentadilla profunda
ANGULO_DE_PIE     = 160  # Por encima de este valor la persona está de pie

# Confianza mínima para aceptar un keypoint detectado por YOLO
CONF_MINIMA = 0.5

# ═══════════════════════════════════════════════════════════════════════════════
# MODELO YOLO DE POSE
# ═══════════════════════════════════════════════════════════════════════════════
# yolov8x-pose.pt → modelo más preciso (pero más lento). Se descarga automáticamente la primera vez.
# Alternativas más rápidas: yolov8n-pose.pt, yolov8s-pose.pt, yolov8m-pose.pt
modelo = YOLO("yolov8x-pose.pt")

# ═══════════════════════════════════════════════════════════════════════════════
# ÍNDICES DE KEYPOINTS (formato COCO - 17 puntos)
# ═══════════════════════════════════════════════════════════════════════════════
# 0:nariz  1:ojo_izq  2:ojo_der  3:oreja_izq  4:oreja_der
# 5:hombro_izq  6:hombro_der  7:codo_izq  8:codo_der
# 9:muñeca_izq  10:muñeca_der  11:cadera_izq  12:cadera_der
# 13:rodilla_izq  14:rodilla_der  15:tobillo_izq  16:tobillo_der

CADERA_IZQ, RODILLA_IZQ, TOBILLO_IZQ = 11, 13, 15
CADERA_DER, RODILLA_DER, TOBILLO_DER = 12, 14, 16

# Conexiones del esqueleto para dibujar líneas entre keypoints
ESQUELETO = [
    (0, 1), (0, 2), (1, 3), (2, 4),           # Cara
    (5, 6),                                     # Hombros
    (5, 7), (7, 9), (6, 8), (8, 10),           # Brazos
    (5, 11), (6, 12),                           # Torso lateral
    (11, 12),                                   # Caderas
    (11, 13), (13, 15), (12, 14), (14, 16),    # Piernas
]


# ═══════════════════════════════════════════════════════════════════════════════
# FUNCIONES AUXILIARES
# ═══════════════════════════════════════════════════════════════════════════════

def calcular_angulo(a, b, c):
    """
    Calcula el ángulo (en grados) en el punto B formado por los segmentos A-B y C-B.

    Parámetros:
        a: coordenadas (x, y) de la cadera
        b: coordenadas (x, y) de la rodilla (vértice del ángulo)
        c: coordenadas (x, y) del tobillo

    Retorna:
        Ángulo en grados entre 0° y 180°.
        - ~180° → pierna estirada (de pie)
        - ~90°  → sentadilla normal
        - <70°  → sentadilla profunda
    """
    # Convertir a arrays numpy para operaciones vectoriales
    a = np.array(a, dtype=np.float64)
    b = np.array(b, dtype=np.float64)
    c = np.array(c, dtype=np.float64)

    # Vectores desde la rodilla hacia la cadera y hacia el tobillo
    vector_ba = a - b  # rodilla → cadera
    vector_bc = c - b  # rodilla → tobillo

    # Producto punto para obtener el coseno del ángulo
    coseno = np.dot(vector_ba, vector_bc) / (np.linalg.norm(vector_ba) * np.linalg.norm(vector_bc) + 1e-6)
    coseno = np.clip(coseno, -1.0, 1.0)  # Evitar errores numéricos en acos

    # Convertir a grados
    angulo = math.degrees(math.acos(coseno))
    return angulo


def dibujar_panel_info(frame, angulo, sentadillas, profundas, estado, pierna_izq, fps):
    """
    Dibuja el panel de información (dashboard) en la esquina superior izquierda del frame.
    Muestra: ángulo actual, estado, contadores y FPS.
    """
    alto, ancho = frame.shape[:2]

    # ── Panel semitransparente de fondo ──
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (340, 260), (40, 40, 40), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # ── Título ──
    cv2.putText(frame, "CONTADOR SENTADILLAS", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)

    # ── Pierna activa ──
    texto_pierna = "Pierna: IZQUIERDA" if pierna_izq else "Pierna: DERECHA"
    cv2.putText(frame, texto_pierna, (15, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    # ── Ángulo actual (color según nivel) ──
    if angulo > ANGULO_SENTADILLA:
        color_angulo = (0, 255, 0)      # Verde → de pie
    elif angulo > ANGULO_PROFUNDA:
        color_angulo = (0, 165, 255)    # Naranja → sentadilla normal
    else:
        color_angulo = (0, 0, 255)      # Rojo → sentadilla profunda

    cv2.putText(frame, f"Angulo: {angulo:.1f} grados", (15, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_angulo, 2)

    # ── Estado actual ──
    colores_estado = {
        "DE PIE":    (0, 255, 0),
        "SENTADILLA": (0, 165, 255),
        "PROFUNDA":  (0, 0, 255),
    }
    color_estado = colores_estado.get(estado, (255, 255, 255))
    cv2.putText(frame, f"Estado: {estado}", (15, 135),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_estado, 2)

    # ── Contadores ──
    cv2.putText(frame, f"Sentadillas:  {sentadillas}", (15, 175),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"Profundas:    {profundas}", (15, 210),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 100, 255), 2)

    # ── FPS ──
    cv2.putText(frame, f"FPS: {fps:.0f}", (15, 245),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    # ── Barra visual de ángulo (parte inferior de la pantalla) ──
    barra_y = alto - 40
    barra_ancho = ancho - 40
    barra_relleno = int(np.clip(angulo / 180, 0, 1) * barra_ancho)

    # Fondo de la barra
    cv2.rectangle(frame, (20, barra_y), (20 + barra_ancho, barra_y + 20), (60, 60, 60), -1)
    # Relleno de la barra (según ángulo actual)
    cv2.rectangle(frame, (20, barra_y), (20 + barra_relleno, barra_y + 20), color_angulo, -1)

    # Marcas de umbral en la barra
    marca_sentadilla = int((ANGULO_SENTADILLA / 180) * barra_ancho) + 20
    marca_profunda   = int((ANGULO_PROFUNDA / 180) * barra_ancho) + 20

    cv2.line(frame, (marca_sentadilla, barra_y - 5), (marca_sentadilla, barra_y + 25), (0, 165, 255), 2)
    cv2.line(frame, (marca_profunda, barra_y - 5), (marca_profunda, barra_y + 25), (0, 0, 255), 2)

    cv2.putText(frame, f"{ANGULO_SENTADILLA}", (marca_sentadilla - 10, barra_y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 165, 255), 1)
    cv2.putText(frame, f"{ANGULO_PROFUNDA}", (marca_profunda - 10, barra_y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)

    # ── Instrucciones (esquina superior derecha) ──
    cv2.putText(frame, "q:Salir  r:Reset  l:Pierna", (ancho - 300, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)


def dibujar_esqueleto(frame, keypoints, indices_pierna_activa, umbral_conf=0.5):
    """
    Dibuja el esqueleto completo de la persona detectada y resalta
    la pierna que se está analizando.

    Parámetros:
        frame: imagen donde dibujar
        keypoints: array (17, 3) con x, y, confianza de cada punto
        indices_pierna_activa: tupla (cadera, rodilla, tobillo) de la pierna activa
        umbral_conf: confianza mínima para dibujar un punto
    """
    kps = keypoints  # (17, 3) → x, y, confianza

    # ── Dibujar las conexiones (huesos) del esqueleto ──
    for i, j in ESQUELETO:
        if kps[i][2] > umbral_conf and kps[j][2] > umbral_conf:
            pt1 = (int(kps[i][0]), int(kps[i][1]))
            pt2 = (int(kps[j][0]), int(kps[j][1]))
            cv2.line(frame, pt1, pt2, (245, 66, 230), 2)  # Líneas rosa

    # ── Dibujar todos los keypoints ──
    for idx, kp in enumerate(kps):
        if kp[2] > umbral_conf:
            cv2.circle(frame, (int(kp[0]), int(kp[1])), 4, (245, 117, 66), -1)  # Puntos naranjas

    # ── Resaltar la pierna activa (cadera, rodilla, tobillo) ──
    idx_cadera, idx_rodilla, idx_tobillo = indices_pierna_activa
    puntos_pierna = []

    for idx in [idx_cadera, idx_rodilla, idx_tobillo]:
        if kps[idx][2] > umbral_conf:
            pt = (int(kps[idx][0]), int(kps[idx][1]))
            puntos_pierna.append(pt)
            # Círculo grande amarillo para los puntos de la pierna activa
            cv2.circle(frame, pt, 8, (0, 255, 255), -1)
            cv2.circle(frame, pt, 10, (255, 255, 255), 2)  # Borde blanco

    # Líneas amarillas gruesas entre los puntos de la pierna activa
    if len(puntos_pierna) >= 2:
        cv2.line(frame, puntos_pierna[0], puntos_pierna[1], (0, 255, 255), 3)
    if len(puntos_pierna) >= 3:
        cv2.line(frame, puntos_pierna[1], puntos_pierna[2], (0, 255, 255), 3)


# ═══════════════════════════════════════════════════════════════════════════════
# FUNCIÓN PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    """Bucle principal: captura video, detecta pose, cuenta sentadillas."""

    # ── Abrir la cámara web (índice 0 = cámara por defecto) ──
    camara = cv2.VideoCapture(0)
    if not camara.isOpened():
        print("ERROR: No se pudo abrir la cámara web.")
        return

    # Configurar resolución de la cámara
    camara.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camara.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # ── Variables de estado ──
    sentadillas   = 0       # Contador total de sentadillas
    profundas     = 0       # Contador de sentadillas profundas
    estado        = "DE PIE"  # Estados posibles: DE PIE, SENTADILLA, PROFUNDA
    fue_profunda  = False   # Flag: ¿la sentadilla actual bajó de 70°?
    pierna_izq    = True    # True = analizar pierna izquierda
    tiempo_previo = cv2.getTickCount()

    print("=" * 50)
    print("  CONTADOR DE SENTADILLAS - YOLO Pose")
    print("=" * 50)
    print(f"  Umbral sentadilla normal:   < {ANGULO_SENTADILLA}°")
    print(f"  Umbral sentadilla profunda: < {ANGULO_PROFUNDA}°")
    print(f"  Umbral de pie:              > {ANGULO_DE_PIE}°")
    print("-" * 50)
    print("  Controles: q=Salir | r=Reset | l=Cambiar pierna")
    print("=" * 50)

    # ── Bucle principal de captura y procesamiento ──
    while camara.isOpened():
        ret, frame = camara.read()
        if not ret:
            break

        # Voltear horizontalmente para efecto espejo (más intuitivo)
        frame = cv2.flip(frame, 1)

        # ── Ejecutar inferencia del modelo de pose YOLO ──
        # verbose=False para no imprimir información en consola cada frame
        resultados = modelo(frame, verbose=False)

        angulo = 180.0  # Valor por defecto cuando no se detecta persona (de pie)

        # ── Procesar resultados si se detectaron keypoints ──
        if resultados and resultados[0].keypoints is not None:
            datos_keypoints = resultados[0].keypoints.data  # Tensor (N, 17, 3)

            if datos_keypoints.shape[0] > 0:
                # Si hay varias personas, elegir la que tiene el bounding box más grande
                if resultados[0].boxes is not None and len(resultados[0].boxes) > 0:
                    areas = resultados[0].boxes.xywh[:, 2] * resultados[0].boxes.xywh[:, 3]
                    mejor_idx = int(areas.argmax())
                else:
                    mejor_idx = 0

                # Obtener keypoints de la persona seleccionada: (17, 3) → x, y, confianza
                kps = datos_keypoints[mejor_idx].cpu().numpy()

                # ── Seleccionar los índices de la pierna activa ──
                if pierna_izq:
                    idx_cadera  = CADERA_IZQ
                    idx_rodilla = RODILLA_IZQ
                    idx_tobillo = TOBILLO_IZQ
                else:
                    idx_cadera  = CADERA_DER
                    idx_rodilla = RODILLA_DER
                    idx_tobillo = TOBILLO_DER

                # Extraer los keypoints de cadera, rodilla y tobillo
                kp_cadera  = kps[idx_cadera]
                kp_rodilla = kps[idx_rodilla]
                kp_tobillo = kps[idx_tobillo]

                # ── Calcular ángulo solo si los 3 puntos tienen buena confianza ──
                if (kp_cadera[2] > CONF_MINIMA and
                    kp_rodilla[2] > CONF_MINIMA and
                    kp_tobillo[2] > CONF_MINIMA):

                    cadera  = (kp_cadera[0], kp_cadera[1])
                    rodilla = (kp_rodilla[0], kp_rodilla[1])
                    tobillo = (kp_tobillo[0], kp_tobillo[1])

                    # Calcular el ángulo cadera-rodilla-tobillo
                    angulo = calcular_angulo(cadera, rodilla, tobillo)

                    # Mostrar el ángulo junto a la rodilla en el frame
                    cv2.putText(frame, f"{angulo:.0f} grados",
                                (int(rodilla[0]) + 15, int(rodilla[1]) - 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                # ══════════════════════════════════════════════════════════
                # MÁQUINA DE ESTADOS PARA CONTAR SENTADILLAS
                # ══════════════════════════════════════════════════════════
                #
                #   DE PIE  ──(ángulo < 90°)──►  SENTADILLA
                #                                    │
                #                           (ángulo < 70°)
                #                                    ▼
                #                                PROFUNDA
                #                                    │
                #                           (ángulo >= 70°)
                #                                    ▼
                #                                SENTADILLA
                #                                    │
                #                          (ángulo > 160°)
                #                                    ▼
                #                                 DE PIE  ← se cuenta aquí
                #
                # ══════════════════════════════════════════════════════════

                # Transición: DE PIE → SENTADILLA (la persona empieza a bajar)
                if estado == "DE PIE" and angulo < ANGULO_SENTADILLA:
                    estado = "SENTADILLA"
                    fue_profunda = False

                # Transición: SENTADILLA → PROFUNDA (la persona baja más)
                if estado == "SENTADILLA" and angulo < ANGULO_PROFUNDA:
                    estado = "PROFUNDA"
                    fue_profunda = True

                # Transición: PROFUNDA → SENTADILLA (empieza a subir pero no está de pie)
                if estado == "PROFUNDA" and angulo >= ANGULO_PROFUNDA:
                    estado = "SENTADILLA"

                # Transición: SENTADILLA/PROFUNDA → DE PIE (la persona se levanta → CONTAR)
                if (estado == "SENTADILLA" or estado == "PROFUNDA") and angulo > ANGULO_DE_PIE:
                    sentadillas += 1  # Siempre contar como sentadilla normal
                    if fue_profunda:
                        profundas += 1  # Además contar como profunda si bajó de 70°
                    estado = "DE PIE"
                    fue_profunda = False
                    print(f"  ✓ Sentadilla #{sentadillas}"
                          f"{' (PROFUNDA)' if profundas == sentadillas or fue_profunda else ''}")

                # ── Dibujar el esqueleto sobre el frame ──
                dibujar_esqueleto(frame, kps,
                                  (idx_cadera, idx_rodilla, idx_tobillo),
                                  CONF_MINIMA)

        # ── Calcular FPS ──
        tiempo_actual = cv2.getTickCount()
        fps = cv2.getTickFrequency() / (tiempo_actual - tiempo_previo + 1e-6)
        tiempo_previo = tiempo_actual

        # ── Dibujar el panel de información ──
        dibujar_panel_info(frame, angulo, sentadillas, profundas,
                           estado, pierna_izq, fps)

        # ── Mostrar la ventana ──
        cv2.imshow("Contador de Sentadillas - YOLO Pose", frame)

        # ── Controles de teclado ──
        tecla = cv2.waitKey(1) & 0xFF

        if tecla in (ord('q'), 27):        # q o ESC → salir
            break
        elif tecla == ord('r'):            # r → reiniciar contadores
            sentadillas, profundas = 0, 0
            estado = "DE PIE"
            fue_profunda = False
            print("  >> Contadores reiniciados a 0.")
        elif tecla == ord('l'):            # l → cambiar pierna
            pierna_izq = not pierna_izq
            print(f"  >> Pierna activa: {'IZQUIERDA' if pierna_izq else 'DERECHA'}")

    # ── Limpieza al salir ──
    camara.release()
    cv2.destroyAllWindows()

    print("\n" + "=" * 50)
    print("  RESULTADOS FINALES")
    print("=" * 50)
    print(f"  Sentadillas totales:   {sentadillas}")
    print(f"  Sentadillas profundas: {profundas}")
    print("=" * 50)


# ── Punto de entrada ──
if __name__ == "__main__":
    main()
