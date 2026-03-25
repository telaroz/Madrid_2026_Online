"""
sam3_futbol_detect.py — Detección de objetos en video de fútbol con SAM3
Procesa los primeros 5 segundos de corto_futbol.mp4, detecta objetos usando SAM3,
genera un MP4 con bounding boxes + máscaras, y exporta anotaciones
(formato YOLO-segmentation) para subida a Roboflow.

Clases detectadas:
  0 - jugador
  1 - balon
  2 - arbitro
  3 - portero
"""

import os
import sys
import importlib

import torch
from PIL import Image
import cv2
import numpy as np

# ── Configuración ──────────────────────────────────────────────────────────────
os.environ["HF_TOKEN"] = "hf_ctjxueztWj5UzfaRAitvzwHAU1UGsCOOXc"

INPUT_VIDEO   = "corto_futbol.mp4"
TRIMMED_VIDEO = "corto_futbol_trimmed.mp4"
OUTPUT_VIDEO  = "corto_futbol_sam3.mp4"
EXPORT_DIR    = "sam3_roboflow_export"        # images + YOLO labels
SECONDS_TO_USE = 7                            # primeros 5 segundos

# Prompts para SAM3, etiquetas, IDs de clase, colores, umbrales
PROMPTS = [
    {"model_text": "player in green",
     "label": "jugador verde",     "class_id": 0,
     "color": (0, 200, 0),   "threshold": 0.50},

    {"model_text": "player in white",
     "label": "jugador blanco",     "class_id": 4,
     "color": (0, 200, 0),   "threshold": 0.50},

    {"model_text": "ball",
     "label": "balon",       "class_id": 1,
     "color": (0, 255, 255), "threshold": 0.50},

    {"model_text": "referee",
     "label": "arbitro",     "class_id": 2,
     "color": (0, 165, 255), "threshold": 0.35},

    {"model_text": "goalkeeper",
     "label": "portero",     "class_id": 3,
     "color": (255, 0, 0),   "threshold": 0.35},
]

CLASS_NAMES = [p["label"] for p in PROMPTS]


# ── Importar SAM3 (evitar conflicto de nombre de fichero) ─────────────────────
def _import_sam3():
    """Import the installed sam3 package even if this file name conflicts."""
    current_dir = os.path.abspath(os.path.dirname(__file__))
    original_paths = sys.path.copy()
    sys.path = [p for p in sys.path if os.path.abspath(p) != current_dir]
    try:
        mod_builder = importlib.import_module("sam3.model_builder")
        mod_proc    = importlib.import_module("sam3.model.sam3_image_processor")
        return mod_builder.build_sam3_image_model, mod_proc.Sam3Processor
    except ImportError:
        print("Error: no se pudo importar SAM3. Asegúrate de que está instalado.")
        print("  pip install sam3   o   consulta https://huggingface.co/facebook/sam3")
        sys.exit(1)
    finally:
        sys.path = original_paths


# ── Paso 1: Recortar video a los primeros 5 segundos ─────────────────────────
def trim_video():
    """Extrae los primeros SECONDS_TO_USE segundos del video original."""
    print(f"\n── Recortando los primeros {SECONDS_TO_USE}s de '{INPUT_VIDEO}'...")
    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        print(f"Error: no se pudo abrir '{INPUT_VIDEO}'.")
        sys.exit(1)

    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames_to_use = int(fps * SECONDS_TO_USE)

    codec  = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(TRIMMED_VIDEO, codec, fps, (width, height))

    written = 0
    while written < frames_to_use:
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(frame)
        written += 1

    cap.release()
    writer.release()
    print(f"   Video recortado: '{TRIMMED_VIDEO}' ({written} frames, {width}x{height} @ {fps:.1f} FPS)")
    return written


# ── Funciones de dibujo ──────────────────────────────────────────────────────
def draw_masks(frame, masks, color, alpha=0.35):
    """Superpone máscaras semi-transparentes sobre el frame."""
    overlay = frame.copy()
    for m in masks:
        mask_np = m.squeeze().cpu().numpy().astype(bool)
        overlay[mask_np] = color
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def draw_boxes(frame, boxes, scores, label, color):
    """Dibuja bounding boxes y etiquetas sobre el frame."""
    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = map(int, box.tolist())
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, text, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


# ── Exportación YOLO-segmentation ────────────────────────────────────────────
def mask_to_polygon(mask_np, width, height, max_points=100):
    """Convierte una máscara binaria en un polígono normalizado."""
    mask_uint8 = (mask_np * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 3:
        return None
    if len(contour) > max_points:
        epsilon = 0.001 * cv2.arcLength(contour, True)
        contour = cv2.approxPolyDP(contour, epsilon, True)
    points = contour.squeeze()
    if points.ndim != 2 or len(points) < 3:
        return None
    normalised = []
    for px, py in points:
        normalised.extend([px / width, py / height])
    return normalised


def save_yolo(txt_path, detections, width, height):
    """Guarda detecciones en formato YOLO-segmentation.
    Cada línea: class_id x1 y1 x2 y2 ... xn yn (coordenadas normalizadas).
    Si no hay máscara, usa el bounding box como polígono de 4 vértices."""
    with open(txt_path, "w") as f:
        for class_id, box, mask in detections:
            polygon = None
            if mask is not None:
                mask_np = mask.squeeze().cpu().numpy().astype(bool)
                polygon = mask_to_polygon(mask_np, width, height)
            if polygon and len(polygon) >= 6:   # al menos 3 puntos
                coords = " ".join(f"{v:.6f}" for v in polygon)
                f.write(f"{class_id} {coords}\n")
            else:
                # Fallback: escribir bbox como polígono de 4 vértices
                x1, y1, x2, y2 = box
                f.write(f"{class_id} {x1/width:.6f} {y1/height:.6f} "
                        f"{x2/width:.6f} {y1/height:.6f} "
                        f"{x2/width:.6f} {y2/height:.6f} "
                        f"{x1/width:.6f} {y2/height:.6f}\n")


# ── Paso 2: Procesar video recortado con SAM3 ────────────────────────────────
def process_video():
    build_sam3_image_model, Sam3Processor = _import_sam3()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDispositivo: {device}")
    print("Cargando modelo SAM3 (se descargará si no está en caché)...")
    model     = build_sam3_image_model(device=device)
    processor = Sam3Processor(model, device=device)
    print("Modelo cargado correctamente.\n")

    cap = cv2.VideoCapture(TRIMMED_VIDEO)
    if not cap.isOpened():
        print(f"Error: no se pudo abrir '{TRIMMED_VIDEO}'.")
        return

    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video recortado: {width}x{height} @ {fps:.1f} FPS, {total} frames\n")

    codec  = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_VIDEO, codec, fps, (width, height))

    # Crear directorios de exportación
    img_dir   = os.path.join(EXPORT_DIR, "images")
    label_dir = os.path.join(EXPORT_DIR, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(label_dir, exist_ok=True)

    # Escribir data.yaml para Roboflow / YOLO training
    yaml_path = os.path.join(EXPORT_DIR, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"train: ./images\n")
        f.write(f"val: ./images\n")
        f.write(f"nc: {len(CLASS_NAMES)}\n")
        f.write(f"names: {CLASS_NAMES}\n")

    frame_num = 0

    print("── Procesando frames con SAM3 ──")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_num += 1
        print(f"Frame {frame_num}/{total}", end="  ")

        # Convertir BGR → RGB → PIL para SAM3
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        state = processor.set_image(pil_image)

        detections_yolo = []
        summary = []

        for p in PROMPTS:
            processor.set_confidence_threshold(p["threshold"])
            try:
                result = processor.set_text_prompt(
                    state=state, prompt=p["model_text"]
                )
            except Exception as e:
                print(f"[error '{p['label']}': {e}]", end=" ")
                continue

            boxes  = result.get("boxes", None)
            masks  = result.get("masks", None)
            scores = result.get("scores", None)

            if boxes is not None and len(boxes) > 0:
                summary.append(f"{p['label']}={len(boxes)}")

                if masks is not None and len(masks) > 0:
                    draw_masks(frame, masks, p["color"])

                draw_boxes(frame, boxes, scores, p["label"], p["color"])

                for i, box in enumerate(boxes):
                    m = masks[i] if masks is not None and i < len(masks) else None
                    detections_yolo.append((p["class_id"], box.tolist(), m))

            # Reset prompts antes de la siguiente clase
            processor.reset_all_prompts(state)
            state = processor.set_image(pil_image)

        # Escribir frame anotado al video de salida
        writer.write(frame)

        # Guardar imagen y etiqueta YOLO para Roboflow
        base_name = f"frame_{frame_num:06d}"
        cv2.imwrite(os.path.join(img_dir, base_name + ".jpg"),
                    frame_rgb[:, :, ::-1])          # guardar como BGR JPEG
        save_yolo(os.path.join(label_dir, base_name + ".txt"),
                  detections_yolo, width, height)

        print(", ".join(summary) if summary else "(sin detecciones)")

    cap.release()
    writer.release()

    print(f"\n{'='*60}")
    print(f"Video de salida       : {OUTPUT_VIDEO}")
    print(f"Frames procesados     : {frame_num}")
    print(f"Carpeta Roboflow      : {EXPORT_DIR}/")
    print(f"  - Imágenes : {img_dir}/")
    print(f"  - Etiquetas: {label_dir}/")
    print(f"  - Config   : {yaml_path}")
    print(f"{'='*60}")


# ── Punto de entrada ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    trim_video()
    process_video()
