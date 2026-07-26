"""Motor de procesamiento para colocar automáticamente un sombrero sobre un rostro.

Código adaptado del notebook "Proyecto Sombrero IA.ipynb".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageFilter, ImageOps
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

IDX = {
    "sien_izq": 234,
    "sien_der": 454,
    "ojo_izq": 33,
    "ojo_der": 263,
    "frente": 10,
    "nariz": 1,
    "menton": 152,
}


@dataclass(frozen=True)
class ResultadoProcesamiento:
    imagen: Image.Image
    resolucion_sombrero: int
    archivo_sombrero: str
    ancho_cabeza_px: float
    angulo_rostro_grados: float


def _notificar(callback: Callable[[int, str], None] | None, valor: int, texto: str) -> None:
    if callback is not None:
        callback(valor, texto)


def preparar_modelo(ruta_modelo: Path) -> Path:
    """Descarga Face Landmarker cuando el archivo todavía no existe."""
    ruta_modelo = Path(ruta_modelo)
    if ruta_modelo.exists() and ruta_modelo.stat().st_size > 0:
        return ruta_modelo

    ruta_modelo.parent.mkdir(parents=True, exist_ok=True)
    temporal = ruta_modelo.with_suffix(".task.tmp")
    try:
        urllib.request.urlretrieve(MODEL_URL, temporal)
        temporal.replace(ruta_modelo)
    except Exception as exc:
        temporal.unlink(missing_ok=True)
        raise RuntimeError(
            "No se pudo descargar el modelo Face Landmarker. "
            "Comprueba la conexión o incorpora face_landmarker.task al repositorio."
        ) from exc
    return ruta_modelo


def registrar_sombreros(carpeta: Path) -> dict[int, Path]:
    """Localiza las cuatro resoluciones utilizadas por el notebook."""
    carpeta = Path(carpeta)
    rutas = {
        1000: carpeta / "sombreroF-ASI1K.png",
        2000: carpeta / "sombreroF-ASI2K.png",
        4000: carpeta / "sombreroF-ASI4K.png",
        8000: carpeta / "sombreroF-ASI8K.png",
    }
    faltantes = [ruta.name for ruta in rutas.values() if not ruta.exists()]
    if faltantes:
        raise FileNotFoundError(
            "Faltan estos sombreros dentro de la carpeta 'sombreros': "
            + ", ".join(faltantes)
        )
    return rutas


def recortar_transparencia(imagen: Image.Image) -> Image.Image:
    """Recorta solo márgenes completamente transparentes; conserva todos los colores."""
    imagen_rgba = imagen.convert("RGBA")
    canal_alpha = imagen_rgba.getchannel("A")
    alpha = np.asarray(canal_alpha)

    if alpha.min() == 255:
        raise ValueError(
            "El sombrero no contiene transparencia real; todos sus valores alfa son 255."
        )

    caja_visible = canal_alpha.getbbox()
    if caja_visible is None:
        raise ValueError("El sombrero es completamente transparente.")

    return imagen_rgba.crop(caja_visible)


def superponer_rgba(
    imagen_base_rgb: np.ndarray,
    accesorio_rgba: Image.Image,
    posicion_x: float,
    posicion_y: float,
) -> np.ndarray:
    """Superpone un accesorio RGBA y recorta automáticamente lo que salga del lienzo."""
    base = np.asarray(imagen_base_rgb, dtype=np.uint8).copy()
    accesorio = np.asarray(accesorio_rgba.convert("RGBA"), dtype=np.uint8)

    alto_base, ancho_base = base.shape[:2]
    alto_acc, ancho_acc = accesorio.shape[:2]
    posicion_x = int(round(posicion_x))
    posicion_y = int(round(posicion_y))

    x_inicio = max(0, posicion_x)
    y_inicio = max(0, posicion_y)
    x_final = min(ancho_base, posicion_x + ancho_acc)
    y_final = min(alto_base, posicion_y + alto_acc)

    if x_inicio >= x_final or y_inicio >= y_final:
        raise ValueError("El sombrero quedó completamente fuera de la imagen.")

    ax1 = x_inicio - posicion_x
    ay1 = y_inicio - posicion_y
    ax2 = ax1 + (x_final - x_inicio)
    ay2 = ay1 + (y_final - y_inicio)

    recorte_accesorio = accesorio[ay1:ay2, ax1:ax2]
    recorte_base = base[y_inicio:y_final, x_inicio:x_final].astype(np.float32)
    alpha = recorte_accesorio[:, :, 3:4].astype(np.float32) / 255.0
    color = recorte_accesorio[:, :, :3].astype(np.float32)
    composicion = color * alpha + recorte_base * (1.0 - alpha)

    base[y_inicio:y_final, x_inicio:x_final] = np.clip(
        composicion, 0, 255
    ).astype(np.uint8)
    return base


def _detectar_landmarks(foto_rgb: np.ndarray, ruta_modelo: Path) -> np.ndarray:
    alto, ancho = foto_rgb.shape[:2]
    opciones = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(ruta_modelo)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )

    imagen_mp = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(foto_rgb),
    )
    with vision.FaceLandmarker.create_from_options(opciones) as landmarker:
        resultado = landmarker.detect(imagen_mp)

    if not resultado.face_landmarks:
        raise ValueError(
            "No se detectó ningún rostro. Usa una fotografía frontal, nítida y bien iluminada."
        )

    return np.array(
        [[p.x * ancho, p.y * alto] for p in resultado.face_landmarks[0]],
        dtype=np.float32,
    )


def procesar_fotografia(
    fotografia: Image.Image,
    carpeta_sombreros: Path,
    ruta_modelo: Path,
    tamano_salida: int = 320,
    progreso: Callable[[int, str], None] | None = None,
) -> ResultadoProcesamiento:
    """Ejecuta el flujo completo validado en el notebook."""
    if tamano_salida < 128 or tamano_salida > 2048:
        raise ValueError("El tamaño de salida debe estar entre 128 y 2048 píxeles.")

    _notificar(progreso, 5, "Preparando archivos")
    rutas_sombreros = registrar_sombreros(carpeta_sombreros)
    ruta_modelo = preparar_modelo(ruta_modelo)

    foto_original = ImageOps.exif_transpose(fotografia).convert("RGB")
    foto_rgb = np.ascontiguousarray(np.asarray(foto_original, dtype=np.uint8))
    alto_original, ancho_original = foto_rgb.shape[:2]
    if min(alto_original, ancho_original) < 200:
        raise ValueError("La fotografía es demasiado pequeña; usa una imagen de al menos 200 px.")

    _notificar(progreso, 25, "Detectando el rostro")
    puntos_originales = _detectar_landmarks(foto_rgb, ruta_modelo)

    referencias = {nombre: puntos_originales[indice] for nombre, indice in IDX.items()}
    sien_izq, sien_der = referencias["sien_izq"], referencias["sien_der"]
    ojo_izq, ojo_der = referencias["ojo_izq"], referencias["ojo_der"]
    frente, menton = referencias["frente"], referencias["menton"]

    centro_sienes = (sien_izq + sien_der) / 2
    ancho_cabeza = float(np.linalg.norm(sien_der - sien_izq))
    altura_rostro = float(np.linalg.norm(menton - frente))
    centro_cabeza = np.array(
        [centro_sienes[0], frente[1] + altura_rostro * 0.18], dtype=np.float32
    )

    _notificar(progreso, 45, "Creando el recorte cuadrado")
    lado = max(ancho_cabeza * 2.8, altura_rostro * 2.0)
    centro_x = centro_cabeza[0]
    centro_y = frente[1] + altura_rostro * 0.35
    x1 = int(round(centro_x - lado / 2))
    y1 = int(round(centro_y - lado / 2))
    x2 = int(round(x1 + lado))
    y2 = int(round(y1 + lado))

    pad_izq = max(0, -x1)
    pad_sup = max(0, -y1)
    pad_der = max(0, x2 - ancho_original)
    pad_inf = max(0, y2 - alto_original)
    foto_expandida = cv2.copyMakeBorder(
        foto_rgb,
        pad_sup,
        pad_inf,
        pad_izq,
        pad_der,
        borderType=cv2.BORDER_REPLICATE,
    )
    x1, x2 = x1 + pad_izq, x2 + pad_izq
    y1, y2 = y1 + pad_sup, y2 + pad_sup
    foto_perfil = foto_expandida[y1:y2, x1:x2].copy()
    if foto_perfil.size == 0:
        raise ValueError("No fue posible generar el recorte de la fotografía.")

    puntos_perfil = puntos_originales.copy()
    puntos_perfil[:, 0] += pad_izq - x1
    puntos_perfil[:, 1] += pad_sup - y1

    sien_izq_p = puntos_perfil[IDX["sien_izq"]]
    sien_der_p = puntos_perfil[IDX["sien_der"]]
    ojo_izq_p = puntos_perfil[IDX["ojo_izq"]]
    ojo_der_p = puntos_perfil[IDX["ojo_der"]]
    centro_sienes_p = (sien_izq_p + sien_der_p) / 2
    ancho_cabeza_p = float(np.linalg.norm(sien_der_p - sien_izq_p))
    angulo_p = float(
        np.degrees(
            np.arctan2(
                ojo_der_p[1] - ojo_izq_p[1],
                ojo_der_p[0] - ojo_izq_p[0],
            )
        )
    )

    ceja_izq_interna = puntos_perfil[107]
    ceja_der_interna = puntos_perfil[336]
    punto_apoyo = (ceja_izq_interna + ceja_der_interna) / 2
    punto_apoyo[0] = centro_sienes_p[0]

    _notificar(progreso, 65, "Seleccionando y ajustando el sombrero")
    ancho_objetivo = max(1, int(round(ancho_cabeza_p * 2.20)))
    escala_interna = 2
    ancho_requerido = int(round(ancho_objetivo * escala_interna * 1.10))
    resolucion = next(
        (r for r in sorted(rutas_sombreros) if r >= ancho_requerido),
        max(rutas_sombreros),
    )
    ruta_sombrero = rutas_sombreros[resolucion]
    sombrero_original = Image.open(ruta_sombrero).convert("RGBA")
    sombrero_limpio = recortar_transparencia(sombrero_original)
    relacion = sombrero_limpio.height / sombrero_limpio.width
    alto_objetivo = max(1, int(round(ancho_objetivo * relacion * 1.18)))

    lanczos = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
    bicubico = Image.Resampling.BICUBIC if hasattr(Image, "Resampling") else Image.BICUBIC
    sombrero_alta = sombrero_limpio.resize(
        (ancho_objetivo * escala_interna, alto_objetivo * escala_interna),
        resample=lanczos,
    )
    sombrero_rotado_alta = sombrero_alta.rotate(
        -angulo_p, resample=bicubico, expand=True
    )
    sombrero_rotado_alta = recortar_transparencia(sombrero_rotado_alta)
    sombrero_rotado = sombrero_rotado_alta.resize(
        (
            max(1, int(round(sombrero_rotado_alta.width / escala_interna))),
            max(1, int(round(sombrero_rotado_alta.height / escala_interna))),
        ),
        resample=lanczos,
    ).filter(ImageFilter.UnsharpMask(radius=0.8, percent=110, threshold=2))

    alpha_rotado = np.asarray(sombrero_rotado.getchannel("A"))
    filas, columnas = np.where(alpha_rotado > 10)
    if len(filas) == 0:
        raise ValueError("No se encontraron píxeles visibles en el sombrero.")

    centro_visible_x = (columnas.min() + columnas.max()) / 2
    parte_inferior_visible = filas.max()
    posicion_x = punto_apoyo[0] - centro_visible_x
    posicion_y = punto_apoyo[1] - parte_inferior_visible

    _notificar(progreso, 85, "Componiendo la imagen final")
    resultado = superponer_rgba(foto_perfil, sombrero_rotado, posicion_x, posicion_y)
    resultado_pil = Image.fromarray(resultado).convert("RGB")
    resultado_final = resultado_pil.resize(
        (tamano_salida, tamano_salida), resample=lanczos
    )

    _notificar(progreso, 100, "Proceso completado")
    return ResultadoProcesamiento(
        imagen=resultado_final,
        resolucion_sombrero=resolucion,
        archivo_sombrero=ruta_sombrero.name,
        ancho_cabeza_px=ancho_cabeza_p,
        angulo_rostro_grados=angulo_p,
    )
