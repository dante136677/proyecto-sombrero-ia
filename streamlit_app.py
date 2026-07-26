from __future__ import annotations

from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

from procesamiento import procesar_fotografia


BASE_DIR = Path(__file__).resolve().parent
CARPETA_SOMBREROS = BASE_DIR / "sombreros"
RUTA_MODELO = BASE_DIR / "face_landmarker.task"

st.set_page_config(
    page_title="Sombrero IA",
    page_icon="🎩",
    layout="centered",
)

st.title("Sombrero IA")
st.write(
    "Sube una fotografía frontal. El sistema detectará el rostro, realizará "
    "un recorte cuadrado y colocará automáticamente el sombrero."
)

archivo = st.file_uploader(
    "Selecciona una fotografía",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=False,
)

tamano_salida = st.select_slider(
    "Resolución de salida",
    options=[320, 640, 1080, 1600],
    value=320,
    format_func=lambda x: f"{x} × {x} px",
)

if archivo is not None:
    try:
        foto = Image.open(archivo)
        st.image(foto, caption="Fotografía original", use_container_width=True)
    except (UnidentifiedImageError, OSError):
        st.error("El archivo seleccionado no es una imagen válida.")
        st.stop()

    if st.button("Procesar fotografía", type="primary", use_container_width=True):
        barra = st.progress(0, text="Iniciando")

        def actualizar(valor: int, texto: str) -> None:
            barra.progress(valor, text=texto)

        try:
            resultado = procesar_fotografia(
                fotografia=foto,
                carpeta_sombreros=CARPETA_SOMBREROS,
                ruta_modelo=RUTA_MODELO,
                tamano_salida=tamano_salida,
                progreso=actualizar,
            )
        except Exception as exc:
            barra.empty()
            st.error(str(exc))
        else:
            st.session_state["resultado"] = resultado
            barra.empty()

if "resultado" in st.session_state:
    resultado = st.session_state["resultado"]
    st.success("Imagen generada correctamente.")
    st.image(
        resultado.imagen,
        caption="Resultado final",
        use_container_width=True,
    )

    with st.expander("Detalles del procesamiento"):
        st.write(f"Sombrero seleccionado: `{resultado.archivo_sombrero}`")
        st.write(f"Resolución fuente: {resultado.resolucion_sombrero} px")
        st.write(f"Ancho facial detectado: {resultado.ancho_cabeza_px:.1f} px")
        st.write(f"Inclinación corregida: {resultado.angulo_rostro_grados:.2f}°")

    buffer = BytesIO()
    resultado.imagen.save(buffer, format="PNG", optimize=True)
    st.download_button(
        "Descargar imagen final",
        data=buffer.getvalue(),
        file_name="resultado_sombrero.png",
        mime="image/png",
        use_container_width=True,
    )

st.caption(
    "Para obtener un mejor resultado, utiliza una imagen nítida, frontal y con buena iluminación."
)
