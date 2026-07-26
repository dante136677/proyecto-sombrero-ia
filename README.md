# Sombrero IA

Aplicación Streamlit adaptada del notebook `Proyecto Sombrero IA.ipynb`.

## Archivos necesarios

Coloca estos cuatro PNG transparentes dentro de `sombreros/`:

- `sombreroF-ASI1K.png`
- `sombreroF-ASI2K.png`
- `sombreroF-ASI4K.png`
- `sombreroF-ASI8K.png`

`face_landmarker.task` se descarga automáticamente durante la primera ejecución. También puede colocarse manualmente en la raíz del proyecto.

## Ejecución local

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Streamlit Community Cloud

Selecciona `streamlit_app.py` como archivo principal de la aplicación.
