"""Web page for the object detector: upload an image and see what was found.

    streamlit run app/frontend.py        # start the backend first, see app/backend.py

The model runs in the backend, this page only sends the image and shows the answer.
The second page is app/pages/Monitoring.py.
"""
import sys
from collections import Counter
from pathlib import Path

import streamlit as st

from api_client import BackendError, call_backend

# Streamlit only adds app/ to the import path, but src is one level up.
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.detector.infer import draw, load_image  # noqa: E402  (neither loads PyTorch nor Ultralytics)

DEFAULT_CONF = 0.25
MAX_UPLOAD_MB = 20  # same limit as in the backend
PREDICT_TIMEOUT = 60  # seconds


def request_detections(upload, conf):
    """Send the uploaded file to the backend."""
    files = {"file": (upload.name, upload.getvalue(), upload.type)}
    return call_backend("POST", "/predict", files=files, params={"conf": conf}, timeout=PREDICT_TIMEOUT)


def show_sidebar(model):
    """Settings and model name. Returns the selected confidence."""
    with st.sidebar:
        st.header("Einstellungen")
        conf = st.slider("Mindest-Konfidenz", 0.05, 0.95, DEFAULT_CONF, 0.05,
                         help="Objekte unter diesem Wert werden ausgeblendet")
        st.write(f"**Modell:** {model}")
    return conf


def show_images(data, result):
    """Original and annotated image side by side."""
    left, right = st.columns(2)
    left.subheader("Original")
    left.image(load_image(data), width="stretch")
    right.subheader("Erkannte Objekte")
    right.image(draw(data, result), width="stretch")


def show_numbers(result):
    """Number of objects and the two times measured by the backend."""
    objects, inference, api = st.columns(3)
    objects.metric("Objekte", len(result["detections"]))
    inference.metric("Inferenzzeit", f"{result['inference_ms']:.1f} ms", help="Nur das Modell")
    api.metric("API-Zeit", f"{result['api_ms']:.1f} ms", help="Modell plus Einlesen des Bildes im Backend")


def show_detections(detections):
    """Count per class and one row per detection."""
    if not detections:
        st.info("Mit dieser Mindest-Konfidenz wurde nichts erkannt.")
        return
    counts = Counter(found["class_name"] for found in detections)
    st.subheader("Anzahl pro Klasse")
    st.dataframe([{"Klasse": name, "Anzahl": count} for name, count in counts.most_common()], hide_index=True)
    st.subheader("Einzelne Erkennungen")
    st.dataframe([{"Klasse": found["class_name"], "Konfidenz": found["confidence"], **found["box"]}
                  for found in detections], hide_index=True)
    st.caption("x1, y1: linke obere Ecke der Box, x2, y2: rechte untere Ecke, in Pixeln des Originalbilds")


def main():
    st.set_page_config(page_title="MirrorCam Objekterkennung", layout="wide")
    st.title("MirrorCam Objekterkennung")
    try:
        conf = show_sidebar(call_backend("GET", "/health")["model"])
        upload = st.file_uploader("MirrorCam-Bild hochladen", type=["jpg", "jpeg", "png"],
                                  max_upload_size=MAX_UPLOAD_MB)
        if upload is None:
            return
        result = request_detections(upload, conf)
    except BackendError as error:
        st.error(str(error))
        return
    show_numbers(result)
    show_images(upload.getvalue(), result)
    show_detections(result["detections"])


main()
