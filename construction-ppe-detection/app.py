from pathlib import Path
import io
import os
import time

import streamlit as st
from PIL import Image
from ultralytics import YOLO

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", APP_DIR / "models" / "best.pt"))
MODEL_REPO = os.getenv("MODEL_REPO", "").strip()
MODEL_FILENAME = os.getenv("MODEL_FILENAME", "best.pt")

st.set_page_config(
    page_title="Construction PPE Detector",
    page_icon="🦺",
    layout="wide",
)

@st.cache_resource(show_spinner="Loading the fine-tuned YOLO11 model...")
def load_model():
    path = MODEL_PATH
    if not path.exists() and MODEL_REPO:
        from huggingface_hub import hf_hub_download
        downloaded = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILENAME)
        path = Path(downloaded)
    if not path.exists():
        raise FileNotFoundError(
            f"Fine-tuned weights not found at {path}. Put best.pt in the models/ "
            "folder, or configure MODEL_REPO and MODEL_FILENAME."
        )
    return YOLO(str(path))

st.title("🦺 Construction PPE Detection")
st.write(
    "Upload a construction-site image to detect people, protective equipment, "
    "forklifts, and visible missing-PPE indicators."
)
st.caption("Model: fine-tuned YOLO11 Nano · Dataset: Ultralytics Construction-PPE")

with st.sidebar:
    st.header("Detection settings")
    confidence = st.slider("Minimum confidence", 0.05, 0.95, 0.25, 0.05)
    image_size = st.select_slider("Inference image size", options=[320, 416, 512, 640, 768, 960], value=640)
    st.divider()
    st.caption("Predictions are model outputs and should be reviewed by a qualified safety professional.")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
    help="Supported formats: JPG, JPEG, PNG, WEBP, BMP.",
)

if uploaded_file is not None:
    try:
        original = Image.open(uploaded_file).convert("RGB")
        with st.spinner("Running object detection..."):
            model = load_model()
            start = time.perf_counter()
            result = model.predict(
                source=original,
                conf=confidence,
                imgsz=image_size,
                verbose=False,
            )[0]
            elapsed_ms = (time.perf_counter() - start) * 1000

        annotated_bgr = result.plot()
        annotated_rgb = annotated_bgr[:, :, ::-1]
        annotated = Image.fromarray(annotated_rgb)

        boxes = result.boxes
        names = result.names
        detections = []
        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                class_id = int(box.cls.item())
                score = float(box.conf.item())
                xyxy = [round(float(v), 1) for v in box.xyxy[0].tolist()]
                detections.append({
                    "Class": names.get(class_id, str(class_id)),
                    "Confidence": f"{score:.1%}",
                    "Bounding box (x1, y1, x2, y2)": str(xyxy),
                })

        left, right = st.columns(2)
        with left:
            st.subheader("Original image")
            st.image(original, use_container_width=True)
        with right:
            st.subheader("Detection result")
            st.image(annotated, use_container_width=True)

        metric_cols = st.columns(3)
        metric_cols[0].metric("Detected objects", len(detections))
        metric_cols[1].metric("Inference time", f"{elapsed_ms:.1f} ms")
        metric_cols[2].metric("Image dimensions", f"{original.width} × {original.height}")

        st.subheader("Detected objects")
        if detections:
            st.dataframe(detections, use_container_width=True, hide_index=True)
        else:
            st.info("No objects met the selected confidence threshold.")

        output = io.BytesIO()
        annotated.save(output, format="PNG")
        st.download_button(
            "Download detection image",
            data=output.getvalue(),
            file_name="ppe_detection_result.png",
            mime="image/png",
            use_container_width=True,
        )

    except Exception as exc:
        st.error(f"Could not process this image: {exc}")
else:
    st.info("Upload an image to begin detection.")

st.divider()
st.caption(
    "Educational demonstration. This system is not a certified safety inspection tool. "
    "A missed or incorrect detection must not be treated as proof of compliance."
)
