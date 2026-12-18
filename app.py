
import streamlit as st
import pandas as pd
import numpy as np
import cv2
import time
import tempfile
import io


from pathlib import Path
from PIL import Image
from ultralytics import YOLO


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Road Object Detection",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Road Object Detection")
st.markdown(
    "Deep learning-based road object detection using a custom-trained "
    "YOLOv8 model on the KITTI dataset."
)


# =========================================================
# 2. MODEL CONFIGURATION
# =========================================================

MODEL_PATH = Path(__file__).parent / "best.pt"


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    return YOLO(str(MODEL_PATH))


try:
    with st.spinner("Loading trained YOLOv8 model..."):
        model = load_model()

except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()


CLASS_NAMES = model.names


# =========================================================
# 3. HELPER FUNCTIONS
# =========================================================

def get_detection_data(result):
    """Extract detection information from YOLO results."""

    detections = []

    for index, box in enumerate(result.boxes):

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        detections.append({
            "Object": index + 1,
            "Class": CLASS_NAMES[class_id],
            "Confidence": round(confidence, 3),
            "X1": round(x1, 1),
            "Y1": round(y1, 1),
            "X2": round(x2, 1),
            "Y2": round(y2, 1)
        })

    return pd.DataFrame(detections)


def get_class_counts(data):
    """Return class-wise detection counts."""

    if data.empty:
        return pd.DataFrame(columns=["Class", "Count"])

    return (
        data["Class"]
        .value_counts()
        .rename_axis("Class")
        .reset_index(name="Count")
    )


def display_detection_metrics(data, inference_time):

    col1, col2, col3 = st.columns(3)

    col1.metric("Objects Detected", len(data))

    col2.metric(
        "Inference Time",
        f"{inference_time:.3f} sec"
    )

    col3.metric(
        "Classes Identified",
        data["Class"].nunique() if not data.empty else 0
    )

    if data.empty:
        st.info("No objects detected.")
        return

    st.subheader("Detection Statistics")

    counts = get_class_counts(data)

    left, right = st.columns(2)

    with left:
        st.markdown("**Class-wise Object Count**")
        st.bar_chart(counts.set_index("Class"))

    with right:
        st.markdown("**Detection Details**")
        st.dataframe(data, use_container_width=True)



def predict_image(image, confidence, iou, image_size):

    # Convert RGB image to OpenCV BGR
    image_array = np.array(image.convert("RGB"))

    image_bgr = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2BGR
    )

    start_time = time.perf_counter()

    result = model.predict(
        source=image_bgr,
        conf=confidence,
        iou=iou,
        imgsz=image_size,
        device="cpu",
        verbose=False
    )[0]

    inference_time = time.perf_counter() - start_time

    # Convert annotated BGR image to RGB
    annotated = cv2.cvtColor(
        result.plot(),
        cv2.COLOR_BGR2RGB
    )

    return annotated, inference_time



# =========================================================
# 4. SIDEBAR - DETECTION SETTINGS
# =========================================================

with st.sidebar:

    st.header("⚙️ Detection Settings")

    confidence = st.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=1.0,
        value=0.25,
        step=0.05
    )

    iou = st.slider(
        "IoU Threshold",
        min_value=0.1,
        max_value=1.0,
        value=0.45,
        step=0.05
    )

    image_size = st.select_slider(
        "Image Resolution",
        options=[320, 480, 640, 800, 960],
        value=640
    )

    st.divider()

    st.markdown("### Model Information")
    st.write("Architecture: YOLOv8")
    st.write("Dataset: KITTI")
    st.write("Device: CPU")
    st.write("Classes:", len(CLASS_NAMES))

    st.divider()

    st.caption(
        "Adjust confidence and IoU thresholds to control "
        "object detection behaviour."
    )


# =========================================================
# 5. APPLICATION TABS
# =========================================================

tab1, tab2, tab3 = st.tabs([
    "🖼️ Image Detection",
    "🎥 Video Detection",
    "ℹ️ About"
])



# =========================================================
# TAB 1 - IMAGE DETECTION
# =========================================================

with tab1:

    st.header("Image-Based Object Detection")

    uploaded_image = st.file_uploader(
        "Upload a road or traffic image",
        type=["jpg", "jpeg", "png"],
        key="single_image"
    )

    if uploaded_image is not None:

        image = Image.open(uploaded_image).convert("RGB")

        st.subheader("Uploaded Image")

        st.image(
            image,
            caption="Original Image",
            use_container_width=True
        )

        if st.button("🔍 Detect Objects", key="detect_image"):

            with st.spinner("Detecting road objects..."):

                annotated, inference_time = predict_image(
                    image,
                    confidence,
                    iou,
                    image_size
                )

            st.success("Detection completed successfully!")

            st.subheader("Detection Result")

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Original Image")

                st.image(
                    image,
                    use_container_width=True
                )

            with col2:
                st.subheader("Detected Objects")

                st.image(
                    annotated,
                    use_container_width=True
                )

            st.caption(
                f"Inference Time: {inference_time:.3f} seconds"
            )

            result_buffer = io.BytesIO()

            Image.fromarray(annotated).save(
                result_buffer,
                format="PNG"
            )

            st.download_button(
                "⬇️ Download Annotated Image",
                data=result_buffer.getvalue(),
                file_name="detected_image.png",
                mime="image/png"
            )


# =========================================================
# TAB 2 - VIDEO DETECTION
# =========================================================

with tab2:

    st.header("Video-Based Object Detection")

    uploaded_video = st.file_uploader(
        "Upload a road traffic video",
        type=["mp4", "avi", "mov"],
        key="video_upload"
    )

    frame_skip = st.slider(
        "Process Every N Frames",
        min_value=1,
        max_value=10,
        value=1
    )

    if uploaded_video is not None:

        st.video(uploaded_video)

        if st.button("▶️ Process Video"):

            progress = st.progress(0)
            status = st.empty()

            try:

                with tempfile.TemporaryDirectory() as temp_dir:

                    input_path = Path(temp_dir) / uploaded_video.name
                    output_path = Path(temp_dir) / "processed_video.mp4"

                    input_path.write_bytes(
                        uploaded_video.getvalue()
                    )

                    cap = cv2.VideoCapture(str(input_path))

                    if not cap.isOpened():
                        raise RuntimeError("Unable to open uploaded video.")

                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

                    fps = cap.get(cv2.CAP_PROP_FPS)
                    total_frames = int(
                        cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    )

                    if width <= 0 or height <= 0:
                        raise RuntimeError("Invalid video dimensions.")

                    if fps <= 0:
                        fps = 25.0

                    writer = cv2.VideoWriter(
                        str(output_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (width, height)
                    )

                    if not writer.isOpened():
                        cap.release()
                        raise RuntimeError(
                            "Unable to initialize video writer."
                        )

                    frame_number = 0
                    total_detections = 0
                    inference_total = 0.0

                    try:

                        while True:

                            ret, frame = cap.read()

                            if not ret:
                                break

                            if frame_number % frame_skip == 0:

                                start = time.perf_counter()

                                result = model.predict(
                                    source=frame,
                                    conf=confidence,
                                    iou=iou,
                                    imgsz=image_size,
                                    device="cpu",
                                    verbose=False
                                )[0]

                                inference_total += (
                                    time.perf_counter() - start
                                )

                                total_detections += len(result.boxes)

                                output_frame = result.plot()

                            else:
                                output_frame = frame

                            writer.write(output_frame)

                            frame_number += 1

                            if total_frames > 0:
                                progress.progress(
                                    min(frame_number / total_frames, 1.0)
                                )

                            status.write(
                                f"Processed {frame_number} frames "
                                f"out of {total_frames or 'unknown'}"
                            )

                    finally:
                        cap.release()
                        writer.release()

                    if not output_path.exists() or output_path.stat().st_size == 0:
                        raise RuntimeError("Video output was not generated.")

                    video_bytes = output_path.read_bytes()

                    st.success("Video processing completed!")

                    st.video(video_bytes)

                    st.download_button(
                        "⬇️ Download Processed Video",
                        data=video_bytes,
                        file_name="processed_video.mp4",
                        mime="video/mp4"
                    )

                    st.divider()

                    col1, col2, col3 = st.columns(3)

                    col1.metric("Frames Processed", frame_number)
                    col2.metric("Detected Objects", total_detections)
                    col3.metric(
                        "Total Inference Time",
                        f"{inference_total:.2f} sec"
                    )

                    if frame_skip > 1:
                        st.info(
                            "Detection was performed on selected frames. "
                            "Frames skipped during processing retain "
                            "their original appearance."
                        )

            except Exception as error:
                st.error(f"Video processing failed: {error}")


# =========================================================
# TAB 4 - ABOUT
# =========================================================

with tab3:

    st.header("About the Project")

    st.markdown("""
    ### Road Object Detection for Autonomous Driving

    This project applies deep learning and computer vision
    techniques to detect road objects in traffic scenes.

    ### Supported Object Classes
    """)

    class_columns = st.columns(4)

    for index, (class_id, class_name) in enumerate(CLASS_NAMES.items()):

        with class_columns[index % 4]:
            st.info(f"**{class_id}** – {class_name}")

    st.divider()

    st.subheader("Application Capabilities")

    st.markdown("""
    1. Image-based object detection
    2. Video-based object detection
    3. Batch image processing
    4. Adjustable detection thresholds
    5. Detection statistics and downloadable results
    """)

    st.divider()

    st.caption(
        "Academic computer vision project. "
        "Detection outputs are experimental and should not be "
        "used as the sole basis for real-world vehicle safety decisions."
    )
