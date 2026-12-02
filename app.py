
import streamlit as st
import cv2
import tempfile
import os
import time
import pandas as pd

from src.detection import load_model, get_device

from src.tracking import (
    track_objects,
    get_annotated_frame
)

from src.counting import (
    process_detections,
    get_unique_object_summary
)

from src.utils import (
    resize_frame,
    convert_bgr_to_rgb,
    calculate_fps
)


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Real-Time Object Detection System",
    page_icon="🎯",
    layout="wide"
)


# ==================================================
# 2. LOAD MODEL
# ==================================================

@st.cache_resource
def initialize_model():

    return load_model("yolo11n.pt")


model = initialize_model()

device = get_device()


# ==================================================
# 3. APPLICATION HEADER
# ==================================================

st.title(
    "Real-Time Object Detection and Tracking System"
)

st.write(
    "Detect, classify and track multiple objects "
    "using YOLO and ByteTrack."
)

st.divider()


# ==================================================
# 4. SIDEBAR SETTINGS
# ==================================================

st.sidebar.header("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=1.00,
    value=0.50,
    step=0.05
)

max_width = st.sidebar.slider(
    "Maximum Display Width",
    min_value=400,
    max_value=1400,
    value=800,
    step=50
)


if device == 0:

    st.sidebar.success("GPU Enabled")

else:

    st.sidebar.info("Using CPU")


# ==================================================
# 5. VIDEO UPLOAD
# ==================================================

st.subheader("Upload Video")

uploaded_file = st.file_uploader(
    "Choose a video",
    type=["mp4", "avi", "mov", "mkv"]
)


# ==================================================
# 6. VIDEO PROCESSING
# ==================================================

if uploaded_file is not None:

    video_path = None

    cap = None

    try:

        # Save uploaded video temporarily

        extension = os.path.splitext(
            uploaded_file.name
        )[1]

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=extension
        ) as temp_file:

            temp_file.write(
                uploaded_file.getbuffer()
            )

            video_path = temp_file.name


        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():

            st.error("Unable to open video.")

            st.stop()


        # ==================================================
        # 7. VIDEO INFORMATION
        # ==================================================

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        video_fps = cap.get(
            cv2.CAP_PROP_FPS
        )


        st.subheader("Video Information")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Resolution",
            f"{width} × {height}"
        )

        col2.metric(
            "Total Frames",
            total_frames
        )

        col3.metric(
            "Video FPS",
            f"{video_fps:.2f}"
        )


        # ==================================================
        # 8. DISPLAY COMPONENTS
        # ==================================================

        st.subheader("Detection Output")

        video_display = st.empty()

        col1, col2, col3, col4 = st.columns(4)

        fps_display = col1.empty()

        inference_display = col2.empty()

        current_display = col3.empty()

        unique_display = col4.empty()

        progress_bar = st.progress(0)


        # ==================================================
        # 9. TRACKING DATA
        # ==================================================

        tracked_objects = {}

        detection_history = []

        frame_count = 0

        last_annotated_frame = None


        # ==================================================
        # 10. PROCESS VIDEO
        # ==================================================

        while cap.isOpened():

            frame_start = time.perf_counter()

            ret, frame = cap.read()

            if not ret:

                break

            frame_count += 1


            # ----------------------------------------------
            # OBJECT DETECTION AND TRACKING
            # ----------------------------------------------

            inference_start = time.perf_counter()

            result = track_objects(
                model,
                frame,
                confidence,
                device
            )

            inference_end = time.perf_counter()

            inference_time = (
                inference_end - inference_start
            ) * 1000


            # ----------------------------------------------
            # OBJECT COUNTING AND HISTORY
            # ----------------------------------------------

            current_counts = process_detections(
                result,
                model,
                frame_count,
                tracked_objects,
                detection_history
            )


            # ----------------------------------------------
            # ANNOTATION
            # ----------------------------------------------

            annotated = get_annotated_frame(result)


            # ----------------------------------------------
            # RESIZE FRAME
            # ----------------------------------------------

            annotated = resize_frame(
                annotated,
                max_width
            )


            # ----------------------------------------------
            # COLOR CONVERSION
            # ----------------------------------------------

            annotated_rgb = convert_bgr_to_rgb(
                annotated
            )


            # ----------------------------------------------
            # DISPLAY VIDEO
            # ----------------------------------------------

            video_display.image(
                annotated_rgb,
                channels="RGB",
                width="stretch"
            )

            last_annotated_frame = annotated_rgb.copy()


            # ----------------------------------------------
            # PERFORMANCE CALCULATION
            # ----------------------------------------------

            frame_end = time.perf_counter()

            fps = calculate_fps(
                frame_start,
                frame_end
            )


            # ----------------------------------------------
            # DISPLAY METRICS
            # ----------------------------------------------

            fps_display.metric(
                "Processing FPS",
                f"{fps:.2f}"
            )

            inference_display.metric(
                "Inference Time",
                f"{inference_time:.2f} ms"
            )

            current_display.metric(
                "Current Objects",
                sum(current_counts.values())
            )

            unique_display.metric(
                "Unique Tracked Objects",
                len(tracked_objects)
            )


            # ----------------------------------------------
            # PROGRESS BAR
            # ----------------------------------------------

            if total_frames > 0:

                progress = min(
                    frame_count / total_frames,
                    1.0
                )

                progress_bar.progress(progress)


        # ==================================================
        # 11. RELEASE VIDEO
        # ==================================================

        cap.release()

        cap = None


        # ==================================================
        # 12. DETECTION SUMMARY
        # ==================================================

        st.divider()

        st.subheader("Detection Summary")

        st.metric(
            "Total Unique Tracked Objects",
            len(tracked_objects)
        )


        summary = get_unique_object_summary(
            tracked_objects
        )


        if summary:

            summary_df = pd.DataFrame(
                list(summary.items()),
                columns=["Object", "Unique Count"]
            )

            st.dataframe(
                summary_df,
                width="stretch",
                hide_index=True
            )

        else:

            st.info("No objects were tracked.")


        # ==================================================
        # 13. DETECTION HISTORY
        # ==================================================

        st.divider()

        st.subheader("Detection History")


        if detection_history:

            history_df = pd.DataFrame(
                detection_history
            )

            st.dataframe(
                history_df,
                width="stretch"
            )


            csv_data = history_df.to_csv(
                index=False
            ).encode("utf-8")


            st.download_button(
                label="Download Detection History CSV",
                data=csv_data,
                file_name="detection_history.csv",
                mime="text/csv"
            )

        else:

            st.info("No detection history available.")


        # ==================================================
        # 14. SCREENSHOT DOWNLOAD
        # ==================================================

        st.divider()

        st.subheader("Screenshot")


        if last_annotated_frame is not None:

            screenshot = cv2.imencode(
                ".jpg",
                cv2.cvtColor(
                    last_annotated_frame,
                    cv2.COLOR_RGB2BGR
                )
            )[1].tobytes()


            st.download_button(
                label="Download Screenshot",
                data=screenshot,
                file_name="detection_screenshot.jpg",
                mime="image/jpeg"
            )


        # ==================================================
        # 15. COMPLETION
        # ==================================================

        st.success(
            "Video processing completed successfully!"
        )


    finally:

        if cap is not None:

            cap.release()

        if video_path and os.path.exists(video_path):

            os.remove(video_path)


# ==================================================
# 16. EMPTY STATE
# ==================================================

else:

    st.info(
        "Upload a video to begin object detection "
        "and tracking."
    )


# ==================================================
# 17. FOOTER
# ==================================================

st.divider()

st.caption(
    "Developed using Python, OpenCV, YOLO, "
    "PyTorch, ByteTrack and Streamlit."
)
