
"""
Tracking Module

Handles object detection and multi-object tracking
using YOLO and ByteTrack.
"""


# ==================================================
# 1. IMPORTS
# ==================================================

from ultralytics import YOLO


# ==================================================
# 2. TRACK OBJECTS
# ==================================================

def track_objects(
    model,
    frame,
    confidence=0.5,
    device="cpu"
):
    """
    Detect and track objects in a video frame.

    Parameters:
        model: Loaded YOLO model.
        frame: Input video frame (OpenCV format).
        confidence: Minimum detection confidence.
        device: CPU or GPU device.

    Returns:
        YOLO Results object containing detections
        and tracking IDs.
    """

    results = model.track(
        source=frame,

        persist=True,

        tracker="bytetrack.yaml",

        conf=confidence,

        device=device,

        verbose=False
    )

    return results[0]


# ==================================================
# 3. GET ANNOTATED FRAME
# ==================================================

def get_annotated_frame(result):
    """
    Draw bounding boxes, class labels,
    confidence scores and tracking IDs.

    Parameters:
        result: YOLO Results object.

    Returns:
        Annotated image in BGR format.
    """

    annotated_frame = result.plot(
        boxes=True,
        labels=True,
        conf=True
    )

    return annotated_frame


# ==================================================
# 4. EXTRACT TRACKING INFORMATION
# ==================================================

def get_tracking_information(result, model):
    """
    Extract tracking IDs, object classes,
    confidence scores and bounding boxes.

    Returns:
        List of dictionaries containing
        information about detected objects.
    """

    tracking_data = []

    boxes = result.boxes

    if boxes is None or len(boxes) == 0:

        return tracking_data

    ids = (
        boxes.id.int().cpu().tolist()
        if boxes.id is not None
        else [None] * len(boxes)
    )

    classes = boxes.cls.int().cpu().tolist()

    confidences = boxes.conf.cpu().tolist()

    coordinates = boxes.xyxy.cpu().tolist()


    for track_id, class_id, confidence, bbox in zip(
        ids,
        classes,
        confidences,
        coordinates
    ):

        tracking_data.append({

            "tracking_id": track_id,

            "object": model.names[class_id],

            "class_id": class_id,

            "confidence": confidence,

            "bounding_box": bbox

        })


    return tracking_data


# ==================================================
# 5. GET TRACKING SUMMARY
# ==================================================

def get_tracking_summary(result, model):
    """
    Generate a summary of currently detected objects.
    """

    tracking_data = get_tracking_information(
        result,
        model
    )

    summary = {}

    for item in tracking_data:

        object_name = item["object"]

        summary[object_name] = (
            summary.get(object_name, 0) + 1
        )

    return summary


# ==================================================
# 6. PRINT TRACKING INFORMATION
# ==================================================

def print_tracking_information(result, model):
    """
    Print tracking IDs and object names
    in the terminal.
    """

    tracking_data = get_tracking_information(
        result,
        model
    )

    for item in tracking_data:

        print(
            "Tracking ID:", item["tracking_id"],
            "| Object:", item["object"],
            "| Confidence:", round(item["confidence"], 2)
        )
