
def process_detections(
    result,
    model,
    frame_count,
    tracked_objects,
    detection_history
):
    """
    Extract detected objects, count them,
    store unique tracking IDs and record history.
    """

    current_counts = {}

    boxes = result.boxes

    if boxes is None or len(boxes) == 0:

        return current_counts

    classes = boxes.cls.int().cpu().tolist()

    confidences = boxes.conf.cpu().tolist()

    coordinates = boxes.xyxy.cpu().tolist()

    if boxes.id is not None:

        ids = boxes.id.int().cpu().tolist()

    else:

        ids = [None] * len(classes)


    for track_id, class_id, conf, xyxy in zip(
        ids,
        classes,
        confidences,
        coordinates
    ):

        object_name = model.names[class_id]

        # Count currently visible objects
        current_counts[object_name] = (
            current_counts.get(object_name, 0) + 1
        )

        # Store unique tracking IDs
        if track_id is not None:

            tracked_objects[track_id] = object_name

        # Store detection history
        detection_history.append({

            "Frame": frame_count,

            "Tracking ID": track_id,

            "Object": object_name,

            "Confidence": round(conf, 4),

            "X1": round(xyxy[0], 2),

            "Y1": round(xyxy[1], 2),

            "X2": round(xyxy[2], 2),

            "Y2": round(xyxy[3], 2)

        })

    return current_counts


def get_unique_object_summary(tracked_objects):
    """
    Count unique tracked objects by category.
    """

    summary = {}

    for object_name in tracked_objects.values():

        summary[object_name] = (
            summary.get(object_name, 0) + 1
        )

    return summary
