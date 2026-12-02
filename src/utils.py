
import cv2


def resize_frame(frame, max_width=800):
    """
    Resize an image while maintaining aspect ratio.
    Does not enlarge smaller images.
    """

    height, width = frame.shape[:2]

    scale = min(1.0, max_width / width)

    new_width = int(width * scale)

    new_height = int(height * scale)

    resized = cv2.resize(
        frame,
        (new_width, new_height)
    )

    return resized


def convert_bgr_to_rgb(frame):
    """
    Convert OpenCV BGR image to RGB.
    """

    return cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


def calculate_fps(start_time, end_time):
    """
    Calculate processing FPS.
    """

    elapsed = end_time - start_time

    if elapsed <= 0:

        return 0

    return 1 / elapsed
