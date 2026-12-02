
import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot access webcam")
    exit()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Perform object detection
    results = model(frame, conf=0.5, verbose=False)

    # Draw bounding boxes
    annotated_frame = results[0].plot()

    cv2.imshow(
        "Real-Time Object Detection",
        annotated_frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
