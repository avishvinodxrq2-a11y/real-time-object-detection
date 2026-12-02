
import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model.predict(
        frame,
        conf=0.20,
        verbose=False
    )

    annotated_frame = results[0].plot()

    cv2.imshow("YOLO Detection Test", annotated_frame)

    # Print detected objects
    for result in results:
        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            print(
                model.names[class_id],
                round(confidence, 2)
            )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
