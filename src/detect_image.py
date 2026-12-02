
from ultralytics import YOLO

# Load a lightweight pretrained model
model = YOLO("yolo11n.pt")

# Detect objects in an image
results = model.predict(
    source="test.jpg",
    conf=0.5,
    save=True
)

for result in results:

    for box in result.boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        print("Object:", model.names[class_id])
        print("Confidence:", confidence)

print("Detection completed!")

