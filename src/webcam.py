
import cv2

# Access the default webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot access webcam")
    exit()

while True:

    # Capture a frame
    ret, frame = cap.read()

    if not ret:
        break

    # Display the frame
    cv2.imshow("Live Webcam", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

