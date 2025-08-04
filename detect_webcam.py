import cv2
from ultralytics import YOLO

# Load the pre-trained YOLOv8 model (automatically downloads if not available)
model = YOLO("yolov8n.pt")  # 'n' stands for nano – fastest, lightest model

# Start webcam capture
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam not accessible")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Unable to read frame")
        break

    # Perform human detection
    results = model(frame, verbose=False)

    # Draw bounding boxes on the frame
    annotated_frame = results[0].plot()

    # Display output
    cv2.imshow("Real-time Human Detection", annotated_frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
