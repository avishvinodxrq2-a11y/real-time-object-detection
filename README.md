
# Real-Time Object Detection and Tracking System

A computer vision application built using Python, OpenCV, YOLO and ByteTrack to detect, classify and track multiple objects in video streams.

## Overview

This project implements a real-time object detection and tracking system capable of identifying multiple objects and tracking their movement across consecutive video frames.

The application uses a pretrained YOLO model for object detection and ByteTrack for multi-object tracking.

A Streamlit interface provides an interactive environment for video processing and visualization.

## Features

- Object detection using YOLO
- Multiple object classification
- Bounding box visualization
- Confidence score display
- Multi-object tracking using ByteTrack
- Unique tracking IDs
- Object counting
- FPS measurement
- Inference time measurement
- Detection history
- CSV export
- Screenshot functionality

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Image and video processing |
| YOLO | Object detection |
| PyTorch | Deep learning framework |
| ByteTrack | Object tracking |
| NumPy | Numerical operations |
| Streamlit | Application interface |
| Pandas | Data processing |

## Project Structure

real-time-object-detection/
│
├── assets/
├── src/
├── tests/
├── outputs/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore

## Installation

### 1. Clone the repository

git clone YOUR_REPOSITORY_URL

### 2. Navigate to the project

cd real-time-object-detection

### 3. Create a virtual environment

python -m venv venv

### 4. Activate the environment

Windows:

venv\Scripts\activate

### 5. Install dependencies

pip install -r requirements.txt

### 6. Run the application

streamlit run app.py

## Model

The project uses a pretrained YOLO11n model.

The model supports object detection across multiple classes from the COCO dataset.

ByteTrack is used to maintain object identities across video frames.

## Performance Evaluation

The application evaluates performance using:

- Frames Per Second (FPS)
- Inference time
- Detection confidence
- Object tracking consistency

Measured performance results will be added after testing.

## Limitations

- Detection accuracy depends on lighting and video quality.
- Small objects may be difficult to detect.
- Tracking IDs may change after occlusion.
- Performance depends on available hardware.

## Future Improvements

- Custom YOLO model training
- Virtual line-crossing detection
- Advanced object counting
- Multiple camera support
- Object movement heatmaps

## Author

Avish Vinod
