import cv2
import torch
import numpy as np
import ultralytics

print("OpenCV:", cv2.__version__)
print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)

print("CUDA Available:", torch.cuda.is_available())
print("Ultralytics:", ultralytics.__version__)