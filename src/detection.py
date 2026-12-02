
from ultralytics import YOLO
import torch


def load_model(model_path="yolo11n.pt"):
    """
    Load the pretrained YOLO model.
    """

    model = YOLO(model_path)

    return model


def get_device():
    """
    Automatically select GPU or CPU.
    """

    if torch.cuda.is_available():

        return 0

    return "cpu"
