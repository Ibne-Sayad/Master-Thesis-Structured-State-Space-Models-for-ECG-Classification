"""Model definitions for ECG classification."""

from src.models.lstm import LSTMClassifier
from src.models.resnet1d import ResNet1DClassifier

__all__ = ["LSTMClassifier", "ResNet1DClassifier"]

