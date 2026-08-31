"""Model definitions for ECG classification."""

from src.models.autoformer import AutoformerClassifier
from src.models.gru import GRUClassifier
from src.models.hybrids import (
    GRUMambaClassifier,
    MambaGRUClassifier,
    MambaResNet1DClassifier,
    ResNet1DMambaClassifier,
)
from src.models.lstm import LSTMClassifier
from src.models.mamba import MambaClassifier, MambaLSTMClassifier
from src.models.patchtst import PatchTSTClassifier
from src.models.resnet1d import ResNet1DClassifier, ResNet50Classifier
from src.models.rnn import RNNClassifier

__all__ = [
    "AutoformerClassifier",
    "GRUClassifier",
    "GRUMambaClassifier",
    "LSTMClassifier",
    "MambaClassifier",
    "MambaGRUClassifier",
    "MambaLSTMClassifier",
    "MambaResNet1DClassifier",
    "PatchTSTClassifier",
    "ResNet1DClassifier",
    "ResNet1DMambaClassifier",
    "ResNet50Classifier",
    "RNNClassifier",
]
