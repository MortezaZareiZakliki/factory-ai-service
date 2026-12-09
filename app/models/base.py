from abc import ABC, abstractmethod
from pathlib import Path


class BasePredictor(ABC):
    """Interface for swappable ML models."""

    @abstractmethod
    def train(self, X, y) -> None: ...

    @abstractmethod
    def predict(self, features: dict) -> dict: ...

    @abstractmethod
    def save(self, path: Path) -> None: ...

    @abstractmethod
    def load(self, path: Path) -> None: ...