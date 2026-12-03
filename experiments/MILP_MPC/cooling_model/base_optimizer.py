"""Common interface for standalone cooling optimizers."""

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

ModelT = TypeVar("ModelT")


class BaseCoolingOptimizer(ABC, Generic[ModelT]):
    """Build and solve a cooling prediction model independently of the plant."""

    @abstractmethod
    def build(self) -> ModelT:
        """Construct the optimization model."""

    @abstractmethod
    def solve(self, model: ModelT):
        """Solve a previously constructed model."""
