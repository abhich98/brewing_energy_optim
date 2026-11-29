"""Common interface for standalone cooling optimizers."""

from abc import ABC, abstractmethod

from pyomo.environ import ConcreteModel


class BaseCoolingOptimizer(ABC):
    """Build and solve a cooling prediction model independently of the plant."""

    @abstractmethod
    def build(self) -> ConcreteModel:
        """Construct the optimization model."""

    @abstractmethod
    def solve(self, model: ConcreteModel):
        """Solve a previously constructed model."""
