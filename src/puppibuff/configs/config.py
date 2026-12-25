from __future__ import annotations

from ..archive import Model
from ..datasets import Dataset
from ..codecs import Codec, ConstituentCodec
from ..build_trainds import build_trainds, Paths
from ..utils import class_path, import_class

from abc import ABC
from dataclasses import dataclass, field, asdict
import json
import numpy as np

from numpy.typing import NDArray
from typing import ClassVar, TYPE_CHECKING

if TYPE_CHECKING:                       # Runtime import for CLI
    from ..flowbdt import FlowBDT

#-----------------------------------------------------------------------------

DEFAULT_TREE_CONFIG = {
    "n_estimators": 50,
    "max_depth": 6,
    "learning_rate": .1,
    "reg_lambda": 0,
    "tree_method": "hist",
    "max_bin": 1024,                    # Linspace bins, see `FlowBDT._binned`
}

@dataclass
class Config(ABC):
    dataset: ClassVar[type[Dataset]]    # Fixed by each concrete config
    codec:   ClassVar[type[Codec]]

    n_steps:  int = 15
    n_events: int | None = 500_000      # None => train on the entire dataset

    seed: int | None = None             # None => fresh

    s1phi: bool = False                 # Encode phi -> (sin, cos) rather than
                                        # normalising it into one channel

    tree_config: dict = field(default_factory = dict)  # Merged onto DEFAULT_TREE_CONFIG

    linspace_bins: bool = True          # `hist` bins evenly spaced rather than
                                        # at quantiles, see `FlowBDT._binned`

    def __post_init__(self) -> None:
        self.tree_config = DEFAULT_TREE_CONFIG | self.tree_config

    def setup(
        self, 
        data: Dataset | None = None, 
        x0: NDArray | None = None
    ) -> tuple[Dataset, Codec, FlowBDT, Paths, NDArray]:
        """Load the dataset, fit + apply the codec, build the flow-matching
        training set, and construct the (untrained) FlowBDT. Pass an already-loaded
        `data` to reuse it instead of reloading from disk.
        """
        from ..flowbdt import FlowBDT

        data = data if data is not None else self.dataset()

        train_data = data[:self.n_events]

        codec = self.codec(self.s1phi)
        codec.fit(train_data)
        
        train_rng, sample_rng = self.rngs()

        x, y = build_trainds(codec.encode(train_data), self.n_steps, x0, train_rng,
                             conditions = codec.conditions(train_data))

        max_multiplicity = codec.max_multiplicity if isinstance(codec, ConstituentCodec) else None
        flowbdt = FlowBDT(self.tree_config, sample_rng, max_multiplicity,
                          self.linspace_bins)

        return data, codec, flowbdt, x, y

    def train(self, data: Dataset | None = None) -> Model:
        """`setup`, then fit the FlowBDT, return archive"""
        _, codec, flowbdt, x, y = self.setup(data)

        flowbdt.fit(x, y)

        return Model(self, codec, flowbdt)

    def rngs(self) -> tuple[np.random.Generator, np.random.Generator]:
        """Split train- and sample rngs from saved seed"""
        train_rng, sample_rng = np.random.default_rng(self.seed).spawn(2)
        return train_rng, sample_rng

# --- Export/import ---

    def to_dict(self) -> dict:
        """Export as a dict every stored field, together with the config class name."""
        return { "cls": class_path(type(self)) } | asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w") as file:
            json.dump(self.to_dict(), file)

    @classmethod
    def from_dict(cls, fields: dict) -> Config:
        """Construct whichever Config the dict's `cls` tag names."""
        fields = dict(fields)           # Make a copy

        return import_class(fields.pop("cls"))(**fields)

    @classmethod
    def load(cls, path: str) -> Config:
        """Construct whichever Config the file's `cls` tag names."""
        with open(path) as file:
            return cls.from_dict(json.load(file))
