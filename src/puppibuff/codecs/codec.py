from __future__ import annotations

from ..datasets import Dataset
from ..utils import Source, from_state, no_conditions, to_state

from abc import ABC, abstractmethod
import json
from pathlib import Path
import numpy as np

from numpy.typing import NDArray

#-----------------------------------------------------------------------------

class Codec(ABC):
    """The interface between a `Dataset`'s physical channels and the encoded  
    space `FlowBDT` is trained in and samples from.
    """

    s_KINEMATICS: list[str]             # The channels generated
    s_DECODED: list[str]                # The channels `decode` returns
    s_CONDITIONS: list[str] = []        # The channels conditioned on, not encoded

    s_DECODE_TOP = "decode"             # `decode_cpp`'s HLS top function
                                        
    s_DECODE_PARAMS = "codec_params.hh"  # The Codec's fitted constants, 
                                        # which `decode.cpp` reads

    def __init__(self, s1phi: bool = False) -> None:  # Agrees with Config.s1phi
        self.s1phi = s1phi

# --- Main functionality --- 

    @abstractmethod
    def fit(self, data: Dataset) -> None:
        """Set every fitted constant from `data`. Called once on the whole 
        dataset, before `encode`.
        """
        ...

    @abstractmethod
    def encode(self, data: Dataset) -> NDArray:
        """Return `data`'s channels, encoded, as one `(n_events, n_columns)` 
        array. Sort the columns channel-major: channel's columns are consecutive.
        """
        ...

    def conditions(self, data: Source) -> NDArray:
        """Return `data`'s `s_CONDITIONS` as one `(n_events, n_conditions)` array."""
        if not self.s_CONDITIONS:
            return no_conditions(len(data))

        return np.column_stack([ data[channel] for channel in self.s_CONDITIONS ]).astype(np.float32)

    def _named_conditions(self, conditions: NDArray | None, n_events: int) -> dict[str, NDArray]:
        """`conditions` as one `(n_events,)` array per `s_CONDITIONS`."""
        if conditions is None:
            conditions = no_conditions(n_events)

        if conditions.shape[1] != len(self.s_CONDITIONS):
            raise ValueError(f"{ type(self).__name__ } expects { len(self.s_CONDITIONS) } "
                             f"conditions per event, got { conditions.shape[1] }.")

        return dict(zip(self.s_CONDITIONS, conditions.T))

    @abstractmethod
    def decode(self, out: NDArray, conditions: NDArray | None = None) -> dict[str, NDArray]:
        """Reverse the transformations done by `encode`, return as one physical
        array per `s_DECODED`. `out` is `(n_events, n_columns)` as `encode`
        returns. A conditional codec also needs the `conditions` `out` was
        sampled on.
        """
        ...

# --- HLS export ---

    @property
    @abstractmethod
    def n_decoded(self) -> int:
        """How many values `decode` returns per event, i.e. how many output
        links the FPGA design needs.
        """
        ...

    @property
    @abstractmethod
    def decoded_precision(self) -> str:
        """The `ap_fixed` type for decoded events"""
        ...

    @abstractmethod
    def decode_cpp(self) -> str:
        """Write `firmware/decode.cpp`: the HLS block that decodes sampled events
        from normalised space.
        """
        ...

    @abstractmethod
    def decode_params_hh(self) -> str:
        """Write `firmware/codec_params.hh`, the fitted constants `decode.cpp`
        reads.
        """
        ...

# --- Export/import ---

    def save(self, path: Path | str) -> None:
        """Write the Codec's class tag and every attribute to `path` as JSON."""
        with open(path, "w") as file:
            json.dump(to_state(self), file)

    @classmethod
    def load(cls, path: Path | str) -> Codec:
        """Construct the Codec specified by the file's `cls` tag."""
        with open(path) as file:
            codec = from_state(json.load(file))

        if not isinstance(codec, Codec):
            raise TypeError(f"{ path } describes a { type(codec).__name__ }, not a Codec.")

        return codec
