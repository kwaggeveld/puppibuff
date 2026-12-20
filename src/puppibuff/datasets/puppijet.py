from __future__ import annotations

from .npydirdataset import NpyDirDataset

import numpy as np

from numpy.typing import NDArray

#-----------------------------------------------------------------------------

class PuppiJet(NpyDirDataset):
    """The L1 PuppiJet collection: every event's jets, one row per jet."""

    s_CHANNELS = [ "pt", "eta", "phi" ]
    s_CHANNEL_KEYS = { channel: "PuppiJet_" + channel for channel in s_CHANNELS }
    s_LOCATION_ENV = "PUPPIJET_LOCATION"

    def _select(self, data: dict) -> dict[str, NDArray]:
        return {
            channel: np.concatenate(data[raw_key])
            for channel, raw_key in self.s_CHANNEL_KEYS.items()
        }
