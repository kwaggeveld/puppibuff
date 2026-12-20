from __future__ import annotations

from .npydirdataset import NpyDirDataset
from ..utils import multiplicities

from numpy.typing import NDArray

#-----------------------------------------------------------------------------

class L1Puppi(NpyDirDataset):
    """Pre-clustered, zero-padded L1Puppi jet constituents.

    Clustering + padding are done by `scripts/cluster_l1puppi.py`: each .npy file
    holds dense (n_jets, m) arrays per channel (jets padded/truncated to a fixed
    m), plus a `real` mask (1 = genuine constituent, 0 = padding), and the
    jets' own (n_jets,) kinematics over all its constituents, kept as (N,)
    channels with each jet's multiplicity.
    """

    s_JET_KEYS = [ "jet_pt", "jet_eta", "jet_phi" ]
    s_STORED   = [ "pt", "eta", "phi", "real" ] + s_JET_KEYS
    s_CHANNELS = s_STORED + [ "multiplicity" ]
    s_LOCATION_ENV = "CLUSTERED_L1PUPPI_LOCATION"

    def _select(self, data: dict) -> dict[str, NDArray]:
        """One file's channels, with each jet's multiplicity."""
        if missing := set(self.s_JET_KEYS) - set(data):
            raise KeyError(f"No { sorted(missing) } in { self.dir }. Cluster "
                           f"with `scripts/cluster_l1puppi.py`.")

        return { channel: data[channel] for channel in self.s_STORED } \
               | { "multiplicity": multiplicities(data["real"]) }
