from __future__ import annotations

from .jetcodec import UnconditionalJetCodec
from .. import utils
from ..datasets import Dataset

import numpy as np

from numpy.typing import NDArray

#-----------------------------------------------------------------------------

class ConstituentCodec(UnconditionalJetCodec):
    """UnconditionalJetCodec's per-channel normalisation for padded (N, M)
    constituents relative to their jet, conditioned on the jet-level
    kinematics. Decodes back to absolute kinematics.
    """
    s_KINEMATICS = [ "pt", "eta", "phi" ]
                                        # Multiplicity first: it masks the slots
    s_CONDITIONS = [ "multiplicity", "jet_pt", "jet_eta", "jet_phi" ]

    s_REQUIRED = s_KINEMATICS + [ "real" ] + s_CONDITIONS
    s_DECODED  = s_KINEMATICS + [ "real" ] + s_CONDITIONS

    max_multiplicity: int               # Slots per jet, M

    def fit(self, data: Dataset) -> None:
        self._check_channels(data)
        relative = utils.relative(data)
                                        # Exclude padded slots from statistics
        real = utils.bool_mask(data["real"])
        self._fit_stats(
            relative["rel_pt" ][real], 
            relative["rel_eta"][real], 
            relative["rel_phi"][real]
        )
                                        # phi -> (sin, cos) adds one
        self.n_features       = len(self.s_KINEMATICS) + self.s1phi
        self.max_multiplicity = data["real"].shape[1]


    def encode(self, data: Dataset) -> NDArray:
        relative = utils.relative(data)
        encoded_channels = self._encode_channels(
            relative["rel_pt"], relative["rel_eta"], relative["rel_phi"]
        )                               # (N, n_features, M)
        jets = np.stack(encoded_channels, axis = 1)
                                        # (N, n_features * M), channel-major
        return jets.reshape(len(jets), -1).astype(np.float32)


    def decode(self, out: NDArray) -> dict[str, NDArray]:
                                        # (N, n_features * M + n_conditions),
                                        # conditions last -> (N, n_features, M)
        n_encoded  = self.n_features * self.max_multiplicity
        jets       = out[:, :n_encoded].reshape(len(out), self.n_features, self.max_multiplicity)
        conditions = dict(zip(self.s_CONDITIONS, out[:, n_encoded:].T))
        real       = utils.real_slots(conditions["multiplicity"], self.max_multiplicity)

        rel_pt, rel_eta, rel_phi = self._decode_channels(*np.moveaxis(jets, 1, 0))
                                        # (N, 1), to broadcast over the slots
        jet_pt, jet_eta, jet_phi = ( conditions[key][:, None] for key in ( "jet_pt", "jet_eta", "jet_phi" ) )

        absolute = {                    # Back out of the jet's frame
            "pt":  rel_pt * jet_pt,
            "eta": rel_eta + jet_eta,
            "phi": utils.wrap(rel_phi + jet_phi),
        }
                                        # pt-descending as in the data, padding last
        order    = np.argsort(np.where(real, -absolute["pt"], np.inf), axis = 1)
        absolute = { channel: np.take_along_axis(values, order, axis = 1)
                     for channel, values in absolute.items() }

        return utils.apply_mask(absolute, real) \
               | { "real": real.astype(np.float32) } \
               | conditions
