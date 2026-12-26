from __future__ import annotations

from .jetcodec import JetCodec, UnconditionalJetCodec
from .. import utils
from ..datasets import Dataset

import numpy as np

from numpy.typing import NDArray

#-----------------------------------------------------------------------------

class ConstituentCodec(UnconditionalJetCodec):
    """UnconditionalJetCodec's per-channel normalisation for padded (N, M)
    constituents relative to their jet, conditioned on the multiplicity and
    the encoded jet. Decodes back to absolute kinematics.
    """
    s_KINEMATICS = [ "pt", "eta", "phi" ]
                                        # Multiplicity first: it masks the slots
    s_CONDITIONS = [ "multiplicity", "jet_pt", "jet_eta", "jet_phi" ]

    s_REQUIRED = s_KINEMATICS + [ "real" ] + s_CONDITIONS
    s_DECODED  = s_KINEMATICS + [ "real" ] + s_CONDITIONS

    max_multiplicity: int               # Slots per jet, M
    jet_codec: JetCodec                 # Encodes the jet conditioned on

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

        self.jet_codec = JetCodec(self.s1phi)
        self.jet_codec.fit(data)


    def conditions(self, data: Dataset) -> NDArray:
        """Return the multiplicity and the encoded jet as one array."""
        return np.column_stack([ 
            self.jet_codec.conditions(data),
            self.jet_codec.encode(data) 
        ])


    def encode(self, data: Dataset) -> NDArray:
        relative = utils.relative(data)
        encoded_channels = self._encode_channels(
            relative["rel_pt"], relative["rel_eta"], relative["rel_phi"]
        )                               # (N, n_features, M)
        jets = np.stack(encoded_channels, axis = 1)
                                        # (N, n_features * M), channel-major
        return jets.reshape(len(jets), -1).astype(np.float32)


    def decode(self, out: NDArray, conditions: NDArray | None = None) -> dict[str, NDArray]:
        if conditions is None:          # To go to the jet's frame 
            raise ValueError(f"{ type(self).__name__ } needs conditions to decode.")

                                        # (N, 1) and (N, 3) (or (N, 4) if s1phi)
        multiplicity, encoded_jet = conditions[:, :1], conditions[:, 1:]
        jet = self.jet_codec.decode(encoded_jet, multiplicity)

                                        # (N, n_features * M) -> (N, n_features, M)
        encoded = out.reshape(len(out), self.n_features, self.max_multiplicity)
        real    = utils.real_slots(jet["multiplicity"], self.max_multiplicity)

        rel_pt, rel_eta, rel_phi = self._decode_channels(*np.moveaxis(encoded, 1, 0))
                                        # (N, 1), to broadcast over the slots
        jet_pt, jet_eta, jet_phi = ( jet[key][:, None] for key in ( "jet_pt", "jet_eta", "jet_phi" ) )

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
               | jet
