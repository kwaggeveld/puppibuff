from __future__ import annotations

from .codec import Codec
from ..datasets import Dataset
from ..utils import fill_template, wrap

import numpy as np

from numpy.typing import NDArray

#-----------------------------------------------------------------------------

class UnconditionalJetCodec(Codec):
    """Per-channel codec for (pt, eta, phi) jets without conditions.

    pt  -> log1p -> normalise (over all jets)
    eta -> normalise          (over all jets)
    phi -> (sin_phi, cos_phi), or normalise if `s1phi = False`
    """

    s_KINEMATICS = [ "pt", "eta", "phi" ]

    s_REQUIRED = s_KINEMATICS           # Expected by `fit` and `encode` 
    s_DECODED  = s_KINEMATICS           # Returned by `decode`, for HLS

    s_FRACTION_BITS = 12                # Decoded outputs' fractional precision

    s_EXPM1_FRAC_BITS = 8               # `expm1` table entries per unit of log1p(pt)


    def fit(self, data: Dataset) -> None:
        self._check_channels(data)

        if (padded_channels := [ channel for channel in self.s_REQUIRED if data[channel].ndim != 1 ]):
            raise ValueError(f"{ type(self).__name__ } expects flat (N,) channels, "
                             f"{ type(data).__name__ }'s { padded_channels } are not.")

        self._fit_stats(*( data[channel] for channel in self.s_KINEMATICS ))

        self.n_features = len(self.s_KINEMATICS) + self.s1phi # phi -> (sin, cos) adds one

    def encode(self, data: Dataset) -> NDArray:
        encoded_channels = self._encode_channels(
            *( data[channel] for channel in self.s_KINEMATICS )
        )
                                        # (N, n_features)
        return np.column_stack(encoded_channels)


    def decode(self, out: NDArray, conditions: NDArray | None = None) -> dict[str, NDArray]:
        kinematics = self._decode_channels(*out.T)

        return dict(zip(self.s_KINEMATICS, kinematics)) \
               | self._named_conditions(conditions, len(out))


    @property
    def n_decoded(self) -> int:
        """Every decoded channel."""
        return len(self.s_DECODED)


    @property
    def decoded_precision(self) -> str:
        """An `ap_fixed` covering every decoded channel's observed range."""
        largest = max(abs(self.pt_min),  abs(self.pt_max),
                      abs(self.eta_min), abs(self.eta_max),
                      np.pi)            # phi wraps to [-pi, pi)

        integer = int(np.ceil(np.log2(largest))) + 1        # Plus a sign bit

        return f"ap_fixed<{ integer + self.s_FRACTION_BITS }, { integer }>"


    @property
    def expm1_scaling(self) -> int:
        """`expm1` table entries per unit of log1p(pt). Used to convert value 
        <-> table idx. idx / scale in the init, value * scale in the lookup.
        """
        return 1 << self.s_EXPM1_FRAC_BITS


    @property
    def expm1_table_size(self) -> int:
        """Enough `expm1` entries to reach log1p(pt_max) given the scaling,
        so that clamping the index saturates at the observed range.
        """
        return int(np.ceil(np.log1p(self.pt_max) * self.expm1_scaling))


    @property
    def expm1_table(self) -> str:
        """Compute the `expm1` table's entries, format as C++ initialiser list."""
                                        # Bottom clipped to pt_min, the top is
        entries = np.maximum(           # within a bin of pt_max by construction
            np.expm1(np.arange(self.expm1_table_size) / self.expm1_scaling),
            self.pt_min,
        )

        per_line = 6
        return "\n".join(
            "    " + " ".join(f"{ entry :.6f}," for entry in row)
            for row in (entries[idx : idx + per_line]
                        for idx in range(0, len(entries), per_line))
        )


    def decode_cpp(self) -> str:
        if self.s1phi:                  # `_decode_channels` needs arctan2
            raise NotImplementedError(
                "`decode_cpp` cannot emit the s1phi (sin, cos) decoding of phi. "
                "Fit the codec with s1phi = False."
            )

        return fill_template("puppibuff.codecs", "jetcodec.cpp")


    def decode_params_hh(self) -> str:
        return fill_template("puppibuff.codecs", self.s_DECODE_PARAMS,
            pt_mean  = self.pt_mean,
            pt_std   = self.pt_std,
            eta_mean = self.eta_mean,
            eta_std  = self.eta_std,
            phi_mean = self.phi_mean / (2 * np.pi),  # phi is decoded in turns
            phi_std  = self.phi_std  / (2 * np.pi),

            eta_min = self.eta_min,
            eta_max = self.eta_max,
            two_pi  = 2 * np.pi,

            expm1_scaling    = self.expm1_scaling,
            expm1_table_size = self.expm1_table_size,
            expm1_table      = self.expm1_table,

            turns_width = self.s_FRACTION_BITS + 4,
        )


    def _check_channels(self, data: Dataset) -> None:
        """Check `data`'s included channels and their shape."""
        if missing := set(self.s_REQUIRED) - set(data.channels()):
            raise ValueError(f"{ type(self).__name__ } expects channels "
                             f"{ sorted(missing) } which are not included in "
                             f"{ type(data).__name__ }.")

        for channel in self.s_REQUIRED:
            arr = data[channel]
            if arr.dtype == object or arr.ndim not in ( 1, 2 ):
                raise ValueError(
                    f"Channel { channel !r} is { arr.ndim }-D of dtype "
                    f"{ arr.dtype }. { type(self).__name__ } expects a flat (N,) "
                    f"or a padded (N, M) array."
                )


    def _fit_stats(self, pt: NDArray, eta: NDArray, phi: NDArray) -> None:
        """Set pt/eta/phi mean/std/min/max from arrays."""
        logpt = np.log1p(pt)

        self.pt_mean  = float(logpt.mean())
        self.pt_std   = float(logpt.std())
        self.eta_mean = float(eta.mean())
        self.eta_std  = float(eta.std())
        self.phi_mean = float(phi.mean())       # Unused when self.s1phi == True
        self.phi_std  = float(phi.std())
                                                
        self.pt_min  = float(np.nanmin(pt))     # Observed physical ranges 
        self.pt_max  = float(np.nanmax(pt))     # to clip samples to
        self.eta_min = float(np.nanmin(eta))
        self.eta_max = float(np.nanmax(eta))
        self.phi_min = float(np.nanmin(phi))
        self.phi_max = float(np.nanmax(phi))


    def _encode_channels(
        self, pt: NDArray, eta: NDArray, phi: NDArray
    ) -> tuple[NDArray, ...]:
        """Normalise log(1 + pt) and eta. Encode phi as (sin(phi), cos(phi)) 
        if self.s1phi, else normalise.
        """
        std_pt  = (np.log1p(pt) - self.pt_mean) / self.pt_std
        std_eta = (eta - self.eta_mean) / self.eta_std

        if self.s1phi:
            return std_pt, std_eta, np.sin(phi), np.cos(phi)

        std_phi = (phi - self.phi_mean) / self.phi_std
        return std_pt, std_eta, std_phi


    def _decode_channels(                      # (sin, cos) or std_phi
        self, std_pt: NDArray, std_eta: NDArray, *phi_channels: NDArray
    ) -> tuple[NDArray, NDArray, NDArray]:
        """Rescale e^pt - 1 and eta back to observed mean, std. Decode phi
        as arctan2(sin(phi), cos(phi)) if self.s1phi, else rescale back, then
        wrap to [-pi, pi).
        """
        pt  = np.expm1(std_pt * self.pt_std + self.pt_mean)
        eta = std_eta * self.eta_std + self.eta_mean

                                        # if self.s1phi: 
                                        #   phi_channels = (sin_phi, cos_phi)
                                        # else:     phi_channels = (std_phi,)
        phi = (np.arctan2(*phi_channels) if self.s1phi          # -> (-pi, pi]
                else phi_channels[0] * self.phi_std + self.phi_mean)
        
        return (                        # Clip to observed range, 
            np.clip(pt,  self.pt_min,  self.pt_max),
            np.clip(eta, self.eta_min, self.eta_max),
            wrap(phi),                  # to [-pi, pi)
        )


class JetCodec(UnconditionalJetCodec):
    """UnconditionalJetCodec for a constituent-level dataset's jet-level
    kinematics, conditioned on the multiplicity.
    """

    s_KINEMATICS = [ "jet_pt", "jet_eta", "jet_phi" ]
    s_CONDITIONS = [ "multiplicity" ]

    s_REQUIRED = s_KINEMATICS + s_CONDITIONS
    s_DECODED  = s_KINEMATICS + s_CONDITIONS

    multiplicity_prior: list[float]     # P(m) in the training cut, by m

    def fit(self, data: Dataset) -> None:
        super().fit(data)

        counts = np.bincount(data["multiplicity"].astype(int))
        self.multiplicity_prior = (counts / counts.sum()).tolist()