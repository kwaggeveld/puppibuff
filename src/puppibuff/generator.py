from __future__ import annotations

from .archive import ArchiveKind, load_model, save_model, Model
from .codecs import ConstituentCodec, JetCodec

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np

from numpy.typing import NDArray

#-----------------------------------------------------------------------------

JET_FILE         = "jet"
CONSTITUENT_FILE = "constituent"


class Generator:
    """Two-stage generator of constituent-level jets: a multiplicity drawn from
    the jet model's training cut, jet kinematics from `jet_model` given it, and
    constituents from `constituent_model` given both.

    ```
    ┌─────────────────────────┐
    │   Multiplicity prior    │
    └────────────┬────────────┘
                 │ (draw multiplicity)
                 ├──────────────────────────────┐
                 ▼                              │
    ┌─────────────────────────┐                 │
    │        Jet model        │                 │ (m)
    └────────────┬────────────┘                 │
                 │ (encoded jet pT, η, ϕ)       │
                 └───────────────┬──────────────┘
                                 ├───────────────────┐
                                 ▼                   │
                 ┌───────────────────────────────┐   │
                 │       Constituent model       │   │ (m, encoded jet)
                 └───────────────┬───────────────┘   │
                                 │ (rel. pT, Δη, Δϕ) │
                                 ▼                   │
                 ┌───────────────────────────────┐   │
                 │     relative ──► absolute     │◄──┘
                 └───────────────┬───────────────┘
                                 ▼
            Jet (pT, η, φ) with constituents (pT, η, ϕ, real)
    ```
    """

    def __init__(self, jet_model: Model, constituent_model: Model) -> None:
        if not isinstance(jet_model.codec, JetCodec):
            raise TypeError(f"Expected a JetCodec for the jet model, got "
                            f"{ type(jet_model.codec).__name__ }.")

        if not isinstance(constituent_model.codec, ConstituentCodec):
            raise TypeError(f"Expected a ConstituentCodec for the constituent "
                            f"model, got "
                            f"{ type(constituent_model.codec).__name__ }.")

        if jet_model.config.dataset is not constituent_model.config.dataset:
            raise ValueError("The jet and constituent models were trained on "
                             "different datasets.")

                                        # Jet channel statistics (and hence
                                        # encoded space) should be the same 
                                        # between jet and constituent model
        if vars(jet_model.codec) != vars(constituent_model.codec.jet_codec):
            raise ValueError("The jet and constituent models store different "
                             "channel statistics. Train both with the same "
                             "`n_events` and `s1phi`.")

        self.jet_model = jet_model
        self.constituent_model = constituent_model
        self.multiplicity_prior = jet_model.codec.multiplicity_prior

    def sample(
        self,
        n_samples: int,
        rng: np.random.Generator | None = None,
    ) -> dict[str, NDArray]:
        """Generate `n_samples` jets with absolute constituents."""
        rng = rng or np.random.default_rng()
        _, _, jet_flowbdt = self.jet_model
        _, constituent_codec, constituent_flowbdt = self.constituent_model

        prior = self.multiplicity_prior
        multiplicities = rng.choice(len(prior), (n_samples, 1), p = prior)

        jets = jet_flowbdt.sample(n_samples, rng = rng, conditions = multiplicities)
                                        # As `ConstituentCodec.conditions`
        conditions = np.column_stack([ multiplicities, jets ]).astype(np.float32)
        return constituent_codec.decode(
            constituent_flowbdt.sample(n_samples, rng = rng, conditions = conditions),
            conditions = conditions
        )

# --- Export/import ---

    def save(self, path: str) -> None:
        """Export as one archive holding both model archives."""
        Path(path).parent.mkdir(parents = True, exist_ok = True)

        with TemporaryDirectory() as tmp, ZipFile(path, "w") as archive:
            archive.comment = ArchiveKind.GENERATOR.encode()
            staged = Path(tmp)          # Write to a tempdir first

            save_model(str(staged / JET_FILE), *self.jet_model)
            save_model(str(staged / CONSTITUENT_FILE), *self.constituent_model)
                                        # Model archives are compressed already
            for name in (JET_FILE, CONSTITUENT_FILE):
                archive.write(staged / name, name)

    @classmethod
    def load(cls, path: str) -> Generator:
        """Read back an archive written by `save`."""
        if ArchiveKind.of(path) is not ArchiveKind.GENERATOR:
            raise ValueError(f"{ path } is not a generator archive.")

        with TemporaryDirectory() as tmp, ZipFile(path) as archive:
            archive.extractall(tmp)
            staged = Path(tmp)

            return cls(load_model(str(staged / JET_FILE)),
                       load_model(str(staged / CONSTITUENT_FILE)))
