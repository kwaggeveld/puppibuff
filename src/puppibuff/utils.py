from __future__ import annotations

import json
import re
import warnings
from importlib import import_module, resources
from operator import attrgetter
from pathlib import Path

import numpy as np

from numpy.typing import NDArray
from collections.abc import Mapping
from typing import TYPE_CHECKING, TypeAlias

if TYPE_CHECKING:
    from .datasets import Dataset

#-----------------------------------------------------------------------------

def output_dir(file: str) -> Path:
    """`file`'s directory / "output" / `file`'s stem, created if absent.

    Scripts call this as `output_dir(__file__)`.
    """
    path = Path(file).resolve().parent / "output" / Path(file).stem
    path.mkdir(parents = True, exist_ok = True)

    return path


def fill_template(package: str, name: str, /, **fields) -> str:
    """Read `package`'s template `firmware/name` and substitute tokens `**field`
    Raise if given tokens are not equal to the expected tokens.
    """
    template = (resources.files(package) / "firmware" / name).read_text()

    token = re.compile(r"\*\*(\w+)\*\*")   # `**name**`
    found_fields = { match[1] for match in token.finditer(template) }
    given_fields = set(fields)

    if found_fields != given_fields:
        raise KeyError(
            f"Incorrect tokens for { package }/firmware/{ name }: "
            f"unfilled { found_fields - given_fields }, "
            f"unused { given_fields - found_fields }."
        )

    return token.sub(lambda match: str(fields[match[1]]), template)


def t_to_step(t: float, n_steps: int) -> int:
    """Snap `t` in [0, 1] to the nearest of `n_steps` integer time steps."""
    return int(np.floor(t * (n_steps - 1) + 0.5 + 1e-6))


def initial_noise(
        shape: tuple[int, int] | None,
        x0: NDArray | None = None,
        rng: np.random.Generator | None = None,
    ) -> NDArray:
    """Return ND Gaussian noise drawn here if `x0` not given."""
    if x0 is not None:
        return x0

    if shape is None:
        raise ValueError("Provide either shape or initial noise x0.")

    rng = np.random.default_rng() if rng is None else rng

    return rng.standard_normal(shape, dtype = np.float32)


def no_conditions(n_events: int) -> NDArray:
    """Empty conditions of an unconditioned model."""
    return np.empty((n_events, 0), dtype = np.float32)


def class_path(cls: type) -> str:
    """`cls` as an importable `module:QualName` tag for a JSON export."""
    if cls.__module__ == "__main__":
        warnings.warn(f"{ cls.__name__ } is defined in __main__, so it loads "
                      f"back only in a script that defines it.")

    return f"{ cls.__module__ }:{ cls.__qualname__ }"


def import_class(path: str) -> type:
    """Resolve a `module:QualName` tag written by `class_path`."""
    module, _, name = path.partition(":")

    return attrgetter(name)(import_module(module))


def _plain(value: object) -> object:
    """`json.dumps` fallback, converting numpy objects to lists and numbers,
    and other objects to their `to_state`.
    """
    if isinstance(value, np.ndarray | np.generic):
        return value.tolist()

    if getattr(value, "__dict__", None):# For nested Codecs
        return to_state(value)

    raise TypeError(f"{ type(value).__name__ } is not JSON serialisable")


def to_state(obj: object) -> dict:
    """Return `obj`'s class tag and every attribute as plain JSON."""
    state = { "cls": class_path(type(obj)) }

    for name, value in vars(obj).items():
        try:
            state[name] = json.loads(json.dumps(value, default = _plain))
        except TypeError as error:
            raise TypeError(f"Cannot save { type(obj).__name__ }.{ name }: { error }.") from None

    return state


def from_state(state: dict) -> object:
    """Rebuild the object from the dict constructed by `to_state`."""
    state = dict(state)
    obj: object = object.__new__(import_class(state.pop("cls")))

    for name, value in state.items():
        nested_object = isinstance(value, dict) and "cls" in value
        setattr(obj, name, from_state(value) if nested_object else value)

    return obj


Source: TypeAlias = "Dataset | Mapping[str, NDArray]"


def bool_mask(mask: NDArray) -> NDArray:
    """Boolean form of a `real` channel."""
    return mask > .5


def multiplicities(mask: NDArray) -> NDArray:
    """Number of genuine constituents per jet from an `(N, M)` `real` channel."""
    return bool_mask(mask).sum(axis = 1)


def real_slots(multiplicities: NDArray, max_multiplicity: int) -> NDArray:
    """`(N, max_multiplicity)` mask of each jet's first `multiplicity` slots."""
    return np.arange(max_multiplicity) < multiplicities[:, None]


def apply_mask(channels: Mapping[str, NDArray], real: NDArray) -> dict[str, NDArray]:
    """`channels` with every slot outside the boolean `(N, M)` `real` set to 0."""
    return { channel: np.where(real, values, 0) for channel, values in channels.items() }


def floor_to_linspace(x: NDArray, n_bins: int) -> NDArray:
    """Round each column of `x` down to `n_bins` evenly spaced steps over
    `x`'s range. Constant columns stay as they are.
    """
                                        # Over events
    low, high = x.min(axis = 0), x.max(axis = 0)
                                        # Constant channel (low == high) width 1
    width = np.where(high > low, (high - low) / n_bins, 1)

    return low + width * np.floor((x - low) / width)


def wrap(x: NDArray, /, mod: float = 2 * np.pi) -> NDArray:
    """Wrap `x` to [-mod / 2, mod / 2): an angle to [-pi, pi) by default."""
    return (x + mod / 2) % mod - mod / 2


def relative(source: Source) -> dict[str, NDArray]:
    """Compute constituents' pt, eta and phi relative to the surrounding jet."""
                                        # (N, 1) for broadcasting
    jet_pt, jet_eta, jet_phi = ( source[key][:, None] for key in ( "jet_pt", "jet_eta", "jet_phi" ) )

    channels = {
        "rel_pt":  source["pt"] / jet_pt,
        "rel_eta": source["eta"] - jet_eta,
        "rel_phi": wrap(source["phi"] - jet_phi),
    }

    real = source["real"]
    return apply_mask(channels, bool_mask(real)) | { "real": real }


def flatten(source: Source, channels: list[str] | None = None) -> dict[str, NDArray]:
    """Construct one 1-D array per channel. Drop padding for jets with a `real` 
    channel and add a leading per-jet `multiplicity`
    """
    channels = channels or [ channel for channel in source if channel != "real" ]

    if "real" not in source:
        return { channel: source[channel] for channel in channels }

    genuine = bool_mask(source["real"])

    return ({ "multiplicity": multiplicities(source["real"]) }
            | { channel: source[channel][genuine] if source[channel].ndim == 2 else source[channel]
                for channel in channels })
