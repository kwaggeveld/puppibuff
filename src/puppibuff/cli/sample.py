from __future__ import annotations

from ..archive import ArchiveKind, save_samples
from .common import (default_out, encoded_option, EXISTING_FILE, load_archive,
                     load_generator, n_samples_option, OUTPUT_DIR, seed_option,
                     timed)

import click
import numpy as np

from numpy.typing import NDArray
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..codecs import Codec
    from ..configs import Config

#-----------------------------------------------------------------------------

def sample_model(
    model: str,
    n_samples: int,
    seed: int | None,
) -> tuple[Config, Codec, NDArray, NDArray | None]:
    """Load `model` and integrate its field from noise. A conditional model
    samples on the conditions of its dataset's first `n_samples` jets.
    """
    config, codec, flowbdt = load_archive(model)

                                        # Overrides the config's seed
    rng = None if seed is None else np.random.default_rng(seed)

    conditions = None
    if codec.s_CONDITIONS:
        conditions = codec.conditions(config.dataset()[:n_samples])

    raw = timed(f"Sampling { n_samples }", flowbdt.sample, n_samples,
                rng = rng, conditions = conditions)

    return config, codec, raw, conditions


def sample_generator(path: str, n_samples: int,
                     seed: int | None) -> tuple[Config, dict[str, NDArray]]:
    """Load the generator at `path` and sample `n_samples` jets with their
    constituents. Return them and the constituent model's config.
    """
    generator = load_generator(path)
                                        # Fresh unless seeded
    rng = None if seed is None else np.random.default_rng(seed)

    samples = timed(f"Sampling { n_samples }", generator.sample, n_samples, rng)

    return generator.constituent_model.config, samples


@click.command()
@click.argument("model", type = EXISTING_FILE)
@n_samples_option
@seed_option
@encoded_option
@click.option("-o", "--output", type = click.Path(dir_okay = False),
              help = f"Output file  [default: ./{ OUTPUT_DIR }/samples/<model>.npz]")
def sample(
    model: str, 
    n_samples: int, 
    seed: int | None, 
    encoded: bool,       
    output: str | None
) -> None:
    """Sample from MODEL, a model or generator archive, into an `.npz` file
    that can be drawn with `puppibuff plot`.

    The output file holds one array per decoded channel and MODEL's config.
    `--encoded` keeps a model's encoded output instead.
    """
    samples: dict[str, NDArray] | NDArray

    if ArchiveKind.of(model) is ArchiveKind.GENERATOR:
        if encoded:
            raise click.BadParameter("A generator's samples can't be encoded.")

        config, samples = sample_generator(model, n_samples, seed)
    else:
        config, codec, raw, conditions = sample_model(model, n_samples, seed)
        samples = raw if encoded else codec.decode(raw, conditions)

    if output is None:
        output = str(default_out("samples", model, ".npz"))

    path = save_samples(output, config, { "Output": samples })

    click.echo(f"Wrote { path } ({ path.stat().st_size / 1e6 :.1f} MB).")
