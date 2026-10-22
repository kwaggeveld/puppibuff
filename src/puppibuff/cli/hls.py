from __future__ import annotations

from ..archive import save_samples
from ..utils import initial_noise
from .common import (default_out, encoded_option, EXISTING_FILE, load_archive,
                     n_samples_option, OUTPUT_DIR, timed)

from pathlib import Path

import click

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..codecs import Codec
    from ..flowbdt import FlowBDT
    from ..hls import FlowHLS

#-----------------------------------------------------------------------------

def build_hls(flowbdt: FlowBDT, codec: Codec, workdir: str,
              merged: bool = True) -> FlowHLS:
    """Bind a design in `workdir` that can be sampled from, reusing compiled and
    written designs.
    """
    from ..hls import FlowHLS
    from ..hls.utils import is_compiled, is_written

    if is_compiled(workdir):
        return timed("Loading compiled grid", FlowHLS.load, workdir)

    if is_written(workdir):
        flowhls = timed("Loading written design", FlowHLS.load, workdir,
                        attach = False)
    else:
        try:
            flowhls = timed("Converting grid", FlowHLS.convert, flowbdt,
                            output_dir = workdir, merged = merged)
        except NotImplementedError as error:
            raise click.ClickException(str(error))
        timed("Writing", flowhls.write, codec)

    timed("Compiling", flowhls.compile)

    return flowhls


@click.group()
def hls() -> None:
    """Interface for HLS firmware writers and C-simulation."""


@hls.command()
@click.argument("model", type = EXISTING_FILE)
@click.option("-o", "--output", type = click.Path(file_okay = False),
              help = f"HLS project directory  [default: ./{ OUTPUT_DIR }/hls/<model>/]")
@click.option("--per-bdt", is_flag = True,
              help = "Write one conifer project per BDT.")
def write(model: str, output: str | None, per_bdt: bool) -> None:
    """Write MODEL's HLS firmware to DIRECTORY."""
    from ..hls import FlowHLS

    _, codec, flowbdt = load_archive(model)

    if output is None:                  # Beside the figures, one dir per model
        output = str(default_out("hls", model, ""))

    try:
        flowhls = FlowHLS.convert(flowbdt, output_dir = output, merged = not per_bdt)
    except NotImplementedError as error:
        raise click.ClickException(str(error))

    flowhls.write(codec)

    click.echo(f"Wrote { flowhls.output_dir }.")


@hls.command()
@click.argument("workdir", type = click.Path(exists = True, file_okay = False))
def build(workdir: str) -> None:
    """Synthesise the design already written into WORKDIR, then its VHDL payload.

    Run `puppibuff hls write` first. Requires `vitis_hls` on PATH.
    """
    from ..hls import constants, FlowHLS

                                        # Nothing here samples, so the design
                                        # need not have been compiled
    flowhls = FlowHLS.load(workdir, attach = False)

    timed("Synthesising", flowhls.build)

    if not flowhls.merged:              # A per-BDT layout has no blocks to tie
        click.echo("Per-BDT layout: no payload to write.")
        return

    flowhls.write_payload()

    click.echo(f"Wrote { flowhls.output_dir / constants.PAYLOAD_FILE }.")


@hls.command()
@click.argument("workdir", type = click.Path(file_okay = False))
@click.argument("model", type = EXISTING_FILE)
@n_samples_option
@encoded_option
@click.option("-o", "--output", type = click.Path(dir_okay = False),
              help = "Output file  [default: WORKDIR/hls_samples.npz]")
def sample(workdir: str, model: str, n_samples: int, encoded: bool,
           output: str | None) -> None:
    """Sample MODEL through both HLS and XGBoost from shared noise.

    Saved into WORKDIR or `--output`, as decoded channels, one array per
    sampler per channel, with MODEL's config. Kept encoded if `--encoded`.
    `puppibuff plot` draws the decoded samples.
    """
    from ..hls import constants

    config, codec, flowbdt = load_archive(model)

    flowhls = build_hls(flowbdt, codec, workdir)

    x0 = initial_noise((n_samples, flowhls.n_channels))

                                        # HLS first so ratios read HLS/target
    samples = {                         # and HLS/XGBoost
        "HLS": timed(f"Sampling { n_samples } with hls", flowhls.sample,
                     x0 = x0, solver = constants.SAMPLE_SOLVER),
        "XGBoost": timed(f"Sampling { n_samples } with XGBoost", flowbdt.sample,
                         x0 = x0, solver = constants.SAMPLE_SOLVER),
    }

    if output is None:                  # Store next to the design
        outdir = Path(workdir)
        output = str(outdir / "hls_samples.npz")

    path = save_samples(output, config, { label: raw if encoded else codec.decode(raw)
                                          for label, raw in samples.items() })

    click.echo(f"Wrote { path } ({ path.stat().st_size / 1e6 :.1f} MB).")
