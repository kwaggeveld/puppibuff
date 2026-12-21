from __future__ import annotations

from .common import EXISTING_FILE, load_archive

import click

#-----------------------------------------------------------------------------

@click.command()
@click.argument("jet_model", type = EXISTING_FILE)
@click.argument("constituent_model", type = EXISTING_FILE)
@click.argument("outfile", type = click.Path(dir_okay = False))
def bundle(jet_model: str, constituent_model: str, outfile: str) -> None:
    """Bundle a trained JET_MODEL and CONSTITUENT_MODEL of the same dataset into
    one generator archive OUTFILE.
    """
    from ..generator import Generator

    jets         = load_archive(jet_model)
    constituents = load_archive(constituent_model)

    try:
        generator = Generator(jets, constituents)
    except (TypeError, ValueError) as error:
        raise click.BadParameter(str(error))

    generator.save(outfile)

    click.echo(f"Wrote a generator to { outfile }.")
