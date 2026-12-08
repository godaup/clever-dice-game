"""Console script for clever."""

import click

from clever import __version__


@click.group()
@click.version_option(__version__, prog_name='clever')
def main() -> None:
    """Ganz schön clever-style dice game engine (scaffold: nothing is playable yet)."""


if __name__ == '__main__':
    main()  # pragma: no cover
