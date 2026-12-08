from click.testing import CliRunner

from clever import __version__
from clever.cli import main


def test_version() -> None:
    result = CliRunner().invoke(main, ['--version'])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_help() -> None:
    result = CliRunner().invoke(main, ['--help'])
    assert result.exit_code == 0
    assert 'clever' in result.output.lower()
