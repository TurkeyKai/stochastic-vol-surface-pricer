"""Module entrypoint for `python -m vol_pricer`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
