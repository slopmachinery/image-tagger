"""Allow running via `python -m image_tagger`."""

from slopmachine.image_tagger.wd14_tagger.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
