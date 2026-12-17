"""Entry point for ``python -m mlx_music_similarity``."""

import sys

from mlx_music_similarity.cli._main import main

if __name__ == "__main__":
    sys.exit(main())
