"""Backwards-compatible entry point redirecting to smolder.trees.features."""
from smolder.trees.features import *  # noqa: F401,F403
from smolder.trees.features import main

if __name__ == "__main__":
    main()
