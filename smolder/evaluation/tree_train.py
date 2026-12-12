"""Backwards-compatible entry point redirecting to smolder.trees.train_grid."""
from smolder.trees.train_grid import *  # noqa: F401,F403
from smolder.trees.train_grid import BASE, CONFIGS, FIRE_INPUTS, columns, load, main

if __name__ == "__main__":
    main()
