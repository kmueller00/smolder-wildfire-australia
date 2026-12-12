"""Backwards-compatible entry point redirecting to smolder.trees.evaluate."""
from smolder.trees.evaluate import *  # noqa: F401,F403
from smolder.trees.evaluate import BANDS, GROUPS, Ranked, at_threshold, booster_gains, logit, main, predict

if __name__ == "__main__":
    main()
