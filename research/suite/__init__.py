"""Experiment suite for the NeDO research (see ``research/experiment-suite.md``).

Everything here is measurement code around the solver package; nothing in
``src/diff_vbd`` imports it. Compute-heavy entry points (``cli``) are meant to run on
the linbox hosts via ``run.py``, not on a laptop.
"""
