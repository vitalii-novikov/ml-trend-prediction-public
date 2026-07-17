"""Evaluation package (public demo build).

Serving-only subset: the private repo's src/evaluate/__init__.py also
re-exports src.evaluate.harness (training-only, not part of this export).
Submodules are imported directly (src.evaluate.eligibility,
src.evaluate.metrics) — this package has no eager re-exports.
"""
