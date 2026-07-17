"""Forecast model package (public demo build).

Serving-only subset: the private repo's src/models/__init__.py also
re-exports src.models.baseline_statsforecast (needs the training-only
statsforecast package) and src.models.interface, neither part of this
export. Submodules are imported directly (src.models.analog_knn,
src.models.global_lgbm) — this package has no eager re-exports.
"""
