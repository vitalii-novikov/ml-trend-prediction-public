"""Train/holdout split package (public demo build).

Serving-only subset: the private repo's src/splits/__init__.py also
re-exports src.splits.manifest and src.splits.outcome_buckets, neither part
of this export. Submodules are imported directly
(src.splits.category_families) — this package has no eager re-exports.
"""
