# Food Trend Forecast — public demo

Read-only demo of a food-trend forecasting pipeline:

- **🏠 Тренды** — live card gallery (legacy + newly registered trends),
  sparkline + YoY/8-week growth, detail view with dual-model forecast
  (analog kNN + global LightGBM) and CSV/PNG export.
- **🔮 Свой прогноз** — pick any keyword from the registry for an instant
  precomputed forecast, or bring your own [Trends MCP](https://trendsmcp.ai)
  API key to forecast an arbitrary free-text keyword (BYOK — your key is
  used only for this browser session's HTTPS calls, never stored server-side).
- **📊 Диагностика (архив)** — the original frozen holdout backtest browser
  (model comparison, per-horizon coverage, feature importance).

This is a **serving-only** export. No training code, no tests, no raw
collection pipeline — just the app, its precomputed artifacts, and the
frozen model. The private source repo (with the full pipeline and
methodology) is not linked from here.

## Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Live input tab

Paste your own Trends MCP API key (never stored server-side, used only for
this browser session's HTTPS calls) to forecast a keyword that isn't in the
registry.
