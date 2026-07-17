# Food Trend Forecast — public demo

Read-only demo of a food-trend forecasting pipeline: a frozen holdout backtest
browser (three models — baseline, analog kNN, global LightGBM) plus a live
"bring your own key" tab that forecasts an arbitrary keyword from your own
[Trends MCP](https://trendsmcp.ai) API key.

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
frozen backtest set.
