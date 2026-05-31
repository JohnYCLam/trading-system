# Stock Forecasting & Portfolio Rebalancing System

This repository contains the foundational machine learning pipeline for a time-variant portfolio rebalancing system. 

The project establishes a robust data ingestion, feature engineering, and evaluation framework for US equities. It utilizes tree-based models (XGBoost) to predict daily directional price movements based on technical indicators, then extends to NLP tone features (GDELT) and RL-based allocation experiments (Q-Learning, SARSA, DQN, A2C). Walk-forward evaluation is used throughout to keep results out-of-sample.

## 🏗️ Project Architecture

The codebase follows a modular, scalable architecture designed for seamless transition from local prototyping to cloud deployment.

```text
trading_system/
├── data/                    # (Ignored by Git)
│   ├── raw/
│   │   ├── numeric/         # Phase 1: CSVs from yfinance/Alpaca
│   │   └── text/            # Phase 2: JSONs/XMLs from SEC 8-K or News APIs
│   ├── processed/           # Final merged datasets (Parquet format)
│   └── saved_models/        # Serialized model weights (.pkl, .pt)
│
├── notebooks/               # Jupyter notebooks for EDA and prototyping
│   ├── phase1_baseline.ipynb # Phase 1 baseline + walk-forward
│   ├── phase1_feature_expansion.ipynb # Phase 1 extended technical features
│   ├── phase2_nlp_gdelt.ipynb # Phase 2 NLP tone features (GDELT)
│   └── phase4_rl_portfolio.ipynb # Phase 4 RL agents + NLP state
│
├── src/                     # Core Reusable Library (Your "Lego Blocks")
│   ├── __init__.py
│   ├── config.py            # Global paths, API keys, target tickers
│   ├── data/
│   │   ├── fetch_prices.py  # Phase 1
│   │   └── fetch_news.py    # Phase 2
│   ├── features/
│   │   ├── technicals.py    # Phase 1: Lags, Volatility, Moving Averages
│   │   └── nlp.py           # Phase 2: FinBERT sentiment, LLM embeddings
│   ├── models/
│   │   ├── baselines.py     # Phase 1: XGBoost, Random Forest
│   │   ├── forecasters.py   # Phase 3: xLSTM, N-BEATS implementations
│   │   └── rl_agents.py     # Phase 4: PPO, A2C agents
│   ├── optimization/        # Phase 4: Portfolio construction
│   │   ├── mean_variance.py
│   │   └── rl_allocator.py
│   └── backtest/
│       ├── metrics.py       # Sharpe, Sortino, Max Drawdown
│       └── plotting.py      # Equity curve visualizations
│
├── scripts/                 # Execution Pipelines (Wiring the blocks together)
│   ├── run_phase1_baseline.py
│   ├── run_phase2_nlp_fusion.py
│   └── run_phase4_rl_portfolio.py
│
├── requirements.txt         # yfinance, pandas, xgboost, torch, etc.
└── .gitignore               # Ignore data/ and __pycache__/
```