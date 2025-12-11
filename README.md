# Numinous Forecasting Agent

A production-ready forecasting agent for the Bittensor Numinous subnet (SN6) that generates probabilistic predictions for binary events.

## Features

- **AI-Powered Research**: Uses Desearch AI search to gather relevant context
- **Multi-Model Support**: Fallback across multiple LLM models (DeepSeek, GLM-4.5, etc.)
- **Robust Error Handling**: Intelligent retry logic and graceful degradation
- **Brier Score Optimization**: Calibrated predictions optimized for forecasting accuracy
- **Time & Cost Management**: Stays within 150s timeout and $0.02 cost limits
- **Context-Aware Fallbacks**: Smart predictions even when models are unavailable

## Architecture

Two-phase approach:
1. **Research Phase**: Gathers context using Desearch AI search
2. **Forecast Phase**: Generates predictions using Chutes LLM inference

## Tech Stack

- Python 3.x
- httpx (async HTTP client)
- Pydantic (data validation)
- Desearch AI (research/search)
- Chutes AI (LLM inference)

## Usage

The agent implements the `agent_main()` function required by the Numinous subnet validator, taking event data and returning probabilistic predictions.
