# 🌊 Hydro-Agent Project

An AI-powered hydrological assistant that analyzes precipitation data to determine the best statistical fit (Normal vs. Gumbel distributions). Built with **LangGraph**, **LangChain**, and **uv**.

## 🚀 Overview
This agent acts as an expert hydrologist. When provided with a series of precipitation values, it:
1. Performs a **Kolmogorov-Smirnov test** to fit Normal and Gumbel distributions.
2. Evaluates statistical significance ($p$-value > 0.05).
3. Provides a structured expert analysis on why one distribution fits better than the other (especially for extreme rainfall events).

## 🛠️ Tech Stack
- **Python** (managed by [uv](https://github.com/astral-sh/uv))
- **LangGraph**: For the agentic workflow and state management.
- **LangChain OpenAI**: For the LLM logic (GPT-4o-mini).
- **SciPy/NumPy**: For statistical distribution fitting.

## 📦 Installation

Ensure you have `uv` installed. If not, get it via `curl -LsSf https://astral-sh.uv.install.sh | sh`.

