import os
from dataclasses import dataclass
from typing import Optional, List
import numpy as np
from scipy import stats
from dotenv import load_dotenv

# LangChain & LangGraph Imports
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

# --- 1. Define the Response Structure ---
@dataclass
class HydrologyResponse:
    """The structured output for the hydrologist's analysis."""
    analysis_en: str  # Expert explanation in English
    normal_p_value: float
    gumbel_p_value: float
    best_fit: str
    is_valid: bool

# --- 2. Define the Hydrology Tool ---
@tool
def fit_hydrology_distributions(precipitations: List[float]) -> dict:
    """
    Fits Normal and Gumbel distributions to a list of precipitation values (mm).
    Performs a Kolmogorov-Smirnov test (ajustement) for each to determine fit.
    """
    data = np.array(precipitations)
    
    # Fit Normal Distribution (Mean and Std Dev)
    mu, sigma = stats.norm.fit(data)
    _, p_norm = stats.kstest(data, 'norm', args=(mu, sigma))
    
    # Fit Gumbel Distribution (Location and Scale)
    loc, scale = stats.gumbel_r.fit(data)
    _, p_gumbel = stats.kstest(data, 'gumbel_r', args=(loc, scale))
    
    # Logic to determine better fit and validity
    best = "Gumbel" if p_gumbel > p_norm else "Normal"
    valid = max(p_norm, p_gumbel) > 0.05
    
    return {
        "normal_params": {"mu": round(mu, 2), "sigma": round(sigma, 2)},
        "gumbel_params": {"loc": round(loc, 2), "scale": round(scale, 2)},
        "p_norm": round(p_norm, 4),
        "p_gumbel": round(p_gumbel, 4),
        "recommended_distribution": best,
        "is_statistically_valid": valid
    }

# --- 3. Setup the Agent ---
SYSTEM_PROMPT = """You are an expert Hydrologist. 
Your task is to analyze precipitation data (Fitting tests).

1. ALWAYS use the 'fit_hydrology_distributions' tool for calculations.
2. Provide your 'analysis_en' strictly in English.
3. Explain the statistical significance of the p-values (alpha = 0.05).
4. Compare the Normal and Gumbel distributions. 
5. If the data has high peaks (extremes), explain why Gumbel might be more appropriate."""

model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
memory = InMemorySaver()

agent = create_agent(
    model=model,
    tools=[fit_hydrology_distributions],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=memory,
    response_format=ToolStrategy(HydrologyResponse)
)

# --- 4. Run the Analysis with your new data ---
if __name__ == "__main__":
    # Your updated rain data
    rain_data = [192, 48, 78, 45, 147, 254, 19, 158, 154, 100, 145, 79, 55, 12, 48, 78, 99, 95]
    
    config = {"configurable": {"thread_id": "hydro_eng_test"}}
    
    print("Initializing Hydrological Analysis (English Mode)...\n")
    
    response = agent.invoke(
        {"messages": [{"role": "user", "content": f"Analyze this precipitation series: {rain_data}. Which distribution fits best?"}]},
        config=config
    )
    
    res = response['structured_response']
    
    print(f"--- EXPERT HYDROLOGY REPORT ---")
    print(f"Expert Analysis: {res.analysis_en}")
    print(f"\nNormal P-Value: {res.normal_p_value}")
    print(f"Gumbel P-Value: {res.gumbel_p_value}")
    print(f"Recommended Fit: {res.best_fit}")
    print(f"Statistically Valid: {res.is_valid}")