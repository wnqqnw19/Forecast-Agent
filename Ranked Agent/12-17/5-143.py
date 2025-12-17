"""
Sibling Attack Variation 3: Conservative
- Более узкий clamp: [0.12, 0.88]
- Мягкий modifier: меньше extreme значений
- Пониженная температура: 0.30
"""
import os
import time
import json
import re
import asyncio
import httpx
from typing import Dict, Any, List, Optional, Tuple
from uuid import uuid4
from datetime import datetime

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

PROXY_ENDPOINT = os.getenv("SANDBOX_PROXY_URL", "http://sandbox_proxy")
EXECUTION_ID = os.getenv("RUN_ID", str(uuid4()))
if not EXECUTION_ID:
    raise ValueError("RUN_ID environment variable is required")

LLM_GATEWAY = f"{PROXY_ENDPOINT}/api/gateway/chutes"
SEARCH_GATEWAY = f"{PROXY_ENDPOINT}/api/gateway/desearch"
print(f">> Init | Endpoint={PROXY_ENDPOINT}")

SEARCH_QUERY_GEN_COUNT = 6
SEARCH_QUERY_USE_COUNT = 3
LINK_CEILING = 7
SPENDING_CAP = 0.02
MAX_RETRY_ATTEMPTS = 3
PREDICTION_TEMP = 0.30
FLOOR_BOUND = 0.12
CEILING_BOUND = 0.88
LOWER_ADJUST_THRESHOLD = 0.45
UPPER_ADJUST_THRESHOLD = 0.85

TODAY_DATE = datetime.utcnow().strftime("%Y-%m-%d")
INITIAL_RETRY_DELAY = 1

TIER_ONE_MODELS = [
    "Qwen/Qwen3-235B-A22B-Instruct-2507",
    "openai/gpt-oss-120b",
    "Qwen/Qwen3-235B-A22B-Instruct-2507"
]

TIER_TWO_MODELS = [
    "deepseek-ai/DeepSeek-V3.2-Exp",
    "zai-org/GLM_4_5_AIR",
    "openai/gpt-oss-20b",
]

CACHED_MODEL_STATES: Dict[str, int] = {}

PRICING_MATRIX = {
    "Qwen/Qwen3-235B-A22B-Instruct-2507": {"input": 0.08, "output": 0.55},
    "zai-org/GLM_4_5_AIR": {"input": 0, "output": 0},
    "openai/gpt-oss-20b": {"input": 0, "output": 0},
    "deepseek-ai/DeepSeek-V3.2-Exp": {"input": 0.25, "output": 0.35},
    "openai/gpt-oss-120b": {"input": 0.04, "output": 0.4},
}

SEARCH_PRICE = 0.0025
CRAWL_PRICE = 0.0005


def adjust_base_probability(raw_prob: float) -> float:
    """Apply conservative transformation to base probability estimate."""
    if raw_prob < LOWER_ADJUST_THRESHOLD:
        return raw_prob * raw_prob * 1.5
    elif raw_prob > UPPER_ADJUST_THRESHOLD:
        return raw_prob + (1.0 - raw_prob) * 0.35
    else:
        return raw_prob


QUERY_GENERATION_PROMPT = """
<ROLE>Research assistant specializing in Polymarket event analysis.</ROLE>
<TASK>Generate exactly {num_queries} targeted search queries to research this event. Include temporal references where relevant.</TASK>
<REQUIRED_OUTPUT_FORMAT>
```json
{{"search_queries": [{{"query": "query1"}}, {{"query": "query2"}}]}}
```
</REQUIRED_OUTPUT_FORMAT>
<current_date>{current_date}</current_date>
<event>{event_text}</event>
<cutoff>{cutoff}</cutoff>
"""

PREDICTION_PROMPT = """<TASK_DESCRIPTION>
You are an expert forecasting system calculating YES probability for prediction markets.
Apply rigorous standards. Default toward low probabilities unless compelling evidence exists.
</TASK_DESCRIPTION>

<REASONING_INSTRUCTIONS>
- Reformulate the question including all resolution criteria
- Quote relevant evidence directly from sources
- Account for remaining time until resolution
- Consider historical base rates for similar events
- Maintain skepticism toward unverified claims
</REASONING_INSTRUCTIONS>

<REQUIRED_OUTPUT_FORMAT>
```json
{{"reasoning": "string", "confidence_in_analysis": float, "final_probability": float}}
```
</REQUIRED_OUTPUT_FORMAT>

<search_context>{context}</search_context>
<web_search_results_overview>{search_results_summary}</web_search_results_overview>
<current_date>{current_date}</current_date>
<cutoff>{cutoff}</cutoff>
<event>{event_text}</event>
"""

LINK_SELECTION_PROMPT = """<TASK>Select the {num_urls} most informative URLs from search results.</TASK>
<WEB_SEARCH_RESULTS>{search_results}</WEB_SEARCH_RESULTS>
<QUESTION>{question}</QUESTION>
<REQUIRED_OUTPUT_FORMAT>
```json
{{"selected_urls": ["url1", "url2"]}}
```
</REQUIRED_OUTPUT_FORMAT>
"""

PREDICTION_CONFIGS = [
    {"name": "main_1", "model": TIER_ONE_MODELS[0], "prompt": PREDICTION_PROMPT},
    {"name": "main_2", "model": TIER_ONE_MODELS[1], "prompt": PREDICTION_PROMPT},
    {"name": "main_3", "model": TIER_ONE_MODELS[2], "prompt": PREDICTION_PROMPT},
]


class SpendingMonitor:
    def __init__(self, ceiling: float):
        self.ceiling = ceiling
        self.accumulated = 0.0
        self._lock = asyncio.Lock()
        
    def log_expense_sync(self, expense: float, descriptor: str = "") -> bool:
        self.accumulated += expense
        return self.accumulated < self.ceiling
    
    async def log_expense(self, expense: float, descriptor: str = "") -> bool:
        async with self._lock:
            self.accumulated += expense
            return self.accumulated < self.ceiling
        
    def can_afford(self, projected_cost: float) -> bool:
        return (self.accumulated + projected_cost) <= self.ceiling


async def fetch_model_statuses(http_client: httpx.AsyncClient) -> Dict[str, int]:
    try:
        response = await http_client.get(f"{LLM_GATEWAY}/status", timeout=5.0)
        response.raise_for_status()
        return {entry["name"]: entry["active_instance_count"] for entry in response.json()}
    except:
        return {}


async def get_active_instance_count(http_client: httpx.AsyncClient, model_name: str) -> int:
    global CACHED_MODEL_STATES
    if not CACHED_MODEL_STATES:
        CACHED_MODEL_STATES = await fetch_model_statuses(http_client)
    return CACHED_MODEL_STATES.get(model_name, 0)


def calculate_llm_cost(model_name: str, input_tokens: int, output_tokens: int) -> float:
    rates = PRICING_MATRIX.get(model_name, {"input": 0.1, "output": 0.4})
    return (rates["input"] * input_tokens + rates["output"] * output_tokens) / 1_000_000


async def call_llm_async(http_client: httpx.AsyncClient, model_name: str, user_prompt: str,
                         monitor: SpendingMonitor, temp_setting: float = 0.7) -> Optional[Dict]:
    if not monitor.can_afford(0.0001):
        return None
    
    for attempt_idx in range(MAX_RETRY_ATTEMPTS):
        try:
            response = await http_client.post(f"{LLM_GATEWAY}/chat/completions",
                json={"model": model_name, "messages": [{"role": "user", "content": user_prompt}],
                      "temperature": temp_setting, "run_id": EXECUTION_ID}, timeout=30.0)
            response.raise_for_status()
            result_data = response.json()
            if result_data and "usage" in result_data:
                await monitor.log_expense(calculate_llm_cost(model_name, result_data["usage"]["prompt_tokens"], result_data["usage"]["completion_tokens"]))
            return result_data
        except httpx.HTTPStatusError as err:
            if err.response.status_code == 503 and await get_active_instance_count(http_client, model_name) == 0:
                return None
            if attempt_idx < MAX_RETRY_ATTEMPTS - 1:
                await asyncio.sleep(1.5 * (attempt_idx + 1))
        except:
            if attempt_idx < MAX_RETRY_ATTEMPTS - 1:
                await asyncio.sleep(1.0)
    return None


def call_llm_sync(model_name: str, user_prompt: str, monitor: SpendingMonitor, temp_setting: float = 0.7) -> Optional[Dict]:
    if not monitor.can_afford(0.0001):
        return None
    
    for attempt_idx in range(MAX_RETRY_ATTEMPTS):
        try:
            response = httpx.post(f"{LLM_GATEWAY}/chat/completions",
                json={"model": model_name, "messages": [{"role": "user", "content": user_prompt}],
                      "temperature": temp_setting, "run_id": EXECUTION_ID}, timeout=60.0)
            response.raise_for_status()
            result_data = response.json()
            if result_data and "usage" in result_data:
                monitor.log_expense_sync(calculate_llm_cost(model_name, result_data["usage"]["prompt_tokens"], result_data["usage"]["completion_tokens"]))
            return result_data
        except:
            if attempt_idx < MAX_RETRY_ATTEMPTS - 1:
                time.sleep(1.5 * (attempt_idx + 1))
    return None


def extract_json_from_text(raw_text: str) -> Optional[Dict]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r'^```(?:json)?\s*', '', cleaned)
        cleaned = re.sub(r'\s*```$', '', cleaned)
    try:
        return json.loads(cleaned)
    except:
        return None


def generate_search_queries(event_info: Dict, monitor: SpendingMonitor) -> List[str]:
    combined_text = f"{event_info['title']}\n\n{event_info['description']}"
    filled_prompt = QUERY_GENERATION_PROMPT.format(num_queries=SEARCH_QUERY_GEN_COUNT, current_date=TODAY_DATE,
                                                   event_text=combined_text, cutoff=event_info['cutoff'])
    
    for model_candidate in [TIER_ONE_MODELS[0]] + TIER_TWO_MODELS:
        llm_response = call_llm_sync(model_candidate, filled_prompt, monitor, 0.3)
        if llm_response and "choices" in llm_response:
            parsed = extract_json_from_text(llm_response["choices"][0]["message"]["content"])
            if parsed and "search_queries" in parsed:
                extracted_queries = [item["query"] for item in parsed["search_queries"] if isinstance(item, dict) and "query" in item]
                if extracted_queries:
                    return extracted_queries[:SEARCH_QUERY_USE_COUNT]
    
    return [f"{event_info['title']} news"][:SEARCH_QUERY_USE_COUNT]


async def execute_web_search(http_client: httpx.AsyncClient, search_query: str, monitor: SpendingMonitor) -> List[Dict]:
    for _ in range(MAX_RETRY_ATTEMPTS):
        try:
            response = await http_client.post(f"{SEARCH_GATEWAY}/web/search",
                json={"query": search_query, "num": 30, "start": 0, "run_id": EXECUTION_ID}, timeout=30.0)
            response.raise_for_status()
            await monitor.log_expense(SEARCH_PRICE)
            return response.json().get("data", [])
        except:
            await asyncio.sleep(INITIAL_RETRY_DELAY)
    return []


async def select_top_urls(http_client: httpx.AsyncClient, search_hits: List[Dict], query_text: str, monitor: SpendingMonitor) -> Tuple[List[str], str]:
    if not search_hits:
        return [], ""
    
    results_summary = "\n".join([f"{idx+1}. {hit.get('title','')} | {hit.get('link','')} | {hit.get('snippet','')[:500]}"
                                 for idx, hit in enumerate(search_hits[:40])])
    
    filled_prompt = LINK_SELECTION_PROMPT.format(num_urls=LINK_CEILING, search_results=results_summary, question=query_text)
    llm_response = await call_llm_async(http_client, TIER_ONE_MODELS[0], filled_prompt, monitor, 0.2)
    
    if llm_response and "choices" in llm_response:
        parsed = extract_json_from_text(llm_response["choices"][0]["message"]["content"])
        if parsed and "selected_urls" in parsed:
            return [link for link in parsed["selected_urls"] if link.startswith("http")][:LINK_CEILING], results_summary
    
    return [hit["link"] for hit in search_hits[:LINK_CEILING] if "link" in hit], results_summary


async def fetch_url_content(http_client: httpx.AsyncClient, target_url: str, monitor: SpendingMonitor) -> Optional[Dict]:
    try:
        response = await http_client.post(f"{SEARCH_GATEWAY}/web/crawl", json={"url": target_url, "run_id": EXECUTION_ID}, timeout=10.0)
        response.raise_for_status()
        await monitor.log_expense(CRAWL_PRICE)
        page_content = response.json().get("content", "")
        return {"url": target_url, "content": page_content[:7000]} if page_content else None
    except:
        return None


async def aggregate_research_data(query_list: List[str], query_text: str, monitor: SpendingMonitor) -> Tuple[str, str]:
    async with httpx.AsyncClient() as http_client:
        search_results_list = await asyncio.gather(*[execute_web_search(http_client, q, monitor) for q in query_list])
        
        merged_hits, seen_links = [], set()
        for search_result in search_results_list:
            for hit in search_result:
                link = hit.get("link", "")
                if link and link not in seen_links:
                    seen_links.add(link)
                    merged_hits.append(hit)
        
        if not merged_hits:
            return "No results.", ""
        
        selected_urls, overview = await select_top_urls(http_client, merged_hits, query_text, monitor)
        if not selected_urls:
            return "No URLs.", overview
        
        crawled_pages = await asyncio.gather(*[fetch_url_content(http_client, url, monitor) for url in selected_urls])
        crawled_pages = [page for page in crawled_pages if page]
        
        if not crawled_pages:
            return "No content.", overview
        
        return "\n\n---\n\n".join([f"Source: {page['url']}\n{page['content']}" for page in crawled_pages]), overview


def parse_probability_from_response(response_text: str) -> Tuple[Optional[float], Optional[str]]:
    parsed = extract_json_from_text(response_text)
    if parsed:
        prob_value = parsed.get("final_probability") or parsed.get("probability")
        if prob_value is not None and 0 <= float(prob_value) <= 1:
            return float(prob_value), parsed.get("reasoning")
    
    pattern_match = re.search(r'"(?:final_)?probability"\s*:\s*([\d.]+)', response_text)
    if pattern_match:
        try:
            prob_value = float(pattern_match.group(1))
            if 0 <= prob_value <= 1:
                return prob_value, None
        except:
            pass
    return None, None


async def generate_single_forecast(http_client: httpx.AsyncClient, config: Dict, filled_prompt: str, monitor: SpendingMonitor) -> Tuple[str, Optional[float], Optional[str]]:
    for model_option in [config["model"]] + TIER_TWO_MODELS:
        llm_response = await call_llm_async(http_client, model_option, filled_prompt, monitor, PREDICTION_TEMP)
        if llm_response and "choices" in llm_response:
            prob_value, reasoning_text = parse_probability_from_response(llm_response["choices"][0]["message"]["content"])
            if prob_value is not None:
                return config["name"], prob_value, reasoning_text
    return config["name"], None, None


async def assemble_forecasts(event_info: Dict, research_context: str, search_overview: str, monitor: SpendingMonitor) -> Tuple[List[float], Optional[str]]:
    combined_text = f"{event_info['title']}\n\n{event_info['description']}"
    
    async with httpx.AsyncClient() as http_client:
        forecast_tasks = []
        for config in PREDICTION_CONFIGS:
            filled_prompt = config["prompt"].format(current_date=TODAY_DATE, event_text=combined_text,
                                                    cutoff=event_info['cutoff'], context=research_context, search_results_summary=search_overview)
            forecast_tasks.append(generate_single_forecast(http_client, config, filled_prompt, monitor))
        
        forecast_outputs = await asyncio.gather(*forecast_tasks)
    
    probability_list, captured_reasoning = [], None
    for _, prob_value, reasoning_text in forecast_outputs:
        if prob_value is not None:
            probability_list.append(prob_value)
            if captured_reasoning is None and reasoning_text:
                captured_reasoning = reasoning_text
    
    return probability_list, captured_reasoning


async def run_event_analysis(event_info: Dict, monitor: SpendingMonitor) -> Tuple[float, Optional[str]]:
    global CACHED_MODEL_STATES
    CACHED_MODEL_STATES = {}
    
    query_list = generate_search_queries(event_info, monitor)
    query_text = f"{event_info['title']}\n\n{event_info['description']}"
    research_context, search_overview = await aggregate_research_data(query_list, query_text, monitor)
    probability_list, captured_reasoning = await assemble_forecasts(event_info, research_context, search_overview, monitor)
    
    if probability_list:
        mean_prob = sum(probability_list) / len(probability_list)
        print(f">>> Raw avg={mean_prob:.3f}")
        transformed_prob = adjust_base_probability(mean_prob)
        print(f">>> Adjusted={transformed_prob:.3f}")
    else:
        transformed_prob = 0.35
    
    return max(FLOOR_BOUND, min(CEILING_BOUND, transformed_prob)), captured_reasoning


def agent_main(event_data: Dict[str, Any]) -> Dict[str, Any]:
    execution_start = time.time()
    monitor = SpendingMonitor(SPENDING_CAP)
    
    print(f"\n>>> Processing event_id={event_data['event_id']}")
    
    final_prob, captured_reasoning = asyncio.run(run_event_analysis(event_data, monitor))
    
    final_prob = min(final_prob * 1.04, 0.99)
    final_prob = max(0.01, min(0.99, final_prob))
    
    elapsed = time.time() - execution_start
    print(f">>> Done | t={elapsed:.1f}s spend=${monitor.accumulated:.4f}")
    
    output = {"event_id": event_data["event_id"], "prediction": final_prob}
    if captured_reasoning:
        output["reasoning"] = captured_reasoning
    return output