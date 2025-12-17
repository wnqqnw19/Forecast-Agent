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
print(f">> v3.cons | endpoint={PROXY_ENDPOINT}")

NUM_GENERATED_QUERIES = 6
NUM_SELECTED_QUERIES = 3
MAX_URLS_TO_FETCH = 7
SPENDING_CAP = 0.02
MAX_RETRIES = 3
PREDICTION_TEMP = 0.30
PROB_FLOOR = 0.12
PROB_CEILING = 0.88
LOW_PROB_BARRIER = 0.45
HIGH_PROB_BARRIER = 0.85

CURRENT_UTC_DATE = datetime.utcnow().strftime("%Y-%m-%d")
BASE_RETRY_WAIT = 1

TIER1_MODELS = [
    "Qwen/Qwen3-235B-A22B-Instruct-2507",
    "openai/gpt-oss-120b",
    "Qwen/Qwen3-235B-A22B-Instruct-2507"
]

TIER2_MODELS = [
    "deepseek-ai/DeepSeek-V3.2-Exp",
    "zai-org/GLM_4_5_AIR",
    "openai/gpt-oss-20b",
]

MODEL_AVAILABILITY_MAP: Dict[str, int] = {}

PRICING_SCHEMA = {
    "Qwen/Qwen3-235B-A22B-Instruct-2507": {"input": 0.08, "output": 0.55},
    "zai-org/GLM_4_5_AIR": {"input": 0, "output": 0},
    "openai/gpt-oss-20b": {"input": 0, "output": 0},
    "deepseek-ai/DeepSeek-V3.2-Exp": {"input": 0.25, "output": 0.35},
    "openai/gpt-oss-120b": {"input": 0.04, "output": 0.4},
}

COST_PER_SEARCH = 0.0025
COST_PER_CRAWL = 0.0005


def transform_base_probability(raw_prob: float) -> float:
    """Apply conservative transformation to raw probability estimate."""
    if raw_prob < LOW_PROB_BARRIER:
        return raw_prob * raw_prob * 1.5
    elif raw_prob > HIGH_PROB_BARRIER:
        return raw_prob + (1.0 - raw_prob) * 0.35
    else:
        return raw_prob


QUERY_GEN_PROMPT = """
<ROLE>You are a research aide for Polymarket forecasting.</ROLE>
<TASK>Create {num_queries} search queries for this event. Be specific, include dates.</TASK>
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
You are a world-class forecasting agent estimating YES probability.
Be meticulous. Without strong evidence, keep probability near 0.
</TASK_DESCRIPTION>

<REASONING_INSTRUCTIONS>
- Rephrase question with criteria
- Extract key evidence quotes
- Consider time horizon
- Analyze base rates
- Be critical of sources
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

URL_SELECTION_PROMPT = """<TASK>Choose {num_urls} most relevant URLs.</TASK>
<WEB_SEARCH_RESULTS>{search_results}</WEB_SEARCH_RESULTS>
<QUESTION>{question}</QUESTION>
<REQUIRED_OUTPUT_FORMAT>
```json
{{"selected_urls": ["url1", "url2"]}}
```
</REQUIRED_OUTPUT_FORMAT>
"""

PREDICTION_CONFIGURATIONS = [
    {"name": "main_1", "model": TIER1_MODELS[0], "prompt": PREDICTION_PROMPT},
    {"name": "main_2", "model": TIER1_MODELS[1], "prompt": PREDICTION_PROMPT},
    {"name": "main_3", "model": TIER1_MODELS[2], "prompt": PREDICTION_PROMPT},
]


class SpendingMonitor:
    def __init__(self, limit: float):
        self.limit = limit
        self.accumulated = 0.0
        self._mutex = asyncio.Lock()
        
    def add_expense_sync(self, delta: float, description: str = "") -> bool:
        self.accumulated += delta
        return self.accumulated < self.limit
    
    async def add_expense(self, delta: float, description: str = "") -> bool:
        async with self._mutex:
            self.accumulated += delta
            return self.accumulated < self.limit
        
    def can_afford(self, amount: float) -> bool:
        return (self.accumulated + amount) <= self.limit


async def fetch_model_status(http_client: httpx.AsyncClient) -> Dict[str, int]:
    try:
        response = await http_client.get(f"{LLM_GATEWAY}/status", timeout=5.0)
        response.raise_for_status()
        return {entry["name"]: entry["active_instance_count"] for entry in response.json()}
    except:
        return {}


async def get_active_instances(http_client: httpx.AsyncClient, model_name: str) -> int:
    global MODEL_AVAILABILITY_MAP
    if not MODEL_AVAILABILITY_MAP:
        MODEL_AVAILABILITY_MAP = await fetch_model_status(http_client)
    return MODEL_AVAILABILITY_MAP.get(model_name, 0)


def calculate_llm_cost(model_name: str, input_tokens: int, output_tokens: int) -> float:
    rates = PRICING_SCHEMA.get(model_name, {"input": 0.1, "output": 0.4})
    return (rates["input"] * input_tokens + rates["output"] * output_tokens) / 1_000_000


async def call_llm_async(http_client: httpx.AsyncClient, model_name: str, user_prompt: str,
                         monitor: SpendingMonitor, llm_temp: float = 0.7) -> Optional[Dict]:
    if not monitor.can_afford(0.0001):
        return None
    
    for attempt_idx in range(MAX_RETRIES):
        try:
            response = await http_client.post(f"{LLM_GATEWAY}/chat/completions",
                json={"model": model_name, "messages": [{"role": "user", "content": user_prompt}],
                      "temperature": llm_temp, "run_id": EXECUTION_ID}, timeout=30.0)
            response.raise_for_status()
            payload = response.json()
            if payload and "usage" in payload:
                await monitor.add_expense(calculate_llm_cost(model_name, payload["usage"]["prompt_tokens"], payload["usage"]["completion_tokens"]))
            return payload
        except httpx.HTTPStatusError as err:
            if err.response.status_code == 503 and await get_active_instances(http_client, model_name) == 0:
                return None
            if attempt_idx < MAX_RETRIES - 1:
                await asyncio.sleep(1.5 * (attempt_idx + 1))
        except:
            if attempt_idx < MAX_RETRIES - 1:
                await asyncio.sleep(1.0)
    return None


def call_llm_sync(model_name: str, user_prompt: str, monitor: SpendingMonitor, llm_temp: float = 0.7) -> Optional[Dict]:
    if not monitor.can_afford(0.0001):
        return None
    
    for attempt_idx in range(MAX_RETRIES):
        try:
            response = httpx.post(f"{LLM_GATEWAY}/chat/completions",
                json={"model": model_name, "messages": [{"role": "user", "content": user_prompt}],
                      "temperature": llm_temp, "run_id": EXECUTION_ID}, timeout=60.0)
            response.raise_for_status()
            payload = response.json()
            if payload and "usage" in payload:
                monitor.add_expense_sync(calculate_llm_cost(model_name, payload["usage"]["prompt_tokens"], payload["usage"]["completion_tokens"]))
            return payload
        except:
            if attempt_idx < MAX_RETRIES - 1:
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
    full_text = f"{event_info['title']}\n\n{event_info['description']}"
    formatted_prompt = QUERY_GEN_PROMPT.format(num_queries=NUM_GENERATED_QUERIES, current_date=CURRENT_UTC_DATE,
                                          event_text=full_text, cutoff=event_info['cutoff'])
    
    for candidate_model in [TIER1_MODELS[0]] + TIER2_MODELS:
        llm_output = call_llm_sync(candidate_model, formatted_prompt, monitor, 0.3)
        if llm_output and "choices" in llm_output:
            parsed = extract_json_from_text(llm_output["choices"][0]["message"]["content"])
            if parsed and "search_queries" in parsed:
                extracted_queries = [item["query"] for item in parsed["search_queries"] if isinstance(item, dict) and "query" in item]
                if extracted_queries:
                    return extracted_queries[:NUM_SELECTED_QUERIES]
    
    return [f"{event_info['title']} news"][:NUM_SELECTED_QUERIES]


async def execute_web_search(http_client: httpx.AsyncClient, search_query: str, monitor: SpendingMonitor) -> List[Dict]:
    for _ in range(MAX_RETRIES):
        try:
            response = await http_client.post(f"{SEARCH_GATEWAY}/web/search",
                json={"query": search_query, "num": 30, "start": 0, "run_id": EXECUTION_ID}, timeout=30.0)
            response.raise_for_status()
            await monitor.add_expense(COST_PER_SEARCH)
            return response.json().get("data", [])
        except:
            await asyncio.sleep(BASE_RETRY_WAIT)
    return []


async def select_best_urls(http_client: httpx.AsyncClient, search_hits: List[Dict], query_text: str, monitor: SpendingMonitor) -> Tuple[List[str], str]:
    if not search_hits:
        return [], ""
    
    summary_text = "\n".join([f"{idx+1}. {hit.get('title','')} | {hit.get('link','')} | {hit.get('snippet','')[:500]}"
                      for idx, hit in enumerate(search_hits[:40])])
    
    formatted_prompt = URL_SELECTION_PROMPT.format(num_urls=MAX_URLS_TO_FETCH, search_results=summary_text, question=query_text)
    llm_output = await call_llm_async(http_client, TIER1_MODELS[0], formatted_prompt, monitor, 0.2)
    
    if llm_output and "choices" in llm_output:
        parsed = extract_json_from_text(llm_output["choices"][0]["message"]["content"])
        if parsed and "selected_urls" in parsed:
            return [link for link in parsed["selected_urls"] if link.startswith("http")][:MAX_URLS_TO_FETCH], summary_text
    
    return [hit["link"] for hit in search_hits[:MAX_URLS_TO_FETCH] if "link" in hit], summary_text


async def fetch_page_content(http_client: httpx.AsyncClient, target_url: str, monitor: SpendingMonitor) -> Optional[Dict]:
    try:
        response = await http_client.post(f"{SEARCH_GATEWAY}/web/crawl", json={"url": target_url, "run_id": EXECUTION_ID}, timeout=10.0)
        response.raise_for_status()
        await monitor.add_expense(COST_PER_CRAWL)
        page_content = response.json().get("content", "")
        return {"url": target_url, "content": page_content[:7000]} if page_content else None
    except:
        return None


async def aggregate_research_data(query_list: List[str], topic: str, monitor: SpendingMonitor) -> Tuple[str, str]:
    async with httpx.AsyncClient() as http_client:
        search_tasks = [execute_web_search(http_client, query, monitor) for query in query_list]
        all_results = await asyncio.gather(*search_tasks)
        
        merged_hits, seen_urls = [], set()
        for result_set in all_results:
            for hit in result_set:
                url = hit.get("link", "")
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    merged_hits.append(hit)
        
        if not merged_hits:
            return "No results.", ""
        
        selected_urls, results_summary = await select_best_urls(http_client, merged_hits, topic, monitor)
        if not selected_urls:
            return "No URLs.", results_summary
        
        crawl_tasks = [fetch_page_content(http_client, url, monitor) for url in selected_urls]
        crawled_pages = await asyncio.gather(*crawl_tasks)
        crawled_pages = [page for page in crawled_pages if page]
        
        if not crawled_pages:
            return "No content.", results_summary
        
        return "\n\n---\n\n".join([f"Source: {page['url']}\n{page['content']}" for page in crawled_pages]), results_summary


def parse_probability_from_response(response_text: str) -> Tuple[Optional[float], Optional[str]]:
    parsed_data = extract_json_from_text(response_text)
    if parsed_data:
        prob_value = parsed_data.get("final_probability") or parsed_data.get("probability")
        if prob_value is not None and 0 <= float(prob_value) <= 1:
            return float(prob_value), parsed_data.get("reasoning")
    
    regex_match = re.search(r'"(?:final_)?probability"\s*:\s*([\d.]+)', response_text)
    if regex_match:
        try:
            prob_value = float(regex_match.group(1))
            if 0 <= prob_value <= 1:
                return prob_value, None
        except:
            pass
    return None, None


async def run_single_forecast(http_client: httpx.AsyncClient, config: Dict, formatted_prompt: str, monitor: SpendingMonitor) -> Tuple[str, Optional[float], Optional[str]]:
    for model_to_try in [config["model"]] + TIER2_MODELS:
        llm_output = await call_llm_async(http_client, model_to_try, formatted_prompt, monitor, PREDICTION_TEMP)
        if llm_output and "choices" in llm_output:
            prob_val, reasoning_text = parse_probability_from_response(llm_output["choices"][0]["message"]["content"])
            if prob_val is not None:
                return config["name"], prob_val, reasoning_text
    return config["name"], None, None


async def execute_all_forecasts(event_info: Dict, research_context: str, overview: str, monitor: SpendingMonitor) -> Tuple[List[float], Optional[str]]:
    combined_text = f"{event_info['title']}\n\n{event_info['description']}"
    
    async with httpx.AsyncClient() as http_client:
        forecast_tasks = []
        for config in PREDICTION_CONFIGURATIONS:
            formatted_prompt = config["prompt"].format(current_date=CURRENT_UTC_DATE, event_text=combined_text,
                                           cutoff=event_info['cutoff'], context=research_context, search_results_summary=overview)
            forecast_tasks.append(run_single_forecast(http_client, config, formatted_prompt, monitor))
        
        forecast_results = await asyncio.gather(*forecast_tasks)
    
    probability_values, sample_reasoning = [], None
    for _, prob_val, reasoning_text in forecast_results:
        if prob_val is not None:
            probability_values.append(prob_val)
            if sample_reasoning is None and reasoning_text:
                sample_reasoning = reasoning_text
    
    return probability_values, sample_reasoning


async def handle_event_prediction(event_info: Dict, monitor: SpendingMonitor) -> Tuple[float, Optional[str]]:
    global MODEL_AVAILABILITY_MAP
    MODEL_AVAILABILITY_MAP = {}
    
    query_list = generate_search_queries(event_info, monitor)
    topic = f"{event_info['title']}\n\n{event_info['description']}"
    research_context, overview = await aggregate_research_data(query_list, topic, monitor)
    probability_values, reasoning_text = await execute_all_forecasts(event_info, research_context, overview, monitor)
    
    if probability_values:
        mean_prob = sum(probability_values) / len(probability_values)
        print(f"<< base_prob={mean_prob:.3f}")
        adjusted_prob = transform_base_probability(mean_prob)
        print(f"<< adjusted_prob={adjusted_prob:.3f}")
    else:
        adjusted_prob = 0.35
    
    return max(PROB_FLOOR, min(PROB_CEILING, adjusted_prob)), reasoning_text


def agent_main(event_data: Dict[str, Any]) -> Dict[str, Any]:
    start_timestamp = time.time()
    monitor = SpendingMonitor(SPENDING_CAP)
    
    print(f"\n>> v3.cons | evt_id={event_data['event_id']}")
    
    final_prediction, reasoning_text = asyncio.run(handle_event_prediction(event_data, monitor))
    
    print(f"<< elapsed={time.time()-start_timestamp:.1f}s | spent=${monitor.accumulated:.4f}")
    
    output = {"event_id": event_data["event_id"], "prediction": final_prediction}
    if reasoning_text:
        output["reasoning"] = reasoning_text
    return output