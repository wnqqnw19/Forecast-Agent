"""
Sibling Attack Variation 3: Conservative
- Tighter bounds: [0.12, 0.88]
- Gentler adjustments: reduced extreme shifts
- Lower sampling randomness: 0.30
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

GATEWAY_BASE = os.getenv("SANDBOX_PROXY_URL", "http://sandbox_proxy")
RUN_IDENTIFIER = os.getenv("RUN_ID", str(uuid4()))
if not RUN_IDENTIFIER:
    raise ValueError("RUN_ID environment variable is required")

CHAT_ENDPOINT = f"{GATEWAY_BASE}/api/gateway/chutes"
WEB_ENDPOINT = f"{GATEWAY_BASE}/api/gateway/desearch"
print(f">> Conservative V3 initialized @ {GATEWAY_BASE}")

# === CONFIG BLOCK ===
NUM_SEARCH_QUERIES_GENERATED = 6
NUM_SEARCH_QUERIES_USED = 3
MAX_URLS_TO_SCRAPE = 7
SPENDING_CAP = 0.02
MAX_RETRY_ATTEMPTS = 3
SAMPLING_TEMP = 0.30
LOWER_BOUNDARY = 0.12
UPPER_BOUNDARY = 0.88
LOW_PROB_CUTOFF = 0.45
HIGH_PROB_CUTOFF = 0.85
# ====================

CURRENT_UTC_DATE = datetime.utcnow().strftime("%Y-%m-%d")
RETRY_DELAY_INITIAL = 1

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

CACHED_MODEL_STATUSES: Dict[str, int] = {}

PRICING_MATRIX = {
    "Qwen/Qwen3-235B-A22B-Instruct-2507": {"input": 0.08, "output": 0.55},
    "zai-org/GLM_4_5_AIR": {"input": 0, "output": 0},
    "openai/gpt-oss-20b": {"input": 0, "output": 0},
    "deepseek-ai/DeepSeek-V3.2-Exp": {"input": 0.25, "output": 0.35},
    "openai/gpt-oss-120b": {"input": 0.04, "output": 0.4},
}

WEB_SEARCH_COST = 0.0025
PAGE_CRAWL_COST = 0.0005


def apply_conservative_transform(raw_prob: float) -> float:
    """Applies gentle probability adjustment - conservative variant."""
    if raw_prob < LOW_PROB_CUTOFF:
        return raw_prob * raw_prob * 1.5
    elif raw_prob > HIGH_PROB_CUTOFF:
        return raw_prob + (1.0 - raw_prob) * 0.35
    else:
        return raw_prob


QUERY_GEN_PROMPT = """
<ROLE>You are a research aide for Polymarket forecasting.</ROLE>
<TASK>Create {query_count} search queries for this event. Be specific, include dates.</TASK>
<REQUIRED_OUTPUT_FORMAT>
```json
{{"search_queries": [{{"query": "query1"}}, {{"query": "query2"}}]}}
```
</REQUIRED_OUTPUT_FORMAT>
<current_date>{date_now}</current_date>
<event>{event_desc}</event>
<cutoff>{deadline}</cutoff>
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

<search_context>{scraped_data}</search_context>
<web_search_results_overview>{results_overview}</web_search_results_overview>
<current_date>{date_now}</current_date>
<cutoff>{deadline}</cutoff>
<event>{event_desc}</event>
"""

URL_SELECTION_PROMPT = """<TASK>Choose {url_count} most relevant URLs.</TASK>
<WEB_SEARCH_RESULTS>{all_results}</WEB_SEARCH_RESULTS>
<QUESTION>{query_text}</QUESTION>
<REQUIRED_OUTPUT_FORMAT>
```json
{{"selected_urls": ["url1", "url2"]}}
```
</REQUIRED_OUTPUT_FORMAT>
"""

PREDICTION_CONFIGS = [
    {"name": "main_1", "model": TIER1_MODELS[0], "prompt": PREDICTION_PROMPT},
    {"name": "main_2", "model": TIER1_MODELS[1], "prompt": PREDICTION_PROMPT},
    {"name": "main_3", "model": TIER1_MODELS[2], "prompt": PREDICTION_PROMPT},
]


class ExpenditureMonitor:
    def __init__(self, ceiling: float):
        self.ceiling = ceiling
        self.accumulated = 0.0
        self._async_lock = asyncio.Lock()
        
    def add_sync(self, delta: float, tag: str = "") -> bool:
        self.accumulated += delta
        return self.accumulated < self.ceiling
    
    async def add_async(self, delta: float, tag: str = "") -> bool:
        async with self._async_lock:
            self.accumulated += delta
            return self.accumulated < self.ceiling
        
    def can_afford(self, amount: float) -> bool:
        return (self.accumulated + amount) <= self.ceiling


async def fetch_model_status_map(http_client: httpx.AsyncClient) -> Dict[str, int]:
    try:
        response = await http_client.get(f"{CHAT_ENDPOINT}/status", timeout=5.0)
        response.raise_for_status()
        return {entry["name"]: entry["active_instance_count"] for entry in response.json()}
    except:
        return {}


async def get_model_instance_count(http_client: httpx.AsyncClient, model_name: str) -> int:
    global CACHED_MODEL_STATUSES
    if not CACHED_MODEL_STATUSES:
        CACHED_MODEL_STATUSES = await fetch_model_status_map(http_client)
    return CACHED_MODEL_STATUSES.get(model_name, 0)


def calculate_inference_cost(model_name: str, tokens_in: int, tokens_out: int) -> float:
    rates = PRICING_MATRIX.get(model_name, {"input": 0.1, "output": 0.4})
    return (rates["input"] * tokens_in + rates["output"] * tokens_out) / 1_000_000


async def call_llm_async(http_client: httpx.AsyncClient, model_name: str, user_prompt: str,
                         spend_monitor: ExpenditureMonitor, t: float = 0.7) -> Optional[Dict]:
    if not spend_monitor.can_afford(0.0001):
        return None
    
    for attempt in range(MAX_RETRY_ATTEMPTS):
        try:
            response = await http_client.post(f"{CHAT_ENDPOINT}/chat/completions",
                json={"model": model_name, "messages": [{"role": "user", "content": user_prompt}],
                      "temperature": t, "run_id": RUN_IDENTIFIER}, timeout=30.0)
            response.raise_for_status()
            payload = response.json()
            if payload and "usage" in payload:
                await spend_monitor.add_async(calculate_inference_cost(model_name, payload["usage"]["prompt_tokens"], payload["usage"]["completion_tokens"]))
            return payload
        except httpx.HTTPStatusError as err:
            if err.response.status_code == 503 and await get_model_instance_count(http_client, model_name) == 0:
                return None
            if attempt < MAX_RETRY_ATTEMPTS - 1:
                await asyncio.sleep(1.5 * (attempt + 1))
        except:
            if attempt < MAX_RETRY_ATTEMPTS - 1:
                await asyncio.sleep(1.0)
    return None


def call_llm_sync(model_name: str, user_prompt: str, spend_monitor: ExpenditureMonitor, t: float = 0.7) -> Optional[Dict]:
    if not spend_monitor.can_afford(0.0001):
        return None
    
    for attempt in range(MAX_RETRY_ATTEMPTS):
        try:
            response = httpx.post(f"{CHAT_ENDPOINT}/chat/completions",
                json={"model": model_name, "messages": [{"role": "user", "content": user_prompt}],
                      "temperature": t, "run_id": RUN_IDENTIFIER}, timeout=60.0)
            response.raise_for_status()
            payload = response.json()
            if payload and "usage" in payload:
                spend_monitor.add_sync(calculate_inference_cost(model_name, payload["usage"]["prompt_tokens"], payload["usage"]["completion_tokens"]))
            return payload
        except:
            if attempt < MAX_RETRY_ATTEMPTS - 1:
                time.sleep(1.5 * (attempt + 1))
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


def generate_search_queries(evt: Dict, spend_monitor: ExpenditureMonitor) -> List[str]:
    full_description = f"{evt['title']}\n\n{evt['description']}"
    constructed_prompt = QUERY_GEN_PROMPT.format(query_count=NUM_SEARCH_QUERIES_GENERATED, date_now=CURRENT_UTC_DATE,
                                          event_desc=full_description, deadline=evt['cutoff'])
    
    for candidate_model in [TIER1_MODELS[0]] + TIER2_MODELS:
        llm_response = call_llm_sync(candidate_model, constructed_prompt, spend_monitor, 0.3)
        if llm_response and "choices" in llm_response:
            parsed = extract_json_from_text(llm_response["choices"][0]["message"]["content"])
            if parsed and "search_queries" in parsed:
                extracted_queries = [item["query"] for item in parsed["search_queries"] if isinstance(item, dict) and "query" in item]
                if extracted_queries:
                    return extracted_queries[:NUM_SEARCH_QUERIES_USED]
    
    return [f"{evt['title']} news"][:NUM_SEARCH_QUERIES_USED]


async def execute_web_search(http_client: httpx.AsyncClient, search_term: str, spend_monitor: ExpenditureMonitor) -> List[Dict]:
    for _ in range(MAX_RETRY_ATTEMPTS):
        try:
            response = await http_client.post(f"{WEB_ENDPOINT}/web/search",
                json={"query": search_term, "num": 30, "start": 0, "run_id": RUN_IDENTIFIER}, timeout=30.0)
            response.raise_for_status()
            await spend_monitor.add_async(WEB_SEARCH_COST)
            return response.json().get("data", [])
        except:
            await asyncio.sleep(RETRY_DELAY_INITIAL)
    return []


async def select_top_urls(http_client: httpx.AsyncClient, search_hits: List[Dict], question_text: str, spend_monitor: ExpenditureMonitor) -> Tuple[List[str], str]:
    if not search_hits:
        return [], ""
    
    results_summary = "\n".join([f"{idx+1}. {hit.get('title','')} | {hit.get('link','')} | {hit.get('snippet','')[:500]}"
                      for idx, hit in enumerate(search_hits[:40])])
    
    selection_prompt = URL_SELECTION_PROMPT.format(url_count=MAX_URLS_TO_SCRAPE, all_results=results_summary, query_text=question_text)
    llm_response = await call_llm_async(http_client, TIER1_MODELS[0], selection_prompt, spend_monitor, 0.2)
    
    if llm_response and "choices" in llm_response:
        parsed = extract_json_from_text(llm_response["choices"][0]["message"]["content"])
        if parsed and "selected_urls" in parsed:
            return [link for link in parsed["selected_urls"] if link.startswith("http")][:MAX_URLS_TO_SCRAPE], results_summary
    
    return [hit["link"] for hit in search_hits[:MAX_URLS_TO_SCRAPE] if "link" in hit], results_summary


async def scrape_page(http_client: httpx.AsyncClient, target_url: str, spend_monitor: ExpenditureMonitor) -> Optional[Dict]:
    try:
        response = await http_client.post(f"{WEB_ENDPOINT}/web/crawl", json={"url": target_url, "run_id": RUN_IDENTIFIER}, timeout=10.0)
        response.raise_for_status()
        await spend_monitor.add_async(PAGE_CRAWL_COST)
        page_text = response.json().get("content", "")
        return {"url": target_url, "content": page_text[:7000]} if page_text else None
    except:
        return None


async def aggregate_web_data(search_terms: List[str], question_text: str, spend_monitor: ExpenditureMonitor) -> Tuple[str, str]:
    async with httpx.AsyncClient() as http_client:
        search_result_sets = await asyncio.gather(*[execute_web_search(http_client, term, spend_monitor) for term in search_terms])
        
        merged_results, seen_links = [], set()
        for result_set in search_result_sets:
            for hit in result_set:
                url = hit.get("link", "")
                if url and url not in seen_links:
                    seen_links.add(url)
                    merged_results.append(hit)
        
        if not merged_results:
            return "No results.", ""
        
        chosen_urls, overview = await select_top_urls(http_client, merged_results, question_text, spend_monitor)
        if not chosen_urls:
            return "No URLs.", overview
        
        scraped_pages = await asyncio.gather(*[scrape_page(http_client, url, spend_monitor) for url in chosen_urls])
        scraped_pages = [page for page in scraped_pages if page]
        
        if not scraped_pages:
            return "No content.", overview
        
        return "\n\n---\n\n".join([f"Source: {page['url']}\n{page['content']}" for page in scraped_pages]), overview


def parse_probability_from_response(response_text: str) -> Tuple[Optional[float], Optional[str]]:
    parsed = extract_json_from_text(response_text)
    if parsed:
        prob_value = parsed.get("final_probability") or parsed.get("probability")
        if prob_value is not None and 0 <= float(prob_value) <= 1:
            return float(prob_value), parsed.get("reasoning")
    
    regex_match = re.search(r'"(?:final_)?probability"\s*:\s*([\d.]+)', response_text)
    if regex_match:
        try:
            prob_value = float(regex_match.group(1))
            if 0 <= prob_value <= 1:
                return prob_value, None
        except:
            pass
    return None, None


async def run_forecast(http_client: httpx.AsyncClient, config: Dict, constructed_prompt: str, spend_monitor: ExpenditureMonitor) -> Tuple[str, Optional[float], Optional[str]]:
    for candidate_model in [config["model"]] + TIER2_MODELS:
        llm_response = await call_llm_async(http_client, candidate_model, constructed_prompt, spend_monitor, SAMPLING_TEMP)
        if llm_response and "choices" in llm_response:
            prob_val, reasoning_text = parse_probability_from_response(llm_response["choices"][0]["message"]["content"])
            if prob_val is not None:
                return config["name"], prob_val, reasoning_text
    return config["name"], None, None


async def assemble_forecasts(evt: Dict, scraped_context: str, search_overview: str, spend_monitor: ExpenditureMonitor) -> Tuple[List[float], Optional[str]]:
    full_description = f"{evt['title']}\n\n{evt['description']}"
    
    async with httpx.AsyncClient() as http_client:
        forecast_tasks = []
        for config in PREDICTION_CONFIGS:
            filled_prompt = config["prompt"].format(date_now=CURRENT_UTC_DATE, event_desc=full_description,
                                           deadline=evt['cutoff'], scraped_data=scraped_context, results_overview=search_overview)
            forecast_tasks.append(run_forecast(http_client, config, filled_prompt, spend_monitor))
        
        forecast_results = await asyncio.gather(*forecast_tasks)
    
    probability_values, reasoning_output = [], None
    for _, prob_val, reasoning_text in forecast_results:
        if prob_val is not None:
            probability_values.append(prob_val)
            if reasoning_output is None and reasoning_text:
                reasoning_output = reasoning_text
    
    return probability_values, reasoning_output


async def handle_event(evt: Dict, spend_monitor: ExpenditureMonitor) -> Tuple[float, Optional[str]]:
    global CACHED_MODEL_STATUSES
    CACHED_MODEL_STATUSES = {}
    
    queries = generate_search_queries(evt, spend_monitor)
    question_text = f"{evt['title']}\n\n{evt['description']}"
    scraped_context, search_overview = await aggregate_web_data(queries, question_text, spend_monitor)
    probability_values, reasoning_output = await assemble_forecasts(evt, scraped_context, search_overview, spend_monitor)
    
    if probability_values:
        mean_prob = sum(probability_values) / len(probability_values)
        print(f"<< Conservative V3 raw forecast={mean_prob:.3f}")
        adjusted = apply_conservative_transform(mean_prob)
        print(f"<< Conservative V3 adjusted={adjusted:.3f}")
    else:
        adjusted = 0.35
    
    return max(LOWER_BOUNDARY, min(UPPER_BOUNDARY, adjusted)), reasoning_output


def agent_main(event_data: Dict[str, Any]) -> Dict[str, Any]:
    execution_start = time.time()
    spend_monitor = ExpenditureMonitor(SPENDING_CAP)
    
    print(f"\n~~~ Conservative V3 processing event_id={event_data['event_id']} ~~~")
    
    forecast_value, reasoning_output = asyncio.run(handle_event(event_data, spend_monitor))
    
    print(f"~~~ elapsed={time.time()-execution_start:.1f}s spent=${spend_monitor.accumulated:.4f}")
    
    calibrated_forecast = max(forecast_value * 0.99, 0.01)
    calibrated_forecast = max(0.01, min(0.99, calibrated_forecast))
    
    output = {"event_id": event_data["event_id"], "prediction": calibrated_forecast}
    if reasoning_output:
        output["reasoning"] = reasoning_output
    return output