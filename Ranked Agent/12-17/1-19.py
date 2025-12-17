"""
Sibling Attack Variation 6: Quadratic Soft Modifier
- Soft quadratic function
- Smoother probability adjustments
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

API_BASE = os.getenv("SANDBOX_PROXY_URL", "http://sandbox_proxy")
RUN_IDENTIFIER = os.getenv("RUN_ID", str(uuid4()))
if not RUN_IDENTIFIER:
    raise ValueError("RUN_ID environment variable is required")

CHAT_API = f"{API_BASE}/api/gateway/chutes"
WEB_SEARCH_API = f"{API_BASE}/api/gateway/desearch"
print(f">> QuadSoft-V6 initialized | Endpoint: {API_BASE}")

GENERATED_QUERY_NUM = 6
SELECTED_QUERY_NUM = 3
MAX_URLS = 7
SPEND_CAP = 0.02
MAX_ATTEMPTS = 3
PREDICTION_TEMP = 0.35
PROB_FLOOR = 0.08
PROB_CEILING = 0.92

CURRENT_DATE = datetime.utcnow().strftime("%Y-%m-%d")
BASE_WAIT_SECONDS = 1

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

INSTANCE_LOOKUP: Dict[str, int] = {}

PRICING_MAP = {
    "Qwen/Qwen3-235B-A22B-Instruct-2507": {"input": 0.08, "output": 0.55},
    "zai-org/GLM_4_5_AIR": {"input": 0, "output": 0},
    "openai/gpt-oss-20b": {"input": 0, "output": 0},
    "deepseek-ai/DeepSeek-V3.2-Exp": {"input": 0.25, "output": 0.35},
    "openai/gpt-oss-120b": {"input": 0.04, "output": 0.4},
}

SEARCH_UNIT_COST = 0.0025
CRAWL_UNIT_COST = 0.0005


def apply_quadratic_transform(probability_val: float) -> float:
    """
    Quadratic soft modification:
    - Smooth transition away from midpoint
    - Transform: p + k * (p - 0.5) * |p - 0.5| with k=0.8
    """
    delta = probability_val - 0.5
    shift = 0.8 * delta * abs(delta)
    transformed = probability_val + shift
    return max(0.01, min(0.99, transformed))


QUERY_GEN_PROMPT = """
<ROLE>Forecasting research assistant.</ROLE>
<TASK>Generate {num_queries} targeted search queries with temporal specificity.</TASK>
<OUTPUT>```json{{"search_queries": [{{"query": "q1"}}]}}```</OUTPUT>
<current_date>{current_date}</current_date>
<event>{event_text}</event>
<cutoff>{cutoff}</cutoff>
"""

PROBABILITY_ESTIMATION_PROMPT = """<TASK>Provide YES probability (range 0-1). Default to low probability without convincing evidence.</TASK>
<OUTPUT>```json{{"reasoning": "string", "final_probability": float}}```</OUTPUT>
<context>{context}</context>
<overview>{search_results_summary}</overview>
<date>{current_date}</date>
<cutoff>{cutoff}</cutoff>
<event>{event_text}</event>
"""

URL_SELECTION_PROMPT = """Pick top {num_urls} most relevant URLs.
<results>{search_results}</results>
<question>{question}</question>
<OUTPUT>```json{{"selected_urls": ["url1"]}}```</OUTPUT>
"""

PREDICTOR_CONFIGS = [
    {"id": "s1", "model": TIER1_MODELS[0], "prompt": PROBABILITY_ESTIMATION_PROMPT},
    {"id": "s2", "model": TIER1_MODELS[1], "prompt": PROBABILITY_ESTIMATION_PROMPT},
    {"id": "s3", "model": TIER1_MODELS[2], "prompt": PROBABILITY_ESTIMATION_PROMPT},
]


class CostManager:
    def __init__(self, limit: float):
        self.limit = limit
        self.total = 0.0
        self._mutex = asyncio.Lock()
        
    def add_sync(self, cost: float, tag: str = "") -> bool:
        self.total += cost
        return self.total < self.limit
    
    async def add(self, cost: float, tag: str = "") -> bool:
        async with self._mutex:
            self.total += cost
            return self.total < self.limit
        
    def check_available(self, amount: float) -> bool:
        return (self.total + amount) <= self.limit


async def fetch_model_status(client: httpx.AsyncClient) -> Dict[str, int]:
    try:
        resp = await client.get(f"{CHAT_API}/status", timeout=5.0)
        resp.raise_for_status()
        return {item["name"]: item["active_instance_count"] for item in resp.json()}
    except:
        return {}


async def lookup_instances(client: httpx.AsyncClient, model_name: str) -> int:
    global INSTANCE_LOOKUP
    if not INSTANCE_LOOKUP:
        INSTANCE_LOOKUP = await fetch_model_status(client)
    return INSTANCE_LOOKUP.get(model_name, 0)


def compute_llm_cost(model_name: str, in_tokens: int, out_tokens: int) -> float:
    rates = PRICING_MAP.get(model_name, {"input": 0.1, "output": 0.4})
    return (rates["input"] * in_tokens + rates["output"] * out_tokens) / 1_000_000


async def call_llm_async(client: httpx.AsyncClient, model_name: str, prompt_text: str, cost_mgr: CostManager, temp: float) -> Optional[Dict]:
    if not cost_mgr.check_available(0.0001):
        return None
    for attempt_idx in range(MAX_ATTEMPTS):
        try:
            resp = await client.post(f"{CHAT_API}/chat/completions",
                json={"model": model_name, "messages": [{"role": "user", "content": prompt_text}], "temperature": temp, "run_id": RUN_IDENTIFIER}, timeout=30.0)
            resp.raise_for_status()
            result = resp.json()
            if result and "usage" in result:
                await cost_mgr.add(compute_llm_cost(model_name, result["usage"]["prompt_tokens"], result["usage"]["completion_tokens"]))
            return result
        except httpx.HTTPStatusError as err:
            if err.response.status_code == 503 and await lookup_instances(client, model_name) == 0:
                return None
            if attempt_idx < MAX_ATTEMPTS - 1:
                await asyncio.sleep(1.5 * (attempt_idx + 1))
        except:
            if attempt_idx < MAX_ATTEMPTS - 1:
                await asyncio.sleep(1.0)
    return None


def call_llm_sync(model_name: str, prompt_text: str, cost_mgr: CostManager, temp: float) -> Optional[Dict]:
    if not cost_mgr.check_available(0.0001):
        return None
    for attempt_idx in range(MAX_ATTEMPTS):
        try:
            resp = httpx.post(f"{CHAT_API}/chat/completions",
                json={"model": model_name, "messages": [{"role": "user", "content": prompt_text}], "temperature": temp, "run_id": RUN_IDENTIFIER}, timeout=60.0)
            resp.raise_for_status()
            result = resp.json()
            if result and "usage" in result:
                cost_mgr.add_sync(compute_llm_cost(model_name, result["usage"]["prompt_tokens"], result["usage"]["completion_tokens"]))
            return result
        except:
            if attempt_idx < MAX_ATTEMPTS - 1:
                time.sleep(1.5 * (attempt_idx + 1))
    return None


def extract_json(text_content: str) -> Optional[Dict]:
    text_content = text_content.strip()
    if text_content.startswith("```"):
        text_content = re.sub(r'^```(?:json)?\s*', '', text_content)
        text_content = re.sub(r'\s*```$', '', text_content)
    try:
        return json.loads(text_content)
    except:
        return None


def generate_search_queries(evt: Dict, cost_mgr: CostManager) -> List[str]:
    event_summary = f"{evt['title']}\n\n{evt['description']}"
    query_prompt = QUERY_GEN_PROMPT.format(num_queries=GENERATED_QUERY_NUM, current_date=CURRENT_DATE, event_text=event_summary, cutoff=evt['cutoff'])
    for model_choice in [TIER1_MODELS[0]] + TIER2_MODELS:
        llm_response = call_llm_sync(model_choice, query_prompt, cost_mgr, 0.3)
        if llm_response and "choices" in llm_response:
            parsed = extract_json(llm_response["choices"][0]["message"]["content"])
            if parsed and "search_queries" in parsed:
                query_list = [item["query"] for item in parsed["search_queries"] if isinstance(item, dict) and "query" in item]
                if query_list:
                    return query_list[:SELECTED_QUERY_NUM]
    return [f"{evt['title']} news"][:SELECTED_QUERY_NUM]


async def execute_search(client: httpx.AsyncClient, search_query: str, cost_mgr: CostManager) -> List[Dict]:
    for _ in range(MAX_ATTEMPTS):
        try:
            resp = await client.post(f"{WEB_SEARCH_API}/web/search", json={"query": search_query, "num": 30, "start": 0, "run_id": RUN_IDENTIFIER}, timeout=30.0)
            resp.raise_for_status()
            await cost_mgr.add(SEARCH_UNIT_COST)
            return resp.json().get("data", [])
        except:
            await asyncio.sleep(BASE_WAIT_SECONDS)
    return []


async def pick_urls(client: httpx.AsyncClient, search_hits: List[Dict], question_text: str, cost_mgr: CostManager) -> Tuple[List[str], str]:
    if not search_hits:
        return [], ""
    summary_text = "\n".join([f"{idx+1}. {hit.get('title','')} | {hit.get('link','')} | {hit.get('snippet','')[:400]}" for idx, hit in enumerate(search_hits[:40])])
    selection_prompt = URL_SELECTION_PROMPT.format(num_urls=MAX_URLS, search_results=summary_text, question=question_text)
    llm_response = await call_llm_async(client, TIER1_MODELS[0], selection_prompt, cost_mgr, 0.2)
    if llm_response and "choices" in llm_response:
        parsed = extract_json(llm_response["choices"][0]["message"]["content"])
        if parsed and "selected_urls" in parsed:
            return [link for link in parsed["selected_urls"] if link.startswith("http")][:MAX_URLS], summary_text
    return [hit["link"] for hit in search_hits[:MAX_URLS] if "link" in hit], summary_text


async def fetch_content(client: httpx.AsyncClient, target_url: str, cost_mgr: CostManager) -> Optional[Dict]:
    try:
        resp = await client.post(f"{WEB_SEARCH_API}/web/crawl", json={"url": target_url, "run_id": RUN_IDENTIFIER}, timeout=10.0)
        resp.raise_for_status()
        await cost_mgr.add(CRAWL_UNIT_COST)
        page_text = resp.json().get("content", "")
        return {"url": target_url, "content": page_text[:7000]} if page_text else None
    except:
        return None


async def research_phase(queries: List[str], question_text: str, cost_mgr: CostManager) -> Tuple[str, str]:
    async with httpx.AsyncClient() as client:
        all_results = await asyncio.gather(*[execute_search(client, q, cost_mgr) for q in queries])
        merged, seen_links = [], set()
        for result_set in all_results:
            for item in result_set:
                link = item.get("link", "")
                if link and link not in seen_links:
                    seen_links.add(link)
                    merged.append(item)
        if not merged:
            return "No results.", ""
        selected_urls, overview = await pick_urls(client, merged, question_text, cost_mgr)
        if not selected_urls:
            return "No URLs.", overview
        crawled_pages = await asyncio.gather(*[fetch_content(client, url, cost_mgr) for url in selected_urls])
        crawled_pages = [page for page in crawled_pages if page]
        if not crawled_pages:
            return "No content.", overview
        return "\n\n---\n\n".join([f"Source: {page['url']}\n{page['content']}" for page in crawled_pages]), overview


def parse_probability(response_text: str) -> Tuple[Optional[float], Optional[str]]:
    parsed = extract_json(response_text)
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


async def get_prediction(client: httpx.AsyncClient, config: Dict, full_prompt: str, cost_mgr: CostManager) -> Tuple[str, Optional[float], Optional[str]]:
    for model_choice in [config["model"]] + TIER2_MODELS:
        llm_response = await call_llm_async(client, model_choice, full_prompt, cost_mgr, PREDICTION_TEMP)
        if llm_response and "choices" in llm_response:
            prob_value, reasoning = parse_probability(llm_response["choices"][0]["message"]["content"])
            if prob_value is not None:
                return config["id"], prob_value, reasoning
    return config["id"], None, None


async def aggregate_predictions(evt: Dict, context_text: str, overview_text: str, cost_mgr: CostManager) -> Tuple[List[float], Optional[str]]:
    event_summary = f"{evt['title']}\n\n{evt['description']}"
    async with httpx.AsyncClient() as client:
        prediction_tasks = []
        for config in PREDICTOR_CONFIGS:
            filled_prompt = config["prompt"].format(current_date=CURRENT_DATE, event_text=event_summary, cutoff=evt['cutoff'], context=context_text, search_results_summary=overview_text)
            prediction_tasks.append(get_prediction(client, config, filled_prompt, cost_mgr))
        prediction_results = await asyncio.gather(*prediction_tasks)
    probabilities, best_reasoning = [], None
    for _, prob_val, reasoning_text in prediction_results:
        if prob_val is not None:
            probabilities.append(prob_val)
            if best_reasoning is None and reasoning_text:
                best_reasoning = reasoning_text
    return probabilities, best_reasoning


async def run_pipeline(evt: Dict, cost_mgr: CostManager) -> Tuple[float, Optional[str]]:
    global INSTANCE_LOOKUP
    INSTANCE_LOOKUP = {}
    queries = generate_search_queries(evt, cost_mgr)
    question_text = f"{evt['title']}\n\n{evt['description']}"
    context_text, overview_text = await research_phase(queries, question_text, cost_mgr)
    probabilities, reasoning = await aggregate_predictions(evt, context_text, overview_text, cost_mgr)
    if probabilities:
        mean_prob = sum(probabilities) / len(probabilities)
        print(f"<QuadSoft> Base probability calculated: {mean_prob:.3f}")
        adjusted = apply_quadratic_transform(mean_prob)
        print(f"<QuadSoft> After quadratic transformation: {adjusted:.3f}")
    else:
        adjusted = 0.35
    return max(PROB_FLOOR, min(PROB_CEILING, adjusted)), reasoning


def agent_main(event_data: Dict[str, Any]) -> Dict[str, Any]:
    start_time = time.time()
    cost_mgr = CostManager(SPEND_CAP)
    print(f"\n{'='*60}\n>> QuadSoft-V6 processing event_id={event_data['event_id']}\n{'='*60}")
    final_prediction, final_reasoning = asyncio.run(run_pipeline(event_data, cost_mgr))
    elapsed = time.time() - start_time
    print(f">> Execution completed: {elapsed:.1f}s elapsed, ${cost_mgr.total:.4f} spent\n")
    output = {"event_id": event_data["event_id"], "prediction": final_prediction}
    if final_reasoning:
        output["reasoning"] = final_reasoning
    return output