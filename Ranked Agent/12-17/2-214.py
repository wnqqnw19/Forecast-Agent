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

SANDBOX_PROXY_URL = os.getenv("SANDBOX_PROXY_URL", "http://sandbox_proxy")
RUN_ID = os.getenv("RUN_ID", str(uuid4()))
if not RUN_ID:
    raise ValueError("RUN_ID environment variable is required")

CHUTES_URL = f"{SANDBOX_PROXY_URL}/api/gateway/chutes"
DESEARCH_URL = f"{SANDBOX_PROXY_URL}/api/gateway/desearch"
print(f">> sandbox_mode={SANDBOX_PROXY_URL}")

SEARCH_QUERY_COUNT = 6
SELECTED_QUERY_COUNT = 4
TODAY_DATE = datetime.utcnow().strftime("%Y-%m-%d")
MINIMUM_INSTANCES = 3

LOW_COST_MODELS = [
    "zai-org/GLM_4_5_AIR",
    "openai/gpt-oss-120b",
]

HIGH_COST_MODELS = [
    "Qwen/Qwen3-235B-A22B-Instruct-2507",
    "deepseek-ai/DeepSeek-V3.2-Exp",
    "zai-org/GLM-4.5",
]

COMPLETE_MODEL_LIST = LOW_COST_MODELS + HIGH_COST_MODELS

INSTANCE_COUNT_CACHE: Dict[str, int] = {}

DESEARCH_MODEL = "NOVA"
MAX_BUDGET = 0.025
RETRY_LIMIT = 3
INITIAL_RETRY_WAIT = 1

PRICING_TABLE = {
    "openai/gpt-oss-20b": {"input": 0, "output": 0},
    "zai-org/GLM_4_5_AIR": {"input": 0, "output": 0},
    "unsloth/gemma-3-4b-it": {"input": 0, "output": 0},
    "openai/gpt-oss-120b": {"input": 0.04, "output": 0.4},
    "unsloth/gemma-3-12b-it": {"input": 0.03, "output": 0.1},
    "Qwen/Qwen3-32B": {"input": 0.05, "output": 0.2},
    "Qwen/Qwen3-235B-A22B-Instruct-2507": {"input": 0.08, "output": 0.55},
    "unsloth/gemma-3-27b-it": {"input": 0.13, "output": 0.52},
    "deepseek-ai/DeepSeek-V3.1": {"input": 0.20, "output": 0.8},
    "deepseek-ai/DeepSeek-V3.2-Exp": {"input": 0.25, "output": 0.35},
    "deepseek-ai/DeepSeek-R1": {"input": 0.3, "output": 1.2},
    "Qwen/Qwen3-235B-A22B": {"input": 0.3, "output": 1.2},
    "Qwen/Qwen3-VL-235B-A22B-Thinking": {"input": 0.3, "output": 1.2},
    "zai-org/GLM-4.5": {"input": 0.35, "output": 1.55},
    "zai-org/GLM-4.6": {"input": 0.4, "output": 1.75},
    "deepseek-ai/DeepSeek-R1-0528": {"input": 0.4, "output": 1.75},
}

SEARCH_COST_PER_CALL = 0.0025
CRAWL_COST_PER_CALL = 0.0005
URL_SELECTION_LIMIT = 8

QUERY_CREATION_TEMPLATE = """
<ROLE>
You are a research specialist working with a forecaster who uses Polymarket questions.
The forecaster needs information about a specific market question and its resolution terms.
</ROLE>

<TASK>
Create a collection of diverse search queries to find news and data related to the forecasting event.
Queries must address the event's resolution terms with specificity.
Include temporal constraints in your search terms where appropriate.
Consider that the event may have already occurred; your initial query should address this possibility.

Your output must contain {num_queries} varied news search queries relevant to this forecasting scenario.
</TASK>

<REQUIRED_OUTPUT_FORMAT>
Return a JSON object with this exact structure. No additional text before or after:
```json
{{
  "search_queries": [
    {{"query": "First search query"}},
    {{"query": "Second search query"}},
    {{"query": "Third search query"}},
    {{"query": "Fourth search query"}}
  ]
}}
```
</REQUIRED_OUTPUT_FORMAT>

<current_date>
{current_date}
</current_date>

<event>
{event_text}
</event>

<cutoff>
{cutoff}
</cutoff>
"""

QUERY_RANKING_TEMPLATE = """<TASK>
From the query list below, identify the {num_queries} most effective searches for gathering forecasting-relevant information.
Prioritize queries that are varied, precise, and have the highest chance of surfacing authoritative news and official data.
Eliminate queries that are redundant or too broad.
</TASK>

<GENERATED_QUERIES>
{queries}
</GENERATED_QUERIES>

<EVENT>
{event_text}
</EVENT>

<REQUIRED_OUTPUT_FORMAT>
Return a JSON object:
```json
{{
  "selected_queries": ["query1", "query2", "query3", "query4"]
}}
```
</REQUIRED_OUTPUT_FORMAT>
"""

ANALYSIS_TEMPLATE_A = """<TASK_DESCRIPTION>
You are an elite forecasting system.
Given: news report, polymarket question, current date.
Output: probability estimate for YES resolution.

This task requires extreme precision. Your score depends on analytical quality and forecast accuracy.

Key considerations:    
Only credible sources mentioned in the question count as evidence. Avoid false positives from speculation.
Evidence validity must align with the temporal window defined in the question.
Valid evidence: occurred during the specified period.
Invalid evidence: occurred before the specified period.

Carefully parse question phrasing - distinguish between asking for event reports versus events themselves. Some events lack reports.

Date discrepancies: When event dates (e.g., report publication, public statements) differ slightly from question dates, apply common sense.
Example: question references Bureau of Statistics report from August 11; actual report from August 10.
Interpretation: question refers to the August 10 report (minor date error in question).
Example: question asks for Treasury rate on October 14; no rates published that exact date.
Action: use nearest available date with published rates.

Without strong YES evidence, probability should approach 0.
</TASK_DESCRIPTION>

<REASONING_INSTRUCTIONS>
Perform thorough analysis. Be skeptical of search results; they may contain bias.

Required analysis components:
a) Question: Rephrase the question focusing on resolution criteria.
b) Key Information: List and number relevant quotes from internet search.
c) Time Horizon: Compute remaining time until resolution; assess impact on certainty.
d) Influencing Factors: Determine factors driving each outcome.
e) Conflicting Evidence: Analyze information contradictions.
f) Probability Assessment: Final probability (0-100).
g) First principles: Base probability reasoning.
h) Base rate: Historical probability for similar questions.

If provided with similar polymarket question price movements, use them to contextualize search results.
Example: search results suggest near-certain YES, but polymarket odds are moderate → search results may be misleading, yet still signal likely YES.
Conclusion: maintain skepticism toward search results; use Polymarket odds from similar questions as ground truth reference.
</REASONING_INSTRUCTIONS>

<REQUIRED_OUTPUT_FORMAT>
Return valid JSON:
```json
{{
  "reasoning": "string", // concise step-by-step analysis with citations,
  "confidence_in_analysis": float // self-assessed certainty (0 to 1),
  "final_probability": float, // YES resolution probability (0 to 1)
}}
```
</REQUIRED_OUTPUT_FORMAT>

<search_context>
{context}
</search_context>

<web_search_results_overview>
{search_results_summary}
</web_search_results_overview>

<current_date>
{current_date}
</current_date>

<cutoff>
{cutoff}
</cutoff>

Here is the question to predict:
<event>
{event_text}
</event>
"""

URL_RANKING_TEMPLATE = """<TASK>
Choose the {num_urls} most relevant URLs for answering this question.
Evaluation criteria: publication recency, source authority, alignment with resolution criteria.
Favor official sources, major news organizations, recent content.
</TASK>

<WEB_SEARCH_RESULTS>
{search_results}
</WEB_SEARCH_RESULTS>

<QUESTION_TO_PREDICT>
{question}
</QUESTION_TO_PREDICT>

<current_date>
{current_date}
</current_date>

<REQUIRED_OUTPUT_FORMAT>
Return JSON with exactly {num_urls} URLs:
```json
{{
  "selected_urls": ["url1", "url2", "url3", "url4", "url5", "url6", "url7", "url8", "url9", "url10"]
}}
```
</REQUIRED_OUTPUT_FORMAT>
"""

ANALYSIS_TEMPLATE_B = """<TASK_DESCRIPTION>
You are a forecasting expert. Using a news report, polymarket question, and today's date, estimate YES resolution probability.

Key considerations:    
Evidence must occur within the question's specified information validity period.
Valid evidence: within period.

Use polymarket YES probability history to calibrate your estimate.

Date discrepancies: When event dates (report publication, appearances, etc.) differ slightly from question dates, apply reason.
Example: question mentions Bureau of Statistics report from August 11; actual report from August 10.
Interpretation: question refers to August 10 report (minor question error).
Example: question asks for Treasury rate on October 14; no rates for that exact date.
Action: use closest available date.
</TASK_DESCRIPTION>

<REASONING_INSTRUCTIONS>
1. Signal Extraction: List every YES-supporting evidence piece.
2. Base Rate: Provide historical probability for similar events.
3. Analyze sources, identify most informative data, potential biases, conflicting evidence.
4. Separation Analysis: Explain positive/negative separation quality (AUC perspective).
5. Recall Check: Identify potentially missed YES cases and threshold rationale.
6. Calibration: Describe probability adjustments for reality alignment.
7. Final Trade-Off: Explain precision/recall balance acceptance.

Optimize for high recall; favor false positives over false negatives.

Output JSON with:
- "reasoning": string, brief reasoning explanation
- "final_probability": float, probability (0 to 1)
- "confidence_in_analysis": float, confidence score (0 to 1)
</REASONING_INSTRUCTIONS>

<REQUIRED_OUTPUT_FORMAT>
Return valid JSON:
```json
{{
  "reasoning": "string", // concise step-by-step with citations,
  "confidence_in_analysis": float // certainty (0 to 1),
  "final_probability": float, // YES probability (0 to 1)
}}
```
</REQUIRED_OUTPUT_FORMAT>

<search_context>
{context}
</search_context>

<web_search_results_overview>
{search_results_summary}
</web_search_results_overview>

<current_date>
{current_date}
</current_date>

<cutoff>
{cutoff}
</cutoff>

Here is the question to predict:
<event>
{event_text}
</event>
"""

BASIC_ANALYSIS_TEMPLATE = """You are a forecaster. Estimate probability (0.0 to 1.0) for this event resolving YES.

<context>
{context}
</context>

<search_overview>
{search_results_summary}
</search_overview>

<event>
{event_text}
</event>

<cutoff>{cutoff}</cutoff>
<current_date>{current_date}</current_date>

Rules:
- Evidence must occur within event's validity period
- Prefer official sources over speculation
- Without strong YES evidence, use lower probability

Output ONLY valid JSON:
```json
{{"reasoning": "brief explanation", "final_probability": 0.XX}}
```
"""

LOW_COST_CONFIGS = [
    {"name": "cheap_1", "model": LOW_COST_MODELS[0], "prompt": BASIC_ANALYSIS_TEMPLATE},
    {"name": "cheap_2", "model": LOW_COST_MODELS[1], "prompt": BASIC_ANALYSIS_TEMPLATE},
]

HIGH_COST_CONFIGS = [
    {"name": "expensive_1", "model": HIGH_COST_MODELS[0], "prompt": ANALYSIS_TEMPLATE_A},
    {"name": "expensive_2", "model": HIGH_COST_MODELS[1], "prompt": ANALYSIS_TEMPLATE_B},
    {"name": "expensive_3", "model": HIGH_COST_MODELS[2], "prompt": ANALYSIS_TEMPLATE_A},
]


class BudgetMonitor:
    def __init__(self, max_amount: float):
        self.max_amount = max_amount
        self.accumulated = 0.0
        self._mutex = asyncio.Lock()
        
    def record_sync(self, amount: float, note: str = "") -> bool:
        self.accumulated += amount
        print(f"${amount:.6f} | {note} | total=${self.accumulated:.6f}")
        return self.accumulated < self.max_amount
    
    async def record_async(self, amount: float, note: str = "") -> bool:
        async with self._mutex:
            self.accumulated += amount
            print(f"${amount:.6f} | {note} | total=${self.accumulated:.6f}")
            return self.accumulated < self.max_amount
        
    def within_budget(self, projected_amount: float) -> bool:
        return (self.accumulated + projected_amount) <= self.max_amount


async def load_model_availability(http_client: httpx.AsyncClient) -> Dict[str, int]:
    try:
        resp = await http_client.get(f"{CHUTES_URL}/status", timeout=5.0)
        resp.raise_for_status()
        payload = resp.json()
        return {entry["name"]: entry["active_instance_count"] for entry in payload}
    except Exception as err:
        print(f"model_status_fetch_error: {err}")
        return {}


async def retrieve_instance_count(http_client: httpx.AsyncClient, model_name: str) -> int:
    global INSTANCE_COUNT_CACHE
    if not INSTANCE_COUNT_CACHE:
        INSTANCE_COUNT_CACHE = await load_model_availability(http_client)
    return INSTANCE_COUNT_CACHE.get(model_name, 0)


def compute_llm_cost(model_name: str, input_tokens: int, output_tokens: int) -> float:
    rates = PRICING_TABLE.get(model_name, {"input": 0.1, "output": 0.4})
    return (rates["input"] * input_tokens + rates["output"] * output_tokens) / 1_000_000


async def invoke_llm_async(
    http_client: httpx.AsyncClient,
    model_name: str,
    user_prompt: str,
    budget_monitor: BudgetMonitor,
    temp: float = 0.7
) -> Optional[Dict[str, Any]]:
    if not budget_monitor.within_budget(0.0001):
        print("budget_exceeded, skip_llm_call")
        return None
    
    for attempt_num in range(RETRY_LIMIT):
        try:
            request_body = {
                "model": model_name,
                "messages": [{"role": "user", "content": user_prompt}],
                "temperature": temp,
                "run_id": RUN_ID
            }
            
            resp = await http_client.post(
                f"{CHUTES_URL}/chat/completions",
                json=request_body,
                timeout=30.0
            )
            resp.raise_for_status()
            response_data = resp.json()
            
            if response_data and "usage" in response_data:
                token_usage = response_data["usage"]
                llm_cost = compute_llm_cost(model_name, token_usage["prompt_tokens"], token_usage["completion_tokens"])
                await budget_monitor.record_async(llm_cost, f"llm:{model_name}")
            
            return response_data
            
        except httpx.HTTPStatusError as http_err:
            code = http_err.response.status_code
            print(f"{model_name} | attempt_{attempt_num + 1} | http_{code}")
            
            if code == 503:
                active_count = await retrieve_instance_count(http_client, model_name)
                if active_count == 0:
                    print(f"{model_name} | no_instances | skip_retry")
                    return None
                if attempt_num < RETRY_LIMIT - 1:
                    wait_time = 1.5 * (attempt_num + 1)
                    print(f"{model_name} | instances={active_count} | retry_in={wait_time}s")
                    await asyncio.sleep(wait_time)
                    continue
            elif code == 429:
                if attempt_num < RETRY_LIMIT - 1:
                    wait_time = 2.0 * (attempt_num + 1)
                    print(f"{model_name} | rate_limit | retry_in={wait_time}s")
                    await asyncio.sleep(wait_time)
                    continue
            return None
            
        except httpx.TimeoutException:
            print(f"{model_name} | attempt_{attempt_num + 1} | timeout")
            if attempt_num < RETRY_LIMIT - 1:
                await asyncio.sleep(1.0)
                continue
            return None
            
        except Exception as err:
            print(f"{model_name} | attempt_{attempt_num + 1} | error: {err}")
            return None
    
    return None


def invoke_llm_sync(model_name: str, user_prompt: str, budget_monitor: BudgetMonitor, temp: float = 0.7) -> Optional[Dict[str, Any]]:
    if not budget_monitor.within_budget(0.0001):
        print("budget_exceeded, skip_llm_call")
        return None
    
    for attempt_num in range(RETRY_LIMIT):
        try:
            request_body = {
                "model": model_name,
                "messages": [{"role": "user", "content": user_prompt}],
                "temperature": temp,
                "run_id": RUN_ID
            }
            
            resp = httpx.post(
                f"{CHUTES_URL}/chat/completions",
                json=request_body,
                timeout=60.0
            )
            resp.raise_for_status()
            response_data = resp.json()
            
            if response_data and "usage" in response_data:
                token_usage = response_data["usage"]
                llm_cost = compute_llm_cost(model_name, token_usage["prompt_tokens"], token_usage["completion_tokens"])
                budget_monitor.record_sync(llm_cost, f"llm:{model_name}")
            
            return response_data
            
        except httpx.HTTPStatusError as http_err:
            code = http_err.response.status_code
            print(f"{model_name} | attempt_{attempt_num + 1} | http_{code}")
            
            if code in (503, 429) and attempt_num < RETRY_LIMIT - 1:
                wait_time = 1.5 * (attempt_num + 1)
                time.sleep(wait_time)
                continue
            return None
            
        except Exception as err:
            print(f"{model_name} | attempt_{attempt_num + 1} | error: {err}")
            return None
    
    return None


def build_search_queries(event_dict: Dict[str, Any], budget_monitor: BudgetMonitor) -> List[str]:
    combined_text = f"{event_dict['title']}\n\n{event_dict['description']}"
    
    formatted_prompt = QUERY_CREATION_TEMPLATE.format(
        num_queries=SEARCH_QUERY_COUNT,
        current_date=TODAY_DATE,
        event_text=combined_text,
        cutoff=event_dict['cutoff']
    )

    candidate_models = LOW_COST_MODELS + HIGH_COST_MODELS
    llm_result = None
    for model_name in candidate_models:
        llm_result = invoke_llm_sync(model_name, formatted_prompt, budget_monitor, temp=0.3)
        if llm_result and "choices" in llm_result:
            break
        print(f"query_gen | {model_name} failed, trying_next")
    
    extracted_queries = []
    
    if llm_result and "choices" in llm_result:
        raw_content = llm_result["choices"][0]["message"]["content"].strip()
        
        if raw_content.startswith("```"):
            raw_content = re.sub(r'^```(?:json)?\s*', '', raw_content)
            raw_content = re.sub(r'\s*```$', '', raw_content)
            raw_content = raw_content.strip()
        
        try:
            decoded = json.loads(raw_content)
            if "search_queries" in decoded and isinstance(decoded["search_queries"], list):
                extracted_queries = [entry["query"] for entry in decoded["search_queries"] if isinstance(entry, dict) and "query" in entry]
                print(f"llm_generated_queries={len(extracted_queries)}")
        except (json.JSONDecodeError, KeyError, TypeError) as parse_err:
            print(f"json_parse_error: {parse_err}")
    
    if not extracted_queries:
        print("fallback_to_template_queries")
        question_title = event_dict['title']
        return [
            f"{question_title} news",
            f"{question_title} latest updates",
            f"{question_title} official announcement",
            f"{question_title} analysis"
        ][:SELECTED_QUERY_COUNT]
    
    if len(extracted_queries) <= SELECTED_QUERY_COUNT:
        return extracted_queries
    
    ranking_prompt = QUERY_RANKING_TEMPLATE.format(
        num_queries=SELECTED_QUERY_COUNT,
        queries="\n".join([f"- {q}" for q in extracted_queries]),
        event_text=combined_text
    )
    
    ranking_result = invoke_llm_sync(candidate_models[0], ranking_prompt, budget_monitor, temp=0.2)
    
    if ranking_result and "choices" in ranking_result:
        raw_content = ranking_result["choices"][0]["message"]["content"].strip()
        
        if raw_content.startswith("```"):
            raw_content = re.sub(r'^```(?:json)?\s*', '', raw_content)
            raw_content = re.sub(r'\s*```$', '', raw_content)
            raw_content = raw_content.strip()
        
        try:
            decoded = json.loads(raw_content)
            if "selected_queries" in decoded and isinstance(decoded["selected_queries"], list):
                filtered = [q for q in decoded["selected_queries"] if q in extracted_queries]
                if filtered:
                    print(f"llm_selected_queries={len(filtered)} from {len(extracted_queries)}")
                    return filtered[:SELECTED_QUERY_COUNT]
        except (json.JSONDecodeError, KeyError, TypeError) as parse_err:
            print(f"selection_json_parse_error: {parse_err}")
    
    print(f"using_first_{SELECTED_QUERY_COUNT}_queries")
    return extracted_queries[:SELECTED_QUERY_COUNT]


async def execute_web_search(
    http_client: httpx.AsyncClient,
    search_query: str,
    budget_monitor: BudgetMonitor
) -> List[Dict[str, str]]:
    for attempt_num in range(RETRY_LIMIT):
        try:
            request_body = {
                "query": search_query,
                "num": 30,
                "start": 0,
                "run_id": RUN_ID
            }
            
            resp = await http_client.post(
                f"{DESEARCH_URL}/web/search",
                json=request_body,
                timeout=30.0
            )
            resp.raise_for_status()
            result_data = resp.json()
            
            await budget_monitor.record_async(SEARCH_COST_PER_CALL, f"web_search:'{search_query[:30]}'")
            
            if "data" in result_data and result_data["data"]:
                return result_data["data"]
            return []
            
        except Exception as err:
            print(f"web_search:'{search_query}' attempt_{attempt_num + 1} error: {err}")
            if attempt_num < RETRY_LIMIT - 1:
                await asyncio.sleep(INITIAL_RETRY_WAIT * (2 ** attempt_num))
    
    return []


async def rank_urls_with_llm(
    http_client: httpx.AsyncClient,
    search_results_list: List[Dict[str, str]],
    query_text: str,
    budget_monitor: BudgetMonitor
) -> Tuple[List[str], str]:
    if not search_results_list:
        return [], ""
    
    capped_results = search_results_list
    aggregated_text = "\n".join([
        f"{idx+1}. {entry.get('title', '')[:1000]} | {entry.get('link', '')} | {entry.get('snippet', '')[:2000]}"
        for idx, entry in enumerate(capped_results)
    ])
    
    ranking_prompt = URL_RANKING_TEMPLATE.format(
        num_urls=URL_SELECTION_LIMIT,
        search_results=aggregated_text,
        question=query_text,
        current_date=TODAY_DATE
    )
    
    for model_candidate in LOW_COST_MODELS + HIGH_COST_MODELS:
        llm_result = await invoke_llm_async(http_client, model_candidate, ranking_prompt, budget_monitor, temp=0.2)
        if llm_result and "choices" in llm_result:
            break
        print(f"url_rank | {model_candidate} failed, trying_next")
    
    if llm_result and "choices" in llm_result:
        raw_content = llm_result["choices"][0]["message"]["content"].strip()
        
        if raw_content.startswith("```"):
            raw_content = re.sub(r'^```(?:json)?\s*', '', raw_content)
            raw_content = re.sub(r'\s*```$', '', raw_content)
            raw_content = raw_content.strip()
        
        try:
            decoded = json.loads(raw_content)
            if "selected_urls" in decoded and isinstance(decoded["selected_urls"], list):
                valid_urls = [u for u in decoded["selected_urls"] if isinstance(u, str) and u.startswith("http")]
                print(f"llm_url_selection={len(valid_urls)}")
                return valid_urls[:URL_SELECTION_LIMIT], aggregated_text
        except (json.JSONDecodeError, KeyError, TypeError) as parse_err:
            print(f"url_selection_json_error: {parse_err}")
    
    print("fallback_to_first_N_urls")
    return [entry["link"] for entry in search_results_list[:URL_SELECTION_LIMIT] if "link" in entry], aggregated_text


async def fetch_url_content(
    http_client: httpx.AsyncClient,
    target_url: str,
    budget_monitor: BudgetMonitor
) -> Optional[Dict[str, str]]:
    try:
        request_body = {"url": target_url, "run_id": RUN_ID}
        
        resp = await http_client.post(
            f"{DESEARCH_URL}/web/crawl",
            json=request_body,
            timeout=10.0
        )
        resp.raise_for_status()
        result_data = resp.json()
        
        await budget_monitor.record_async(CRAWL_COST_PER_CALL, f"web_crawl")
        
        page_content = result_data.get("content", "")
        if page_content:
            print(f"  crawled {len(page_content)} chars | {target_url[:60]}")
            return {"url": target_url, "content": page_content[:7000]}
        return None
        
    except httpx.HTTPStatusError as http_err:
        print(f"web_crawl '{target_url[:50]}' http_{http_err.response.status_code}")
        return None
    except Exception as err:
        print(f"web_crawl '{target_url[:50]}' error: {err}")
        return None


async def batch_crawl_urls(
    http_client: httpx.AsyncClient,
    url_list: List[str],
    budget_monitor: BudgetMonitor
) -> List[Dict[str, str]]:
    crawl_tasks = [asyncio.create_task(fetch_url_content(http_client, url, budget_monitor)) for url in url_list]
    crawl_outcomes = await asyncio.gather(*crawl_tasks)
    successful_crawls = [outcome for outcome in crawl_outcomes if outcome is not None]
    print(f"crawl_success={len(successful_crawls)}/{len(url_list)}")
    return successful_crawls


async def gather_search_data(query_list: List[str], query_text: str, budget_monitor: BudgetMonitor) -> Tuple[str, str]:
    async with httpx.AsyncClient() as http_client:
        search_jobs = [asyncio.create_task(execute_web_search(http_client, q, budget_monitor)) for q in query_list]
        all_search_outcomes = await asyncio.gather(*search_jobs)
        
        deduplicated_results = []
        visited_urls = set()
        for outcome_batch in all_search_outcomes:
            for entry in outcome_batch:
                entry_url = entry.get("link", "")
                if entry_url and entry_url not in visited_urls:
                    visited_urls.add(entry_url)
                    deduplicated_results.append(entry)
        
        print(f"unique_urls={len(deduplicated_results)} from {len(query_list)} queries")
        
        if not deduplicated_results:
            return "No search results available.", ""
        
        ranked_urls, aggregated_results = await rank_urls_with_llm(http_client, deduplicated_results, query_text, budget_monitor)
        
        if not ranked_urls:
            return "No URLs selected for crawling.", aggregated_results
        
        crawled_data = await batch_crawl_urls(http_client, ranked_urls, budget_monitor)
        crawled_url_set = {item['url'] for item in crawled_data}
        
        if len(crawled_data) < URL_SELECTION_LIMIT:
            backup_urls = [entry['link'] for entry in deduplicated_results if entry.get('link') and entry['link'] not in crawled_url_set and entry['link'] not in ranked_urls]
            additional_needed = URL_SELECTION_LIMIT - len(crawled_data)
            extra_urls = backup_urls[:additional_needed * 2]
            if extra_urls:
                print(f"attempting {len(extra_urls)} backup_urls")
                extra_crawled = await batch_crawl_urls(http_client, extra_urls, budget_monitor)
                crawled_data.extend(extra_crawled)
    
    if not crawled_data:
        return "No content crawled from URLs.", aggregated_results
    
    formatted_segments = []
    for item in crawled_data:
        formatted_segments.append(f"Source: {item['url']}\n{item['content']}")
    
    combined_context = "\n\n---\n\n".join(formatted_segments)
    print(f"context_built from {len(crawled_data)} pages")
    return combined_context, aggregated_results


def extract_probability(response_text: str) -> Tuple[Optional[float], Optional[str]]:
    cleaned_text = response_text.strip()
    
    if cleaned_text.startswith("```"):
        cleaned_text = re.sub(r'^```(?:json)?\s*', '', cleaned_text)
        cleaned_text = re.sub(r'\s*```$', '', cleaned_text)
        cleaned_text = cleaned_text.strip()
    
    try:
        decoded = json.loads(cleaned_text)
        if isinstance(decoded, dict):
            prob_value = None
            if "final_probability" in decoded:
                prob_value = float(decoded["final_probability"])
            elif "probability" in decoded:
                prob_value = float(decoded["probability"])
            
            if prob_value is not None and 0.0 <= prob_value <= 1.0:
                explanation = decoded.get("reasoning", "")
                if explanation:
                    print(f"  reasoning: {explanation}")
                return prob_value, explanation if explanation else None
    except (json.JSONDecodeError, ValueError, KeyError):
        pass
    
    pattern_match = re.search(r'"(?:final_)?probability"\s*:\s*([\d.]+)', cleaned_text)
    if pattern_match:
        try:
            prob_value = float(pattern_match.group(1))
            if 0.0 <= prob_value <= 1.0:
                return prob_value, None
        except ValueError:
            pass
    
    try:
        prob_value = float(cleaned_text)
        if 0.0 <= prob_value <= 1.0:
            return prob_value, None
    except ValueError:
        pass
    
    return None, None


async def execute_prediction(
    http_client: httpx.AsyncClient,
    prediction_cfg: Dict[str, Any],
    formatted_prompt: str,
    budget_monitor: BudgetMonitor
) -> Tuple[str, Optional[float], Optional[str]]:
    cfg_identifier = prediction_cfg["name"]
    preferred_model = prediction_cfg["model"]
    
    fallback_models = [preferred_model] + [m for m in COMPLETE_MODEL_LIST if m != preferred_model]
    
    for model_name in fallback_models:
        llm_result = await invoke_llm_async(http_client, model_name, formatted_prompt, budget_monitor, temp=0.35)
        
        if llm_result and "choices" in llm_result:
            response_content = llm_result["choices"][0]["message"]["content"].strip()
            probability, explanation = extract_probability(response_content)
            
            if probability is not None:
                fallback_indicator = " (fb)" if model_name != preferred_model else ""
                print(f"{cfg_identifier} | {model_name}{fallback_indicator} | p={probability:.3f}")
                return cfg_identifier, probability, explanation
            else:
                print(f"{cfg_identifier} | {model_name} | parse_fail: '{response_content[:80]}'")
        else:
            print(f"{cfg_identifier} | {model_name} | unavailable")
    
    return cfg_identifier, None, None


async def collect_predictions(event_dict: Dict[str, Any], context_text: str, results_summary: str, budget_monitor: BudgetMonitor) -> Tuple[List[float], Optional[str]]:
    combined_event = f"{event_dict['title']}\n\n{event_dict['description']}"
    
    probability_estimates = []
    first_explanation = None
    
    async with httpx.AsyncClient() as http_client:
        print("phase_1: high_cost_models")
        high_cost_jobs = []
        for cfg in HIGH_COST_CONFIGS:
            filled_prompt = cfg["prompt"].format(
                current_date=TODAY_DATE,
                event_text=combined_event,
                cutoff=event_dict['cutoff'],
                context=context_text,
                search_results_summary=results_summary
            )
            job = asyncio.create_task(execute_prediction(http_client, cfg, filled_prompt, budget_monitor))
            high_cost_jobs.append(job)
        
        high_cost_outcomes = await asyncio.gather(*high_cost_jobs)
        
        for identifier, prob, explanation in high_cost_outcomes:
            if prob is not None:
                probability_estimates.append(prob)
                if first_explanation is None and explanation:
                    first_explanation = explanation
        
        print(f"high_cost_predictions={len(probability_estimates)}")
        
        if len(probability_estimates) >= 2:
            print(f"sufficient_predictions from high_cost_models")
            return probability_estimates, first_explanation
        
        print("phase_2: low_cost_models")
        low_cost_jobs = []
        for cfg in LOW_COST_CONFIGS:
            filled_prompt = cfg["prompt"].format(
                current_date=TODAY_DATE,
                event_text=combined_event,
                cutoff=event_dict['cutoff'],
                context=context_text,
                search_results_summary=results_summary
            )
            job = asyncio.create_task(execute_prediction(http_client, cfg, filled_prompt, budget_monitor))
            low_cost_jobs.append(job)
        
        low_cost_outcomes = await asyncio.gather(*low_cost_jobs)
        
        for identifier, prob, explanation in low_cost_outcomes:
            if prob is not None:
                probability_estimates.append(prob)
                if first_explanation is None and explanation:
                    first_explanation = explanation
    
    print(f"total_predictions={len(probability_estimates)}")
    return probability_estimates, first_explanation


async def process_event(event_dict: Dict[str, Any], budget_monitor: BudgetMonitor) -> Tuple[float, Optional[str]]:
    global INSTANCE_COUNT_CACHE
    INSTANCE_COUNT_CACHE = {}
    
    print(f"max_budget=${MAX_BUDGET:.4f}")
    
    query_list = build_search_queries(event_dict, budget_monitor)
    print(f"post_query_gen: spent=${budget_monitor.accumulated:.4f}")
    
    combined_question = f"{event_dict['title']}\n\n{event_dict['description']}"
    context_text, results_summary = await gather_search_data(query_list, combined_question, budget_monitor)
    print(f"post_search: spent=${budget_monitor.accumulated:.4f}")
    
    probability_list, explanation = await collect_predictions(event_dict, context_text, results_summary, budget_monitor)
    
    if probability_list:
        mean_probability = sum(probability_list) / len(probability_list)
        print(f"final_p={mean_probability:.3f} (avg of {len(probability_list)} estimates)")
    else:
        mean_probability = 0.35
        print("no_predictions, fallback=0.35")
        explanation = "All models failed, returning neutral fallback"
    
    return max(0.05, min(0.9, mean_probability)), explanation


def agent_main(event_data: Dict[str, Any]) -> Dict[str, Any]:
    exec_start = time.time()
    budget_monitor = BudgetMonitor(MAX_BUDGET)
    
    print(f"\n>>> event_id={event_data['event_id']}")
    print(f">>> title={event_data['title']}")
    print(f">>> data={event_data}")
    
    final_prob, explanation = asyncio.run(process_event(event_data, budget_monitor))
    
    exec_duration = time.time() - exec_start
    print(f"total_spent=${budget_monitor.accumulated:.6f}")
    print(f"exec_time={exec_duration:.1f}s")
    print(">>> complete\n")
    
    output = {
        "event_id": event_data["event_id"],
        "prediction": final_prob
    }
    
    if explanation:
        output["reasoning"] = explanation
    
    return output
    
    
if __name__ == "__main__":
    event_data = {
        "event_id": "0ea08ade-2aed-47bb-9bc5-d30a298ae611",
        "market_type": "LLM",
        "event_type": "LLM",
        "title": (
            "Will the Knesset Internal Security Committee approve and forward the bill granting "
            "the communications minister authority to shut down foreign media outlets to the "
            "Knesset plenum for a second reading by 23:59 UTC on November 25, 2025?"
        ),
        "description": (
            "On November 10, 2025, the Israeli Knesset passed the first reading of a bill that would "
            "grant the communications minister the authority to permanently shut down foreign media "
            "outlets deemed harmful to national security, without requiring court approval. The bill "
            "is currently under review by the Knesset Internal Security Committee. This question "
            "resolves as 'Yes' if, according to official Knesset records or press releases, the Internal "
            "Security Committee approves and forwards the bill to the Knesset plenum for a second reading "
            "by 23:59 UTC on November 25, 2025. If the committee does not approve and forward the bill by "
            "the deadline, or if the Knesset is dissolved before such action, the question resolves as 'No.' "
            "Extraordinary events (such as session extensions or unexpected scheduling changes) do not alter "
            "the resolution criteria.\n\nInformation validity period: 2025-11-18 00:00:00 UTC to "
            "2025-11-25 23:59:59 UTC."
        ),
        "cutoff": "2025-11-26T03:00:00Z",
        "metadata": {
            "topics": ["Israel", "Gaza", "Trump", "Geopolitics", "Middle East", "Politics"],
            "trigger_name": "Will Israel allow independent journalists into Gaza by December 31, 2025?",
            "polymarket_market_id": None
        }
    }
    agent_main(event_data)