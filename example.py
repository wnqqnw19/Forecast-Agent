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
print(f"Running in sandbox mode: {SANDBOX_PROXY_URL}")

NUM_QUERIES_TO_GENERATE = 6
NUM_QUERIES_TO_SELECT = 3
CURRENT_DATE = datetime.utcnow().strftime("%Y-%m-%d")
MIN_INSTANCES = 3

BAGGING_MODELS = [
    "Qwen/Qwen3-235B-A22B-Instruct-2507",
    "openai/gpt-oss-120b",
    "Qwen/Qwen3-235B-A22B-Instruct-2507"
]

FALLBACK_MODELS = [
    "deepseek-ai/DeepSeek-V3.2-Exp",
    "zai-org/GLM_4_5_AIR",
    "openai/gpt-oss-20b",
]

MODEL_INSTANCE_CACHE: Dict[str, int] = {}

DESEARCH_MODEL = "NOVA"
COST_BUDGET = 0.02
MAX_RETRIES = 3
BASE_RETRY_DELAY = 1

MODEL_PRICING = {
    "Qwen/Qwen3-VL-235B-A22B-Thinking": {"input": 0.3, "output": 1.2},
    "Qwen/Qwen3-235B-A22B-Instruct-2507": {"input": 0.08, "output": 0.55},
    "zai-org/GLM-4.6": {"input": 0.4, "output": 1.75},
    "zai-org/GLM-4.5": {"input": 0.35, "output": 1.55},
    "zai-org/GLM_4_5_AIR": {"input": 0, "output": 0},
    "openai/gpt-oss-20b": {"input": 0, "output": 0},
    "deepseek-ai/DeepSeek-V3.2-Exp": {"input": 0.25, "output": 0.35},
    "openai/gpt-oss-120b": {"input": 0.04, "output": 0.4},
}

WEB_SEARCH_COST = 0.0025
WEB_CRAWL_COST = 0.0005
NUM_URLS_TO_SELECT = 7

QUERY_GENERATION_PROMPT = """
<ROLE>
You are an expert research assistant to a professional forecaster on Polymarket questions.
The forecaster has provided a question and its resolution criteria.
</ROLE>

<TASK>
You are tasked with generating a set of news search queries to gather information about this forecasting event.
Your queries should be diverse and specific about the event resolution criteria.
You should include specific date ranges in your queries.
Sometimes event could have happend already, so you should ask if it has happened already in the first query. 

Generate {num_queries} diverse news search queries to gather information about this forecasting event.
</TASK>

<REQUIRED_OUTPUT_FORMAT>
Respond with a single valid JSON object strictly following this format. Do not include any other text before or after the JSON object:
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

QUERY_SELECTION_PROMPT = """<TASK>
Select the {num_queries} best search queries from the list below for gathering information about this forecasting event.
Choose queries that are diverse, specific, and most likely to find relevant news and official sources.
Avoid redundant or overly generic queries.
</TASK>

<GENERATED_QUERIES>
{queries}
</GENERATED_QUERIES>

<EVENT>
{event_text}
</EVENT>

<REQUIRED_OUTPUT_FORMAT>
Respond with a valid JSON object:
```json
{{
  "selected_queries": ["query1", "query2", "query3", "query4"]
}}
```
</REQUIRED_OUTPUT_FORMAT>
"""

PREDICTION_PROMPT_1 = """<TASK_DESCRIPTION>
You are the best forecasting agent in the world.
You are given a news report, a polymarket question, and the current date.
Your task is to give the best probability estimate for the question to resolve YES.

Approach this task with the utmost professionalism and attention to detail.
You will be scored on the quality of your analysis and the accuracy of your forecast.

Special note:    
We can only count evidence from reputable sources as stated in the question. Specilations may lead to false positives, which we should avoid.
Evidence should occur in the information validity period specified in the question.
If it falls within the period - it should be counted as evidence.
If it has occured before the information validity period - it should be discarded as evidence.

Read the question and its resolution criteria VERY CAREFULLY - notice subtle detailes of how it is formulated - if it askes specifically about some events being reported, it is important to predict reports, not the events themselves. Some events may not be reported.

Note about misleading dates: Sometimes, the dates of some events such as report publication, or public appearance, or anything else referenced in the question may divert from the actual dates of those events.
If it is obvious, than assume that the question is referencing that specific event, it is slight inaccuracy in the question and not a big deal.
For example, the question may ask about specific report from bureao of statistics published on 11 August, but the actual report was published on 10 August.
In this case, it is evident that the question was referencing the report published on 10 August, and not 11 August.
Another example - if it asks about treasure rate on October 14th, but there are no published rates on exactly this date, take the closest date that has rates.

If you did not find very strong evidence for the market to resolve YES make the predicted proability closer to 0.
</TASK_DESCRIPTION>

<REASONING_INSTRUCTIONS>
You must conduct a thorough analysis and provide a probability forecast in JSON format. Be very critical and skeptical abouts news search results, because they may be biased.

Your analysis must cover:
a) Question: Restate the question in your own words emphasizing the resolution criteria.
b) Key Information: Extract and number the most relevant quotes from the internet search
c) Time Horizon: Calculate time remaining until resolution and how it affects certainty
d) Influencing Factors: Identify key factors that could lead to either outcome
e) Conflicting Evidence: Analyze contradictions in the information
f) Probability Assessment: Your final probability estimate (0-100)
g) Think from first principles: What is the probability of the question being true?
h) Think about the base rate of the question

If you are provided with a similar polymarket question recent price movements you can use it to connect the dots of news search results, and the actual probabilities.
For example, if the news search results confirming almost 100% Yes resolution, while polymarket odds are moderate - it means that the news search results may be misleading, but still it is a good indicator that the question is likely to resolve YES.
That is why, you should be very critical about news search results, and not trust them blindly and use Polymarket odds from similar questions as a ground truth reference.
</REASONING_INSTRUCTIONS>

<REQUIRED_OUTPUT_FORMAT>
Respond with correct JSON:
```json
{{
  "reasoning": "string", // use this field to think through the question step by step, be very short and specific, use citations to justify your reasoning,
  "confidence_in_analysis": float // self-assessed certainty in its own analysis (between 0 and 1),
  "final_probability": float, // final probability of event resolving as YES (between 0 and 1)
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

URL_SELECTION_PROMPT = """<TASK>
Select the {num_urls} most relevant URLs for predicting this question.
Consider: date freshness, source credibility, relevance to resolution criteria.
Prefer official sources, major news outlets, and recently published content.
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
Respond with a valid JSON object containing exactly {num_urls} URLs:
```json
{{
  "selected_urls": ["url1", "url2", "url3", "url4", "url5", "url6", "url7", "url8", "url9", "url10"]
}}
```
</REQUIRED_OUTPUT_FORMAT>
"""

PREDICTION_PROMPT_2 = """<TASK_DESCRIPTION>
You are an expert forecaster. Given a news report, a polymarket question, and today's date, estimate the chance for the question to resolve as YES.

Special note:    
Evidence should occur in the information validity period specified in the question.
If it falls within the period - it should be counted as evidence.

We can use the yes probability history from polymarket to get a sense of the probability of the question being true.

Note about misleading dates: Sometimes, the dates of some events such as report publication, or public appearance, or anything else referenced in the question may divert from the actual dates of those events.
If it is obvious, than assume that the question is referencing that specific event, it is slight inaccuracy in the question and not a big deal.
For example, the question may ask about specific report from bureao of statistics published on 11 August, but the actual report was published on 10 August.
In this case, it is evident that the question was referencing the report published on 10 August, and not 11 August.
Another example - if it asks about treasure rate on October 14th, but there are no published rates on exactly this date, take the closest date that has rates.
</TASK_DESCRIPTION>

<REASONING_INSTRUCTIONS>
1. Signal Extraction: List every piece of evidence favoring YES.
2. Base Rate: State the historical probability of similar events.
3. Analyze news sources, determine the most informative data points, potential biases, and conflicting evidence.
4. Separation Analysis: Explain how well positives and negatives separate (AUC focus).
5. Recall Check: Identify what kinds of YES cases you might miss and why you choose your threshold.
6. Calibration: Describe any adjustments to align your probability with reality.
7. Final Trade-Off: Summarize why you accept this precision/recall balance.

Your goal is to optimize for high recall metrics, favoring false positives over false negatives.

Your output should be a JSON object with the following fields:
- "reasoning": string, a short explanation of your reasoning
- "final_probability": float, a probability between 0 and 1
- "confidence_in_analysis": float, a confidence score between 0 and 1
</REASONING_INSTRUCTIONS>

<REQUIRED_OUTPUT_FORMAT>
Respond with correct JSON:
```json
{{
  "reasoning": "string", // use this field to think through the question step by step, be very short and specific, use citations to justify your reasoning,
  "confidence_in_analysis": float // self-assessed certainty in its own analysis (between 0 and 1),
  "final_probability": float, // final probability of event resolving as YES (between 0 and 1)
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

PREDICTION_CONFIGS = [
    {"name": "qwen_analytical", "model": BAGGING_MODELS[0], "prompt": PREDICTION_PROMPT_1},
    {"name": "qwen_recall", "model": BAGGING_MODELS[0], "prompt": PREDICTION_PROMPT_2},
    {"name": "deepseek_analytical", "model": BAGGING_MODELS[1], "prompt": PREDICTION_PROMPT_1},
]


class CostTracker:
    def __init__(self, budget: float):
        self.budget = budget
        self.total_cost = 0.0
        self._lock = asyncio.Lock()
        
    def add_cost_sync(self, cost: float, description: str = "") -> bool:
        self.total_cost += cost
        print(f"Cost: ${cost:.6f} ({description}). Total: ${self.total_cost:.6f}")
        return self.total_cost < self.budget
    
    async def add_cost(self, cost: float, description: str = "") -> bool:
        async with self._lock:
            self.total_cost += cost
            print(f"Cost: ${cost:.6f} ({description}). Total: ${self.total_cost:.6f}")
            return self.total_cost < self.budget
        
    def can_afford(self, estimated_cost: float) -> bool:
        return (self.total_cost + estimated_cost) <= self.budget


async def fetch_model_status(client: httpx.AsyncClient) -> Dict[str, int]:
    try:
        response = await client.get(f"{CHUTES_URL}/status", timeout=5.0)
        response.raise_for_status()
        data = response.json()
        return {item["name"]: item["active_instance_count"] for item in data}
    except Exception as e:
        print(f"[STATUS] Failed to fetch model status: {e}")
        return {}


async def get_model_instances(client: httpx.AsyncClient, model: str) -> int:
    global MODEL_INSTANCE_CACHE
    if not MODEL_INSTANCE_CACHE:
        MODEL_INSTANCE_CACHE = await fetch_model_status(client)
    return MODEL_INSTANCE_CACHE.get(model, 0)


def calculate_chutes_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    pricing = MODEL_PRICING.get(model, {"input": 0.1, "output": 0.4})
    return (pricing["input"] * prompt_tokens + pricing["output"] * completion_tokens) / 1_000_000


async def call_chutes_async(
    client: httpx.AsyncClient,
    model: str,
    prompt: str,
    cost_tracker: CostTracker,
    temperature: float = 0.7
) -> Optional[Dict[str, Any]]:
    if not cost_tracker.can_afford(0.0001):
        print("Budget exceeded, skipping Chutes call")
        return None
    
    for attempt in range(MAX_RETRIES):
        try:
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "run_id": RUN_ID
            }
            
            response = await client.post(
                f"{CHUTES_URL}/chat/completions",
                json=payload,
                timeout=30.0
            )
            response.raise_for_status()
            result = response.json()
            
            if result and "usage" in result:
                usage = result["usage"]
                cost = calculate_chutes_cost(model, usage["prompt_tokens"], usage["completion_tokens"])
                await cost_tracker.add_cost(cost, f"Chutes {model}")
            
            return result
            
        except httpx.HTTPStatusError as e:
            status_code = e.response.status_code
            print(f"[{model}] Attempt {attempt + 1} failed: HTTP {status_code}")
            
            if status_code == 503:
                instances = await get_model_instances(client, model)
                if instances == 0:
                    print(f"[{model}] No instances available (cold model), skipping retries")
                    return None
                if attempt < MAX_RETRIES - 1:
                    delay = 1.5 * (attempt + 1)
                    print(f"[{model}] {instances} instances, likely overloaded. Retry in {delay}s...")
                    await asyncio.sleep(delay)
                    continue
            elif status_code == 429:
                if attempt < MAX_RETRIES - 1:
                    delay = 2.0 * (attempt + 1)
                    print(f"[{model}] Rate limited. Retry in {delay}s...")
                    await asyncio.sleep(delay)
                    continue
            return None
            
        except httpx.TimeoutException:
            print(f"[{model}] Attempt {attempt + 1} timed out")
            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(1.0)
                continue
            return None
            
        except Exception as e:
            print(f"[{model}] Attempt {attempt + 1} failed: {e}")
            return None
    
    return None


def call_chutes_sync(model: str, prompt: str, cost_tracker: CostTracker, temperature: float = 0.7) -> Optional[Dict[str, Any]]:
    if not cost_tracker.can_afford(0.0001):
        print("Budget exceeded, skipping Chutes call")
        return None
    
    for attempt in range(MAX_RETRIES):
        try:
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "run_id": RUN_ID
            }
            
            response = httpx.post(
                f"{CHUTES_URL}/chat/completions",
                json=payload,
                timeout=60.0
            )
            response.raise_for_status()
            result = response.json()
            
            if result and "usage" in result:
                usage = result["usage"]
                cost = calculate_chutes_cost(model, usage["prompt_tokens"], usage["completion_tokens"])
                cost_tracker.add_cost_sync(cost, f"Chutes {model}")
            
            return result
            
        except httpx.HTTPStatusError as e:
            status_code = e.response.status_code
            print(f"[{model}] Attempt {attempt + 1} failed: HTTP {status_code}")
            
            if status_code in (503, 429) and attempt < MAX_RETRIES - 1:
                delay = 1.5 * (attempt + 1)
                time.sleep(delay)
                continue
            return None
            
        except Exception as e:
            print(f"[{model}] Attempt {attempt + 1} failed: {e}")
            return None
    
    return None


def generate_search_queries(event_data: Dict[str, Any], cost_tracker: CostTracker) -> List[str]:
    event_text = f"{event_data['title']}\n\n{event_data['description']}"
    
    prompt = QUERY_GENERATION_PROMPT.format(
        num_queries=NUM_QUERIES_TO_GENERATE,
        current_date=CURRENT_DATE,
        event_text=event_text,
        cutoff=event_data['cutoff']
    )

    models_to_try = [BAGGING_MODELS[0]] + FALLBACK_MODELS
    result = None
    for model in models_to_try:
        result = call_chutes_sync(model, prompt, cost_tracker, temperature=0.3)
        if result and "choices" in result:
            break
        print(f"[QueryGen] {model} failed, trying next...")
    
    generated_queries = []
    
    if result and "choices" in result:
        content = result["choices"][0]["message"]["content"].strip()
        
        if content.startswith("```"):
            content = re.sub(r'^```(?:json)?\s*', '', content)
            content = re.sub(r'\s*```$', '', content)
            content = content.strip()
        
        try:
            parsed = json.loads(content)
            if "search_queries" in parsed and isinstance(parsed["search_queries"], list):
                generated_queries = [item["query"] for item in parsed["search_queries"] if isinstance(item, dict) and "query" in item]
                print(f"Generated {len(generated_queries)} queries via LLM")
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            print(f"JSON parsing failed: {e}")
    
    if not generated_queries:
        print("Falling back to templated queries")
        title = event_data['title']
        return [
            f"{title} news",
            f"{title} latest updates",
            f"{title} official announcement",
            f"{title} analysis"
        ][:NUM_QUERIES_TO_SELECT]
    
    if len(generated_queries) <= NUM_QUERIES_TO_SELECT:
        return generated_queries
    
    selection_prompt = QUERY_SELECTION_PROMPT.format(
        num_queries=NUM_QUERIES_TO_SELECT,
        queries="\n".join([f"- {q}" for q in generated_queries]),
        event_text=event_text
    )
    
    selection_result = call_chutes_sync(model, selection_prompt, cost_tracker, temperature=0.2)
    
    if selection_result and "choices" in selection_result:
        content = selection_result["choices"][0]["message"]["content"].strip()
        
        if content.startswith("```"):
            content = re.sub(r'^```(?:json)?\s*', '', content)
            content = re.sub(r'\s*```$', '', content)
            content = content.strip()
        
        try:
            parsed = json.loads(content)
            if "selected_queries" in parsed and isinstance(parsed["selected_queries"], list):
                selected = [q for q in parsed["selected_queries"] if q in generated_queries]
                if selected:
                    print(f"LLM selected {len(selected)} queries from {len(generated_queries)}")
                    return selected[:NUM_QUERIES_TO_SELECT]
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            print(f"Query selection JSON parsing failed: {e}")
    
    print(f"Using first {NUM_QUERIES_TO_SELECT} generated queries")
    return generated_queries[:NUM_QUERIES_TO_SELECT]


async def fetch_web_search(
    client: httpx.AsyncClient,
    query: str,
    cost_tracker: CostTracker
) -> List[Dict[str, str]]:
    for attempt in range(MAX_RETRIES):
        try:
            payload = {
                "query": query,
                "num": 30,
                "start": 0,
                "run_id": RUN_ID
            }
            
            response = await client.post(
                f"{DESEARCH_URL}/web/search",
                json=payload,
                timeout=30.0
            )
            response.raise_for_status()
            result = response.json()
            
            await cost_tracker.add_cost(WEB_SEARCH_COST, f"web/search '{query[:30]}'")
            
            if "data" in result and result["data"]:
                return result["data"]
            return []
            
        except Exception as e:
            print(f"web/search '{query}' attempt {attempt + 1} failed: {e}")
            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(BASE_RETRY_DELAY * (2 ** attempt))
    
    return []


async def select_urls_with_llm(
    client: httpx.AsyncClient,
    search_results: List[Dict[str, str]],
    question: str,
    cost_tracker: CostTracker
) -> Tuple[List[str], str]:
    if not search_results:
        return [], ""
    
    limited_results = search_results
    results_text = "\n".join([
        f"{i+1}. {r.get('title', '')[:1000]} | {r.get('link', '')} | {r.get('snippet', '')[:2000]}"
        for i, r in enumerate(limited_results)
    ])
    
    prompt = URL_SELECTION_PROMPT.format(
        num_urls=NUM_URLS_TO_SELECT,
        search_results=results_text,
        question=question,
        current_date=CURRENT_DATE
    )
    
    result = await call_chutes_async(client, BAGGING_MODELS[0], prompt, cost_tracker, temperature=0.2)
    
    if result and "choices" in result:
        content = result["choices"][0]["message"]["content"].strip()
        
        if content.startswith("```"):
            content = re.sub(r'^```(?:json)?\s*', '', content)
            content = re.sub(r'\s*```$', '', content)
            content = content.strip()
        
        try:
            parsed = json.loads(content)
            if "selected_urls" in parsed and isinstance(parsed["selected_urls"], list):
                urls = [u for u in parsed["selected_urls"] if isinstance(u, str) and u.startswith("http")]
                print(f"LLM selected {len(urls)} URLs")
                return urls[:NUM_URLS_TO_SELECT], results_text
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            print(f"URL selection JSON parsing failed: {e}")
    
    print("Falling back to first N URLs from search results")
    return [r["link"] for r in search_results[:NUM_URLS_TO_SELECT] if "link" in r], results_text


async def crawl_single_url(
    client: httpx.AsyncClient,
    url: str,
    cost_tracker: CostTracker
) -> Optional[Dict[str, str]]:
    try:
        payload = {"url": url, "run_id": RUN_ID}
        
        response = await client.post(
            f"{DESEARCH_URL}/web/crawl",
            json=payload,
            timeout=10.0
        )
        response.raise_for_status()
        result = response.json()
        
        await cost_tracker.add_cost(WEB_CRAWL_COST, f"web/crawl")
        
        content = result.get("content", "")
        if content:
            print(f"  Crawled {len(content)} chars from {url[:60]}")
            return {"url": url, "content": content[:7000]}
        return None
        
    except httpx.HTTPStatusError as e:
        print(f"web/crawl '{url[:50]}' failed: HTTP {e.response.status_code}")
        return None
    except Exception as e:
        print(f"web/crawl '{url[:50]}' failed: {e}")
        return None


async def crawl_urls(
    client: httpx.AsyncClient,
    urls: List[str],
    cost_tracker: CostTracker
) -> List[Dict[str, str]]:
    tasks = [asyncio.create_task(crawl_single_url(client, url, cost_tracker)) for url in urls]
    results = await asyncio.gather(*tasks)
    crawled = [r for r in results if r is not None]
    print(f"Crawled {len(crawled)}/{len(urls)} URLs")
    return crawled


async def fetch_search_results_async(queries: List[str], question: str, cost_tracker: CostTracker) -> Tuple[str, str]:
    async with httpx.AsyncClient() as client:
        search_tasks = [asyncio.create_task(fetch_web_search(client, q, cost_tracker)) for q in queries]
        search_results_lists = await asyncio.gather(*search_tasks)
        
        all_search_results = []
        seen_urls = set()
        for results in search_results_lists:
            for r in results:
                url = r.get("link", "")
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    all_search_results.append(r)
        
        print(f"Found {len(all_search_results)} unique URLs from {len(queries)} queries")
        
        if not all_search_results:
            return "No search results available.", ""
        
        selected_urls, results_text = await select_urls_with_llm(client, all_search_results, question, cost_tracker)
        
        if not selected_urls:
            return "No URLs selected for crawling.", results_text
        
        crawled_content = await crawl_urls(client, selected_urls, cost_tracker)
        crawled_urls = {item['url'] for item in crawled_content}
        
        if len(crawled_content) < NUM_URLS_TO_SELECT:
            remaining_urls = [r['link'] for r in all_search_results if r.get('link') and r['link'] not in crawled_urls and r['link'] not in selected_urls]
            needed = NUM_URLS_TO_SELECT - len(crawled_content)
            extra_urls = remaining_urls[:needed * 2]
            if extra_urls:
                print(f"Trying {len(extra_urls)} additional URLs to compensate for failures...")
                extra_crawled = await crawl_urls(client, extra_urls, cost_tracker)
                crawled_content.extend(extra_crawled)
    
    if not crawled_content:
        return "No content crawled from URLs.", results_text
    
    context_parts = []
    for item in crawled_content:
        context_parts.append(f"Source: {item['url']}\n{item['content']}")
    
    context = "\n\n---\n\n".join(context_parts)
    print(f"Built context from {len(crawled_content)} crawled pages")
    return context, results_text


def parse_prediction(text: str) -> Tuple[Optional[float], Optional[str]]:
    text = text.strip()
    
    if text.startswith("```"):
        text = re.sub(r'^```(?:json)?\s*', '', text)
        text = re.sub(r'\s*```$', '', text)
        text = text.strip()
    
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            value = None
            if "final_probability" in parsed:
                value = float(parsed["final_probability"])
            elif "probability" in parsed:
                value = float(parsed["probability"])
            
            if value is not None and 0.0 <= value <= 1.0:
                reasoning = parsed.get("reasoning", "")
                if reasoning:
                    print(f"  Reasoning: {reasoning}")
                return value, reasoning if reasoning else None
    except (json.JSONDecodeError, ValueError, KeyError):
        pass
    
    match = re.search(r'"(?:final_)?probability"\s*:\s*([\d.]+)', text)
    if match:
        try:
            value = float(match.group(1))
            if 0.0 <= value <= 1.0:
                return value, None
        except ValueError:
            pass
    
    try:
        value = float(text)
        if 0.0 <= value <= 1.0:
            return value, None
    except ValueError:
        pass
    
    return None, None


async def run_single_prediction(
    client: httpx.AsyncClient,
    config: Dict[str, Any],
    prompt: str,
    cost_tracker: CostTracker
) -> Tuple[str, Optional[float], Optional[str]]:
    config_name = config["name"]
    primary_model = config["model"]
    
    result = await call_chutes_async(client, primary_model, prompt, cost_tracker, temperature=0.35)
    
    if result and "choices" in result:
        content = result["choices"][0]["message"]["content"].strip()
        prediction, reasoning = parse_prediction(content)
        
        if prediction is not None:
            print(f"[{config_name}] {primary_model}: prediction={prediction:.3f}")
            return config_name, prediction, reasoning
        else:
            print(f"[{config_name}] {primary_model}: failed to parse '{content[:80]}'")
    else:
        print(f"[{config_name}] {primary_model}: unavailable, trying fallbacks...")
    
    for fallback_model in FALLBACK_MODELS:
        result = await call_chutes_async(client, fallback_model, prompt, cost_tracker, temperature=0.35)
        
        if result and "choices" in result:
            content = result["choices"][0]["message"]["content"].strip()
            prediction, reasoning = parse_prediction(content)
            
            if prediction is not None:
                print(f"[{config_name}] {fallback_model} (fallback): prediction={prediction:.3f}")
                return config_name, prediction, reasoning
            else:
                print(f"[{config_name}] {fallback_model}: failed to parse")
        else:
            print(f"[{config_name}] {fallback_model}: unavailable")
    
    return config_name, None, None


async def get_model_predictions_async(event_data: Dict[str, Any], search_context: str, search_results_summary: str, cost_tracker: CostTracker) -> Tuple[List[float], Optional[str]]:
    event_text = f"{event_data['title']}\n\n{event_data['description']}"
    truncated_context = search_context
    truncated_summary = search_results_summary
    
    async with httpx.AsyncClient() as client:
        tasks = []
        for config in PREDICTION_CONFIGS:
            prompt = config["prompt"].format(
                current_date=CURRENT_DATE,
                event_text=event_text,
                cutoff=event_data['cutoff'],
                context=truncated_context,
                search_results_summary=truncated_summary
            )
            task = asyncio.create_task(run_single_prediction(client, config, prompt, cost_tracker))
            tasks.append(task)
        
        results = await asyncio.gather(*tasks)
    
    predictions = []
    first_reasoning = None
    
    for name, pred, reasoning in results:
        if pred is not None:
            predictions.append(pred)
            if first_reasoning is None and reasoning:
                first_reasoning = reasoning
    
    print(f"Got {len(predictions)} predictions from {len(PREDICTION_CONFIGS)} configs")
    return predictions, first_reasoning

def clip_probability(prediction: float) -> float:
    # Align closer to subnet clipping behavior
    return max(0.01, min(0.99, prediction))

def estimate_context_strength(context: str) -> float:
    """Rough estimate of how strong the research context is, in [0,1]."""
    if not context:
        return 0.0
    length = len(context)
    # More text -> more evidence, but cap
    strength = min(1.0, length / 3000.0)
    return strength

def calibrate_prediction(prediction: float, context_strength: float) -> float:
    """
    Shrink LLM predictions toward 0.5 when context is weak.
    This is key for Brier score.
    """
    prediction = clip_probability(prediction)

    # Weight in [0.3, 1.0] depending on context strength
    w = 0.3 + 0.7 * max(0.0, min(1.0, context_strength))
    base_rate = 0.5  # could later be per-category
    p = base_rate + (prediction - base_rate) * w

    # Avoid extreme bets when context is weak
    if context_strength < 0.4:
        p = max(0.15, min(0.85, p))

    # Final clamp to subnet-like range
    return clip_probability(p)

async def run_agent_async(event_data: Dict[str, Any], cost_tracker: CostTracker) -> Tuple[float, Optional[str]]:
    global MODEL_INSTANCE_CACHE
    MODEL_INSTANCE_CACHE = {}
    
    queries = generate_search_queries(event_data, cost_tracker)
    
    question = f"{event_data['title']}\n\n{event_data['description']}"
    search_context, search_results_summary = await fetch_search_results_async(queries, question, cost_tracker)
    context_strength = estimate_context_strength(search_context)
    
    predictions, reasoning = await get_model_predictions_async(event_data, search_context, search_results_summary, cost_tracker)
    
    if predictions:
        final_prediction = sum(predictions) / len(predictions)
        print(f"Final prediction: {final_prediction:.3f} (avg of {len(predictions)} predictions)")
    else:
        final_prediction = 0.35
        print("No predictions obtained, using fallback: 0.35")

    final_prediction = calibrate_prediction(final_prediction, context_strength)

    return max(0.1, min(0.9, final_prediction)), reasoning


def agent_main(event_data: Dict[str, Any]) -> Dict[str, Any]:
    start_time = time.time()
    cost_tracker = CostTracker(COST_BUDGET)
    
    print(f"\n=== Processing Event: {event_data['event_id']} ===")
    print(f"Title: {event_data['title']}")
    print(f"event_data: {event_data}")
    
    final_prediction, reasoning = asyncio.run(run_agent_async(event_data, cost_tracker))
    
    elapsed_time = time.time() - start_time
    print(f"Total cost: ${cost_tracker.total_cost:.6f}")
    print(f"Total time: {elapsed_time:.1f}s")
    print("=== Processing Complete ===\n")
    
    result = {
        "event_id": event_data["event_id"],
        "prediction": final_prediction
    }
    
    if reasoning:
        result["reasoning"] = reasoning
    
    return result
