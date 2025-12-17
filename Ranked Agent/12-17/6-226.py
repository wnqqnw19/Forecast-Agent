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

CHUTES_ENDPOINT = f"{GATEWAY_BASE}/api/gateway/chutes"
DESEARCH_ENDPOINT = f"{GATEWAY_BASE}/api/gateway/desearch"
print(f">> Sandbox endpoint: {GATEWAY_BASE}")

NUM_QUERIES_GEN = 6
NUM_QUERIES_FINAL = 3
CURRENT_UTC_DATE = datetime.utcnow().strftime("%Y-%m-%d")
MIN_MODEL_INSTANCES = 3

MAIN_MODELS = [
    "Qwen/Qwen3-235B-A22B-Instruct-2507",
    "openai/gpt-oss-120b",
    "Qwen/Qwen3-235B-A22B-Instruct-2507"
]

FALLBACK_MODELS = [
    "deepseek-ai/DeepSeek-V3.2-Exp",
    "zai-org/GLM_4_5_AIR",
    "openai/gpt-oss-20b",
]

MODEL_AVAILABILITY_CACHE: Dict[str, int] = {}

SEARCH_MODEL = "NOVA"
BUDGET_LIMIT = 0.02
MAX_RETRIES = 3
BACKOFF_START = 1

PRICING_MAP = {
    "Qwen/Qwen3-VL-235B-A22B-Thinking": {"input": 0.3, "output": 1.2},
    "Qwen/Qwen3-235B-A22B-Instruct-2507": {"input": 0.08, "output": 0.55},
    "zai-org/GLM-4.6": {"input": 0.4, "output": 1.75},
    "zai-org/GLM-4.5": {"input": 0.35, "output": 1.55},
    "zai-org/GLM_4_5_AIR": {"input": 0, "output": 0},
    "openai/gpt-oss-20b": {"input": 0, "output": 0},
    "deepseek-ai/DeepSeek-V3.2-Exp": {"input": 0.25, "output": 0.35},
    "openai/gpt-oss-120b": {"input": 0.04, "output": 0.4},
}

SEARCH_COST = 0.0025
CRAWL_COST = 0.0005
MAX_URLS = 7

QUERY_GEN_PROMPT = """
<ROLE>
You assist professional forecasters by identifying critical search queries for Polymarket predictions.
Your goal is to help locate relevant news and data about the forecast target.
</ROLE>

<TASK>
Generate {num_queries} distinct search queries targeting information about this forecast.
Each query should be precise and address resolution conditions.
Include temporal constraints where useful.
Account for events that may have already happened - search for confirmation.

Produce {num_queries} search queries for this forecasting scenario.
</TASK>

<REQUIRED_OUTPUT_FORMAT>
Respond with a JSON object only, nothing else:
```json
{{
  "search_queries": [
    {{"query": "query text one"}},
    {{"query": "query text two"}},
    {{"query": "query text three"}},
    {{"query": "query text four"}}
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

QUERY_SELECT_PROMPT = """<TASK>
Choose {num_queries} best queries from below for obtaining forecast-relevant information.
Select queries that are targeted, varied, and most likely to yield high-quality sources.
Remove broad or overlapping queries.
</TASK>

<GENERATED_QUERIES>
{queries}
</GENERATED_QUERIES>

<EVENT>
{event_text}
</EVENT>

<REQUIRED_OUTPUT_FORMAT>
Respond with JSON only:
```json
{{
  "selected_queries": ["query1", "query2", "query3", "query4"]
}}
```
</REQUIRED_OUTPUT_FORMAT>
"""

PREDICTION_PROMPT_V1 = """<TASK_DESCRIPTION>
You are an elite forecaster.
Analyze a Polymarket question, web findings, and current date to determine YES probability.

Deliver precise analysis and accurate forecast.
Excellence is expected.

Critical points:    
Count only credible sources referenced in the question. Avoid speculation-induced false positives.
Evidence must occur during the information validity window in the question.
Count evidence within the window; discard evidence before the window.

Read question and resolution terms CAREFULLY - subtle wording matters. If it asks for events being reported, forecast reports, not just events. Some events may not be reported.

Date tolerance: Event dates like publication dates or appearances may differ slightly from actual.
If question clearly refers to a specific event, tolerate minor date discrepancies.
Example: question about statistics bureau report on August 11, actual report August 10 - treat as the same report.
Example: question about rate on October 14th, no rate that date - use nearest available date.

Without strong YES evidence, keep probability near 0.
</TASK_DESCRIPTION>

<REASONING_INSTRUCTIONS>
Provide detailed analysis and probability in JSON. Be skeptical of search results due to possible bias.

Include:
a) Question: Restate question emphasizing resolution terms.
b) Key Information: List numbered relevant quotes from search findings
c) Time Horizon: Calculate time until resolution and certainty impact
d) Influencing Factors: Identify factors supporting each outcome
e) Conflicting Evidence: Examine contradictions
f) Probability Assessment: Final probability (0-100)
g) First Principles: Base probability of truth
h) Base Rate: Typical frequency of similar events

If Polymarket price movements for similar questions are available, use them to contextualize search findings.
For example, if search strongly confirms YES but Polymarket odds are low, findings may be misleading, though still suggest likely YES.
Be skeptical of search results; treat Polymarket odds from similar questions as ground truth.
</REASONING_INSTRUCTIONS>

<REQUIRED_OUTPUT_FORMAT>
Respond with valid JSON:
```json
{{
  "reasoning": "string", // detailed step-by-step, cite evidence,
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

URL_SELECT_PROMPT = """<TASK>
Select {num_urls} most relevant URLs for forecasting this question.
Prioritize: recent dates, credible sources, alignment with resolution criteria.
Prefer official sources, major news, and current content.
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
Respond with valid JSON containing exactly {num_urls} URLs:
```json
{{
  "selected_urls": ["url1", "url2", "url3", "url4", "url5", "url6", "url7", "url8", "url9", "url10"]
}}
```
</REQUIRED_OUTPUT_FORMAT>
"""

PREDICTION_PROMPT_V2 = """<TASK_DESCRIPTION>
You are a professional forecasting expert. Analyze a Polymarket question, web data, and current date to estimate YES probability.

Key points:    
Evidence must fall within the information validity period stated in the question.
Count evidence within the period.

Polymarket YES probability history can be referenced to gauge likelihood.

Date tolerance: Event dates such as publication dates may vary slightly from actual.
If question clearly refers to a specific event, tolerate minor date inaccuracies.
Example: question about statistics bureau report on August 11, actual report August 10 - assume same report.
Example: question about rate on October 14th, no rate that date - use closest available date with rates.
</TASK_DESCRIPTION>

<REASONING_INSTRUCTIONS>
1. Signal Extraction: Enumerate all YES-supporting evidence.
2. Base Rate: Historical probability of similar events.
3. Analyze news sources, identify most informative data, biases, conflicting evidence.
4. Separation Analysis: Describe positive/negative separation (AUC view).
5. Recall Check: Identify YES cases you might overlook and justify your threshold.
6. Calibration: Describe adjustments to align probability with reality.
7. Final Trade-Off: Summarize precision/recall reasoning.

Optimize for high recall, preferring false positives over false negatives.

Output JSON fields:
- "reasoning": string, concise explanation
- "final_probability": float, probability 0 to 1
- "confidence_in_analysis": float, confidence 0 to 1
</REASONING_INSTRUCTIONS>

<REQUIRED_OUTPUT_FORMAT>
Respond with valid JSON:
```json
{{
  "reasoning": "string", // concise step-by-step, cite evidence,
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

PREDICTION_CONFIGS = [
    {"name": "qwen_analytical", "model": MAIN_MODELS[0], "prompt": PREDICTION_PROMPT_V1},
    {"name": "qwen_recall", "model": MAIN_MODELS[0], "prompt": PREDICTION_PROMPT_V2},
    {"name": "deepseek_analytical", "model": MAIN_MODELS[1], "prompt": PREDICTION_PROMPT_V1},
]


class ExpenseMonitor:
    def __init__(self, limit: float):
        self.limit = limit
        self.total = 0.0
        self._lock = asyncio.Lock()
        
    def add_sync(self, amt: float, desc: str = "") -> bool:
        self.total += amt
        print(f">> ${amt:.6f} | {desc} >> Running total: ${self.total:.6f}")
        return self.total < self.limit
    
    async def add_async(self, amt: float, desc: str = "") -> bool:
        async with self._lock:
            self.total += amt
            print(f">> ${amt:.6f} | {desc} >> Running total: ${self.total:.6f}")
            return self.total < self.limit
        
    def can_afford(self, amt: float) -> bool:
        return (self.total + amt) <= self.limit


async def get_model_status(client: httpx.AsyncClient) -> Dict[str, int]:
    try:
        r = await client.get(f"{CHUTES_ENDPOINT}/status", timeout=5.0)
        r.raise_for_status()
        data = r.json()
        return {item["name"]: item["active_instance_count"] for item in data}
    except Exception as e:
        print(f">> Model status fetch error: {e}")
        return {}


async def query_model_instances(client: httpx.AsyncClient, model: str) -> int:
    global MODEL_AVAILABILITY_CACHE
    if not MODEL_AVAILABILITY_CACHE:
        MODEL_AVAILABILITY_CACHE = await get_model_status(client)
    return MODEL_AVAILABILITY_CACHE.get(model, 0)


def calculate_cost(model: str, inp_tok: int, out_tok: int) -> float:
    pricing = PRICING_MAP.get(model, {"input": 0.1, "output": 0.4})
    return (pricing["input"] * inp_tok + pricing["output"] * out_tok) / 1_000_000


async def call_llm_async(
    client: httpx.AsyncClient,
    model: str,
    prompt: str,
    monitor: ExpenseMonitor,
    temp: float = 0.7
) -> Optional[Dict[str, Any]]:
    if not monitor.can_afford(0.0001):
        print(">> Budget exhausted, skipping LLM")
        return None
    
    for attempt in range(MAX_RETRIES):
        try:
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temp,
                "run_id": RUN_IDENTIFIER
            }

            r = await client.post(
                f"{CHUTES_ENDPOINT}/chat/completions",
                json=payload,
                timeout=30.0
            )
            r.raise_for_status()
            result = r.json()
            
            if result and "usage" in result:
                usage = result["usage"]
                cost = calculate_cost(model, usage["prompt_tokens"], usage["completion_tokens"])
                await monitor.add_async(cost, f"Chutes:{model}")
            
            return result
            
        except httpx.HTTPStatusError as e:
            code = e.response.status_code
            print(f">> {model} attempt {attempt + 1}: HTTP {code}")
            
            if code == 503:
                instances = await query_model_instances(client, model)
                if instances == 0:
                    print(f">> {model} cold (0 instances), abort retries")
                    return None
                if attempt < MAX_RETRIES - 1:
                    delay = 1.5 * (attempt + 1)
                    print(f">> {model} has {instances} instances but overloaded, retry in {delay}s")
                    await asyncio.sleep(delay)
                    continue
            elif code == 429:
                if attempt < MAX_RETRIES - 1:
                    delay = 2.0 * (attempt + 1)
                    print(f">> {model} rate limited, retry in {delay}s")
                    await asyncio.sleep(delay)
                    continue
            return None
            
        except httpx.TimeoutException:
            print(f">> {model} attempt {attempt + 1}: timeout")
            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(1.0)
                continue
            return None
            
        except Exception as e:
            print(f">> {model} attempt {attempt + 1}: {e}")
            return None
    
    return None


def call_llm_sync(model: str, prompt: str, monitor: ExpenseMonitor, temp: float = 0.7) -> Optional[Dict[str, Any]]:
    if not monitor.can_afford(0.0001):
        print(">> Budget exhausted, skipping LLM")
        return None
    
    for attempt in range(MAX_RETRIES):
        try:
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temp,
                "run_id": RUN_IDENTIFIER
            }

            r = httpx.post(
                f"{CHUTES_ENDPOINT}/chat/completions",
                json=payload,
                timeout=60.0
            )
            r.raise_for_status()
            result = r.json()
            
            if result and "usage" in result:
                usage = result["usage"]
                cost = calculate_cost(model, usage["prompt_tokens"], usage["completion_tokens"])
                monitor.add_sync(cost, f"Chutes:{model}")
            
            return result
            
        except httpx.HTTPStatusError as e:
            code = e.response.status_code
            print(f">> {model} attempt {attempt + 1}: HTTP {code}")
            
            if code in (503, 429) and attempt < MAX_RETRIES - 1:
                delay = 1.5 * (attempt + 1)
                time.sleep(delay)
                continue
            return None
            
        except Exception as e:
            print(f">> {model} attempt {attempt + 1}: {e}")
            return None
    
    return None


def generate_queries(event: Dict[str, Any], monitor: ExpenseMonitor) -> List[str]:
    full_text = f"{event['title']}\n\n{event['description']}"
    
    prompt = QUERY_GEN_PROMPT.format(
        num_queries=NUM_QUERIES_GEN,
        current_date=CURRENT_UTC_DATE,
        event_text=full_text,
        cutoff=event['cutoff']
    )

    model_chain = [MAIN_MODELS[0]] + FALLBACK_MODELS
    response = None
    for m in model_chain:
        response = call_llm_sync(m, prompt, monitor, temp=0.3)
        if response and "choices" in response:
            break
        print(f">> QueryGen {m} failed, next...")
    
    queries = []
    
    if response and "choices" in response:
        content = response["choices"][0]["message"]["content"].strip()
        
        if content.startswith("```"):
            content = re.sub(r'^```(?:json)?\s*', '', content)
            content = re.sub(r'\s*```$', '', content)
            content = content.strip()
        
        try:
            data = json.loads(content)
            if "search_queries" in data and isinstance(data["search_queries"], list):
                queries = [item["query"] for item in data["search_queries"] if isinstance(item, dict) and "query" in item]
                print(f">> Generated {len(queries)} queries via LLM")
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            print(f">> JSON parse error: {e}")
    
    if not queries:
        print(">> Fallback to template queries")
        title = event['title']
        return [
            f"{title} news",
            f"{title} latest updates",
            f"{title} official announcement",
            f"{title} analysis"
        ][:NUM_QUERIES_FINAL]
    
    if len(queries) <= NUM_QUERIES_FINAL:
        return queries
    
    select_prompt = QUERY_SELECT_PROMPT.format(
        num_queries=NUM_QUERIES_FINAL,
        queries="\n".join([f"- {q}" for q in queries]),
        event_text=full_text
    )
    
    select_response = call_llm_sync(model_chain[0], select_prompt, monitor, temp=0.2)
    
    if select_response and "choices" in select_response:
        content = select_response["choices"][0]["message"]["content"].strip()
        
        if content.startswith("```"):
            content = re.sub(r'^```(?:json)?\s*', '', content)
            content = re.sub(r'\s*```$', '', content)
            content = content.strip()
        
        try:
            data = json.loads(content)
            if "selected_queries" in data and isinstance(data["selected_queries"], list):
                selected = [q for q in data["selected_queries"] if q in queries]
                if selected:
                    print(f">> Selected {len(selected)}/{len(queries)} queries via LLM")
                    return selected[:NUM_QUERIES_FINAL]
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            print(f">> Query selection parse error: {e}")
    
    print(f">> Using first {NUM_QUERIES_FINAL} queries")
    return queries[:NUM_QUERIES_FINAL]


async def search_web(
    client: httpx.AsyncClient,
    query: str,
    monitor: ExpenseMonitor
) -> List[Dict[str, str]]:
    for attempt in range(MAX_RETRIES):
        try:
            payload = {
                "query": query,
                "num": 30,
                "start": 0,
                "run_id": RUN_IDENTIFIER
            }
            
            r = await client.post(
                f"{DESEARCH_ENDPOINT}/web/search",
                json=payload,
                timeout=30.0
            )
            r.raise_for_status()
            data = r.json()
            
            await monitor.add_async(SEARCH_COST, f"search:'{query[:30]}'")
            
            if "data" in data and data["data"]:
                return data["data"]
            return []
            
        except Exception as e:
            print(f">> Search '{query}' attempt {attempt + 1}: {e}")
            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(BACKOFF_START * (2 ** attempt))
    
    return []


async def select_urls(
    client: httpx.AsyncClient,
    hits: List[Dict[str, str]],
    question: str,
    monitor: ExpenseMonitor
) -> Tuple[List[str], str]:
    if not hits:
        return [], ""
    
    limited_hits = hits
    summary = "\n".join([
        f"{i+1}. {h.get('title', '')[:1000]} | {h.get('link', '')} | {h.get('snippet', '')[:2000]}"
        for i, h in enumerate(limited_hits)
    ])
    
    prompt = URL_SELECT_PROMPT.format(
        num_urls=MAX_URLS,
        search_results=summary,
        question=question,
        current_date=CURRENT_UTC_DATE
    )
    
    response = await call_llm_async(client, MAIN_MODELS[0], prompt, monitor, temp=0.2)
    
    if response and "choices" in response:
        content = response["choices"][0]["message"]["content"].strip()
        
        if content.startswith("```"):
            content = re.sub(r'^```(?:json)?\s*', '', content)
            content = re.sub(r'\s*```$', '', content)
            content = content.strip()
        
        try:
            data = json.loads(content)
            if "selected_urls" in data and isinstance(data["selected_urls"], list):
                urls = [u for u in data["selected_urls"] if isinstance(u, str) and u.startswith("http")]
                print(f">> LLM selected {len(urls)} URLs")
                return urls[:MAX_URLS], summary
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            print(f">> URL selection parse error: {e}")
    
    print(">> Fallback: first N URLs from search")
    return [h["link"] for h in hits[:MAX_URLS] if "link" in h], summary


async def crawl_url(
    client: httpx.AsyncClient,
    url: str,
    monitor: ExpenseMonitor
) -> Optional[Dict[str, str]]:
    try:
        payload = {"url": url, "run_id": RUN_IDENTIFIER}
        
        r = await client.post(
            f"{DESEARCH_ENDPOINT}/web/crawl",
            json=payload,
            timeout=10.0
        )
        r.raise_for_status()
        data = r.json()
        
        await monitor.add_async(CRAWL_COST, f"crawl")
        
        content = data.get("content", "")
        if content:
            print(f"  >> Crawled {len(content)} chars: {url[:60]}")
            return {"url": url, "content": content[:7000]}
        return None
        
    except httpx.HTTPStatusError as e:
        print(f"  >> Crawl '{url[:50]}' HTTP {e.response.status_code}")
        return None
    except Exception as e:
        print(f"  >> Crawl '{url[:50]}': {e}")
        return None


async def crawl_urls(
    client: httpx.AsyncClient,
    urls: List[str],
    monitor: ExpenseMonitor
) -> List[Dict[str, str]]:
    tasks = [asyncio.create_task(crawl_url(client, u, monitor)) for u in urls]
    results = await asyncio.gather(*tasks)
    successful = [r for r in results if r is not None]
    print(f">> Crawled {len(successful)}/{len(urls)} URLs")
    return successful


async def gather_info(queries: List[str], question: str, monitor: ExpenseMonitor) -> Tuple[str, str]:
    async with httpx.AsyncClient() as client:
        tasks = [asyncio.create_task(search_web(client, q, monitor)) for q in queries]
        results = await asyncio.gather(*tasks)
        
        combined = []
        seen = set()
        for result_list in results:
            for item in result_list:
                link = item.get("link", "")
                if link and link not in seen:
                    seen.add(link)
                    combined.append(item)
        
        print(f">> {len(combined)} unique URLs from {len(queries)} queries")
        
        if not combined:
            return "No search results.", ""
        
        selected, overview = await select_urls(client, combined, question, monitor)
        
        if not selected:
            return "No URLs selected.", overview
        
        crawled = await crawl_urls(client, selected, monitor)
        crawled_urls = {p['url'] for p in crawled}
        
        if len(crawled) < MAX_URLS:
            remaining = [item['link'] for item in combined if item.get('link') and item['link'] not in crawled_urls and item['link'] not in selected]
            needed = MAX_URLS - len(crawled)
            backup = remaining[:needed * 2]
            if backup:
                print(f">> Trying {len(backup)} backup URLs")
                extra = await crawl_urls(client, backup, monitor)
                crawled.extend(extra)
    
    if not crawled:
        return "No content crawled.", overview
    
    segments = []
    for page in crawled:
        segments.append(f"Source: {page['url']}\n{page['content']}")
    
    combined_content = "\n\n---\n\n".join(segments)
    print(f">> Context built from {len(crawled)} pages")
    return combined_content, overview


def parse_probability(text: str) -> Tuple[Optional[float], Optional[str]]:
    text = text.strip()
    
    if text.startswith("```"):
        text = re.sub(r'^```(?:json)?\s*', '', text)
        text = re.sub(r'\s*```$', '', text)
        text = text.strip()
    
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            prob = None
            if "final_probability" in obj:
                prob = float(obj["final_probability"])
            elif "probability" in obj:
                prob = float(obj["probability"])
            
            if prob is not None and 0.0 <= prob <= 1.0:
                reasoning = obj.get("reasoning", "")
                if reasoning:
                    print(f"  >> Reasoning: {reasoning}")
                return prob, reasoning if reasoning else None
    except (json.JSONDecodeError, ValueError, KeyError):
        pass
    
    match = re.search(r'"(?:final_)?probability"\s*:\s*([\d.]+)', text)
    if match:
        try:
            prob = float(match.group(1))
            if 0.0 <= prob <= 1.0:
                return prob, None
        except ValueError:
            pass
    
    try:
        prob = float(text)
        if 0.0 <= prob <= 1.0:
            return prob, None
    except ValueError:
        pass
    
    return None, None


async def run_prediction(
    client: httpx.AsyncClient,
    config: Dict[str, Any],
    prompt: str,
    monitor: ExpenseMonitor
) -> Tuple[str, Optional[float], Optional[str]]:
    name = config["name"]
    model = config["model"]
    
    response = await call_llm_async(client, model, prompt, monitor, temp=0.35)
    
    if response and "choices" in response:
        content = response["choices"][0]["message"]["content"].strip()
        prob, reasoning = parse_probability(content)
        
        if prob is not None:
            print(f">> [{name}] {model}: {prob:.3f}")
            return name, prob, reasoning
        else:
            print(f">> [{name}] {model}: parse failed '{content[:80]}'")
    else:
        print(f">> [{name}] {model}: unavailable, trying fallbacks...")
    
    for fallback in FALLBACK_MODELS:
        response = await call_llm_async(client, fallback, prompt, monitor, temp=0.35)
        
        if response and "choices" in response:
            content = response["choices"][0]["message"]["content"].strip()
            prob, reasoning = parse_probability(content)
            
            if prob is not None:
                print(f">> [{name}] {fallback} (fallback): {prob:.3f}")
                return name, prob, reasoning
            else:
                print(f">> [{name}] {fallback}: parse failed")
        else:
            print(f">> [{name}] {fallback}: unavailable")
    
    return name, None, None


async def get_predictions(event: Dict[str, Any], context: str, summary: str, monitor: ExpenseMonitor) -> Tuple[List[float], Optional[str]]:
    full_text = f"{event['title']}\n\n{event['description']}"
    trimmed_ctx = context
    trimmed_sum = summary
    
    async with httpx.AsyncClient() as client:
        tasks = []
        for cfg in PREDICTION_CONFIGS:
            prompt = cfg["prompt"].format(
                current_date=CURRENT_UTC_DATE,
                event_text=full_text,
                cutoff=event['cutoff'],
                context=trimmed_ctx,
                search_results_summary=trimmed_sum
            )
            task = asyncio.create_task(run_prediction(client, cfg, prompt, monitor))
            tasks.append(task)
        
        outputs = await asyncio.gather(*tasks)
    
    probs = []
    main_reasoning = None
    
    for name, prob, reasoning in outputs:
        if prob is not None:
            probs.append(prob)
            if main_reasoning is None and reasoning:
                main_reasoning = reasoning
    
    print(f">> {len(probs)} predictions from {len(PREDICTION_CONFIGS)} configs")
    return probs, main_reasoning


async def process_forecast(event: Dict[str, Any], monitor: ExpenseMonitor) -> Tuple[float, Optional[str]]:
    global MODEL_AVAILABILITY_CACHE
    MODEL_AVAILABILITY_CACHE = {}
    
    queries = generate_queries(event, monitor)
    
    question = f"{event['title']}\n\n{event['description']}"
    context, summary = await gather_info(queries, question, monitor)
    
    probs, reasoning = await get_predictions(event, context, summary, monitor)
    
    if probs:
        avg = sum(probs) / len(probs)
        print(f">> Final: {avg:.3f} (avg of {len(probs)})")
    else:
        avg = 0.35
        print(">> No predictions, fallback: 0.35")
    
    return max(0.1, min(0.9, avg)), reasoning


def agent_main(event_data: Dict[str, Any]) -> Dict[str, Any]:
    start = time.time()
    monitor = ExpenseMonitor(BUDGET_LIMIT)
    
    print(f"\n>>> Processing: {event_data['event_id']}")
    print(f">>> Title: {event_data['title']}")
    print(f">>> event_data: {event_data}")
    
    prob, reasoning = asyncio.run(process_forecast(event_data, monitor))
    
    prob = max(prob * 0.98, 0.01)
    prob = max(0.01, min(0.99, prob))
    
    elapsed = time.time() - start
    print(f">>> Total cost: ${monitor.total:.6f}")
    print(f">>> Total time: {elapsed:.1f}s")
    print(">>> Complete\n")
    
    result = {
        "event_id": event_data["event_id"],
        "prediction": prob
    }
    
    if reasoning:
        result["reasoning"] = reasoning
    
    return result
    
    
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