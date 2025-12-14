import asyncio
import os
import random
import time
import traceback
from datetime import datetime
from typing import Optional

import httpx
from pydantic import BaseModel

# Try to import desearch_py, fallback to None if not available
try:
    from desearch_py import Desearch
    DESEARCH_AVAILABLE = True
except ImportError:
    Desearch = None
    DESEARCH_AVAILABLE = False

# =============================================================================
# ENVIRONMENT SETUP
# =============================================================================

# Fetch run ID from environment
RUN_ID = os.getenv("RUN_ID")
if not RUN_ID:
    raise ValueError("RUN_ID environment variable is required but not set")

# Fetch proxy URL from environment
PROXY_URL = os.getenv("SANDBOX_PROXY_URL", "http://sandbox_proxy")
CHUTES_URL = f"{PROXY_URL}/api/gateway/chutes"
DESEARCH_URL = f"{PROXY_URL}/api/gateway/desearch"

# Fetch Desearch API key from environment
DESEARCH_API_KEY = os.getenv("DESEARCH_API_KEY")
desearch = None
if DESEARCH_AVAILABLE and DESEARCH_API_KEY:
    desearch = Desearch(DESEARCH_API_KEY)
elif DESEARCH_AVAILABLE:
    # Will log warning after logging functions are defined
    pass


# =============================================================================
# CONSTANTS
# =============================================================================

MIN_INSTANCES = 5
LLMS = [
    "tngtech/DeepSeek-TNG-R1T2-Chimera",  # 671B Tri-Mind (V3+R1+R1-0528 hybrid), fixed <think> token
    "deepseek-ai/DeepSeek-V3.1",  # 685B MoE, general-purpose powerhouse
    "zai-org/GLM-4.5",  # Faster tool-calling specialist
    "openai/gpt-oss-120b",  # 120B open-source fallback
]

# Retry configuration
MAX_RETRIES = 3
BASE_BACKOFF = 1.5  # seconds

# Rate limit specific configuration
RATE_LIMIT_BASE_DELAY = 5.0  # Initial delay for rate limits (seconds)
RATE_LIMIT_MAX_DELAY = 60.0  # Maximum delay between retries (seconds)
RATE_LIMIT_MULTIPLIER = 2.0  # Multiplier for exponential backoff
RATE_LIMIT_JITTER = 0.2  # Random jitter (20% of delay) to prevent thundering herd

# Research method configuration
# Options: "ai_search", "web_search", "web_crawl", "combined_web", "auto"
RESEARCH_METHOD = os.getenv("RESEARCH_METHOD", "combined_web")

# Prompt configuration
USE_ENHANCED_PROMPTS = os.getenv("USE_ENHANCED_PROMPTS", "true").lower() == "true"
USE_LLM_QUERY_GENERATION = os.getenv("USE_LLM_QUERY_GENERATION", "false").lower() == "true"
MAX_CONTEXT_LENGTH = int(os.getenv("MAX_CONTEXT_LENGTH", "5000"))  # Characters before truncation

# Global cost tracking
TOTAL_COST = 0.0

# Logging configuration
VERBOSE_LOGGING = os.getenv("VERBOSE_LOGGING", "true").lower() == "true"


# =============================================================================
# MODELS
# =============================================================================


class AgentData(BaseModel):
    event_id: str
    title: str
    description: str
    cutoff: datetime
    metadata: dict


class ChuteModelStatus(BaseModel):
    chute_id: str
    name: str
    active_instance_count: int


# =============================================================================
# TOOL PROMPTS
# =============================================================================


def build_research_prompt(event: AgentData) -> str:
    """Build targeted research prompt for Desearch."""
    return f"""Search for recent information to help forecast this event:
"{event.title}"

Focus on:
- Latest news, announcements, or developments related to this topic
- Historical patterns or precedents
- Expert opinions or market sentiment
- Any relevant data, statistics, or indicators

Event description: {event.description}
Forecast deadline: {event.cutoff.strftime('%Y-%m-%d')}"""


def build_forecast_messages(event: AgentData, context: str, use_enhanced: bool = True) -> list[dict]:
    """
    Build LLM messages for forecasting.
    
    Args:
        event: Event data to forecast
        context: Research context from Phase 1
        use_enhanced: If True, use enhanced prompt with examples and structured reasoning
    """
    cutoff_date = event.cutoff.strftime("%Y-%m-%d %H:%M UTC")
    
    if use_enhanced:
        system_prompt = """You are an expert forecaster specializing in probabilistic predictions for binary events (YES/NO outcomes).

Your approach should follow these steps:
1. **Base Rate Analysis**: Consider historical frequency of similar events
2. **Evidence Evaluation**: Assess quality, recency, and reliability of available information
3. **Uncertainty Assessment**: Identify gaps in knowledge and their impact
4. **Calibration**: Adjust probability to account for overconfidence/underconfidence
5. **Final Estimate**: Synthesize all factors into a well-calibrated probability

Key principles:
- Use the full probability range: 0.0 (impossible) to 1.0 (certain)
- Avoid extreme predictions (0 or 1) unless evidence is overwhelming
- Consider both supporting and contradicting evidence
- Weight recent information more heavily than old information
- Account for systematic biases (optimism, pessimism, availability heuristic)
- Be well-calibrated: if you say 70%, events should occur ~70% of the time

Output your reasoning in a structured format."""
    else:
        system_prompt = """You are an expert forecaster specializing in probabilistic predictions.
Your task is to estimate the likelihood of binary events (YES/NO outcomes).

Key principles:
- Consider base rates and historical precedents
- Weigh evidence quality and recency
- Account for uncertainty and missing information
- Avoid extreme predictions (0 or 1) unless evidence is overwhelming
- Use the full probability range: 0.0 (impossible) to 1.0 (certain)"""

    if use_enhanced:
        user_prompt = f"""**Event to Forecast:**
{event.title}

**Full Description:**
{event.description}

**Forecast Deadline:** {cutoff_date}

**Research Context:**
{context if context else "No additional research context available. Base your forecast on the event description and general knowledge."}

**Your Task:**
Estimate the probability (0.0 to 1.0) that this event will occur or resolve as YES by the deadline.

**Structured Analysis:**
1. **Base Rate**: What is the historical frequency of similar events? (If unknown, estimate based on event type)
2. **Supporting Evidence**: What specific information suggests this event will occur?
3. **Contradicting Evidence**: What information suggests this event will NOT occur?
4. **Uncertainty Factors**: What key information is missing or uncertain?
5. **Confidence Level**: How confident are you in the available information? (High/Medium/Low)
6. **Final Probability**: Synthesize the above into a probability estimate

**Required Output Format:**
PREDICTION: [number between 0.0 and 1.0]
REASONING: [2-4 sentences explaining your probability estimate, key factors considered, and main uncertainties]

**Example Output:**
PREDICTION: 0.65
REASONING: Based on historical patterns showing similar events occur ~60% of the time, combined with recent positive developments mentioned in the research context, I estimate a 65% probability. The main uncertainty is the timeline, as the deadline is several months away and circumstances may change."""
    else:
        user_prompt = f"""**Event to Forecast:**
{event.title}

**Full Description:**
{event.description}

**Forecast Deadline:** {cutoff_date}

**Research Context:**
{context if context else "No additional research context available. Base your forecast on the event description and general knowledge."}

**Your Task:**
Estimate the probability (0.0 to 1.0) that this event will occur or resolve as YES by the deadline.

Consider:
1. What is the base rate for similar events?
2. What specific evidence supports or contradicts this outcome?
3. What uncertainties or unknowns remain?
4. How confident are you in available information?

**Required Output Format:**
PREDICTION: [number between 0.0 and 1.0]
REASONING: [2-4 sentences explaining your probability estimate, key factors considered, and main uncertainties]"""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


async def fetch_chutes_active_models(min_instances: int = 5) -> list[ChuteModelStatus]:
    start_time = time.time()
    log_phase("MODEL_CHECK", f"Fetching active models (min_instances={min_instances})...")
    
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            log_api_request("GET", f"{CHUTES_URL}/status")
            request_start = time.time()
            response = await client.get(f"{CHUTES_URL}/status")
            request_duration = time.time() - request_start
            log_api_response(response.status_code, request_duration, len(response.content) if hasattr(response, 'content') else None)
            
            response.raise_for_status()

            chutes_statuses = [ChuteModelStatus.model_validate(item) for item in response.json()]
            filtered_chutes = [
                chute for chute in chutes_statuses if chute.active_instance_count >= min_instances
            ]
            
            total_duration = time.time() - start_time
            log_phase("MODEL_CHECK", f"Found {len(filtered_chutes)} active models", {
                "total_checked": len(chutes_statuses),
                "min_instances": min_instances,
                "duration": f"{total_duration:.3f}s"
            })
            log_timing("fetch_chutes_active_models", total_duration, {"models_found": len(filtered_chutes)})
            
            return filtered_chutes

    except Exception as e:
        total_duration = time.time() - start_time
        log_error("Failed to fetch chutes status", e, {"duration": f"{total_duration:.3f}s"})
        return []


def get_available_models(all_models: list[str], active_chutes: list[ChuteModelStatus]) -> list[str]:
    active_names = {chute.name for chute in active_chutes}
    available = [model for model in all_models if model in active_names]

    if available:
        log_info(f"Available models: {available}", {
            "count": len(available),
            "total_preferred": len(all_models),
            "active_chutes": len(active_chutes)
        })
    else:
        log_warning("No preferred models available. Will try all from list.", {
            "preferred_models": all_models,
            "active_chutes": [chute.name for chute in active_chutes]
        })
        available = all_models  # Fallback: try anyway

    return available


async def retry_with_backoff(func, max_retries: int = MAX_RETRIES):
    operation_start = time.time()
    for attempt in range(max_retries):
        try:
            attempt_start = time.time()
            result = await func()
            attempt_duration = time.time() - attempt_start
            if attempt > 0:
                total_duration = time.time() - operation_start
                log_info(f"Retry succeeded on attempt {attempt + 1}", {
                    "attempt": attempt + 1,
                    "attempt_duration": f"{attempt_duration:.3f}s",
                    "total_duration": f"{total_duration:.3f}s"
                })
            return result
        except httpx.TimeoutException as e:
            if attempt < max_retries - 1:
                delay = BASE_BACKOFF ** (attempt + 1)
                log_warning(f"Timeout on attempt {attempt + 1}/{max_retries}, retrying in {delay:.1f}s", {
                    "attempt": attempt + 1,
                    "max_retries": max_retries,
                    "delay": f"{delay:.1f}s"
                })
                await asyncio.sleep(delay)
            else:
                total_duration = time.time() - operation_start
                log_error(f"Max retries exceeded after {max_retries} attempts", e, {
                    "total_duration": f"{total_duration:.3f}s"
                })
                raise Exception(f"Max retries exceeded: {e}")
        except httpx.HTTPStatusError as e:
            try:
                error_json = e.response.json()
                # Try multiple possible error fields
                error_detail = (
                    error_json.get("detail") or 
                    error_json.get("message") or 
                    error_json.get("error") or 
                    str(e)
                )
            except Exception:
                error_detail = e.response.text if hasattr(e.response, "text") else str(e)

            if e.response.status_code == 429:  # Rate limit
                if attempt < max_retries - 1:
                    # Use smart backoff calculation with Retry-After header support
                    retry_after = e.response.headers.get("Retry-After")
                    delay = calculate_rate_limit_delay(attempt, retry_after)
                    
                    log_warning(f"Rate limited (429) on attempt {attempt + 1}/{max_retries}, retrying in {delay:.1f}s", {
                        "attempt": attempt + 1,
                        "max_retries": max_retries,
                        "delay": f"{delay:.1f}s",
                        "retry_after_header": retry_after if retry_after else "not provided"
                    })
                    await asyncio.sleep(delay)
                else:
                    # Extract clean error message
                    error_msg = error_detail
                    if isinstance(error_detail, str) and "Chutes API error" in error_detail:
                        # Try to extract just the message part
                        if "message=" in error_detail:
                            try:
                                msg_start = error_detail.find("message='") + 9
                                msg_end = error_detail.find("'", msg_start)
                                if msg_end > msg_start:
                                    error_msg = error_detail[msg_start:msg_end]
                            except Exception:
                                pass
                    raise Exception(
                        f"Rate limit exceeded after {max_retries} retries: {error_msg}"
                    )
            else:
                # Don't retry other HTTP errors - re-raise with detail
                raise Exception(f"HTTP {e.response.status_code}: {error_detail}")
        except Exception:
            # Unknown error - don't retry
            raise


def clip_probability(prediction: float) -> float:
    return max(0.0, min(1.0, prediction))


# =============================================================================
# LOGGING UTILITIES
# =============================================================================

def log_info(message: str, details: Optional[dict] = None):
    """Log informational message with optional details."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    log_msg = f"[{timestamp}] [INFO] {message}"
    if details and VERBOSE_LOGGING:
        detail_str = ", ".join(f"{k}={v}" for k, v in details.items())
        log_msg += f" | {detail_str}"
    print(log_msg)


def log_warning(message: str, details: Optional[dict] = None):
    """Log warning message with optional details."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    log_msg = f"[{timestamp}] [WARNING] {message}"
    if details and VERBOSE_LOGGING:
        detail_str = ", ".join(f"{k}={v}" for k, v in details.items())
        log_msg += f" | {detail_str}"
    print(log_msg)


def log_error(message: str, error: Optional[Exception] = None, details: Optional[dict] = None):
    """Log error message with exception and optional details."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    log_msg = f"[{timestamp}] [ERROR] {message}"
    if error:
        log_msg += f" | Exception: {type(error).__name__}: {str(error)}"
        if VERBOSE_LOGGING:
            log_msg += f"\n{traceback.format_exc()}"
    if details and VERBOSE_LOGGING:
        detail_str = ", ".join(f"{k}={v}" for k, v in details.items())
        log_msg += f" | {detail_str}"
    print(log_msg)


def log_phase(phase: str, message: str, details: Optional[dict] = None):
    """Log phase-specific message."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    log_msg = f"[{timestamp}] [{phase}] {message}"
    if details and VERBOSE_LOGGING:
        detail_str = ", ".join(f"{k}={v}" for k, v in details.items())
        log_msg += f" | {detail_str}"
    print(log_msg)


def log_timing(operation: str, duration: float, details: Optional[dict] = None):
    """Log timing information for an operation."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    log_msg = f"[{timestamp}] [TIMING] {operation} took {duration:.3f}s"
    if details and VERBOSE_LOGGING:
        detail_str = ", ".join(f"{k}={v}" for k, v in details.items())
        log_msg += f" | {detail_str}"
    print(log_msg)


def log_api_request(method: str, url: str, payload: Optional[dict] = None):
    """Log API request details."""
    if not VERBOSE_LOGGING:
        return
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    log_msg = f"[{timestamp}] [API_REQUEST] {method} {url}"
    if payload:
        # Truncate large payloads for readability
        payload_str = str(payload)
        if len(payload_str) > 200:
            payload_str = payload_str[:200] + "... [truncated]"
        log_msg += f" | Payload: {payload_str}"
    print(log_msg)


def log_api_response(status_code: int, duration: float, size: Optional[int] = None):
    """Log API response details."""
    if not VERBOSE_LOGGING:
        return
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    log_msg = f"[{timestamp}] [API_RESPONSE] Status: {status_code} | Duration: {duration:.3f}s"
    if size:
        log_msg += f" | Size: {size} bytes"
    print(log_msg)


def calculate_rate_limit_delay(attempt: int, retry_after: str = None) -> float:
    """
    Calculate smart backoff delay for rate limit errors.
    
    Args:
        attempt: Current retry attempt (0-indexed)
        retry_after: Optional Retry-After header value from API
    
    Returns:
        Delay in seconds before retry
    """
    if retry_after:
        try:
            # Retry-After can be seconds (int) or HTTP date string
            if retry_after.isdigit():
                delay = float(retry_after)
            else:
                # Try to parse HTTP date (RFC 7231)
                from email.utils import parsedate_to_datetime
                try:
                    retry_date = parsedate_to_datetime(retry_after)
                    delay = max(1.0, (retry_date.timestamp() - time.time()))
                except Exception:
                    delay = RATE_LIMIT_BASE_DELAY * (RATE_LIMIT_MULTIPLIER ** attempt)
            # Add buffer and ensure minimum delay
            delay = max(RATE_LIMIT_BASE_DELAY, delay + 2.0)
        except (ValueError, TypeError):
            delay = RATE_LIMIT_BASE_DELAY * (RATE_LIMIT_MULTIPLIER ** attempt)
    else:
        # Smart exponential backoff: base_delay * (multiplier ^ attempt)
        delay = RATE_LIMIT_BASE_DELAY * (RATE_LIMIT_MULTIPLIER ** attempt)
    
    # Apply jitter to prevent thundering herd problem
    # Jitter: random value between -jitter% and +jitter% of delay
    jitter_amount = delay * RATE_LIMIT_JITTER * (2 * random.random() - 1)
    delay = delay + jitter_amount
    
    # Cap at maximum delay
    delay = min(delay, RATE_LIMIT_MAX_DELAY)
    
    # Ensure minimum delay
    delay = max(1.0, delay)
    
    return delay


# =============================================================================
# PHASE 1: RESEARCH WITH DESEARCH
# =============================================================================


async def research_event(event: AgentData) -> str:
    global TOTAL_COST
    print("[PHASE 1] Researching event via Desearch...")

    try:

        async def desearch_call():
            async with httpx.AsyncClient(timeout=30.0) as client:
                payload = {
                    "prompt": build_research_prompt(event),
                    "model": "NOVA",
                    "tools": ["web", "reddit", "wikipedia"],
                    "count": 10,
                    "run_id": RUN_ID,
                }
                response = await client.post(f"{DESEARCH_URL}/ai/search", json=payload)
                response.raise_for_status()
                return response.json()

        result = await retry_with_backoff(desearch_call)

        # Extract context and cost from response
        context = result.get("completion", "")
        cost = result.get("cost", 0.0)
        TOTAL_COST += cost

        if context:
            context = context[:5000]  # Limit size
            # Show preview of research findings
            preview = context[:300].replace("\n", " ")
            print(f"[PHASE 1] Research complete. Context length: {len(context)}")
            print(f"[PHASE 1] Preview: {preview}...")
        else:
            print("[PHASE 1] No context in response")

        print(f"[PHASE 1] Cost: ${cost:.6f} | Total: ${TOTAL_COST:.6f}")

        return context

    except Exception as e:
        print(f"[PHASE 1] Research failed: {e}. Continuing without context.")
        return ""

def build_web_search_query(event: AgentData, use_llm: bool = False) -> str:
    """
    Build optimized search query for web search from event data.
    Can optionally use LLM to generate better queries.
    
    Args:
        event: Event data to build query from
        use_llm: If True, use LLM to generate query (default: False for speed)
    
    Returns:
        Optimized search query string
    """
    if not use_llm:
        # Fast keyword-based approach
        query = event.title.strip()
        
        # Extract key terms from description if available
        if event.description:
            # Remove common stop words and extract meaningful terms
            stop_words = {
                'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'her', 
                'was', 'one', 'our', 'out', 'day', 'get', 'has', 'him', 'his', 'how', 
                'its', 'may', 'let', 'put', 'say', 'she', 'too', 'did', 'boy'
            }
            # Get first 15 words, filter out very short words (< 3 chars) and common stop words
            words = [w for w in event.description.split()[:15] 
                    if len(w) > 3 and w.lower() not in stop_words]
            
            if words:
                # Add unique meaningful words to query
                unique_words = []
                seen = set()
                for word in words:
                    word_lower = word.lower()
                    if word_lower not in seen:
                        unique_words.append(word)
                        seen.add(word_lower)
                        if len(unique_words) >= 5:  # Limit to 5 additional terms
                            break
                if unique_words:
                    query += " " + " ".join(unique_words)
        
        return query.strip()
    else:
        # LLM-powered query generation (for better results when needed)
        # This would require an async LLM call - can be implemented if needed
        # For now, return the keyword-based approach
        return build_web_search_query(event, use_llm=False)


def build_query_generation_prompt(event: AgentData) -> str:
    """
    Build prompt for LLM to generate optimized search queries.
    """
    return f"""Generate an optimized web search query to find information about this forecasting event.

Event Title: {event.title}
Event Description: {event.description}
Forecast Deadline: {event.cutoff.strftime('%Y-%m-%d')}

Requirements:
- Use 5-10 key terms that are most relevant for finding recent information
- Include specific names, dates, locations, or technical terms if relevant
- Focus on terms that would appear in news articles or official sources
- Avoid generic words that don't add search value
- Keep the query concise (under 15 words)

Generate the search query:"""


def build_context_summarization_prompt(context: str, max_length: int = 2000) -> str:
    """
    Build prompt for summarizing research context when it's too long.
    """
    return f"""Summarize the following research context, keeping only the most relevant and recent information for forecasting.

Focus on:
- Key facts and evidence
- Recent developments or news
- Relevant statistics or data
- Expert opinions or authoritative sources
- Information directly related to the forecast

Target length: {max_length} characters

Research Context:
{context}

Provide a concise summary:"""

async def research_with_web_search(event: AgentData) -> str:
    """
    Research event using web search endpoint.
    Uses desearch_py library if available, otherwise falls back to HTTP API.
    Returns aggregated search results as context string.
    """
    global TOTAL_COST
    phase_start = time.time()
    log_phase("PHASE 1", "Researching event via Web Search...")

    try:
        query = build_web_search_query(event)
        log_info(f"Web search query: {query[:100]}...", {"query_length": len(query)})
        
        # Use desearch_py library if available, otherwise use HTTP API
        if desearch:
            async def web_search_call():
                # Run synchronous library call in executor to avoid blocking
                loop = asyncio.get_event_loop()
                request_start = time.time()
                log_api_request("LIBRARY", "desearch.basic_web_search", {"query": query, "num": 10})
                
                result = await loop.run_in_executor(
                    None,
                    lambda: desearch.basic_web_search(query=query, num=10, start=0)
                )
                
                request_duration = time.time() - request_start
                log_api_response(200, request_duration)
                
                # Convert library response to expected format
                # Library returns list of results directly or dict with results
                if isinstance(result, list):
                    return {"results": result, "cost": 0.0}
                elif isinstance(result, dict):
                    # Ensure results key exists
                    if "results" not in result:
                        result["results"] = result.get("items", result.get("data", []))
                    return result
                else:
                    return {"results": [], "cost": 0.0}
            
            result = await retry_with_backoff(web_search_call)
        else:
            # Fallback to HTTP API
            async def web_search_call():
                async with httpx.AsyncClient(timeout=30.0) as client:
                    payload = {
                        "query": query,
                        "count": 10,  # Number of search results to fetch
                        "run_id": RUN_ID,
                    }
                    log_api_request("POST", f"{DESEARCH_URL}/web/search", payload)
                    
                    request_start = time.time()
                    response = await client.post(
                        f"{DESEARCH_URL}/web/search",
                        json=payload
                    )
                    request_duration = time.time() - request_start
                    log_api_response(response.status_code, request_duration, len(response.content) if hasattr(response, 'content') else None)
                    
                    response.raise_for_status()
                    return response.json()
            
            result = await retry_with_backoff(web_search_call)
        
        # Extract results from response (handle both library and API formats)
        if isinstance(result, list):
            results = result
            cost = 0.0
        elif isinstance(result, dict):
            results = result.get("results", [])
            cost = result.get("cost", 0.0)
        else:
            results = []
            cost = 0.0
        
        if not results:
            phase_duration = time.time() - phase_start
            log_warning("Empty response or no results from web search", {
                "duration": f"{phase_duration:.3f}s",
                "has_result": result is not None,
                "result_type": type(result).__name__,
                "using_library": desearch is not None
            })
            return ""
        TOTAL_COST += cost

        log_info(f"Web search response received", {
            "results_count": len(results),
            "cost": f"${cost:.6f}",
            "response_type": type(result).__name__,
            "using_library": desearch is not None
        })

        # Aggregate search results into context with better formatting
        context_parts = []
        valid_results = 0
        for idx, item in enumerate(results[:10], 1):  # Limit to 10 results
            # Handle different field names from library vs API
            title = (item.get("title") or item.get("name") or "").strip()
            snippet = (
                item.get("snippet") or 
                item.get("description") or 
                item.get("text") or 
                item.get("content") or 
                ""
            ).strip()
            url = (item.get("url") or item.get("link") or item.get("href") or "").strip()
            
            if snippet and title:
                valid_results += 1
                # Format: Title, snippet, and source URL
                formatted_result = f"--- Result {idx} ---\nTitle: {title}\nContent: {snippet}"
                if url:
                    formatted_result += f"\nSource: {url}"
                formatted_result += "\n"
                context_parts.append(formatted_result)

        context = "\n".join(context_parts)
        
        phase_duration = time.time() - phase_start
        
        if context:
            context = context[:5000]  # Limit size
            preview = context[:300].replace("\n", " ")
            log_phase("PHASE 1", "✓ Web search complete", {
                "results_found": len(results),
                "valid_results": valid_results,
                "context_length": len(context),
                "cost": f"${cost:.6f}",
                "total_cost": f"${TOTAL_COST:.6f}",
                "duration": f"{phase_duration:.3f}s"
            })
            log_info(f"Preview: {preview}...")
        else:
            log_warning("No results from web search", {
                "results_count": len(results),
                "duration": f"{phase_duration:.3f}s"
            })

        return context

    except httpx.HTTPStatusError as e:
        phase_duration = time.time() - phase_start
        log_error(f"Web search HTTP error {e.response.status_code}", e, {
            "status_code": e.response.status_code,
            "duration": f"{phase_duration:.3f}s"
        })
        return ""
    except httpx.TimeoutException as e:
        phase_duration = time.time() - phase_start
        log_error("Web search timeout", e, {"duration": f"{phase_duration:.3f}s"})
        return ""
    except Exception as e:
        phase_duration = time.time() - phase_start
        log_error("Web search failed", e, {
            "error_type": type(e).__name__,
            "duration": f"{phase_duration:.3f}s"
        })
        return ""

async def research_with_web_crawl(event: AgentData, max_urls: int = 5) -> str:
    """
    Research event using web crawl search endpoint.
    Fetches search results and then crawls the top URLs for detailed content.
    
    Args:
        event: Event data to research
        max_urls: Maximum number of URLs to crawl (default: 5)
    """
    global TOTAL_COST
    print(f"[PHASE 1] Researching event via Web Crawl Search (max {max_urls} URLs)...")

    try:
        async def web_crawl_call():
            async with httpx.AsyncClient(timeout=60.0) as client:  # Longer timeout for crawling
                query = build_web_search_query(event)
                payload = {
                    "query": query,
                    "count": max_urls,  # Number of URLs to crawl
                    "run_id": RUN_ID,
                }
                print(f"[PHASE 1] Web crawl query: {query[:100]}...")
                response = await client.post(
                    f"{DESEARCH_URL}/web/crawl",
                    json=payload
                )
                response.raise_for_status()
                return response.json()

        result = await retry_with_backoff(web_crawl_call)
        
        if not result:
            print("[PHASE 1] Empty response from web crawl")
            return ""
        
        # Check if we have any actual content
        crawled_content = result.get("crawled_content", []) or result.get("results", [])
        if not crawled_content:
            print("[PHASE 1] No crawled content in response")
            return ""

        # Extract context from response (already checked above that content exists)
        # Expected response format: {"crawled_content": [...], "cost": 0.0}
        cost = result.get("cost", 0.0)
        TOTAL_COST += cost

        # Aggregate crawled content into context with better formatting
        context_parts = []
        for idx, item in enumerate(crawled_content[:max_urls], 1):
            title = item.get("title", "").strip()
            content = (item.get("content", "") or item.get("text", "") or item.get("body", "")).strip()
            url = item.get("url", "").strip()
            
            if content:
                # Truncate individual content to avoid overwhelming context
                # Keep more content for crawled results since they're more detailed
                content_preview = content[:1000] if len(content) > 1000 else content
                if len(content) > 1000:
                    content_preview += "... [truncated]"
                
                formatted_result = f"--- Crawled Content {idx} ---\nTitle: {title}\nContent: {content_preview}"
                if url:
                    formatted_result += f"\nSource: {url}"
                formatted_result += "\n"
                context_parts.append(formatted_result)

        context = "\n".join(context_parts)
        
        if context:
            context = context[:5000]  # Limit total size
            preview = context[:300].replace("\n", " ")
            print(f"[PHASE 1] ✓ Web crawl complete")
            print(f"[PHASE 1]   URLs crawled: {len(crawled_content)}")
            print(f"[PHASE 1]   Context length: {len(context)} chars")
            print(f"[PHASE 1]   Preview: {preview}...")
        else:
            print("[PHASE 1] ✗ No content from web crawl")

        print(f"[PHASE 1] Cost: ${cost:.6f} | Total: ${TOTAL_COST:.6f}")

        return context

    except httpx.HTTPStatusError as e:
        print(f"[PHASE 1] Web crawl HTTP error {e.response.status_code}: {e}")
        return ""
    except httpx.TimeoutException as e:
        print(f"[PHASE 1] Web crawl timeout: {e}")
        return ""
    except Exception as e:
        print(f"[PHASE 1] Web crawl failed: {type(e).__name__}: {e}. Continuing without context.")
        return ""

async def research_with_combined_web(event: AgentData) -> str:
    """
    Research event using both web search and web crawl for comprehensive results.
    First performs web search to get URLs, then crawls top results.
    """
    global TOTAL_COST
    print("[PHASE 1] Researching event via Combined Web Search + Crawl...")

    try:
        # Step 1: Web Search
        async def web_search_call():
            async with httpx.AsyncClient(timeout=30.0) as client:
                payload = {
                    "query": build_web_search_query(event),
                    "count": 5,  # Get top 5 URLs for crawling
                    "run_id": RUN_ID,
                }
                response = await client.post(
                    f"{DESEARCH_URL}/web/search",
                    json=payload
                )
                response.raise_for_status()
                return response.json()

        search_result = await retry_with_backoff(web_search_call)
        search_cost = search_result.get("cost", 0.0)
        TOTAL_COST += search_cost
        
        search_results = search_result.get("results", [])
        print(f"[PHASE 1] ✓ Web search found {len(search_results)} results. Cost: ${search_cost:.6f}")

        if not search_results:
            # If no search results, try to extract any available information from the response
            # or return empty to trigger fallback in research_event_with_fallback
            print("[PHASE 1] ✗ No search results from web search, will trigger fallback")
            return ""

        # Step 2: Extract URLs and crawl them (filter out empty/None URLs)
        urls_to_crawl = []
        for item in search_results[:5]:
            url = item.get("url", "").strip()
            if url:  # Only add non-empty URLs
                urls_to_crawl.append(url)
        
        if not urls_to_crawl:
            # Fallback: use search snippets if no URLs
            context_parts = []
            context_parts.append("=== SEARCH RESULTS (No URLs to crawl) ===\n")
            for idx, item in enumerate(search_results, 1):
                title = item.get("title", "").strip()
                snippet = (item.get("snippet", "") or item.get("description", "")).strip()
                url = item.get("url", "").strip()
                
                if snippet and title:
                    formatted_result = f"--- Result {idx} ---\nTitle: {title}\nContent: {snippet}"
                    if url:
                        formatted_result += f"\nSource: {url}"
                    formatted_result += "\n"
                    context_parts.append(formatted_result)
            return "\n".join(context_parts)[:5000]

        # Step 3: Crawl the URLs
        # Note: This uses "urls" parameter (direct URL crawling) vs "query" + "count" 
        # in research_with_web_crawl (search then crawl). Both are valid API patterns.
        async def web_crawl_call():
            async with httpx.AsyncClient(timeout=60.0) as client:
                payload = {
                    "urls": urls_to_crawl,
                    "run_id": RUN_ID,
                }
                response = await client.post(
                    f"{DESEARCH_URL}/web/crawl",
                    json=payload
                )
                response.raise_for_status()
                return response.json()

        crawl_result = await retry_with_backoff(web_crawl_call)
        crawl_cost = crawl_result.get("cost", 0.0)
        TOTAL_COST += crawl_cost

        crawled_content = crawl_result.get("crawled_content", []) or crawl_result.get("results", [])
        print(f"[PHASE 1] ✓ Crawled {len(crawled_content)} URLs. Cost: ${crawl_cost:.6f}")
        context_parts = []
        
        # Add search snippets for context (quick overview)
        if search_results:
            context_parts.append("=== SEARCH RESULTS OVERVIEW ===\n")
            for idx, item in enumerate(search_results[:3], 1):
                title = item.get("title", "").strip()
                snippet = (item.get("snippet", "") or item.get("description", "")).strip()
                url = item.get("url", "").strip()
                
                if snippet and title:
                    formatted_result = f"--- Search Result {idx} ---\nTitle: {title}\nSnippet: {snippet}"
                    if url:
                        formatted_result += f"\nSource: {url}"
                    formatted_result += "\n"
                    context_parts.append(formatted_result)
        
        # Add crawled content (detailed information)
        if crawled_content:
            context_parts.append("\n=== DETAILED CRAWLED CONTENT ===\n")
            for idx, item in enumerate(crawled_content, 1):
                title = item.get("title", "").strip()
                content = (item.get("content", "") or item.get("text", "") or item.get("body", "")).strip()
                url = item.get("url", "").strip()
                
                if content:
                    # Keep more content for crawled results
                    content_preview = content[:800] if len(content) > 800 else content
                    if len(content) > 800:
                        content_preview += "... [truncated]"
                    
                    formatted_result = f"--- Crawled Content {idx} ---\nTitle: {title}\nContent: {content_preview}"
                    if url:
                        formatted_result += f"\nSource: {url}"
                    formatted_result += "\n"
                    context_parts.append(formatted_result)

        context = "\n".join(context_parts)
        if context:
            context = context[:5000]  # Limit total size
            preview = context[:300].replace("\n", " ")
            print(f"[PHASE 1] ✓ Combined research complete")
            print(f"[PHASE 1]   Search results: {len(search_results)}")
            print(f"[PHASE 1]   Crawled URLs: {len(crawled_content)}")
            print(f"[PHASE 1]   Context length: {len(context)} chars")
            print(f"[PHASE 1]   Preview: {preview}...")
        else:
            print("[PHASE 1] ✗ No content from combined research")

        print(f"[PHASE 1] Total cost: ${search_cost + crawl_cost:.6f} | Cumulative: ${TOTAL_COST:.6f}")

        return context

    except httpx.HTTPStatusError as e:
        print(f"[PHASE 1] Combined web research HTTP error {e.response.status_code}: {e}")
        return ""
    except httpx.TimeoutException as e:
        print(f"[PHASE 1] Combined web research timeout: {e}")
        return ""
    except Exception as e:
        print(f"[PHASE 1] Combined web research failed: {type(e).__name__}: {e}. Continuing without context.")
        return ""


async def research_event_with_fallback(event: AgentData, method: str = "auto") -> str:
    """
    Research event using specified method with intelligent fallback chain.
    
    Args:
        event: Event data to research
        method: Research method to use. Options:
            - "ai_search": Use AI-powered search (original method)
            - "web_search": Use web search only (fast, snippets)
            - "web_crawl": Use web crawl only (slow, detailed)
            - "combined_web": Use web search + crawl (comprehensive)
            - "auto": Try combined_web, fallback to web_search, then ai_search
    
    Returns:
        Context string from research
    """
    if method == "auto":
        # Intelligent fallback chain: try best method first, fallback if needed
        methods_to_try = [
            ("combined_web", research_with_combined_web),
            ("web_search", research_with_web_search),
            ("ai_search", research_event),
        ]
        
        for method_name, research_func in methods_to_try:
            try:
                print(f"[PHASE 1] → Attempting research method: {method_name}")
                context = await research_func(event)
                if context and len(context.strip()) > 50:  # Ensure we got meaningful content
                    print(f"[PHASE 1] ✓ Successfully used method: {method_name}")
                    return context
                else:
                    print(f"[PHASE 1] ✗ Method {method_name} returned insufficient context ({len(context) if context else 0} chars), trying next...")
            except Exception as e:
                print(f"[PHASE 1] ✗ Method {method_name} failed: {type(e).__name__}: {e}, trying next...")
                continue
        
        print("[PHASE 1] ✗ All research methods failed, returning empty context")
        return ""
    
    elif method == "ai_search":
        return await research_event(event)
    elif method == "web_search":
        return await research_with_web_search(event)
    elif method == "web_crawl":
        return await research_with_web_crawl(event)
    elif method == "combined_web":
        return await research_with_combined_web(event)
    else:
        print(f"[WARNING] Unknown research method: {method}, using auto fallback")
        return await research_event_with_fallback(event, "auto")


# =============================================================================
# PHASE 2: FORECAST WITH LLM (CHUTES)
# =============================================================================
#
# Error Handling Strategy for 503 (Service Unavailable):
#
# 503 can mean two things:
# 1. No instances available (cold model) - retrying won't help immediately
# 2. Model overloaded/restarting - short retry might work
#
# Solution: Try SHORT retry (2 attempts, 1.5s backoff) before swapping models
# This handles overloaded scenarios without wasting too much time on cold models


async def call_llm(model: str, messages: list[dict]) -> tuple[str, float]:
    call_start = time.time()
    log_phase("PHASE 2", f"Calling LLM: {model}")
    
    async with httpx.AsyncClient(timeout=45.0) as client:
        payload = {
            "model": model,
            "messages": messages,
            "run_id": RUN_ID,
        }  # Must ALWAYS include RUN_ID on body
        
        # Log request details
        log_api_request("POST", f"{CHUTES_URL}/chat/completions", {
            "model": model,
            "message_count": len(messages),
            "run_id": RUN_ID
        })
        
        request_start = time.time()
        response = await client.post(
            f"{CHUTES_URL}/chat/completions",
            json=payload,
        )
        request_duration = time.time() - request_start
        log_api_response(response.status_code, request_duration, len(response.content) if hasattr(response, 'content') else None)
        
        response.raise_for_status()

        data = response.json()
        content = data["choices"][0]["message"]["content"]
        cost = data.get("cost", 0.0)
        
        total_duration = time.time() - call_start
        log_timing(f"call_llm({model})", total_duration, {
            "response_length": len(content),
            "cost": f"${cost:.6f}"
        })
        
        return content, cost


def parse_llm_response(response_text: str) -> tuple[float, str]:
    try:
        lines = response_text.strip().split("\n")
        prediction = 0.5
        reasoning = "No reasoning provided."

        for line in lines:
            if line.startswith("PREDICTION:"):
                # Clip probability to [0.0, 1.0]
                prediction = clip_probability(float(line.replace("PREDICTION:", "").strip()))
            elif line.startswith("REASONING:"):
                reasoning = line.replace("REASONING:", "").strip()

        return prediction, reasoning

    except Exception as e:
        print(f"[WARNING] Failed to parse LLM response: {e}")
        return 0.5, "Failed to parse LLM response."


async def forecast_with_llm(event: AgentData, context: str, available_models: list[str]) -> dict:
    global TOTAL_COST
    phase_start = time.time()
    log_phase("PHASE 2", "Generating forecast with LLM...", {
        "available_models": len(available_models),
        "context_length": len(context) if context else 0
    })

    # Summarize context if too long
    if context and len(context) > MAX_CONTEXT_LENGTH:
        log_info(f"Context too long ({len(context)} chars), truncating to {MAX_CONTEXT_LENGTH} chars")
        context = context[:MAX_CONTEXT_LENGTH] + "... [truncated]"
        log_info("Context truncated", {"final_length": len(context)})
    
    messages = build_forecast_messages(event, context, use_enhanced=USE_ENHANCED_PROMPTS)
    log_info("Forecast messages prepared", {
        "system_message_length": len(messages[0]["content"]) if messages else 0,
        "user_message_length": len(messages[1]["content"]) if len(messages) > 1 else 0,
        "enhanced_prompts": USE_ENHANCED_PROMPTS
    })
    log_info("Forecast messages prepared", {
        "system_message_length": len(messages[0]["content"]) if messages else 0,
        "user_message_length": len(messages[1]["content"]) if len(messages) > 1 else 0
    })

    # Track if all models failed due to rate limits
    all_rate_limited = True
    
    # Try each available model in order
    for i, model in enumerate(available_models):
        model_start = time.time()
        log_phase("PHASE 2", f"Trying model {i+1}/{len(available_models)}: {model}", {
            "model_index": i + 1,
            "total_models": len(available_models)
        })

        max_503_retries = 2
        backoff_503 = 1.5
        model_rate_limited = False

        for attempt in range(max_503_retries):
            try:

                async def llm_call():
                    return await call_llm(model, messages)

                response_text, cost = await retry_with_backoff(llm_call)
                TOTAL_COST += cost
                prediction, reasoning = parse_llm_response(response_text)
                
                model_duration = time.time() - model_start
                phase_duration = time.time() - phase_start
                
                log_phase("PHASE 2", f"✓ Success with {model}", {
                    "prediction": prediction,
                    "reasoning_length": len(reasoning),
                    "cost": f"${cost:.6f}",
                    "total_cost": f"${TOTAL_COST:.6f}",
                    "model_duration": f"{model_duration:.3f}s",
                    "phase_duration": f"{phase_duration:.3f}s"
                })
                
                return {
                    "event_id": event.event_id,
                    "prediction": prediction,
                    "reasoning": reasoning,
                }

            except httpx.HTTPStatusError as e:
                try:
                    error_detail = e.response.json().get("detail", "")
                except Exception:
                    error_detail = ""

                if e.response.status_code == 503:
                    if attempt < max_503_retries - 1:
                        delay = backoff_503 ** (attempt + 1)
                        print(f"[PHASE 2] Model {model} unavailable (503). Retrying in {delay}s...")
                        await asyncio.sleep(delay)
                        continue  # Retry same model
                    else:
                        # After retries, swap to next model
                        detail_msg = f": {error_detail}" if error_detail else ""
                        print(
                            f"[PHASE 2] Model {model} still unavailable after {max_503_retries} retries{detail_msg}. Trying next model..."
                        )
                        break
                elif e.response.status_code == 429:
                    # Rate limit - handled by retry_with_backoff, but if it still fails, move to next model
                    model_rate_limited = True
                    detail_msg = f": {error_detail}" if error_detail else ""
                    print(
                        f"[PHASE 2] Model {model} rate limited (429){detail_msg}. Trying next model..."
                    )
                    break
                else:
                    detail_msg = f": {error_detail}" if error_detail else ""
                    print(
                        f"[PHASE 2] HTTP error {e.response.status_code} with {model}{detail_msg}. Trying next model..."
                    )
                    break

            except Exception as e:
                error_str = str(e)
                # Check if it's a rate limit error from retry_with_backoff
                if "Rate limit exceeded" in error_str or "429" in error_str:
                    model_rate_limited = True
                    print(f"[PHASE 2] Model {model} rate limited: {error_str}. Trying next model...")
                else:
                    all_rate_limited = False  # Not all failures are rate limits
                    print(f"[PHASE 2] Error with {model}: {error_str}. Trying next model...")
                break
        
        # If this model wasn't rate limited, not all models are rate limited
        if not model_rate_limited:
            all_rate_limited = False

    # Determine failure reason
    if all_rate_limited:
        print("[PHASE 2] All models failed due to rate limits. Returning fallback prediction.")
        reasoning = "Unable to generate forecast due to rate limiting on all available models. Returning neutral prediction."
    else:
        print("[PHASE 2] All models failed. Returning fallback prediction.")
        reasoning = "Unable to generate forecast due to model availability issues. Returning neutral prediction."
    
    return {
        "event_id": event.event_id,
        "prediction": 0.5,
        "reasoning": reasoning,
    }


# =============================================================================
# MAIN AGENT
# =============================================================================


async def run_agent(event: AgentData) -> dict:
    """
    Two-phase forecasting agent:
    1. Research: Gather context using Desearch
    2. Forecast: Generate prediction using LLM (Chutes)

    Demonstrates:
    - Model availability checking
    - Retry with exponential backoff
    - Model swapping on 503 errors
    - Graceful fallback
    """
    global TOTAL_COST
    TOTAL_COST = 0.0  # Reset cost tracker for this run

    start_time = time.time()
    log_info("=" * 80)
    log_info("Starting agent run", {
        "event_id": event.event_id,
        "title": event.title[:60] + "..." if len(event.title) > 60 else event.title,
        "cutoff": event.cutoff.strftime("%Y-%m-%d %H:%M UTC")
    })

    # Check which models are available
    model_check_start = time.time()
    active_chutes = await fetch_chutes_active_models(min_instances=MIN_INSTANCES)
    available_models = get_available_models(LLMS, active_chutes)
    model_check_duration = time.time() - model_check_start
    log_timing("Model availability check", model_check_duration)

    if not available_models:
        log_warning("No models available. Will attempt with preferred list anyway.", {
            "preferred_models": LLMS
        })
        available_models = LLMS

    # Phase 1: Research (using configured method with fallback)
    research_start = time.time()
    log_info("Starting Phase 1: Research", {
        "research_method": RESEARCH_METHOD,
        "event_title": event.title[:80] + "..." if len(event.title) > 80 else event.title
    })
    context = await research_event_with_fallback(event, method=RESEARCH_METHOD)
    research_duration = time.time() - research_start
    
    if context:
        log_info("✓ Research phase complete", {
            "context_length": len(context),
            "duration": f"{research_duration:.3f}s",
            "cost": f"${TOTAL_COST:.6f}"
        })
    else:
        log_warning("Research phase completed with no context", {
            "duration": f"{research_duration:.3f}s",
            "note": "Will proceed with event description only"
        })

    # Phase 2: Forecast
    forecast_start = time.time()
    log_info("Starting Phase 2: Forecast")
    result = await forecast_with_llm(event, context, available_models)
    forecast_duration = time.time() - forecast_start

    elapsed = time.time() - start_time
    
    log_info("=" * 80)
    log_info("Agent run complete", {
        "total_duration": f"{elapsed:.2f}s",
        "research_duration": f"{research_duration:.3f}s",
        "forecast_duration": f"{forecast_duration:.3f}s",
        "total_cost": f"${TOTAL_COST:.6f}",
        "prediction": result.get("prediction"),
        "event_id": result.get("event_id")
    })
    log_info("=" * 80)

    return result


def agent_main(event_data: dict) -> dict:
    """
    Entry point for the forecasting agent.

    Args:
        event_data: Event information dict

    Returns:
        dict with keys: event_id, prediction, reasoning
    """
    # Initialize desearch if available (after logging functions are defined)
    global desearch
    if DESEARCH_AVAILABLE and DESEARCH_API_KEY and desearch is None:
        desearch = Desearch(DESEARCH_API_KEY)
        log_info("Desearch library initialized", {"api_key_set": True})
    elif DESEARCH_AVAILABLE and desearch is None:
        log_warning("Desearch library available but API key not set. Will use HTTP API.")
    elif not DESEARCH_AVAILABLE:
        log_warning("Desearch library not available. Will use HTTP API.")
    
    main_start = time.time()
    log_info("\n" + "=" * 80)
    log_info("Agent main entry point called")
    
    try:
        event = AgentData.model_validate(event_data)
        log_info("Event data validated", {
            "event_id": event.event_id,
            "title": event.title,
            "description_length": len(event.description),
            "metadata_keys": list(event.metadata.keys()) if event.metadata else []
        })
    except Exception as e:
        log_error("Failed to validate event data", e)
        raise
    
    result = asyncio.run(run_agent(event))
    
    main_duration = time.time() - main_start
    log_info("Agent main completed", {
        "total_duration": f"{main_duration:.2f}s",
        "result_keys": list(result.keys()) if result else []
    })
    
    return result
