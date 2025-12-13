import asyncio
import os
import random
import time
from datetime import datetime

import httpx
from pydantic import BaseModel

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

# Global cost tracking
TOTAL_COST = 0.0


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


def build_forecast_messages(event: AgentData, context: str) -> list[dict]:
    """Build LLM messages for forecasting."""
    cutoff_date = event.cutoff.strftime("%Y-%m-%d %H:%M UTC")

    system_prompt = """You are an expert forecaster specializing in probabilistic predictions.
Your task is to estimate the likelihood of binary events (YES/NO outcomes).

Key principles:
- Consider base rates and historical precedents
- Weigh evidence quality and recency
- Account for uncertainty and missing information
- Avoid extreme predictions (0 or 1) unless evidence is overwhelming
- Use the full probability range: 0.0 (impossible) to 1.0 (certain)"""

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
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{CHUTES_URL}/status")
            response.raise_for_status()

            chutes_statuses = [ChuteModelStatus.model_validate(item) for item in response.json()]
            filtered_chutes = [
                chute for chute in chutes_statuses if chute.active_instance_count >= min_instances
            ]
            return filtered_chutes

    except Exception as e:
        print(f"[WARNING] Failed to fetch chutes status: {e}")
        return []


def get_available_models(all_models: list[str], active_chutes: list[ChuteModelStatus]) -> list[str]:
    active_names = {chute.name for chute in active_chutes}
    available = [model for model in all_models if model in active_names]

    if available:
        print(f"[INFO] Available models: {available}")
    else:
        print("[WARNING] No preferred models available. Will try all from list.")
        available = all_models  # Fallback: try anyway

    return available


async def retry_with_backoff(func, max_retries: int = MAX_RETRIES):
    for attempt in range(max_retries):
        try:
            return await func()
        except httpx.TimeoutException as e:
            if attempt < max_retries - 1:
                delay = BASE_BACKOFF ** (attempt + 1)
                print(f"[RETRY] Timeout, retrying in {delay}s...")
                await asyncio.sleep(delay)
            else:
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
                    
                    print(f"[RETRY] Rate limited (429), retrying in {delay:.1f}s (attempt {attempt + 1}/{max_retries})...")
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

def build_web_search_query(event: AgentData) -> str:
    """
    Build optimized search query for web search from event data.
    Extracts key terms from title and description for better search results.
    """
    # Start with the event title as primary query
    query = event.title.strip()
    
    # Extract key terms from description if available
    if event.description:
        # Remove common stop words and extract meaningful terms
        # Common stop words that are rarely meaningful in search queries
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

async def research_with_web_search(event: AgentData) -> str:
    """
    Research event using web search endpoint.
    Returns aggregated search results as context string.
    """
    global TOTAL_COST
    print("[PHASE 1] Researching event via Web Search...")

    try:
        async def web_search_call():
            async with httpx.AsyncClient(timeout=30.0) as client:
                query = build_web_search_query(event)
                payload = {
                    "query": query,
                    "count": 10,  # Number of search results to fetch
                    "run_id": RUN_ID,
                }
                print(f"[PHASE 1] Web search query: {query[:100]}...")
                response = await client.post(
                    f"{DESEARCH_URL}/web/search",
                    json=payload
                )
                response.raise_for_status()
                return response.json()

        result = await retry_with_backoff(web_search_call)
        
        if not result or not result.get("results"):
            print("[PHASE 1] Empty response or no results from web search")
            return ""

        # Extract context from response
        # Expected response format: {"results": [...], "cost": 0.0}
        results = result.get("results", [])
        cost = result.get("cost", 0.0)
        TOTAL_COST += cost

        # Aggregate search results into context with better formatting
        context_parts = []
        for idx, item in enumerate(results[:10], 1):  # Limit to 10 results
            title = item.get("title", "").strip()
            snippet = (item.get("snippet", "") or item.get("description", "")).strip()
            url = item.get("url", "").strip()
            
            if snippet and title:
                # Format: Title, snippet, and source URL
                formatted_result = f"--- Result {idx} ---\nTitle: {title}\nContent: {snippet}"
                if url:
                    formatted_result += f"\nSource: {url}"
                formatted_result += "\n"
                context_parts.append(formatted_result)

        context = "\n".join(context_parts)
        
        if context:
            context = context[:5000]  # Limit size
            preview = context[:300].replace("\n", " ")
            print(f"[PHASE 1] ✓ Web search complete")
            print(f"[PHASE 1]   Results found: {len(results)}")
            print(f"[PHASE 1]   Context length: {len(context)} chars")
            print(f"[PHASE 1]   Preview: {preview}...")
        else:
            print("[PHASE 1] ✗ No results from web search")

        print(f"[PHASE 1] Cost: ${cost:.6f} | Total: ${TOTAL_COST:.6f}")

        return context

    except httpx.HTTPStatusError as e:
        print(f"[PHASE 1] Web search HTTP error {e.response.status_code}: {e}")
        return ""
    except httpx.TimeoutException as e:
        print(f"[PHASE 1] Web search timeout: {e}")
        return ""
    except Exception as e:
        print(f"[PHASE 1] Web search failed: {type(e).__name__}: {e}. Continuing without context.")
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
    async with httpx.AsyncClient(timeout=45.0) as client:
        payload = {
            "model": model,
            "messages": messages,
            "run_id": RUN_ID,
        }  # Must ALWAYS include RUN_ID on body
        response = await client.post(
            f"{CHUTES_URL}/chat/completions",
            json=payload,
        )
        response.raise_for_status()

        data = response.json()
        content = data["choices"][0]["message"]["content"]
        cost = data.get("cost", 0.0)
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
    print("[PHASE 2] Generating forecast with LLM...")

    messages = build_forecast_messages(event, context)

    # Track if all models failed due to rate limits
    all_rate_limited = True
    
    # Try each available model in order
    for i, model in enumerate(available_models):
        print(f"[PHASE 2] Trying model {i+1}/{len(available_models)}: {model}")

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

                print(f"[PHASE 2] Success with {model}: prediction={prediction}")
                print(f"[PHASE 2] Cost: ${cost:.6f} | Total: ${TOTAL_COST:.6f}")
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

    # Check which models are available
    active_chutes = await fetch_chutes_active_models(min_instances=MIN_INSTANCES)
    available_models = get_available_models(LLMS, active_chutes)

    if not available_models:
        print("[WARNING] No models available. Will attempt with preferred list anyway.")
        available_models = LLMS

    # Phase 1: Research (using configured method with fallback)
    print(f"[AGENT] Research method: {RESEARCH_METHOD}")
    print(f"[AGENT] Event: {event.title[:80]}...")
    context = await research_event_with_fallback(event, method=RESEARCH_METHOD)
    
    if context:
        print(f"[AGENT] ✓ Research phase complete ({len(context)} chars of context)")
    else:
        print(f"[AGENT] ⚠ Research phase completed with no context (will proceed with event description only)")

    # Phase 2: Forecast
    result = await forecast_with_llm(event, context, available_models)

    elapsed = time.time() - start_time
    print(f"[AGENT] Complete in {elapsed:.2f}s")
    print(f"[AGENT] Total run cost: ${TOTAL_COST:.6f}")

    return result


def agent_main(event_data: dict) -> dict:
    """
    Entry point for the forecasting agent.

    Args:
        event_data: Event information dict

    Returns:
        dict with keys: event_id, prediction, reasoning
    """
    event = AgentData.model_validate(event_data)
    print(f"\n[AGENT] Running forecast for event: {event.event_id}")
    print(f"[AGENT] Title: {event.title}")

    return asyncio.run(run_agent(event))
