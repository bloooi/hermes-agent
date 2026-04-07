#!/usr/bin/env python3
"""
Herplexity Tool -- Multi-Agent Parallel Search

Perplexity-style deep search using DuckDuckGo + Scrapling with a
2-coordinator × 3-worker architecture for maximum throughput.

Architecture:
    herplexity_search(query)
        │
        ├─ LLM: decompose query → 6 sub-queries (2 themes × 3 angles)
        │
        ├─ Coordinator A (Thread)           Coordinator B (Thread)
        │   ├─ Worker 1: ddg → scrape       ├─ Worker 4: ddg → scrape
        │   ├─ Worker 2: ddg → scrape       ├─ Worker 5: ddg → scrape
        │   └─ Worker 3: ddg → scrape       └─ Worker 6: ddg → scrape
        │   └─ LLM: aggregate               └─ LLM: aggregate
        │
        └─ Final LLM: synthesize both coordinator results

Each worker:
  1. Searches DuckDuckGo with its sub-query
  2. Picks top URLs from results
  3. Extracts content via Scrapling (Fetcher for speed)
  4. Returns structured {query, results, extracted_content}

Dependencies: ddgs, scrapling
"""

import asyncio
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

from agent.auxiliary_client import async_call_llm, extract_content_or_reasoning
from tools.debug_helpers import DebugSession

logger = logging.getLogger(__name__)

_debug = DebugSession("herplexity", env_var="HERPLEXITY_DEBUG")

# ─── Configuration ───────────────────────────────────────────────────────────

MAX_COORDINATORS = 2
WORKERS_PER_COORDINATOR = 3
DDG_RESULTS_PER_WORKER = 5
SCRAPE_TOP_N_URLS = 3          # Extract content from top N search results
SCRAPE_MAX_CHARS = 4000        # Max chars per extracted page
SCRAPE_TIMEOUT_SECONDS = 10    # Per-page scrape timeout
TOTAL_TIMEOUT_SECONDS = 120    # Overall timeout for entire search

# LLM settings for decomposition / aggregation / synthesis
LLM_TEMPERATURE = 0.3
LLM_MAX_TOKENS = 2048
SYNTHESIS_MAX_TOKENS = 4096


# ─── Worker: DDG Search + Scrapling Extract ──────────────────────────────────

def _ddg_search(query: str, max_results: int = DDG_RESULTS_PER_WORKER) -> List[Dict[str, str]]:
    """Search DuckDuckGo and return list of {title, href, body}."""
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        try:
            from ddgs import DDGS
        except ImportError:
            logger.error("ddgs package not installed. Run: pip install ddgs")
            return []

    results = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append({
                    "title": r.get("title", ""),
                    "href": r.get("href", ""),
                    "body": r.get("body", ""),
                })
    except Exception as e:
        logger.warning("DDG search failed for '%s': %s", query, e)
    return results


def _scrape_url(url: str, timeout: int = SCRAPE_TIMEOUT_SECONDS) -> str:
    """Extract text content from a URL using Scrapling Fetcher."""
    try:
        from scrapling.fetchers import Fetcher
    except ImportError:
        logger.error("scrapling not installed. Run: pip install scrapling")
        return ""

    try:
        page = Fetcher.get(url, timeout=timeout, stealthy_headers=True)
        # Try common content selectors, fall back to body
        for selector in ['article', 'main', '.content', '#content', 'body']:
            texts = page.css(f'{selector} *::text').getall()
            if texts:
                content = ' '.join(t.strip() for t in texts if t.strip())
                if len(content) > 200:  # Meaningful content threshold
                    return content[:SCRAPE_MAX_CHARS]
        # Fallback: all body text
        all_text = page.css('body *::text').getall()
        content = ' '.join(t.strip() for t in all_text if t.strip())
        return content[:SCRAPE_MAX_CHARS]
    except Exception as e:
        logger.debug("Scrape failed for %s: %s", url, e)
        return ""


def _run_worker(worker_index: int, sub_query: str, progress_cb=None) -> Dict[str, Any]:
    """Single search worker: DDG search → Scrapling extract → return results."""
    worker_start = time.monotonic()

    if progress_cb:
        progress_cb(f"worker_{worker_index}", f"🔍 Searching: {sub_query[:40]}...")

    # Step 1: DuckDuckGo search
    search_results = _ddg_search(sub_query)

    if progress_cb:
        progress_cb(f"worker_{worker_index}", f"📄 Found {len(search_results)} results, extracting...")

    # Step 2: Extract content from top URLs
    extracted = []
    urls_to_scrape = [r["href"] for r in search_results[:SCRAPE_TOP_N_URLS] if r.get("href")]

    for url in urls_to_scrape:
        content = _scrape_url(url)
        if content:
            extracted.append({
                "url": url,
                "title": next((r["title"] for r in search_results if r["href"] == url), ""),
                "content": content,
            })

    duration = round(time.monotonic() - worker_start, 2)

    return {
        "worker_index": worker_index,
        "sub_query": sub_query,
        "search_results": search_results,
        "extracted_content": extracted,
        "duration_seconds": duration,
    }


# ─── Coordinator: Manages 3 Workers + Aggregates ────────────────────────────

def _run_coordinator(
    coord_index: int,
    sub_queries: List[str],
    event_loop: asyncio.AbstractEventLoop,
    progress_cb=None,
) -> Dict[str, Any]:
    """Run WORKERS_PER_COORDINATOR workers in parallel and aggregate results."""
    coord_start = time.monotonic()
    worker_results = []

    # Run workers in parallel
    with ThreadPoolExecutor(max_workers=WORKERS_PER_COORDINATOR) as executor:
        futures = {}
        for i, sq in enumerate(sub_queries):
            worker_idx = coord_index * WORKERS_PER_COORDINATOR + i
            future = executor.submit(_run_worker, worker_idx, sq, progress_cb)
            futures[future] = worker_idx

        for future in as_completed(futures):
            try:
                result = future.result()
                worker_results.append(result)
            except Exception as e:
                idx = futures[future]
                logger.warning("Worker %d failed: %s", idx, e)
                worker_results.append({
                    "worker_index": idx,
                    "sub_query": sub_queries[idx % len(sub_queries)],
                    "search_results": [],
                    "extracted_content": [],
                    "error": str(e),
                })

    worker_results.sort(key=lambda r: r["worker_index"])

    # Aggregate via LLM
    aggregation = _sync_aggregate(coord_index, worker_results, event_loop)

    duration = round(time.monotonic() - coord_start, 2)

    return {
        "coordinator_index": coord_index,
        "worker_results": worker_results,
        "aggregation": aggregation,
        "duration_seconds": duration,
    }


def _sync_aggregate(coord_index: int, worker_results: List[Dict], loop: asyncio.AbstractEventLoop) -> str:
    """Run async aggregation LLM call from a sync context."""
    future = asyncio.run_coroutine_threadsafe(
        _aggregate_worker_results(coord_index, worker_results),
        loop,
    )
    try:
        return future.result(timeout=60)
    except Exception as e:
        logger.warning("Coordinator %d aggregation failed: %s", coord_index, e)
        # Fallback: concatenate snippets
        snippets = []
        for wr in worker_results:
            for ext in wr.get("extracted_content", []):
                snippets.append(f"[{ext['title']}] {ext['content'][:500]}")
        return "\n\n".join(snippets) if snippets else "Aggregation failed."


async def _aggregate_worker_results(coord_index: int, worker_results: List[Dict]) -> str:
    """LLM call to aggregate a coordinator's worker results."""
    # Build context from worker results
    context_parts = []
    for wr in worker_results:
        part = f"### Sub-query: {wr['sub_query']}\n"
        for ext in wr.get("extracted_content", []):
            part += f"\n**{ext['title']}** ({ext['url']})\n{ext['content'][:1500]}\n"
        if not wr.get("extracted_content"):
            # Use search snippets as fallback
            for sr in wr.get("search_results", [])[:3]:
                part += f"\n- {sr['title']}: {sr['body']}\n"
        context_parts.append(part)

    context = "\n---\n".join(context_parts)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a research coordinator. Synthesize the search results below into "
                "a coherent, well-structured summary. Preserve key facts, statistics, and "
                "source URLs. Remove duplicates. Highlight the most important findings."
            ),
        },
        {
            "role": "user",
            "content": f"Synthesize these search results:\n\n{context}",
        },
    ]

    response = await async_call_llm(
        task="herplexity_aggregate",
        messages=messages,
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS,
    )

    return extract_content_or_reasoning(response)


# ─── Query Decomposition ────────────────────────────────────────────────────

async def _decompose_query(query: str) -> List[str]:
    """Use LLM to decompose a query into 6 sub-queries (2 themes × 3 angles)."""
    messages = [
        {
            "role": "system",
            "content": (
                "You are a search query decomposer. Given a user question, generate "
                "exactly 6 diverse search sub-queries that together would comprehensively "
                "answer the question. Organize as 2 themes × 3 angles per theme.\n\n"
                "Rules:\n"
                "- Each sub-query should target different aspects or perspectives\n"
                "- Use specific, searchable terms (not vague phrases)\n"
                "- Include both broad and specific queries\n"
                "- If the query is in Korean, generate Korean sub-queries\n\n"
                "Return ONLY a JSON array of 6 strings, nothing else.\n"
                'Example: ["query1", "query2", "query3", "query4", "query5", "query6"]'
            ),
        },
        {
            "role": "user",
            "content": query,
        },
    ]

    try:
        response = await async_call_llm(
            task="herplexity_decompose",
            messages=messages,
            temperature=LLM_TEMPERATURE,
            max_tokens=512,
        )
        content = extract_content_or_reasoning(response)

        # Parse JSON array from response
        # Handle markdown code blocks
        content = content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

        sub_queries = json.loads(content)
        if isinstance(sub_queries, list) and len(sub_queries) >= 6:
            return sub_queries[:6]
        elif isinstance(sub_queries, list) and sub_queries:
            # Pad to 6 if fewer returned
            while len(sub_queries) < 6:
                sub_queries.append(f"{query} {len(sub_queries) + 1}")
            return sub_queries[:6]
    except Exception as e:
        logger.warning("Query decomposition failed: %s. Using fallback.", e)

    # Fallback: generate simple variations
    return [
        query,
        f"{query} 최신 정보",
        f"{query} 장단점",
        f"{query} 비교 분석",
        f"{query} 사례",
        f"{query} 전문가 의견",
    ]


# ─── Final Synthesis ─────────────────────────────────────────────────────────

async def _final_synthesis(query: str, coordinator_results: List[Dict]) -> str:
    """Final LLM call to synthesize both coordinator aggregations into answer."""
    parts = []
    sources = []
    for cr in coordinator_results:
        parts.append(cr.get("aggregation", ""))
        # Collect all source URLs
        for wr in cr.get("worker_results", []):
            for ext in wr.get("extracted_content", []):
                if ext.get("url") and ext["url"] not in sources:
                    sources.append(ext["url"])

    combined = "\n\n---\n\n".join(parts)
    source_list = "\n".join(f"- {url}" for url in sources[:15])

    messages = [
        {
            "role": "system",
            "content": (
                "You are Herplexity, a deep research assistant. Synthesize the research "
                "findings below into a comprehensive, well-structured answer. Follow these rules:\n\n"
                "1. Start with a direct, concise answer to the question\n"
                "2. Expand with detailed findings organized by theme\n"
                "3. Include specific facts, numbers, and quotes where available\n"
                "4. Note any conflicting information across sources\n"
                "5. End with a 'Sources' section listing the reference URLs\n"
                "6. Match the language of the user's question (Korean → Korean, English → English)\n"
                "7. Be thorough but avoid repetition"
            ),
        },
        {
            "role": "user",
            "content": (
                f"**Question:** {query}\n\n"
                f"**Research Findings:**\n\n{combined}\n\n"
                f"**Sources:**\n{source_list}"
            ),
        },
    ]

    response = await async_call_llm(
        task="herplexity_synthesis",
        messages=messages,
        temperature=LLM_TEMPERATURE,
        max_tokens=SYNTHESIS_MAX_TOKENS,
    )

    return extract_content_or_reasoning(response)


# ─── Main Entry Point ────────────────────────────────────────────────────────

async def herplexity_search(query: str, parent_agent=None) -> str:
    """
    Herplexity deep search: parallel multi-agent web research.

    2 coordinators × 3 workers = 6 parallel search streams,
    aggregated and synthesized into a comprehensive answer.

    Args:
        query: The user's search question
        parent_agent: Optional parent agent for progress callbacks

    Returns:
        JSON string with the synthesized answer and metadata
    """
    overall_start = time.monotonic()

    progress_cb = getattr(parent_agent, 'tool_progress_callback', None) if parent_agent else None

    if progress_cb:
        progress_cb("herplexity", "🧠 Decomposing query into sub-queries...")

    # Step 1: Decompose query into 6 sub-queries
    sub_queries = await _decompose_query(query)

    if progress_cb:
        progress_cb("herplexity", f"🔀 Launching {MAX_COORDINATORS} coordinators × {WORKERS_PER_COORDINATOR} workers...")

    # Step 2: Split sub-queries between 2 coordinators
    group_a = sub_queries[:WORKERS_PER_COORDINATOR]
    group_b = sub_queries[WORKERS_PER_COORDINATOR:]

    # Get the running event loop for async LLM calls from coordinator threads
    loop = asyncio.get_event_loop()

    # Step 3: Run 2 coordinators in parallel
    coordinator_results = []
    with ThreadPoolExecutor(max_workers=MAX_COORDINATORS) as executor:
        futures = {
            executor.submit(_run_coordinator, 0, group_a, loop, progress_cb): 0,
            executor.submit(_run_coordinator, 1, group_b, loop, progress_cb): 1,
        }
        for future in as_completed(futures):
            try:
                result = future.result(timeout=TOTAL_TIMEOUT_SECONDS)
                coordinator_results.append(result)
            except Exception as e:
                idx = futures[future]
                logger.warning("Coordinator %d failed: %s", idx, e)
                coordinator_results.append({
                    "coordinator_index": idx,
                    "worker_results": [],
                    "aggregation": f"Coordinator {idx} failed: {e}",
                    "duration_seconds": 0,
                })

    coordinator_results.sort(key=lambda r: r["coordinator_index"])

    if progress_cb:
        progress_cb("herplexity", "✨ Synthesizing final answer...")

    # Step 4: Final synthesis
    final_answer = await _final_synthesis(query, coordinator_results)

    total_duration = round(time.monotonic() - overall_start, 2)

    # Collect stats
    total_searches = sum(
        len(wr.get("search_results", []))
        for cr in coordinator_results
        for wr in cr.get("worker_results", [])
    )
    total_extractions = sum(
        len(wr.get("extracted_content", []))
        for cr in coordinator_results
        for wr in cr.get("worker_results", [])
    )
    all_sources = []
    for cr in coordinator_results:
        for wr in cr.get("worker_results", []):
            for ext in wr.get("extracted_content", []):
                if ext.get("url"):
                    all_sources.append({"title": ext["title"], "url": ext["url"]})

    result = {
        "answer": final_answer,
        "sub_queries": sub_queries,
        "sources": all_sources,
        "stats": {
            "total_searches": total_searches,
            "total_extractions": total_extractions,
            "coordinators": MAX_COORDINATORS,
            "workers": MAX_COORDINATORS * WORKERS_PER_COORDINATOR,
            "total_duration_seconds": total_duration,
        },
    }

    _debug.log_call("herplexity_search", {
        "query": query,
        "sub_queries": sub_queries,
        "stats": result["stats"],
    })
    _debug.save()

    return json.dumps(result, ensure_ascii=False)


# Sync wrapper for tool registry (handles async internally)
def _herplexity_search_sync(query: str, parent_agent=None) -> str:
    """Synchronous wrapper for herplexity_search."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        # Already in an async context — schedule as task
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            return pool.submit(
                asyncio.run, herplexity_search(query, parent_agent)
            ).result(timeout=TOTAL_TIMEOUT_SECONDS + 30)
    else:
        return asyncio.run(herplexity_search(query, parent_agent))


# ─── Availability Check ─────────────────────────────────────────────────────

def check_herplexity_requirements() -> bool:
    """Check if ddgs and scrapling are available."""
    try:
        try:
            from duckduckgo_search import DDGS
        except ImportError:
            from ddgs import DDGS
        from scrapling.fetchers import Fetcher
        return True
    except ImportError:
        return False


# ─── OpenAI Function-Calling Schema ─────────────────────────────────────────

HERPLEXITY_SEARCH_SCHEMA = {
    "name": "herplexity_search",
    "description": (
        "Deep web research using parallel multi-agent search. "
        "Decomposes a question into 6 sub-queries, searches them in parallel "
        "using 2 coordinators × 3 workers (DuckDuckGo + Scrapling), "
        "then synthesizes a comprehensive answer with sources.\n\n"
        "WHEN TO USE:\n"
        "- Complex questions requiring multi-faceted research\n"
        "- Questions where breadth of coverage matters\n"
        "- When you need a comprehensive answer with multiple sources\n"
        "- Research tasks, fact-finding, comparisons, analysis\n\n"
        "WHEN NOT TO USE:\n"
        "- Simple factual lookups (use web_search instead)\n"
        "- URL-specific content extraction (use web_extract)\n"
        "- Non-search tasks\n\n"
        "Returns a JSON object with 'answer' (synthesized text), "
        "'sub_queries' (what was searched), 'sources' (URLs), and 'stats'."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "The research question to investigate. Be specific and descriptive. "
                    "The query will be automatically decomposed into 6 diverse sub-queries "
                    "for parallel search."
                ),
            },
        },
        "required": ["query"],
    },
}


# ─── Registry ────────────────────────────────────────────────────────────────

from tools.registry import registry

registry.register(
    name="herplexity_search",
    toolset="herplexity",
    schema=HERPLEXITY_SEARCH_SCHEMA,
    handler=lambda args, **kw: _herplexity_search_sync(
        query=args.get("query", ""),
        parent_agent=kw.get("parent_agent"),
    ),
    check_fn=check_herplexity_requirements,
    emoji="🔮",
)
