#!/usr/bin/env python3
"""
Herplexity Tool -- Background Deep Search Launcher

Launches an independent Python process for deep web research using
DuckDuckGo + Scrapling, then delivers results via Discord Webhook.

Architecture:
    herplexity_search(query, search_type, max_results, workers)
        │
        └─ terminal(background=true)
            │
            └─ python3 herplexity_runner.py
                ├─ Phase 1: LLM 분해 (1회) → N개 서브쿼리
                ├─ Phase 2: 검색 워커 N개 병렬
                │   ├─ DDG 검색 (text/news/images/videos)
                │   └─ Scrapling 추출 (text/news만)
                ├─ Phase 3: LLM 종합 (1회) → 최종 답변
                └─ Phase 4: Discord Webhook으로 결과 전송

API 소모: 최대 2회 (분해 1회 + 종합 1회)
웹 검색 API: 0원 (ddgs + Scrapling CLI)

Dependencies: ddgs, scrapling, httpx
"""

import json
import logging
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

# ─── Configuration ───────────────────────────────────────────────────────────

VALID_SEARCH_TYPES = ("text", "news", "images", "videos")
DEFAULT_SEARCH_TYPE = "text"
DEFAULT_MAX_RESULTS = 20
DEFAULT_WORKERS = 3
MAX_WORKERS = 6
DEFAULT_WEBHOOK_ENV_VAR = "HERMES_HERPLEXITY_WEBHOOK_URL"
DEFAULT_PYTHON_ENV_VAR = "HERMES_HERPLEXITY_PYTHON"

# Runner 스크립트 경로 (도구와 함께 배포)
_RUNNER_PATH = Path(__file__).parent / "herplexity_runner.py"

# 결과 저장 디렉토리
_RESULTS_DIR = get_hermes_home() / "herplexity_results"


def _resolve_default_webhook_url() -> str:
    """Resolve the default Discord webhook URL from environment only."""
    return os.getenv(DEFAULT_WEBHOOK_ENV_VAR, "").strip()


def _resolve_runner_python() -> str:
    """Use the current venv/interpreter when available to avoid system Python drift."""
    explicit = os.getenv(DEFAULT_PYTHON_ENV_VAR, "").strip()
    if explicit:
        return explicit

    venv = os.getenv("VIRTUAL_ENV", "").strip()
    if venv:
        candidate = Path(venv) / "bin" / "python"
        if candidate.exists():
            return str(candidate)

    if sys.executable:
        return sys.executable

    return "python3"


# ─── Availability Check ─────────────────────────────────────────────────────

def check_herplexity_requirements() -> bool:
    """Check if ddgs and scrapling are available."""
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS
        from scrapling.fetchers import Fetcher
        return True
    except ImportError:
        return False


# ─── Main Tool Function ──────────────────────────────────────────────────────

def herplexity_search(
    query: str,
    search_type: str = DEFAULT_SEARCH_TYPE,
    max_results: int = DEFAULT_MAX_RESULTS,
    workers: int = DEFAULT_WORKERS,
    webhook_url: Optional[str] = None,
    parent_agent=None,
) -> str:
    """
    Launch background deep search.

    Args:
        query: 검색 질문
        search_type: 검색 타입 (text, news, images, videos)
        max_results: DDG 검색 결과 수 (기본 20, 최대 50)
        workers: 병렬 워커 수 (기본 3, 최대 6)
        webhook_url: 결과 전송용 Discord Webhook URL (옵션)

    Returns:
        JSON with job_id and status
    """
    # Validate inputs
    if search_type not in VALID_SEARCH_TYPES:
        return json.dumps({
            "error": f"Invalid search_type: {search_type}. Must be one of {VALID_SEARCH_TYPES}",
        }, ensure_ascii=False)

    workers = min(max(workers, 1), MAX_WORKERS)
    max_results = min(max(max_results, 5), 50)

    # Generate job ID
    job_id = f"hp_{uuid.uuid4().hex[:8]}"

    # Create results directory
    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_file = str(_RESULTS_DIR / f"{job_id}.json")

    # Resolve API credentials — priority:
    # 1. parent_agent (Gateway injects via resolve_runtime_provider)
    # 2. Environment variable
    # 3. ~/.hermes/.env file
    api_key = ""
    base_url = "http://localhost:11434/v1"
    model = "gemma4:latest"

    # Local Ollama — no API key needed, use dummy key for OpenAI client compat
    api_key = "ollama"

    # Build runner command
    runner_python = _resolve_runner_python()
    cmd_parts = [
        runner_python, str(_RUNNER_PATH),
        "--query", query,
        "--job-id", job_id,
        "--api-key", api_key,
        "--base-url", base_url,
        "--model", model,
        "--search-type", search_type,
        "--max-results", str(max_results),
        "--workers", str(workers),
        "--output-file", output_file,
    ]

    resolved_webhook_url = (webhook_url or _resolve_default_webhook_url()).strip()
    if resolved_webhook_url:
        # Append Discord thread_id so results go to the right thread
        thread_id = os.getenv("HERMES_SESSION_THREAD_ID", "")
        if thread_id:
            resolved_webhook_url = f"{resolved_webhook_url}?thread_id={thread_id}"
        cmd_parts.extend(["--webhook-url", resolved_webhook_url])

    import shlex
    cmd = " ".join(shlex.quote(part) for part in cmd_parts)
    logger.info("Herplexity job %s launched: %s", job_id, query[:80])

    # ─── 실행 방법: terminal_tool 호출 ───
    # parent_agent가 있으면 parent_agent.run_terminal() 사용
    # 없으면 registry를 통해 terminal 툴 호출
    try:
        from tools.registry import registry

        result = registry.dispatch(
            "terminal",
            {
                "command": cmd,
                "background": True,
                "timeout": 600,
            },
        )
        result_data = json.loads(result) if isinstance(result, str) else result
        session_id = result_data.get("session_id", "")

        delivery_line = (
            "검색이 완료되면 Discord webhook으로 결과가 전송됩니다."
            if resolved_webhook_url
            else "webhook이 설정되지 않아 결과는 결과 파일에만 저장됩니다."
        )
        status = (
            f"✅ Herplexity 검색 시작됨\n\n"
            f"🔍 쿼리: `{query}`\n"
            f"📊 타입: {search_type} | 워커: {workers}개 | 결과: {max_results}개\n"
            f"🆔 Job ID: `{job_id}`\n"
            f"📁 결과: `{output_file}`\n\n"
            f"{delivery_line}\n"
            f"상태 확인: `herplexity_status({job_id!r})`"
        )

        if session_id:
            status += f"\n🔄 프로세스: `{session_id}`"

        return json.dumps({
            "status": "started",
            "job_id": job_id,
            "session_id": session_id,
            "query": query,
            "search_type": search_type,
            "workers": workers,
            "max_results": max_results,
            "output_file": output_file,
            "message": status,
        }, ensure_ascii=False)

    except Exception as e:
        logger.error("Herplexity launch failed: %s", e, exc_info=True)
        return json.dumps({
            "status": "error",
            "error": str(e),
            "job_id": job_id,
        }, ensure_ascii=False)


def herplexity_status(job_id: str) -> str:
    """
    Check status of a Herplexity job.

    Args:
        job_id: The job ID from herplexity_search
    """
    result_file = _RESULTS_DIR / f"{job_id}.json"

    if not result_file.exists():
        # Check if it's still running in process registry
        try:
            from tools.registry import registry
            pr_result = registry.dispatch("process", {"action": "list"})
            pr_data = json.loads(pr_result) if isinstance(pr_result, str) else pr_result
            processes = pr_data.get("processes", [])
            for p in processes:
                cmd = p.get("command", "")
                if job_id in cmd and "herplexity" in cmd:
                    return json.dumps({
                        "status": "running",
                        "job_id": job_id,
                        "process": p,
                        "message": f"⏳ Job {job_id} 실행 중...",
                    }, ensure_ascii=False)
        except Exception:
            pass

        return json.dumps({
            "status": "not_found",
            "job_id": job_id,
            "message": f"❌ Job {job_id} 을 찾을 수 없습니다.",
        }, ensure_ascii=False)

    try:
        with open(result_file) as f:
            data = json.load(f)

        if "error" in data:
            return json.dumps({
                "status": "error",
                "job_id": job_id,
                "error": data["error"],
                "message": f"❌ Job {job_id} 실패: {data['error']}",
            }, ensure_ascii=False)

        answer = data.get("answer", "")[:500]
        stats = data.get("stats", {})
        total_searches = stats.get("total_searches", 0)
        if total_searches == 0:
            return json.dumps({
                "status": "completed_empty",
                "job_id": job_id,
                "query": stats.get("query", ""),
                "sub_queries": stats.get("sub_queries", []),
                "total_searches": total_searches,
                "total_duration_seconds": stats.get("total_duration_seconds", 0),
                "answer_preview": answer,
                "message": (
                    f"⚠️ Job {job_id} 완료됐지만 검색 결과가 없습니다.\n\n"
                    f"검색: 0개 | 시간: {stats.get('total_duration_seconds', 0):.1f}초"
                ),
            }, ensure_ascii=False)

        return json.dumps({
            "status": "completed",
            "job_id": job_id,
            "query": stats.get("query", ""),
            "sub_queries": stats.get("sub_queries", []),
            "total_searches": total_searches,
            "total_duration_seconds": stats.get("total_duration_seconds", 0),
            "answer_preview": answer,
            "message": f"✅ Job {job_id} 완료\n\n검색: {total_searches}개 |\n시간: {stats.get('total_duration_seconds', 0):.1f}초",
        }, ensure_ascii=False)

    except Exception as e:
        return json.dumps({
            "status": "error",
            "job_id": job_id,
            "error": str(e),
            "message": f"❌ Job {job_id} 결과 읽기 실패: {e}",
        }, ensure_ascii=False)


# ─── OpenAI Function-Calling Schemas ─────────────────────────────────────────

HERPLEXITY_SEARCH_SCHEMA = {
    "name": "herplexity_search",
    "description": (
        "Launch background deep web research using DuckDuckGo + Scrapling. "
        "Decomposes a question into sub-queries, searches them in parallel, "
        "synthesizes an answer, and delivers it via Discord webhook.\n\n"
        "The main agent returns immediately and can continue other work. "
        "Results are delivered directly to the user's chat.\n\n"
        "SEARCH TYPES:\n"
        "- 'text': Standard web page search + content extraction (default)\n"
        "- 'news': Latest news articles\n"
        "- 'images': Image search (returns image URLs and descriptions)\n"
        "- 'videos': Video search (returns video URLs and summaries)\n\n"
        "WHEN TO USE:\n"
        "- Complex multi-faceted research questions\n"
        "- Breaking news monitoring\n"
        "- Finding product images or reference photos\n"
        "- Locating tutorial/review videos\n\n"
        "WHEN NOT TO USE:\n"
        "- Simple factual lookups (use existing search tools)\n"
        "- Non-search tasks"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "The research question. Be specific and descriptive. "
                    "The query will be automatically decomposed into sub-queries "
                    "for parallel search."
                ),
            },
            "search_type": {
                "type": "string",
                "enum": ["text", "news", "images", "videos"],
                "description": (
                    "DuckDuckGo search type. 'text' for general web pages, "
                    "'news' for latest news, 'images' for photos/diagrams, "
                    "'videos' for video content. Default: 'text'."
                ),
                "default": "text",
            },
            "max_results": {
                "type": "integer",
                "description": (
                    "Number of DuckDuckGo results per sub-query. "
                    "Default: 20, Max: 50. More results = more thorough but slower."
                ),
                "default": 20,
            },
            "workers": {
                "type": "integer",
                "description": (
                    "Number of parallel search workers. Each gets a different sub-query. "
                    "Default: 3, Max: 6."
                ),
                "default": 3,
            },
            "webhook_url": {
                "type": "string",
                "description": (
                    "Optional Discord webhook URL to deliver results to. "
                    f"If omitted, the tool uses ${DEFAULT_WEBHOOK_ENV_VAR} when available."
                ),
            },
        },
        "required": ["query"],
    },
}

HERPLEXITY_STATUS_SCHEMA = {
    "name": "herplexity_status",
    "description": (
        "Check the status of a previously launched Herplexity search job. "
        "Returns 'running', 'completed', or 'not_found'."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "job_id": {
                "type": "string",
                "description": "The job ID returned by herplexity_search (e.g., 'hp_abc12345').",
            },
        },
        "required": ["job_id"],
    },
}


# ─── Registry ────────────────────────────────────────────────────────────────

from tools.registry import registry

registry.register(
    name="herplexity_search",
    toolset="herplexity",
    schema=HERPLEXITY_SEARCH_SCHEMA,
    handler=lambda args, **kw: herplexity_search(
        query=args.get("query", ""),
        search_type=args.get("search_type", "text"),
        max_results=args.get("max_results", 20),
        workers=args.get("workers", 3),
        webhook_url=args.get("webhook_url"),
        parent_agent=kw.get("parent_agent"),
    ),
    check_fn=check_herplexity_requirements,
    emoji="🔮",
)

registry.register(
    name="herplexity_status",
    toolset="herplexity",
    schema=HERPLEXITY_STATUS_SCHEMA,
    handler=lambda args, **kw: herplexity_status(
        job_id=args.get("job_id", ""),
    ),
    check_fn=lambda: True,
    emoji="📋",
)
