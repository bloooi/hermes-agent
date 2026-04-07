#!/usr/bin/env python3
"""
Herplexity Runner -- Background Deep Search Pipeline

실행 흐름:
  1. 서브쿼리 분해 (LLM 1회, OpenRouter API 키 사용)
  2. 검색 워커 3개 병렬 실행 (ddgs 검색 20개 × 3, Scrapling 추출 상단 5개 URL)
  3. 종합 에이전트 (LLM 1회, 최종 답변 생성)
  4. Discord Webhook으로 결과 전송

호출 방법:
  python3 herplexity_runner.py --query "2025년 트렌드" --job-id "abc123" \
      --api-key "sk-..." --base-url "https://..." --model "..." \
      --webhook-url "https://discord.com/api/webhooks/..." \
      --search-type text --workers 3
"""

import argparse
import json
import logging
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("herplexity_runner")

# ─── Configuration ───────────────────────────────────────────────────────────
SCRAPE_TOP_N_URLS = 5          # 상위 N개 URL 본문 추출
SCRAPE_MAX_CHARS = 4000        # 페이지당 최대 문자수
SCRAPE_TIMEOUT_SECONDS = 10    # 페이지 스크래핑 타임아웃
TOTAL_TIMEOUT_SECONDS = 300    # 전체 파이프라인 타임아웃 (5분)
DEFAULT_WORKERS = 3            # 기본 워커 수
MAX_WORKERS = 6                # 최대 워커 수
DEFAULT_SEARCH_TYPE = "text"   # 기본 검색 타입
VALID_SEARCH_TYPES = ("text", "news", "images", "videos")

LLM_TEMPERATURE = 0.3
DECOMPOSE_MAX_TOKENS = 512
SYNTHESIS_MAX_TOKENS = 4096

LLM_MODEL = None               # CLI에서 설정
LLM_BASE_URL = None            # CLI에서 설정
LLM_API_KEY = None             # CLI에서 설정
JOB_ID = ""                    # 작업 식별자


# ─── OpenRouter API 호출 (동기) ──────────────────────────────────────────────

def _call_openrouter(messages: list, max_tokens: int) -> str:
    """Call LLM via OpenRouter API (synchronous, requests-based)."""
    import httpx

    url = f"{LLM_BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        "temperature": LLM_TEMPERATURE,
        "max_tokens": max_tokens,
    }

    with httpx.Client(timeout=120) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]


# ─── DuckDuckGo 검색 ────────────────────────────────────────────────────────

def _ddg_search(
    query: str,
    search_type: str = DEFAULT_SEARCH_TYPE,
    max_results: int = 20,
) -> List[Dict[str, str]]:
    """DuckDuckGo 검색 (text/news/images/videos)."""
    try:
        from ddgs import DDGS
    except ImportError:
        try:
            from duckduckgo_search import DDGS
        except ImportError:
            logger.error("ddgs 패키지가 없습니다: pip install ddgs")
            return []

    results = []
    max_results = min(max_results, 50)  # DDG API 최대 제한

    try:
        with DDGS() as ddgs:
            if search_type == "text":
                search_fn = ddgs.text
                key_map = lambda r: {
                    "title": r.get("title", ""),
                    "href": r.get("href", ""),
                    "body": r.get("body", ""),
                }
            elif search_type == "news":
                search_fn = ddgs.news
                key_map = lambda r: {
                    "title": r.get("title", ""),
                    "href": r.get("url", ""),
                    "body": r.get("body", ""),
                    "date": r.get("date", ""),
                    "source": r.get("source", ""),
                }
            elif search_type == "images":
                search_fn = ddgs.images
                key_map = lambda r: {
                    "title": r.get("title", ""),
                    "href": r.get("image", ""),
                    "body": r.get("source", ""),
                    "image_url": r.get("image", ""),
                }
            elif search_type == "videos":
                search_fn = ddgs.videos
                key_map = lambda r: {
                    "title": r.get("title", ""),
                    "href": r.get("content", ""),
                    "body": r.get("description", ""),
                    "video_url": r.get("content", ""),
                }
            else:
                search_fn = ddgs.text
                key_map = lambda r: {
                    "title": r.get("title", ""),
                    "href": r.get("href", ""),
                    "body": r.get("body", ""),
                }

            for r in search_fn(query, max_results=max_results):
                results.append(key_map(r))
    except Exception as e:
        logger.warning("DDG %s 검색 실패 '%s': %s", search_type, query, e)
    return results


# ─── Scrapling 페이지 추출 ────────────────────────────────────────────────────

def _scrape_url(url: str, timeout: int = SCRAPE_TIMEOUT_SECONDS) -> str:
    """Scraping으로 페이지 본문 추출."""
    try:
        from scrapling.fetchers import Fetcher
    except ImportError:
        logger.error("scrapling이 없습니다: pip install scrapling")
        return ""

    try:
        page = Fetcher.get(url, timeout=timeout, stealthy_headers=True)
        for selector in ['article', 'main', '.content', '#content', 'body']:
            texts = page.css(f'{selector} *::text').getall()
            if texts:
                content = ' '.join(t.strip() for t in texts if t.strip())
                if len(content) > 200:
                    return content[:SCRAPE_MAX_CHARS]
        all_text = page.css('body *::text').getall()
        content = ' '.join(t.strip() for t in all_text if t.strip())
        return content[:SCRAPE_MAX_CHARS]
    except Exception as e:
        logger.debug("스크래핑 실패 %s: %s", url, e)
        return ""


# ─── 워커 (개별 검색 담당) ──────────────────────────────────────────────────

def _run_worker(
    worker_index: int,
    sub_query: str,
    search_type: str,
    max_results: int,
) -> Dict[str, Any]:
    """단일 검색 워커: DDG 검색 → Scrapling 추출 → 결과 반환."""
    worker_start = time.monotonic()
    logger.info("[Worker %d] 검색 시작: %s", worker_index, sub_query)

    # Step 1: DuckDuckGo 검색
    search_results = _ddg_search(sub_query, search_type, max_results)
    logger.info("[Worker %d] 검색 결과 %d개", worker_index, len(search_results))

    # Step 2: 상위 URL 본문 추출 (텍스트/뉴스 검색만)
    extracted = []
    if search_type in ("text", "news"):
        urls_to_scrape = [r["href"] for r in search_results[:SCRAPE_TOP_N_URLS] if r.get("href")]
        for url in urls_to_scrape:
            content = _scrape_url(url)
            if content:
                extracted.append({
                    "url": url,
                    "title": next((r["title"] for r in search_results if r["href"] == url), ""),
                    "content": content,
                })
    elif search_type == "images":
        # 이미지 검색은 이미지 URL + 소스 정보만 수집
        extracted = [{
            "title": r["title"],
            "image_url": r.get("image_url", r.get("href", "")),
            "source": r["body"],
        } for r in search_results[:10]]
    elif search_type == "videos":
        # 비디오 검색은 비디오 URL + 설명 수집
        extracted = [{
            "title": r["title"],
            "video_url": r.get("video_url", r.get("href", "")),
            "description": r["body"],
        } for r in search_results[:10]]

    duration = round(time.monotonic() - worker_start, 2)
    logger.info("[Worker %d] 완료 (%.2f초, 추출 %d개)", worker_index, duration, len(extracted))

    return {
        "worker_index": worker_index,
        "sub_query": sub_query,
        "search_results": search_results,
        "extracted_content": extracted,
        "duration_seconds": duration,
    }


# ─── 서브쿼리 분해 ───────────────────────────────────────────────────────────

def _decompose_query(query: str, num_workers: int) -> List[str]:
    """LLM으로 쿼리를 N개 서브쿼리로 분해."""
    messages = [
        {
            "role": "system",
            "content": (
                f"You are a search query decomposer. Given a user question, generate "
                f"exactly {num_workers} diverse search sub-queries that together would comprehensively "
                f"answer the question.\n\n"
                "Rules:\n"
                "- Each sub-query should target different aspects or perspectives\n"
                "- Use specific, searchable terms (not vague phrases)\n"
                "- Include both broad and specific queries\n"
                "- If the query is in Korean, generate Korean sub-queries\n\n"
                "Return ONLY a JSON array of strings, nothing else.\n"
                'Example: ["query1", "query2", "query3"]'
            ),
        },
        {"role": "user", "content": query},
    ]

    try:
        content = _call_openrouter(messages, max_tokens=DECOMPOSE_MAX_TOKENS)
        content = content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

        sub_queries = json.loads(content)
        if isinstance(sub_queries, list) and sub_queries:
            return sub_queries[:num_workers]
    except Exception as e:
        logger.warning("쿼리 분해 실패: %s. 폴백 사용.", e)

    # 폴백: 단순 변형
    variations = [query]
    while len(variations) < num_workers:
        variations.append(f"{query} {'최신' if len(variations) % 2 == 1 else '상세 정보'} {len(variations) + 1}")
    return variations[:num_workers]


# ─── 최종 종합 ───────────────────────────────────────────────────────────────

def _synthesize(
    query: str,
    worker_results: List[Dict],
    search_type: str,
) -> str:
    """LLM으로 모든 워커 결과를 종합."""
    # 검색 결과 요약 생성
    context_parts = []
    for wr in worker_results:
        part = f"### Sub-query: {wr['sub_query']}\n"
        extracted = wr.get("extracted_content", [])

        if search_type in ("text", "news"):
            for ext in extracted:
                part += f"\n**{ext['title']}** ({ext['url']})\n{ext['content'][:1500]}\n"
            if not extracted:
                for sr in wr.get("search_results", [])[:10]:
                    part += f"\n- {sr['title']}: {sr['body']}\n"
        elif search_type == "images":
            for ext in extracted:
                part += f"\n- {ext['title']} ({ext['image_url']}) - Source: {ext['source']}\n"
        elif search_type == "videos":
            for ext in extracted:
                part += f"\n- {ext['title']} ({ext['video_url']}) - {ext.get('description', '')}\n"

        context_parts.append(part)

    context = "\n---\n".join(context_parts)

    # 검색 타입별 시스템 프롬프트
    if search_type == "text":
        sys_content = (
            "You are Herplexity, a deep research assistant. Synthesize the research "
            "findings below into a comprehensive, well-structured answer. Follow these rules:\n\n"
            "1. Start with a direct, concise answer to the question\n"
            "2. Expand with detailed findings organized by theme\n"
            "3. Include specific facts, numbers, and quotes where available\n"
            "4. Note any conflicting information across sources\n"
            "5. End with a 'Sources' section listing the reference URLs\n"
            "6. Match the language of the user's question (Korean → Korean, English → English)\n"
            "7. Be thorough but avoid repetition"
        )
    elif search_type == "news":
        sys_content = (
            "You are Herplexity, a news research assistant. Synthesize the latest news "
            "findings below into a well-structured summary. Follow these rules:\n\n"
            "1. Start with the most important/breaking news\n"
            "2. Organize by topic or chronologically\n"
            "3. Include source names and dates where available\n"
            "4. Note any conflicting reports\n"
            "5. End with sources list\n"
            "6. Match the language of the user's question"
        )
    elif search_type == "images":
        sys_content = (
            "You are Herplexity, an image research assistant. Summarize the image search "
            "results below. Follow these rules:\n\n"
            "1. Describe what images were found and their common themes\n"
            "2. List notable image titles and sources\n"
            "3. Include image URLs so the user can view them\n"
            "4. Match the language of the user's question"
        )
    elif search_type == "videos":
        sys_content = (
            "You are Herplexity, a video research assistant. Summarize the video search "
            "results below. Follow these rules:\n\n"
            "1. List the most relevant videos with titles and URLs\n"
            "2. Summarize what each video covers\n"
            "3. Include video URLs so the user can watch them\n"
            "4. Match the language of the user's question"
        )
    else:
        sys_content = "Summarize the search results below concisely."

    messages = [
        {"role": "system", "content": sys_content},
        {"role": "user", "content": f"**Question:** {query}\n\n**Research Findings:**\n\n{context}"},
    ]

    try:
        return _call_openrouter(messages, max_tokens=SYNTHESIS_MAX_TOKENS)
    except Exception as e:
        logger.error("종합 LLM 호출 실패: %s", e)
        return f"⚠️ 종합 단계 실패: {e}\n\n원시 검색 결과는 아래에 있습니다."


# ─── Discord Webhook 전송 ────────────────────────────────────────────────────

def _send_webhook(webhook_url: str, content: str, title: str = None):
    """Discord Webhook으로 메시지 전송."""
    import httpx

    payload = {
        "content": content,
    }

    try:
        with httpx.Client(timeout=30) as client:
            resp = client.post(webhook_url, json=payload)
            if resp.status_code in (200, 204):
                logger.info("Webhook 전송 성공")
            else:
                logger.error("Webhook 전송 실패: %d %s", resp.status_code, resp.text)
    except Exception as e:
        logger.error("Webhook 전송 오류: %s", e)


# ─── 메인 파이프라인 ──────────────────────────────────────────────────────────

def run_pipeline(
    query: str,
    job_id: str,
    webhook_url: Optional[str] = None,
    search_type: str = DEFAULT_SEARCH_TYPE,
    max_results: int = 20,
    num_workers: int = DEFAULT_WORKERS,
) -> str:
    """
    Herplexity 검색 파이프라인:
    1. 서브쿼리 분해
    2. 워커 N개 병렬 검색
    3. 종합
    4. Webhook 전송
    """
    global JOB_ID, LLM_MODEL, LLM_BASE_URL, LLM_API_KEY
    JOB_ID = job_id
    num_workers = min(max(num_workers, 1), MAX_WORKERS)

    logger.info("🔮 Herplexity 검색 시작 | job=%s | query=%s | type=%s | workers=%d",
                job_id, query, search_type, num_workers)

    overall_start = time.monotonic()

    # Phase 1: 서브쿼리 분해
    logger.info("🧠 Phase 1: 서브쿼리 분해 중...")
    sub_queries = _decompose_query(query, num_workers)
    logger.info("📋 서브쿼리: %s", sub_queries)

    # Phase 2: 워커 병렬 검색
    logger.info("🔍 Phase 2: %d개 검색 워커 병렬 실행 중...", num_workers)
    worker_results = []

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {}
        for i, sq in enumerate(sub_queries):
            future = executor.submit(_run_worker, i, sq, search_type, max_results)
            futures[future] = i

        for future in as_completed(futures):
            try:
                result = future.result(timeout=TOTAL_TIMEOUT_SECONDS)
                worker_results.append(result)
            except Exception as e:
                idx = futures[future]
                logger.error("Worker %d 실패: %s", idx, e)
                worker_results.append({
                    "worker_index": idx,
                    "sub_query": sub_queries[idx],
                    "search_results": [],
                    "extracted_content": [],
                    "error": str(e),
                    "duration_seconds": 0,
                })

    worker_results.sort(key=lambda r: r["worker_index"])

    # Phase 3: 종합
    logger.info("✨ Phase 3: 결과 종합 중...")
    final_answer = _synthesize(query, worker_results, search_type)

    total_duration = round(time.monotonic() - overall_start, 2)

    # 통계
    total_searches = sum(len(wr.get("search_results", [])) for wr in worker_results)
    total_extractions = sum(len(wr.get("extracted_content", [])) for wr in worker_results)

    stats = {
        "job_id": job_id,
        "query": query,
        "search_type": search_type,
        "sub_queries": sub_queries,
        "workers": num_workers,
        "total_searches": total_searches,
        "total_extractions": total_extractions,
        "total_duration_seconds": total_duration,
    }
    logger.info("📊 완료: %d 검색, %d 추출, %.2f초", total_searches, total_extractions, total_duration)

    # Phase 4: Discord Webhook 전송
    if webhook_url:
        logger.info("📨 Phase 4: Discord Webhook 전송 중...")
        webhook_message = f"🔮 **Herplexity 검색 완료**\n\n`{query}`\n\n{final_answer}"
        # Discord 메시지 길이 제한 2000자
        if len(webhook_message) > 2000:
            webhook_message = webhook_message[:1990] + "\n\n... (이하 계속)"
        _send_webhook(webhook_url, webhook_message)

    # 결과 JSON 반환
    result = {
        "answer": final_answer,
        "sub_queries": sub_queries,
        "stats": stats,
    }

    return json.dumps(result, ensure_ascii=False, indent=2)


# ─── CLI 엔트리 포인트 ───────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Herplexity Deep Search Runner")
    parser.add_argument("--query", required=True, help="검색 질문")
    parser.add_argument("--job-id", required=True, help="작업 ID")
    parser.add_argument("--api-key", required=True, help="OpenRouter API 키")
    parser.add_argument("--base-url", required=True, help="OpenRouter base URL")
    parser.add_argument("--model", required=True, help="LLM 모델명")
    parser.add_argument("--webhook-url", default=None, help="Discord Webhook URL")
    parser.add_argument("--search-type", default=DEFAULT_SEARCH_TYPE,
                        choices=VALID_SEARCH_TYPES, help="검색 타입 (기본: text)")
    parser.add_argument("--max-results", type=int, default=20,
                        help="DDG 결과 수 (기본: 20, 최대: 50)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help="워커 수 (기본: 3, 최대: 6)")
    parser.add_argument("--output-file", default=None, help="결과 저장 파일 경로")

    args = parser.parse_args()

    global LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
    LLM_API_KEY = args.api_key
    LLM_BASE_URL = args.base_url
    LLM_MODEL = args.model

    try:
        result = run_pipeline(
            query=args.query,
            job_id=args.job_id,
            webhook_url=args.webhook_url,
            search_type=args.search_type,
            max_results=args.max_results,
            num_workers=args.workers,
        )

        if args.output_file:
            Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
            with open(args.output_file, "w") as f:
                f.write(result)

        print(result)
        sys.exit(0)

    except Exception as e:
        logger.error("Herplexity 파이프라인 실패: %s", e, exc_info=True)
        error_result = json.dumps({
            "error": str(e),
            "job_id": args.job_id,
            "query": args.query,
        }, ensure_ascii=False)
        print(error_result)

        if args.webhook_url:
            _send_webhook(args.webhook_url, f"❌ Herplexity 오류\n\n`{args.query}`\n```{e}```")

        sys.exit(1)


if __name__ == "__main__":
    main()
