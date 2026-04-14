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
SYNTHESIS_MAX_TOKENS = 8192

LLM_MODEL = None               # CLI에서 설정
LLM_BASE_URL = None            # CLI에서 설정
LLM_API_KEY = None             # CLI에서 설정
JOB_ID = ""                    # 작업 식별자


# ─── OpenRouter API 호출 (동기) ──────────────────────────────────────────────

def _call_openrouter(messages: list, max_tokens: int, max_retries: int = 3) -> str:
    """Call LLM via OpenRouter API with retry + exponential backoff."""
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
        "options": {"num_ctx": 32768},
    }

    last_error = None
    for attempt in range(max_retries):
        try:
            with httpx.Client(timeout=120) as client:
                resp = client.post(url, headers=headers, json=payload)
                if resp.status_code == 429:
                    wait = min(2 ** attempt * 5, 30)  # 5s, 10s, 20s
                    logger.warning("429 rate limit, %d초 대기 후 재시도 (%d/%d)", wait, attempt + 1, max_retries)
                    time.sleep(wait)
                    last_error = f"429 Too Many Requests (attempt {attempt + 1})"
                    continue
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"]
        except Exception as e:
            last_error = e
            if "429" in str(e) or "rate" in str(e).lower():
                wait = min(2 ** attempt * 5, 30)
                logger.warning("Rate limit error, %d초 대기 후 재시도 (%d/%d): %s", wait, attempt + 1, max_retries, e)
                time.sleep(wait)
            else:
                raise

    raise RuntimeError(f"LLM 호출 {max_retries}회 재시도 후 실패: {last_error}")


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


def _fallback_search_types(search_type: str) -> List[str]:
    if search_type == "news":
        return ["text"]
    if search_type in ("images", "videos"):
        return ["text"]
    return []


def _fallback_query(query: str, original_type: str, fallback_type: str) -> str:
    if original_type == "news" and fallback_type == "text":
        return f"{query} 기사 OR 뉴스"
    return query


# ─── Scrapling 페이지 추출 ────────────────────────────────────────────────────

def _scrape_url(url: str, timeout: int = SCRAPE_TIMEOUT_SECONDS) -> str:
    """Scraping으로 페이지 본문 추출."""
    try:
        from scrapling.fetchers import Fetcher
    except ImportError:
        logger.error("scrapling이 없습니다: pip install scrapling")
        return ""

    try:
        page = Fetcher().get(url, timeout=timeout, stealthy_headers=True)
        content = str(page.get_all_text())
        if len(content) > 200:
            return content[:SCRAPE_MAX_CHARS]
        return ""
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
    search_type_used = search_type
    fallback_applied = False
    fallback_note = ""

    if not search_results:
        for fallback_type in _fallback_search_types(search_type):
            fallback_query = _fallback_query(sub_query, search_type, fallback_type)
            logger.warning(
                "[Worker %d] %s 검색 결과 0건. %s fallback 시도: %s",
                worker_index,
                search_type,
                fallback_type,
                fallback_query,
            )
            search_results = _ddg_search(fallback_query, fallback_type, max_results)
            if search_results:
                search_type_used = fallback_type
                fallback_applied = True
                fallback_note = f"fallback:{search_type}->{fallback_type}"
                break

    logger.info(
        "[Worker %d] 검색 결과 %d개 (requested=%s, used=%s)",
        worker_index,
        len(search_results),
        search_type,
        search_type_used,
    )

    # Step 2: 상위 URL 본문 추출 (텍스트/뉴스 검색만)
    extracted = []
    if search_type_used in ("text", "news"):
        urls_to_scrape = [r["href"] for r in search_results[:SCRAPE_TOP_N_URLS] if r.get("href")]
        for url in urls_to_scrape:
            content = _scrape_url(url)
            if content:
                extracted.append({
                    "url": url,
                    "title": next((r["title"] for r in search_results if r["href"] == url), ""),
                    "content": content,
                })
    elif search_type_used == "images":
        extracted = [{
            "title": r["title"],
            "image_url": r.get("image_url", r.get("href", "")),
            "source": r["body"],
        } for r in search_results[:10]]
    elif search_type_used == "videos":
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
        "search_type_requested": search_type,
        "search_type_used": search_type_used,
        "fallback_applied": fallback_applied,
        "fallback_note": fallback_note,
    }


# ─── 서브쿼리 분해 ───────────────────────────────────────────────────────────

def _decompose_query(query: str, num_workers: int) -> List[str]:
    """LLM으로 쿼리를 N개 검색 최적화 키워드 서브쿼리로 분해."""
    from datetime import date
    today = date.today().strftime("%Y-%m-%d")

    messages = [
        {
            "role": "system",
            "content": (
                f"You are a search query optimizer. Today's date is {today}. "
                f"Convert the user's natural language question into exactly {num_workers} concise, "
                f"keyword-based search queries for a web search engine.\n\n"
                "Rules:\n"
                "- Convert natural language questions into short keyword phrases (2-5 words each)\n"
                "- Do NOT use question forms (avoid '누구인가요', 'what is', 'how to', etc.)\n"
                "- Each query should target a different specific aspect of the topic\n"
                "- Use proper nouns, technical terms, and specific keywords\n"
                f"- For time-sensitive topics, use the actual current year ({date.today().year}) not guessed years\n"
                "- If the input is in Korean, generate Korean keyword queries\n"
                "- Good example: '사도세자 생애 조선' not '사도세자가 누구인가요?'\n\n"
                "Return ONLY a JSON array of strings, nothing else.\n"
                'Example: ["keyword1 keyword2", "term1 term2 term3"]'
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
    from datetime import date
    today = date.today().strftime("%Y-%m-%d")

    # 검색 결과 요약 생성
    context_parts = []
    for wr in worker_results:
        part = f"### Sub-query: {wr['sub_query']}\n"
        extracted = wr.get("extracted_content", [])

        if search_type in ("text", "news"):
            for ext in extracted:
                part += f"\n**{ext['title']}** ({ext['url']})\n{ext['content'][:800]}\n"
            # Always include DDG search result URLs as references
            for sr in wr.get("search_results", [])[:10]:
                if not any(ext.get("url") == sr.get("href") for ext in extracted):
                    part += f"\n- [{sr['title']}]({sr.get('href', '')}) — {sr.get('body', '')[:200]}\n"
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
            f"You are Herplexity, a deep research assistant. Today's date is {today}. "
            "Synthesize the research findings below into a detailed, concrete answer. Follow these rules:\n\n"
            "1. ALWAYS write the answer in Korean regardless of the query language\n"
            "2. Start with a direct answer to the question\n"
            "3. For each key topic, include SPECIFIC details: exact numbers, dates, names, versions, prices, specs — do NOT paraphrase into vague generalities\n"
            "4. Preserve concrete data points from the sources (e.g. '1,230만 관객', 'v2.1.3', '4.2GB/s', '2026년 3월 15일')\n"
            "5. Add inline citations using ONLY real URLs from the research findings, in Discord hyperlink format: [사이트명](URL). Use the domain name as link text. NEVER use N/A or placeholder URLs\n"
            "6. Note any conflicting information across sources\n"
            "7. End with a '## 참고 자료' section listing sources as [사이트명](URL) hyperlinks\n"
            "8. Prefer depth over breadth — cover fewer topics more thoroughly rather than many topics superficially"
        )
    elif search_type == "news":
        sys_content = (
            f"You are Herplexity, a news research assistant. Today's date is {today}. "
            "Synthesize the latest news findings into a detailed, concrete summary. Follow these rules:\n\n"
            "1. ALWAYS write the answer in Korean regardless of the query language\n"
            "2. Start with the most important/breaking news\n"
            "3. Include SPECIFIC details: exact figures, dates, names, locations, statements — avoid vague summaries\n"
            "4. Organize by topic or chronologically\n"
            "5. Add inline citations using ONLY real URLs from findings, in Discord hyperlink format: [사이트명](URL). NEVER use N/A\n"
            "6. End with '## 참고 자료' section with [사이트명](URL) hyperlinks only\n"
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
    """Discord Webhook으로 메시지 전송. 2000자 초과 시 분할 전송."""
    import httpx

    DISCORD_LIMIT = 1990

    def _post(text: str):
        try:
            with httpx.Client(timeout=30) as client:
                resp = client.post(webhook_url, json={"content": text, "flags": 4})
                if resp.status_code in (200, 204):
                    logger.info("Webhook 전송 성공")
                else:
                    logger.error("Webhook 전송 실패: %d %s", resp.status_code, resp.text)
        except Exception as e:
            logger.error("Webhook 전송 오류: %s", e)

    if len(content) <= DISCORD_LIMIT:
        _post(content)
        return

    # 2000자 초과 시 분할
    chunks = []
    while content:
        if len(content) <= DISCORD_LIMIT:
            chunks.append(content)
            break
        # 줄바꿈 기준으로 자르기
        split_at = content.rfind("\n", 0, DISCORD_LIMIT)
        if split_at == -1:
            split_at = DISCORD_LIMIT
        chunks.append(content[:split_at])
        content = content[split_at:].lstrip("\n")

    for i, chunk in enumerate(chunks):
        if len(chunks) > 1:
            _post(f"{chunk}\n*(계속 {i+1}/{len(chunks)})*" if i < len(chunks) - 1 else chunk)
        else:
            _post(chunk)


# ─── 메인 파이프라인 ──────────────────────────────────────────────────────────

def _normalize_time_in_query(query: str) -> str:
    """시간 관련 키워드가 있을 때 연도/월을 현재 기준으로 교체."""
    import re
    from datetime import date

    TEMPORAL_KEYWORDS = [
        # 한국어
        "최신", "최근", "오늘", "올해", "이번달", "이번 달", "이번주", "이번 주",
        "현재", "지금", "요즘", "근래", "요즈음",
        # 영어
        "latest", "recent", "today", "this year", "this month", "this week",
        "current", "now", "nowadays", "up to date", "up-to-date",
    ]

    has_temporal = any(kw in query.lower() for kw in TEMPORAL_KEYWORDS)
    if not has_temporal:
        return query

    now = date.today()
    current_year = str(now.year)

    explicit_year = re.search(r'(?<!\d)20[2-3]\d(?!\d)', query)

    if explicit_year:
        # 시간 키워드 + 명시 연도 → 연도를 현재 연도로 교체
        def replace_year(m):
            return current_year
        normalized = re.sub(r'(?<!\d)20[2-3]\d(?!\d)', replace_year, query)
    else:
        # 시간 키워드만 있고 연도 없음 → 현재 연도 추가
        normalized = query.rstrip() + f" {current_year}"

    if normalized != query:
        logger.info("쿼리 시간 정규화: '%s' → '%s'", query, normalized)

    return normalized


def _build_no_results_answer(query: str, search_type: str, worker_results: List[Dict[str, Any]]) -> str:
    fallback_notes = [wr.get("fallback_note") for wr in worker_results if wr.get("fallback_note")]
    errors = [wr.get("error") for wr in worker_results if wr.get("error")]

    details = []
    if fallback_notes:
        details.append(f"- 적용된 fallback: {', '.join(fallback_notes)}")
    if errors:
        details.append(f"- 워커 오류: {' | '.join(errors[:3])}")

    detail_block = "\n".join(details)
    if detail_block:
        detail_block = f"\n{detail_block}"

    return (
        f"⚠️ '{query}' 검색이 완료됐지만 유효한 검색 결과를 확보하지 못했습니다.\n\n"
        f"- 요청 검색 타입: {search_type}\n"
        f"- 워커 수: {len(worker_results)}\n"
        f"- 현재 상태: total_searches = 0{detail_block}\n\n"
        "권장 조치:\n"
        "1. 같은 질문을 text 검색 타입으로 다시 시도\n"
        "2. DDGS 네트워크/응답 상태 확인\n"
        "3. 필요하면 다른 검색 도구로 fallback\n"
    )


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

    # 시간 키워드 감지 시 연도/월을 현재 기준으로 정규화
    query = _normalize_time_in_query(query)

    logger.info("🔮 Herplexity 검색 시작 | job=%s | query=%s | type=%s | workers=%d",
                job_id, query, search_type, num_workers)

    overall_start = time.monotonic()
    sub_queries = []

    try:
        # Phase 1: 서브쿼리 분해
        logger.info("🧠 Phase 1: 서브쿼리 분해 중...")
        if webhook_url:
            _send_webhook(webhook_url, f"🔍 **Herplexity 검색 시작** `[{job_id}]`\n**질문:** {query}")
        sub_queries = _decompose_query(query, num_workers)
        logger.info("📋 서브쿼리: %s", sub_queries)
        if webhook_url:
            kw_list = "\n".join(f"  {i+1}. `{sq}`" for i, sq in enumerate(sub_queries))
            _send_webhook(webhook_url, f"📋 **검색 키워드 분해 완료** `[{job_id}]`\n{kw_list}")

        # Phase 2: 워커 병렬 검색
        logger.info("🔍 Phase 2: %d개 검색 워커 병렬 실행 중...", num_workers)
        worker_results = []

        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {}
            for i, sq in enumerate(sub_queries):
                future = executor.submit(_run_worker, i, sq, search_type, max_results)
                futures[future] = i

            completed = 0
            for future in as_completed(futures):
                try:
                    result = future.result(timeout=TOTAL_TIMEOUT_SECONDS)
                    worker_results.append(result)
                    completed += 1
                    if webhook_url:
                        sites = [ext.get("url", ext.get("image_url", ext.get("video_url", "")))
                                 for ext in result.get("extracted_content", [])]
                        site_list = ", ".join(
                            s.split("/")[2] for s in sites[:4] if s
                        )
                        _send_webhook(
                            webhook_url,
                            f"✅ **[{completed}/{num_workers}]** `{result['sub_query']}`\n"
                            f"검색 {len(result.get('search_results', []))}건 | 분석 사이트: {site_list or '없음'}"
                        )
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
                    if webhook_url:
                        _send_webhook(webhook_url, f"⚠️ **워커 {idx+1} 실패** `[{job_id}]`\n`{e}`")

        worker_results.sort(key=lambda r: r["worker_index"])

        # Phase 3: 종합
        logger.info("✨ Phase 3: 결과 종합 중...")
        if webhook_url:
            _send_webhook(webhook_url, f"✨ **결과 종합 중...** `[{job_id}]`")

        total_duration = round(time.monotonic() - overall_start, 2)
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
            "fallbacks_applied": [wr.get("fallback_note") for wr in worker_results if wr.get("fallback_note")],
        }
        logger.info("📊 완료: %d 검색, %d 추출, %.2f초", total_searches, total_extractions, total_duration)

        if total_searches == 0:
            logger.warning("검색 결과가 0건입니다. 종합 대신 no-results 응답을 생성합니다.")
            final_answer = _build_no_results_answer(query, search_type, worker_results)
        else:
            final_answer = _synthesize(query, worker_results, search_type)

        # Phase 4: Discord Webhook 전송
        if webhook_url:
            logger.info("📨 Phase 4: Discord Webhook 전송 중...")
            _send_webhook(
                webhook_url,
                f"🔮 **Herplexity 검색 완료** `[{job_id}]`\n"
                f"**질문:** {query}\n"
                f"*{total_searches}건 검색 | {total_extractions}개 사이트 분석 | {total_duration}초*\n\n"
                f"{final_answer}"
            )

    except Exception as e:
        logger.error("Pipeline 오류: %s", e)
        if webhook_url:
            _send_webhook(
                webhook_url,
                f"❌ **Herplexity 오류** `[{job_id}]`\n**질문:** {query}\n```{e}```"
            )
        raise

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
