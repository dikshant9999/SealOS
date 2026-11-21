import logging
import re
from datetime import datetime
from typing import Any, Callable, Iterable
from urllib.parse import urlparse

from ddgs import DDGS

try:
    from ddgs.exceptions import DDGSException
except ImportError:  # Layout differs across ddgs versions; fall back to the package-level name if present.
    import ddgs as _ddgs_package

    DDGSException = getattr(_ddgs_package, "DDGSException", None) or type("DDGSException", (Exception,), {})


logger = logging.getLogger(__name__)
SearchBackend = Callable[..., Iterable[Any]]


class WebSearchError(RuntimeError):
    """The web search backend failed; distinct from a successful search with no results."""


def _clean_text(text: str) -> str:
    """Clean whitespace and basic search-result noise."""

    if not isinstance(text, str) or not text:
        return ""

    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _domain(url: str) -> str:
    """Extract a clean domain from a URL."""

    try:
        return urlparse(url).netloc.lower().replace("www.", "")
    except Exception:
        return ""


def _normalise_result(result: dict) -> dict:
    """Convert a DDGS result into Seal's standard format."""

    url = result.get("url", result.get("href", ""))
    url = url if isinstance(url, str) else ""

    return {
        "title": _clean_text(result.get("title", "")),
        "url": url.strip(),
        "snippet": _clean_text(
            result.get("body", result.get("snippet", ""))
        ),
        "date": _clean_text(result.get("date", "")),
        "source": _clean_text(
            result.get("source", "")
        ),
        "domain": _domain(url)
    }


def _is_useful(result: dict) -> bool:
    """Reject obviously broken or empty results."""

    if not result["title"]:
        return False

    if not result["url"]:
        return False

    if not result["snippet"]:
        return False

    return True


def _deduplicate(results: list[dict]) -> list[dict]:
    """Remove duplicate URLs and duplicate titles."""

    seen_urls = set()
    seen_titles = set()

    cleaned = []

    for result in results:

        url = result["url"].lower().rstrip("/")
        title = result["title"].lower()

        if url in seen_urls:
            continue

        if title in seen_titles:
            continue

        seen_urls.add(url)
        seen_titles.add(title)

        cleaned.append(result)

    return cleaned


def _parse_date(date_text: str):
    if not date_text:
        return None

    date_text = date_text.strip()

    formats = [
        "%B %d, %Y",
        "%b %d, %Y",
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d %B %Y",
        "%d %b %Y",
    ]

    for fmt in formats:
        try:
            return datetime.strptime(date_text, fmt)
        except ValueError:
            pass

    # Try to find a year even when the source formats the date strangely
    match = re.search(r"\b(20\d{2})\b", date_text)

    if match:
        try:
            return datetime(int(match.group(1)), 1, 1)
        except ValueError:
            pass

    return None


def _score_result(result: dict, query: str) -> float:
    """
    Score a search result for relevance and usefulness.

    Higher = better.
    """

    title = result.get("title", "").lower()
    snippet = result.get("snippet", "").lower()
    url = result.get("url", "").lower()
    domain = result.get("domain", "").lower()

    text = f"{title} {snippet}"

    score = 0.0

    # --------------------------------------------------
    # 1. Query relevance
    # --------------------------------------------------

    query_words = {
        word.lower()
        for word in re.findall(r"[a-zA-Z0-9]+", query)
        if len(word) > 2
    }

    if query_words:
        matches = sum(
            1 for word in query_words
            if word in text
        )

        score += matches * 8

    # Stronger match when important query words are in title
    title_matches = sum(
        1 for word in query_words
        if word in title
    )

    score += title_matches * 12

    # --------------------------------------------------
    # 2. Page quality
    # --------------------------------------------------

    path = urlparse(url).path.lower().strip("/")
    category_patterns = [
        "/tag/",
        "/tags/",
        "/topic/",
        "/topics/",
        "/category/",
        "/categories/",
        "/search/",
        "/archive/",
        ]
    if any(pattern in url for pattern in category_patterns):
        score -= 35


    category_paths = {
        "gaming",
        "minecraft",
        "minecraft-news",
        "news",
        "articles",
        "article",
        "updates",
        "latest",
    }

    if path in category_paths:
        score -= 35

    # Generic homepage
    parsed_path = urlparse(url).path.strip("/")

    if parsed_path == "":
        score -= 10

    # Google News topic pages are not actual articles
    if "news.google.com/topics/" in url:
        score -= 35

    # --------------------------------------------------
    # 3. Source quality
    # --------------------------------------------------

    high_quality_domains = {
        "nvidia.com",
        "nvidianews.nvidia.com",
        "asus.com",
        "press.asus.com",
        "msi.com",
        "gigabyte.com",
        "minecraft.net",
        "mojang.com",
        "microsoft.com",
        "tomshardware.com",
        "pcgamer.com",
        "techradar.com",
        "arstechnica.com",
        "theverge.com",
        "reuters.com",
        "apnews.com",
        "bbc.com",
        "bbc.co.uk",
        "bleepingcomputer.com",
    }

    if domain in high_quality_domains:
        score += 15

    # --------------------------------------------------
    # 4. Currentness
    # --------------------------------------------------

    date_text = result.get("date", "")
    parsed_date = _parse_date(date_text)

    if parsed_date:
        now = datetime.now()
        age_days = max((now - parsed_date).days, 0)

        if age_days <= 1:
            score += 35
        elif age_days <= 7:
            score += 30
        elif age_days <= 30:
            score += 22
        elif age_days <= 90:
            score += 12
        elif age_days <= 365:
            score += 3
        else:
            score -= 25

    # --------------------------------------------------
    # 5. Article-like result
    # --------------------------------------------------

    article_indicators = [
        "news",
        "announces",
        "announced",
        "reveals",
        "revealed",
        "launches",
        "launched",
        "update",
        "updates",
        "report",
        "reports",
        "rumor",
        "rumors",
        "leak",
        "leaks",
    ]

    if any(word in title for word in article_indicators):
        score += 8

    # --------------------------------------------------
    # 6. Video penalty
    # --------------------------------------------------

    if domain in {"youtube.com", "youtu.be"}:
        score -= 10

    return score


def _is_no_results(error: Exception) -> bool:
    """ddgs reports an empty result set by raising DDGSException("No results found.")."""
    return "no results" in str(error).lower()


# ddgs reports an engine that blocked or rate-limited it as "No results found.", and its default mix of engines often
# comes back empty while a single engine still answers. So an empty search is checked with these before it is believed.
FALLBACK_ENGINES = ("yahoo", "duckduckgo", "brave")


def _ddgs_text(query: str, **kwargs: Any) -> Iterable[Any]:
    try:
        results = list(DDGS().text(query, **kwargs))
    except DDGSException as error:
        if not _is_no_results(error):
            raise  # the search itself failed (no internet, a timeout): trying more engines would only take longer
        results = []
    for engine in FALLBACK_ENGINES:
        if results:
            break
        try:
            results = list(DDGS().text(query, backend=engine, **kwargs))
        except Exception as error:  # this engine found nothing or is unreachable: the next one may still answer
            logger.info("Search engine %s gave no results (%s).", engine, type(error).__name__)
            results = []
    return results


def web_search(
    query: str,
    max_results: int = 15,
    timelimit: str | None = None,
    *,
    backend: SearchBackend | None = None,
):
    """
    Search the web using DDGS.

    Returns a list of normalised results; an empty list means the search worked but found
    nothing usable. Raises WebSearchError when the search itself fails.
    """

    query = query.strip()

    if not query:
        return []

    search_kwargs = {
        "region": "us-en",
        "safesearch": "moderate",
        "max_results": max_results,
    }

    if timelimit:
        search_kwargs["timelimit"] = timelimit

    try:
        raw_results = list((backend or _ddgs_text)(query, **search_kwargs))
    except DDGSException as error:
        if _is_no_results(error):
            return []
        raise WebSearchError(f"Web search backend failed: {type(error).__name__}") from error
    except Exception as error:  # External-library boundary: unexpected backend failures become WebSearchError.
        raise WebSearchError(f"Web search backend failed unexpectedly: {type(error).__name__}") from error

    results = []
    skipped = 0

    for result in raw_results:

        if not isinstance(result, dict):
            skipped += 1
            continue

        cleaned = _normalise_result(result)

        if _is_useful(cleaned):
            results.append(cleaned)

    if skipped:
        logger.warning("Ignored %d malformed web search results.", skipped)

    results = _deduplicate(results)

    for result in results:
        result["score"] = _score_result(result, query)
    results.sort(
        key=lambda result: result.get("score", 0),
        reverse=True
    )

    final_results = results[:max_results]

    for result in final_results:
        result.pop("score", None)

    return final_results

if __name__ == "__main__":

    results = web_search("latest Minecraft news")

    for i, result in enumerate(results, 1):

        print(f"\n{i}. {result['title']}")
        print(f"   {result['domain']}")
        print(f"   {result['url']}")
        print(f"   {result['snippet']}")
        print(f"   {result['date']}")
