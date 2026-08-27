from ddgs import DDGS
from urllib.parse import urlparse
import re


def _clean_text(text: str) -> str:
    """Clean whitespace and basic search-result noise."""

    if not text:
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

    return {
        "title": _clean_text(result.get("title", "")),
        "url": url.strip() if isinstance(url, str) else "",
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


from datetime import datetime
from urllib.parse import urlparse
import re


def _get_domain(url: str) -> str:
    try:
        return urlparse(url).netloc.lower().replace("www.", "")
    except Exception:
        return ""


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


def web_search(
    query: str,
    max_results: int = 15,
    timelimit: str | None = None
):
    """
    Search the web using DDGS.

    This function focuses on retrieving clean, diverse results.
    Relevance decisions are handled separately.
    """

    query = query.strip()

    if not query:
        return []

    try:

        search_kwargs = {
            "region": "us-en",
            "safesearch": "moderate",
            "max_results": max_results,
        }

        if timelimit:
            search_kwargs["timelimit"] = timelimit

        raw_results = DDGS().text(
            query,
            **search_kwargs
        )

        results = []

        for result in raw_results:

            cleaned = _normalise_result(result)

            if _is_useful(cleaned):
                results.append(cleaned)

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

    except Exception as e:

        print(f"WEB SEARCH ERROR: {e}")

        return []

if __name__ == "__main__":

    results = web_search("latest Minecraft news")

    for i, result in enumerate(results, 1):

        print(f"\n{i}. {result['title']}")
        print(f"   {result['domain']}")
        print(f"   {result['url']}")
        print(f"   {result['snippet']}")
        print(f"   {result['date']}")