def build_web_context(results):
    if not results:
        return "No web search results were found."

    parts = []

    for i, result in enumerate(results, start=1):
        parts.append(
            f"Source {i}:\n"
            f"Title: {result.get('title', '')}\n"
            f"URL: {result.get('url', '')}\n"
            f"Snippet: {result.get('snippet', '')}"
        )

    return "\n\n".join(parts)