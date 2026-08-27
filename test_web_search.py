from commands.web_search import web_search


if __name__ == "__main__":
    results = web_search("latest NVIDIA RTX 5090 news")
    if not results:
        print("No results found.")
    else:
        for i, result in enumerate(results, start=1):
            print(f"\n{i}. {result['title']}")
            print(f"   {result['snippet']}")
            print(f"   Source: {result['url']}")
