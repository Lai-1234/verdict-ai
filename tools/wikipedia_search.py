import requests


def wikipedia_search(query: str) -> list[dict]:

    url = "https://en.wikipedia.org/w/api.php"

    headers = {
        "User-Agent": "VerdictAI/1.0 (Educational Research Project)"
    }

    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrlimit": 2,
        "prop": "extracts|info",
        "inprop": "url",
        "exintro": 1,
        "explaintext": 1,
        "exlimit": 2,
        "format": "json",
        "formatversion": 2
    }

    try:
        response = requests.get(
            url,
            headers=headers,
            params=params,
            timeout=10
        )

        response.raise_for_status()

        data = response.json()

        if "error" in data:
            print("Wikipedia API error:", data["error"]["info"])
            return []

        pages = data.get("query", {}).get("pages", [])

        results = []

        for page in pages:

            results.append({
                "title": page["title"],
                "url": page["fullurl"],
                "content": page.get("extract", "")[:1500]
            })

        return results

    except requests.exceptions.RequestException as error:
        print("Wikipedia search failed:", error)
        return []


if __name__ == "__main__":

    results = wikipedia_search("Ten percent of the brain myth")

    for result in results:
        print("Title:", result["title"])
        print("URL:", result["url"])
        print("Content:", result["content"])
        print("-" * 60)
        