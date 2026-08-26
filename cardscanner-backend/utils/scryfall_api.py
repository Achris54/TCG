import requests
import time
from urllib.parse import quote

CACHE_TTL = 60 * 60  # Cache time (1 hour)
cache = {}


def get_from_cache(key):
    value = cache.get(key)
    if not value:
        return None
    data, timestamp = value
    if time.time() - timestamp > CACHE_TTL:
        del cache[key]
        return None
    return data


def set_in_cache(key, data):
    cache[key] = (data, time.time())


HEADERS = {"User-Agent": "TCGCardScanner/1.0 (github.com/local)"}


def search_card(name: str):
    """
    Searches for a Magic card by name using Scryfall's fuzzy endpoint.
    Results are cached in memory for one hour.
    """
    if not name:
        return {"error": "No text detected"}

    key = name.lower()
    cached = get_from_cache(key)
    if cached:
        return cached

    url = f"https://api.scryfall.com/cards/named?fuzzy={quote(name)}"
    response = requests.get(url, headers=HEADERS)
    if response.status_code == 200:
        data = response.json()
        set_in_cache(key, data)
        return data

    return {"error": "Card not found"}


def search_card_with_fallback(name: str) -> tuple[dict, str]:
    """
    Tries Scryfall with progressively shorter substrings if the full text fails.
    Stops at 2 words minimum — single-word queries are too ambiguous to trust.
    Returns (result, matched_query) so the caller can log which query succeeded.
    """
    words = name.split()

    for n in range(len(words), 1, -1):
        candidate = " ".join(words[:n])
        result = search_card(candidate)
        if "error" not in result:
            return result, candidate

    return {"error": "Card not found"}, name
