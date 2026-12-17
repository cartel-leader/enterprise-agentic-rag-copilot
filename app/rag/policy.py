import re

# Only constant public phrases can leave the search boundary.
PUBLIC_SEARCHES = {
    "what is the latest microsoft teams outage guidance": "Microsoft Teams service health outage guidance site:learn.microsoft.com",
    "how do i update google chrome": "update Google Chrome site:support.google.com",
}


def normalize(text: str) -> str:
    return " ".join(text.casefold().split()).strip(" .?!")


def public_search(question: str, enabled: bool) -> str | None:
    return PUBLIC_SEARCHES.get(normalize(question)) if enabled else None


def is_greeting(question: str) -> bool:
    return normalize(question) in {
        "hello",
        "hi",
        "hey",
        "thanks",
        "thank you",
        "good morning",
        "good evening",
        "bye",
    }


def valid_rewrite(question: str, rewrite: str, attempted: list[str]) -> bool:
    candidate = normalize(rewrite)
    if not candidate or len(rewrite) > 500 or candidate in map(normalize, attempted):
        return False
    # Keep error codes and ticket numbers intact.
    identifiers = re.findall(r"\b[\w.-]*\d[\w.-]*\b", normalize(question))
    return all(token in candidate.split() for token in identifiers)
