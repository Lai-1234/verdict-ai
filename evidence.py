"""Shared evidence checks, independent of Streamlit, models, and API clients.

URL validity and copied excerpts help trace a citation to retrieved material.
They do not prove that a document is authoritative or that a claim is true.
"""

from ipaddress import ip_address
import re
from urllib.parse import urlsplit


def validated_source(url):
    """Validate without fetching, rewriting, or following a source URL.

    This is the existing frontend URL check, shared without a UI dependency.
    """
    if not isinstance(url, str) or not url or re.search(r'[\s\\<>"\x00-\x1f\x7f]', url):
        return None
    try:
        parsed = urlsplit(url)
        if (parsed.scheme not in ("https", "http") or not parsed.hostname
                or parsed.username is not None or parsed.password is not None):
            return None
        parsed.port
        hostname = parsed.hostname.encode("idna").decode("ascii")
        if ":" in hostname:
            ip_address(hostname)
        else:
            labels = hostname.rstrip(".").split(".")
            if len(hostname) > 253 or any(
                not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", label)
                for label in labels
            ):
                return None
        return {"url": url, "domain": parsed.hostname.removeprefix("www.")}
    except (ValueError, UnicodeError):
        return None


def validate_evidence(items):
    """Keep usable records and the first occurrence of each exact original URL.

    Keep the investigator's existing 1,500-character excerpt limit. Copies avoid
    mutating saved state or the tool's response while preparing evidence.
    """
    if not isinstance(items, list):
        return []

    evidence = []
    seen_urls = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        content = item.get("content")
        if not validated_source(url) or not isinstance(content, str):
            continue
        content = content[:1500]
        if not content.strip() or url in seen_urls:
            continue

        record = item.copy()
        title = item.get("title")
        record["title"] = title if isinstance(title, str) and title.strip() else "Untitled"
        record["content"] = content
        evidence.append(record)
        seen_urls.add(url)
    return evidence


def _normalize_whitespace(text):
    """Ignore formatting whitespace only; do not change words or letter case."""
    return " ".join(text.split())


def validate_citations(source_ids, supporting_excerpts, evidence, *, diagnostics=None):
    """Return (verified URLs, all_requested_citations_valid).

    IDs refer to the cleaned evidence array supplied to the evaluator. Every
    selected ID needs a nonempty excerpt found in that same document. Rejecting
    the whole assessment on a mixed-validity response avoids displaying an
    unchanged explanation after silently dropping some of its citations.

    Optional diagnostics contain only fixed reason codes and numeric positions
    or IDs, never retrieved text, quotations, URLs, or model explanations.
    """
    def record_reason(reason):
        if diagnostics is not None:
            diagnostics.append(reason)

    if not isinstance(source_ids, list) or not isinstance(supporting_excerpts, list):
        record_reason("citation_fields_not_lists")
        return [], False

    selected_ids = set()
    all_valid = True
    for position, source_id in enumerate(source_ids, start=1):
        # bool is an int subclass, but it is not a meaningful evidence ID.
        if type(source_id) is not int or not 1 <= source_id <= len(evidence):
            all_valid = False
            record_reason(f"invalid_source_id(position={position})")
            continue
        selected_ids.add(source_id)

    verified_ids = set()
    for position, excerpt in enumerate(supporting_excerpts, start=1):
        if not isinstance(excerpt, dict):
            all_valid = False
            record_reason(f"excerpt_not_object(position={position})")
            continue
        source_id = excerpt.get("source_id")
        quote = excerpt.get("quote")
        if type(source_id) is not int or source_id not in selected_ids or not isinstance(quote, str):
            all_valid = False
            record_reason(f"invalid_excerpt_fields_or_unselected_id(position={position})")
            continue
        quote = _normalize_whitespace(quote)
        content = _normalize_whitespace(evidence[source_id - 1]["content"])
        if not quote or quote not in content:
            all_valid = False
            reason = "empty_quote" if not quote else "quote_not_in_supplied_content"
            record_reason(f"{reason}(source_id={source_id})")
            continue
        verified_ids.add(source_id)

    for source_id in sorted(selected_ids - verified_ids):
        record_reason(f"source_without_verified_excerpt(source_id={source_id})")

    sources = []
    for source_id in source_ids:
        if type(source_id) is int and source_id in verified_ids:
            url = evidence[source_id - 1]["url"]
            if url not in sources:
                sources.append(url)

    return sources, all_valid and verified_ids == selected_ids
