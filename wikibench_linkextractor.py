#!/usr/bin/env python3
"""
wikibench_linkextractor.py
-----------------------------------
Shared extraction + fetching utilities for WikiBench.

Provides:

✔ fetch_article_html(title)
✔ extract_text_with_links(html)
✔ extract_link_titles(html)

This keeps extract_text_with_links.py and wikibench_pathfinder_async.py
in perfect sync.
"""

import re
import html
import os
import requests
import urllib.parse
from bs4 import BeautifulSoup, Comment

# ------------------------------------------------------
# HTTP constants
# ------------------------------------------------------

API_URL = "https://en.wikipedia.org/w/api.php"
UA = "WikiBenchBot/0.1 (https://github.com/soyuz43/wikibench; contact: kebekad673@proton.me)"


def debug(msg: str):
    if os.getenv("WIKIBENCH_DEBUG", "0").lower() in ("1", "true", "yes"):
        print(f"[DEBUG] {msg}")


# ------------------------------------------------------
# Shared section constants
# ------------------------------------------------------

STRIP_SECTIONS = {
    "see also",
    "references",
    "external links",
    "notes",
    "further reading",
}

STOP_H2_SECTIONS = {
    "See also",
    "References",
    "External links",
    "Notes",
    "Further reading",
}

DISALLOWED_ANCESTORS = {
    "navbox", "vertical-navbox", "sidebar", "infobox", "toc",
    "mw-references-wrap", "reflist", "hatnote", "thumb",
    "gallery", "metadata", "mbox-small", "sistersitebox"
}

BAD_PREFIXES = (
    "Special:", "File:", "Help:", "Category:", "Template:", "Template_talk:",
    "Talk:", "Wikipedia:", "Portal:", "Draft:", "Module:", "MediaWiki:",
)


# ------------------------------------------------------
# Wikipedia fetching
# ------------------------------------------------------

def fetch_article_html(title: str) -> str:
    """
    Fetch the rendered HTML fragment for a Wikipedia article.
    This is shared by the CLI extractor and the async pathfinder.
    """
    params = {
        "action": "parse",
        "page": title,
        "format": "json",
        "prop": "text",
        "redirects": 1
    }

    headers = {
        "User-Agent": UA,
        "Accept-Encoding": "gzip"
    }

    debug(f"Requesting Wikipedia for '{title}'")
    r = requests.get(API_URL, params=params, headers=headers, timeout=20)
    debug(f"status: {r.status_code}")

    r.raise_for_status()

    try:
        data = r.json()
    except Exception:
        debug("JSON decode failed. Response snippet:")
        debug(r.text[:2000])
        raise RuntimeError("Failed to decode JSON from Wikipedia API.")

    if "error" in data:
        raise RuntimeError(f"API error: {data['error']}")

    return data["parse"]["text"]["*"]


# ------------------------------------------------------
# Title normalization
# ------------------------------------------------------

def _wiki_title_raw(href: str) -> str | None:
    """Extract the raw (still URL-encoded) article title from an anchor href.

    Accepts the href forms Wikipedia has used over time:
      - root-relative:   /wiki/Markup_language
      - absolute URLs:   https://en.wikipedia.org/wiki/Markup_language
      - protocol-relative: //en.wikipedia.org/wiki/Markup_language
      - Parsoid-relative: ./Markup_language
    Returns None for external links, other wikis, or non-article namespaces.
    """
    if not href:
        return None
    href = href.strip()
    if href.startswith("./") and not href.startswith(".//"):
        raw = href[2:]
    elif href.startswith("/wiki/"):
        raw = href[len("/wiki/"):]
    else:
        parsed = urllib.parse.urlparse(href)
        if not parsed.netloc:
            return None
        if parsed.netloc.lower() not in ("en.wikipedia.org", "en.m.wikipedia.org"):
            return None
        if not parsed.path.startswith("/wiki/"):
            return None
        raw = parsed.path[len("/wiki/"):]

    raw = raw.split("#", 1)[0].split("?", 1)[0]
    if not raw:
        return None
    if any(raw.startswith(ns) for ns in BAD_PREFIXES):
        return None
    return raw


def normalize_wiki_title(href: str) -> str | None:
    raw = _wiki_title_raw(href)
    if raw is None:
        return None
    return urllib.parse.unquote(raw).replace("_", " ")


def normalize_wiki_title_preserve_underscore(href: str) -> str | None:
    raw = _wiki_title_raw(href)
    if raw is None:
        return None
    return urllib.parse.unquote(raw)


# ------------------------------------------------------
# HTML stripping utilities
# ------------------------------------------------------

def remove_sections_by_heading(content: BeautifulSoup) -> None:
    for h2 in list(content.find_all("h2")):
        heading_txt = h2.get_text(" ", strip=True).lower()
        heading_txt = re.sub(r"\s*\[edit\]\s*$", "", heading_txt)
        if heading_txt in STRIP_SECTIONS:
            node = h2
            while node:
                nxt = node.find_next_sibling()
                node.decompose()
                if not nxt or nxt.name == "h2":
                    break


def has_disallowed_ancestor(a_tag) -> bool:
    for parent in a_tag.parents:
        cls = parent.get("class") or []
        if any(c in DISALLOWED_ANCESTORS for c in cls):
            return True
        if parent.get("role") == "navigation":
            return True
        if parent.get("class") and "mw-parser-output" in parent.get("class", []):
            break
    return False


# ------------------------------------------------------
# Main extraction: <link>label</link>
# ------------------------------------------------------

# Selectors removed from article content before links are extracted. These are
# shared by the agent-facing renderer and the graph builder so that both see
# exactly the same set of "clickable" links.
DROP_SELECTORS = [
    "table", ".infobox", ".navbox", ".metadata", ".ambox", ".hatnote", ".toc",
    ".reflist", ".reference", ".mw-editsection", ".thumb", "figure",
    "style", "script", "noscript", ".shortdescription", ".mw-empty-elt",
]


def _content_root(soup: BeautifulSoup):
    """Return the article-body element for a page or API fragment."""
    content = soup.find("div", {"id": "mw-content-text"})
    if content:
        content = content.find("div", class_="mw-parser-output") or content
    else:
        # Parsoid/API output is a bare <div class="mw-parser-output"> without
        # the #mw-content-text wrapper.
        content = soup.find("div", class_="mw-parser-output") or soup
    return content


def _clean_content(content):
    """Strip non-article furniture from a parsed content element."""
    for c in content.find_all(string=lambda t: isinstance(t, Comment)):
        c.extract()

    for sel in DROP_SELECTORS:
        for el in content.select(sel):
            el.decompose()

    remove_sections_by_heading(content)
    return content


def extract_text_with_links(html_snippet: str) -> str:
    soup = BeautifulSoup(html_snippet, "html.parser")
    content = _content_root(soup)
    _clean_content(content)

    # Rewrite anchors → <link>
    for a in content.find_all("a"):
        href = a.get("href", "")
        title = normalize_wiki_title(href)
        if title:
            label = a.get_text(separator="", strip=False)
            new = soup.new_tag("link")
            new["title"] = title
            new.string = label
            a.replace_with(new)
        else:
            a.unwrap()

    # Remove cites
    for sup in content.find_all("sup"):
        sup.decompose()

    # Unwrap all non-link tags
    for tag in list(content.find_all()):
        if tag.name != "link":
            tag.unwrap()

    out = html.unescape(str(content))
    out = re.sub(r"[ \t]+\n", "\n", out)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()

    return out


# ------------------------------------------------------
# Graph-mode visible link extraction
# ------------------------------------------------------

def extract_link_titles(html_page: str) -> list[str]:
    """Titles of the links the agent can actually follow from a page.

    This is the canonical "graph" relation used by the pathfinder. It is
    derived from the same cleaned article body the agent is shown, so the
    shortest-path computation and the agent's legal moves agree.
    """
    soup = BeautifulSoup(html_page, "html.parser")
    content = _content_root(soup)
    if not content:
        return []
    _clean_content(content)

    found: set[str] = set()

    for a in content.find_all("a", href=True):
        if has_disallowed_ancestor(a):
            continue
        title = normalize_wiki_title_preserve_underscore(a["href"])
        if title:
            found.add(title)

    return sorted(found)
