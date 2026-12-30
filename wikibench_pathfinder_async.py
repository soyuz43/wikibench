#!/usr/bin/env python3
"""
wikibench_pathfinder_async.py
-----------------------------------
Efficient Wikipedia link pathfinder with:
 - Local caching (JSON per page)
 - Async concurrent link fetching (HTML parsed)
 - Bidirectional BFS
 - Optional live graph visualization of visited nodes
 - Polite rate limiting & retry/backoff
 - Strict visible in-body link extraction (now delegated to wikibench_linkextractor)
 - Path verification (each hop must be a real visible link)
"""

import os
import sys
import json
import time
import asyncio
import threading
import aiohttp
import urllib.parse
import networkx as nx
import matplotlib.pyplot as plt
from dotenv import load_dotenv

# NEW: import shared extractor module
from wikibench_linkextractor import extract_link_titles

# Load environment variables from .env file if present
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

load_dotenv()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(SCRIPT_DIR, "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

# ----------------------------------------------------------------------
# Logging utilities
# ----------------------------------------------------------------------
def debug(msg: str):
    """Debug logger controlled by WIKIBENCH_DEBUG env var."""
    if os.getenv("WIKIBENCH_DEBUG", "0").lower() in ("1", "true", "yes", "on"):
        print(f"[DEBUG] {msg}")

# Exclusions
EXCLUDE_TITLES = {
    "Doi (identifier)", "ISBN (identifier)", "Internet Archive",
    "Wayback Machine", "OCLC (identifier)", "PMC (identifier)",
    "PMID (identifier)", "ISSN (identifier)", "CiteSeerX (identifier)",
    "ARIA Charts", "Billboard 200", "Music Canada",
    "Recording Industry Association of America"
}

EXCLUDE_PATTERNS = [
    " (identifier)", " charts", " (magazine)", " (website)",
    "Archive.org", "AllMusic", "Discogs", "MusicBrainz"
]

HEADERS = {
    "User-Agent": "WikiBenchBot/0.3 (+https://github.com/soyuz43; contact: kebekad673@proton.me)",
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "en-US,en;q=0.9",
}

API_URL = "https://en.wikipedia.org/w/api.php"

# Work limits for a single path search. A search that exceeds them returns an
# explicit "incomplete" result instead of running unbounded.
MAX_SEARCH_PAGES = int(os.getenv("WIKIBENCH_MAX_SEARCH_PAGES", "400"))
MAX_SEARCH_SECONDS = float(os.getenv("WIKIBENCH_MAX_SEARCH_SECONDS", "120"))
MAX_BACKLINKS = int(os.getenv("WIKIBENCH_MAX_BACKLINKS", "5000"))

# Politeness / concurrency (defaults: ~6 rps; 8 concurrent connections)
MAX_RPS = float(os.getenv("WIKIBENCH_MAX_RPS", "6"))
MAX_CONCURRENCY = int(
    os.getenv("WIKIBENCH_MAX_CONCURRENCY")
    or os.getenv("WIKIBENCH_CONCURRENCY")
    or "8"
)
MAX_RETRIES = 5

# ------------------------------------------------------
# Cache Helpers
# ------------------------------------------------------

# Bump this whenever the link-extraction semantics change: entries written by
# an older extractor are invalidated instead of being reused (they may contain
# empty or wrong link lists).
LINK_CACHE_VERSION = 2


def cache_path(title: str) -> str:
    safe = title.replace("/", "_").replace(" ", "_")
    return os.path.join(CACHE_DIR, f"{safe}.json")


def load_cached_links(title: str):
    """Return cached links for `title`, or None when there is no usable entry.

    Cache entries are versioned. Entries written by an older extractor (bare
    JSON lists, or a different version) are treated as a cache miss so the page
    is fetched again with the current extraction rules.
    """
    path = cache_path(title)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        debug(f"Ignoring unreadable cache entry for {title}: {e}")
        return None
    if isinstance(data, dict) and data.get("v") == LINK_CACHE_VERSION:
        links = data.get("links")
        if isinstance(links, list):
            debug(f"Loading cached links for {title} from {path}")
            return links
        return None
    debug(f"Discarding stale cache entry for {title} (version mismatch)")
    return None


def save_cached_links(title: str, links):
    """Atomically write the link cache entry for `title`.

    The write goes to a unique temp file first and is then moved into place, so
    a concurrent reader never observes a half-written file.
    """
    path = cache_path(title)
    debug(f"Saving {len(links)} links for {title} to {path}")
    payload = {"v": LINK_CACHE_VERSION, "links": links}
    tmp_path = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except OSError as e:
        debug(f"Could not write cache entry for {title}: {e}")
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# ------------------------------------------------------
# Filtering & Normalization
# ------------------------------------------------------

def _norm_for_compare(title: str) -> str:
    # Compare both underscore and space forms fairly
    return title.replace("_", " ")


def should_exclude(title: str) -> bool:
    # Accepts underscore titles; compare against both variants
    t_space = _norm_for_compare(title)
    if t_space in EXCLUDE_TITLES:
        return True
    if any(p.lower() in t_space.lower() or p.lower().replace(" ", "_") in title.lower()
           for p in EXCLUDE_PATTERNS):
        return True
    if ":" in title:  # non-article namespaces (e.g., File:, Category:, Help:)
        return True
    return False


# ------------------------------------------------------
# Async Fetching (Visible Links) + Politeness
# ------------------------------------------------------

class FetchError(RuntimeError):
    """Raised when a page could not be fetched or parsed from Wikipedia."""


class RateLimiter:
    """Thread-safe token bucket shared by all concurrent searches (~ MAX_RPS/s)."""
    def __init__(self, rate: float):
        self.rate = max(rate, 0.1)
        self._capacity = max(1.0, self.rate)
        self._last = time.monotonic()
        self._allowance = self._capacity
        # threading.Lock (not asyncio.Lock) so separate asyncio.run() searches
        # running in different server threads still share one politeness budget.
        self._lock = threading.Lock()

    async def acquire(self):
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = now - self._last
                self._last = now
                self._allowance += elapsed * self.rate
                if self._allowance > self._capacity:
                    self._allowance = self._capacity
                if self._allowance >= 1.0:
                    self._allowance -= 1.0
                    return
                wait = (1.0 - self._allowance) / self.rate
            debug(f"RateLimiter sleeping {wait:.3f}s")
            await asyncio.sleep(wait)


rate_limiter = RateLimiter(MAX_RPS)


async def fetch_visible_links(session: aiohttp.ClientSession, title: str, limiter=None):
    """
    Fetch visible article links using the shared HTML link extractor.

    Replaces the old bespoke BeautifulSoup traversal with a clean call to:
        extract_link_titles(html)
    """

    cached = load_cached_links(title)
    if cached is not None:
        filtered = [l for l in cached if not should_exclude(l)]
        debug(f"[FETCH] {title}: using cache with {len(filtered)} links (raw {len(cached)})")
        return filtered

    title_norm = title.replace(" ", "_")
    params = {
        "action": "parse",
        "page": title_norm,
        "prop": "text",
        "format": "json",
        "redirects": 1,
    }
    debug(f"[FETCH] {title}: requesting {API_URL} with params={params}")

    # polite limiter + robust retry/backoff
    attempt = 0
    html = None
    while attempt < MAX_RETRIES:
        await (limiter or rate_limiter).acquire()
        attempt += 1
        try:
            async with session.get(API_URL, params=params, allow_redirects=True, headers=HEADERS) as resp:
                status = resp.status
                debug(f"[HTTP] {title}: status={status} attempt={attempt}")
                if status == 200:
                    raw = await resp.text(errors="ignore")
                    try:
                        data = json.loads(raw)
                    except ValueError:
                        # Keep compatibility with simple HTML fixtures/responses.
                        html = raw
                        break
                    if isinstance(data, dict) and "error" in data:
                        raise FetchError(f"Wikipedia API error for {title}: {data['error']}")
                    try:
                        html = data["parse"]["text"]["*"]
                    except (KeyError, TypeError):
                        raise FetchError(f"Wikipedia API returned no HTML for {title}")
                    break
                elif status in (429, 500, 502, 503, 504):
                    backoff = (2 ** (attempt - 1)) + (0.1 * attempt)
                    print(f"[WARN] {status} on {title}; backoff {backoff:.2f}s (attempt {attempt})")
                    await asyncio.sleep(backoff)
                else:
                    print(f"[WARN] Failed to fetch {title} ({status})")
                    raise FetchError(f"Failed to fetch {title} ({status})")
        except FetchError:
            raise
        except Exception as e:
            backoff = (2 ** (attempt - 1)) + (0.1 * attempt)
            print(f"[WARN] Network error fetching {title}: {e}; backoff {backoff:.2f}s")
            await asyncio.sleep(backoff)

    if html is None:
        debug(f"[FETCH] {title}: no HTML after {MAX_RETRIES} attempts")
        raise FetchError(f"Failed to fetch {title} after {MAX_RETRIES} attempts")

    # 🌟 NEW: extract all visible link titles using your shared extractor module
    raw_links = extract_link_titles(html)
    debug(f"[PARSE] {title}: extracted {len(raw_links)} raw links")

    # Apply exclusions
    final_links = sorted({l for l in raw_links if not should_exclude(l)})
    debug(f"[FILTER] {title}: {len(final_links)} links remain after exclusions")

    save_cached_links(title, final_links)
    return final_links


async def verify_path(session: aiohttp.ClientSession, path: list[str], limiter=None) -> bool:
    """Re-verify each hop as a real visible link."""
    debug(f"[VERIFY] Verifying path: {' -> '.join(path)}")
    for src, dst in zip(path, path[1:]):
        out = await fetch_visible_links(session, src, limiter=limiter)
        found = dst in out
        debug(f"[VERIFY] {src} → {dst} | found={found} | out_count={len(out)}")
        if not found:
            print(f"[VERIFY] Missing edge {src} -> {dst}")
            return False
    return True


# ------------------------------------------------------
# BFS
# ------------------------------------------------------

async def bidirectional_bfs(start, target, visualize=False, max_depth=6, info=None):
    """
    Find a shortest *directed* visible-link path from start to target.

    Wikipedia links are directed (A linking to B does not imply B links to A),
    so the target side cannot simply follow outgoing links backwards.  A
    level-by-level forward BFS guarantees the first path found is shortest.
    max_depth keeps its historical "per side" meaning: up to 2*max_depth hops.

    Returns: (path, meeting_node, parent_start, parent_target)
      - path: list[str] | None
      - meeting_node: str | None
      - parent_start: dict[child->parent] from the forward search
      - parent_target: dict[child->parent] (kept for API compatibility)
    """
    if info is None:
        info = {}
    info.update({
        "complete": True,
        "fetch_failures": 0,
        "pages_fetched": 0,
        "reason": None,
    })

    if start == target:
        return [start], start, {}, {}

    max_depth = max(0, int(max_depth))
    max_hops = max_depth * 2
    start_time = time.monotonic()
    deadline = start_time + MAX_SEARCH_SECONDS

    visited_start = {start}
    parent_start: dict[str, str] = {}
    parent_target: dict[str, str] = {}
    front = [start]
    pages_fetched = 0
    finished = False

    G = nx.Graph()
    G.add_nodes_from([start, target])
    pos = nx.spring_layout(G, seed=42, k=0.8)

    if visualize:
        plt.ion()
        plt.figure(figsize=(8, 6))

    connector = aiohttp.TCPConnector(limit=MAX_CONCURRENCY)
    timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(headers=HEADERS, connector=connector, timeout=timeout) as session:
        limiter = rate_limiter
        depth = 0
        while front and depth < max_hops:
            depth += 1
            remaining_time = deadline - time.monotonic()
            if remaining_time <= 0:
                info["complete"] = False
                info["reason"] = "time_limit"
                print(f"[INFO] Search stopped: time limit ({MAX_SEARCH_SECONDS}s) exceeded")
                break
            if pages_fetched + len(front) > MAX_SEARCH_PAGES:
                info["complete"] = False
                info["reason"] = "page_limit"
                print(f"[INFO] Search stopped: page limit ({MAX_SEARCH_PAGES} pages) exceeded")
                break

            print(f"[INFO] Depth {depth} | frontier size: {len(front)}")
            debug(f"[FRONT] {front[:10]} ...")

            tasks = [
                asyncio.create_task(fetch_visible_links(session, n, limiter=limiter))
                for n in front
            ]
            pages_fetched += len(front)
            info["pages_fetched"] = pages_fetched
            try:
                results = await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True),
                    timeout=remaining_time,
                )
            except asyncio.TimeoutError:
                info["complete"] = False
                info["reason"] = "time_limit"
                print(f"[INFO] Search stopped: time limit ({MAX_SEARCH_SECONDS}s) exceeded")
                break

            new_front: list[str] = []
            fetch_failed = False
            found_path = None

            for node, links in zip(front, results):
                if isinstance(links, BaseException):
                    if isinstance(links, asyncio.CancelledError):
                        raise links
                    fetch_failed = True
                    info["fetch_failures"] += 1
                    print(f"[WARN] Failed to expand {node}: {links}")
                    continue
                if not links:
                    debug(f"[EXPAND] {node}: 0 links")
                    continue
                debug(f"[EXPAND] {node}: {len(links)} links")
                for link in links:
                    if link in visited_start:
                        continue
                    visited_start.add(link)
                    parent_start[link] = node
                    G.add_edge(node, link)
                    if link == target:
                        path = [target]
                        cur = target
                        while cur in parent_start:
                            cur = parent_start[cur]
                            path.append(cur)
                        path.reverse()
                        found_path = path
                        break
                    new_front.append(link)
                if found_path is not None:
                    break

            if found_path is not None:
                debug(f"[PATH] found in {len(found_path) - 1} hops: {' -> '.join(found_path)}")
                if visualize:
                    pos = nx.spring_layout(G, pos=pos, fixed=list(pos.keys()), k=0.8)
                    visualize_graph(G, target, target, pos)
                    plt.ioff()
                    plt.show()
                return found_path, target, parent_start, parent_target

            if fetch_failed:
                info["complete"] = False
                info["reason"] = "fetch_failure"
                break

            front = new_front

            if visualize:
                pos = nx.spring_layout(G, pos=pos, fixed=list(pos.keys()), k=0.8)
                visualize_graph(G, None, target, pos)
        else:
            finished = True

    if info.get("reason") is None:
        info["reason"] = "depth_limit" if front else "no_path"
    if visualize:
        plt.ioff()
        plt.show()
    return None, None, parent_start, parent_target


# ------------------------------------------------------
# Visualization helpers (unchanged)
# ------------------------------------------------------

def visualize_graph(G, current_node, target, pos):
    plt.clf()
    node_colors = [
        "red" if n == target else
        "green" if n == current_node else
        "lightblue"
        for n in G.nodes()
    ]
    nx.draw(G, pos, with_labels=False, node_color=node_colors, node_size=80, alpha=0.8)
    plt.title(f"Exploring: {current_node if current_node else '...'}")
    plt.pause(0.001)


def visualize_search_path(forward_parents, backward_parents, meeting_node, start, goal, cache_dir):
    """
    Generate a simple text visualization of how the bidirectional search met.
    Writes a formatted tree-style view of the forward and backward exploration
    to a subdirectory within the cache directory (cache/viz/).
    """
    def build_path(parents, node):
        path = [node]
        while node in parents:
            node = parents[node]
            path.append(node)
        path.reverse()
        return path

    # forward: start -> ... -> meeting
    forward_path = build_path(forward_parents, meeting_node)
    # backward: target -> ... -> meeting
    backward_path = build_path(backward_parents, meeting_node)

    forward_depth = len(forward_path) - 1
    backward_depth = len(backward_path) - 1

    lines = []
    lines.append(f"Forward search (depth 0–{forward_depth}):")
    for i, node in enumerate(forward_path):
        indent = "     " * i
        lines.append(f"{indent}{node}")
        if i < len(forward_path) - 1:
            lines.append(f"{indent} └─> {forward_path[i+1]}")

    lines.append("")
    lines.append(f"Backward search (depth 0–{backward_depth}):")
    for i, node in enumerate(backward_path):
        indent = "     " * i
        lines.append(f"{indent}{node}")
        if i < len(backward_path) - 1:
            lines.append(f"{indent} └─> {backward_path[i+1]}")

    viz_text = "\n".join(lines)
    print(viz_text)

    # create subdirectory inside cache for visualizations
    viz_dir = os.path.join(cache_dir, "viz")
    os.makedirs(viz_dir, exist_ok=True)

    out_path = os.path.join(viz_dir, f"search_viz_{start}_to_{goal}.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(viz_text)

    print(f"[INFO] Saved search visualization to {out_path}")


# ------------------------------------------------------
# CLI Entry
# ------------------------------------------------------

if __name__ == "__main__":
    import sys
    import argparse

    parser = argparse.ArgumentParser(
        description="Find the shortest visible hyperlink path between two Wikipedia articles."
    )
    parser.add_argument("start", help="Start article title")
    parser.add_argument("target", help="Target article title")
    parser.add_argument("max_depth", nargs="?", type=int, default=None,
                        help="Maximum BFS depth per side (default: WIKIBENCH_MAX_DEPTH or 6)")
    parser.add_argument("--viz", action="store_true", help="Show live graph visualization")
    args = parser.parse_args()

    start = args.start.replace(" ", "_")
    target = args.target.replace(" ", "_")
    max_depth = args.max_depth if args.max_depth is not None else int(os.getenv("WIKIBENCH_MAX_DEPTH", "6"))

    visualize = args.viz or os.getenv("WIKIBENCH_VIZ", "0") == "1"

    print(f"[INFO] Searching path from '{start}' to '{target}' (max depth {max_depth})")
    print(f"[INFO] Viz={'ON' if visualize else 'OFF'} | MAX_RPS={MAX_RPS} | CONC={MAX_CONCURRENCY}")
    start_time = time.time()

    path, meeting_node, parent_start, parent_target = asyncio.run(
        bidirectional_bfs(start, target, visualize=visualize, max_depth=max_depth)
    )

    elapsed = time.time() - start_time

    if path:
        print(f"[SUCCESS] Path found in {len(path)-1} hops ({elapsed:.2f}s):")
        for step in path:
            print(f" → {step}")
        print(json.dumps(path, indent=2))

        if meeting_node is not None:
            visualize_search_path(parent_start, parent_target, meeting_node, start, target, CACHE_DIR)
    else:
        print(f"[FAILURE] No path found within depth {max_depth} ({elapsed:.2f}s)")
