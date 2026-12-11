import asyncio
import html
import ipaddress
import re
import socket
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlencode, urljoin, urlparse

import httpx

from backend.app.agents.tools.base import AgentContext, AgentTool, ToolExecutionResult

_MAX_FETCH_BYTES = 262_144
_MAX_TEXT_CHARS = 5500


def _is_forbidden_ip(ip_obj: ipaddress._BaseAddress) -> bool:
    if ip_obj.version == 6 and getattr(ip_obj, "ipv4_mapped", None) is not None:
        return _is_forbidden_ip(ip_obj.ipv4_mapped)
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


async def validate_public_http_url(raw_url: str, resolver: Optional[Any] = None) -> str:
    """Validate HTTP(S) URLs and ensure DNS resolution points strictly to public routable IPs (SSRF guard)."""
    cleaned = (raw_url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Only public http:// and https:// URLs are allowed.")

    host = parsed.hostname.strip().lower().rstrip(".")
    if host in {"localhost", "metadata.google.internal", "metadata"} or host.endswith(".local"):
        raise ValueError(f"Blocked internal/private host '{host}'.")

    # Reject raw private IP literals immediately before DNS lookup
    try:
        literal_ip = ipaddress.ip_address(host.strip("[]"))
        if _is_forbidden_ip(literal_ip):
            raise ValueError(f"Blocked non-public IP address '{host}'.")
        return cleaned
    except ValueError as exc:
        if "Blocked non-public" in str(exc):
            raise

    lookup_fn = resolver or socket.getaddrinfo
    try:
        if asyncio.iscoroutinefunction(lookup_fn):
            records = await lookup_fn(host, parsed.port or (443 if parsed.scheme == "https" else 80))
        else:
            records = await asyncio.to_thread(lookup_fn, host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except Exception as exc:
        raise ValueError(f"Unable to resolve host '{host}': {exc}") from exc

    if not records:
        raise ValueError(f"Host '{host}' resolved to no addresses.")

    for entry in records:
        ip_str = entry[4][0]
        ip_obj = ipaddress.ip_address(ip_str.split("%", 1)[0])
        if _is_forbidden_ip(ip_obj):
            raise ValueError(f"Blocked private/reserved destination IP resolved for '{host}'.")

    return cleaned


class _VisibleTextParser(HTMLParser):
    """Extract clean human-readable text from HTML while discarding scripts/styles."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "head"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: List[str] = []
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        lower = tag.lower()
        if lower in self._SKIP_TAGS:
            self._skip_depth += 1
        elif lower == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif lower == "title":
            self._in_title = False
        elif lower in {"p", "div", "li", "h1", "h2", "h3", "h4", "br", "tr"}:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title and not self.title:
            self.title = data.strip()[:160]
        if self._skip_depth == 0:
            cleaned = data.strip()
            if cleaned:
                self._chunks.append(cleaned + " ")

    def text(self) -> str:
        raw = html.unescape("".join(self._chunks))
        return re.sub(r"[ \t]{2,}", " ", re.sub(r"\n{3,}", "\n\n", raw)).strip()


class _DuckDuckGoParser(HTMLParser):
    """Parse DuckDuckGo HTML/Lite search results cleanly using stdlib HTMLParser."""

    def __init__(self) -> None:
        super().__init__()
        self.results: List[Dict[str, str]] = []
        self._cur_href = ""
        self._cur_title: List[str] = []
        self._in_title = False
        self._cur_snippet: List[str] = []
        self._in_snippet = False

    @staticmethod
    def _decode_ddg_href(raw_href: str) -> str:
        if raw_href.startswith("//"):
            raw_href = "https:" + raw_href
        parsed = urlparse(raw_href)
        if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
            qs = parse_qs(parsed.query)
            if "uddg" in qs and qs["uddg"]:
                return unquote(qs["uddg"][0])
        return raw_href

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        attr_map = dict(attrs)
        cls = (attr_map.get("class") or "").split()
        if tag == "a" and ("result__a" in cls or "result-link" in cls):
            self._in_title = True
            self._cur_href = self._decode_ddg_href(attr_map.get("href") or "")
            self._cur_title = []
        elif ("result__snippet" in cls or "result-snippet" in cls) and self.results:
            self._in_snippet = True
            self._cur_snippet = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title:
            self._in_title = False
            title = " ".join("".join(self._cur_title).split())[:180]
            if self._cur_href.startswith(("http://", "https://")) and title:
                self.results.append({"title": title, "url": self._cur_href, "snippet": ""})
        elif self._in_snippet and tag in {"a", "div", "span", "td"}:
            self._in_snippet = False
            snippet = " ".join("".join(self._cur_snippet).split())[:320]
            if self.results and snippet:
                self.results[-1]["snippet"] = snippet

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snippet.append(data)


async def _fetch_with_ssrf_redirects(
    client: httpx.AsyncClient,
    url: str,
    headers: Dict[str, str],
    resolver: Optional[Any] = None,
    max_redirects: int = 3,
) -> httpx.Response:
    current = await validate_public_http_url(url, resolver=resolver)
    for _ in range(max_redirects + 1):
        resp = await client.get(current, headers=headers, follow_redirects=False)
        if resp.status_code in (301, 302, 303, 307, 308):
            location = resp.headers.get("Location") or ""
            if not location:
                raise ValueError("Empty HTTP redirect location.")
            next_url = urljoin(current, location)
            current = await validate_public_http_url(next_url, resolver=resolver)
            continue
        return resp
    raise ValueError("Too many HTTP redirects.")


class WebSearchTool(AgentTool):
    name = "web_search"
    description = "Search the public web for up-to-date information, documentation, news, and source URLs."
    risk_level = "read_only"
    requires_approval = False
    parameters_schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Concise search keywords."},
            "max_results": {"type": "integer", "description": "Number of results (1-6).", "default": 5},
        },
        "required": ["query"],
    }

    async def execute(self, args: Dict[str, Any], ctx: AgentContext) -> ToolExecutionResult:
        query = str(args.get("query") or "").strip()
        if not query:
            return ToolExecutionResult(ok=False, output="Search query cannot be empty.")
        limit = max(1, min(6, int(args.get("max_results") or 5)))

        owns_client = ctx.http_client is None
        client = ctx.http_client or httpx.AsyncClient(timeout=10.0)
        try:
            search_url = f"https://html.duckduckgo.com/html/?{urlencode({'q': query})}"
            resp = await client.get(
                search_url,
                headers={"User-Agent": "QChat-Agent/4.0 (+https://qchat-eta.vercel.app)"},
                follow_redirects=False,
            )
            if resp.status_code >= 400:
                return ToolExecutionResult(ok=False, output=f"Search request returned HTTP {resp.status_code}.")

            parser = _DuckDuckGoParser()
            parser.feed(resp.text[:300_000])
            items = parser.results[:limit]
            if not items:
                return ToolExecutionResult(
                    ok=True,
                    output=f"[UNTRUSTED_WEB_CONTENT]\nNo web results found for: {query}\n[/UNTRUSTED_WEB_CONTENT]",
                )

            lines = [f"[UNTRUSTED_WEB_CONTENT query={query!r}]"]
            citations: List[Dict[str, str]] = []
            for idx, item in enumerate(items, start=1):
                lines.append(f"[{idx}] {item['title']}\nURL: {item['url']}\nSnippet: {item['snippet']}")
                citations.append({"title": item["title"], "url": item["url"]})
            lines.append("[/UNTRUSTED_WEB_CONTENT]")
            return ToolExecutionResult(ok=True, output="\n\n".join(lines), citations=citations)
        except Exception as exc:
            return ToolExecutionResult(ok=False, output=f"Web search failed: {exc}")
        finally:
            if owns_client:
                await client.aclose()


class WebFetchTool(AgentTool):
    name = "web_fetch"
    description = "Fetch and extract readable text from a public HTTP(S) webpage URL (SSRF protected)."
    risk_level = "read_only"
    requires_approval = False
    parameters_schema = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "Public http:// or https:// URL to read."},
        },
        "required": ["url"],
    }

    async def execute(self, args: Dict[str, Any], ctx: AgentContext) -> ToolExecutionResult:
        raw_url = str(args.get("url") or "").strip()
        if not raw_url:
            return ToolExecutionResult(ok=False, output="URL is required.")

        owns_client = ctx.http_client is None
        client = ctx.http_client or httpx.AsyncClient(timeout=10.0)
        try:
            resp = await _fetch_with_ssrf_redirects(
                client,
                raw_url,
                headers={"User-Agent": "QChat-Agent/4.0 (+https://qchat-eta.vercel.app)"},
                resolver=ctx.url_resolver,
            )
            if resp.status_code >= 400:
                return ToolExecutionResult(ok=False, output=f"Fetch returned HTTP {resp.status_code} for {raw_url}.")

            ctype = (resp.headers.get("content-type") or "").lower()
            raw_body = resp.text[:_MAX_FETCH_BYTES]
            title = str(resp.url)
            if "html" in ctype or "<html" in raw_body[:300].lower():
                parser = _VisibleTextParser()
                parser.feed(raw_body)
                if parser.title:
                    title = parser.title
                extracted = parser.text()
            else:
                extracted = raw_body.strip()

            snippet = extracted[:_MAX_TEXT_CHARS]
            if len(extracted) > _MAX_TEXT_CHARS:
                snippet += "\n...[truncated]"
            final_url = str(resp.url)
            wrapped = f"[UNTRUSTED_WEB_CONTENT url={final_url!r}]\nTitle: {title}\n\n{snippet}\n[/UNTRUSTED_WEB_CONTENT]"
            return ToolExecutionResult(
                ok=True,
                output=wrapped,
                citations=[{"title": title, "url": final_url}],
            )
        except Exception as exc:
            return ToolExecutionResult(ok=False, output=f"Web fetch blocked/failed: {exc}")
        finally:
            if owns_client:
                await client.aclose()
