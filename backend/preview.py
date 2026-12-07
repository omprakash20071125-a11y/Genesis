"""Bundle a generated static site into a single self-contained HTML document.

The resulting string is loaded into an <iframe srcdoc> in the dashboard, so it
must not rely on relative URLs for local files. We inline local stylesheets and
scripts, turn generated local images into data URIs, and leave external URLs
(fonts, image services, icon fonts) untouched.

`files` maps a relative path to its content (str or bytes).
"""

from __future__ import annotations

import base64
import mimetypes
import os
import re
from urllib.parse import unquote

_LINK_RE = re.compile(r"<link\b[^>]*>", re.IGNORECASE)
_SCRIPT_RE = re.compile(r"<script\b([^>]*)>\s*</script>", re.IGNORECASE)
_SRC_IN_ATTRS_RE = re.compile(r"""(?<![\w-])src\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
_TYPE_IN_ATTRS_RE = re.compile(r"""(?<![\w-])type\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
_DEFER_RE = re.compile(r"(?<![\w-])defer(?![\w-])", re.IGNORECASE)
_HREF_RE = re.compile(r"""(?<![\w-])href\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
_REL_RE = re.compile(r"""(?<![\w-])rel\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
_MEDIA_RE = re.compile(r"""(?<![\w-])media\s*=\s*["']([^"']+)["']""", re.IGNORECASE)

# Only touch src/poster on media-like tags (never on <script>).
_MEDIA_TAG_RE = re.compile(r"<(?:img|source|video|audio|track|embed|iframe|input)\b[^>]*>", re.IGNORECASE)
_SRC_ATTR_RE = re.compile(r"""((?<![\w-])(?:src|poster)\s*=\s*["'])([^"']+)(["'])""", re.IGNORECASE)

_CSS_URL_RE = re.compile(r"""url\(\s*(["']?)([^)"']+)\1\s*\)""", re.IGNORECASE)
_A_HREF_RE = re.compile(r"""(<a\b[^>]*?href=["'])([^"']+)(["'])""", re.IGNORECASE)
_VIEWPORT_RE = re.compile(r"""<meta[^>]+name=["']viewport["']""", re.IGNORECASE)

_VIEWPORT_TAG = '\n  <meta name="viewport" content="width=device-width, initial-scale=1">'


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _is_local(ref: str) -> bool:
    ref = (ref or "").strip()
    return bool(ref) and not ref.lower().startswith(
        ("http://", "https://", "//", "data:", "#", "mailto:", "tel:", "blob:", "javascript:")
    )


def _normalize(ref: str) -> str:
    clean = unquote(ref.split("#")[0].split("?")[0]).replace("\\", "/")
    parts: list[str] = []
    for p in clean.split("/"):
        if p in ("", "."):
            continue
        if p == "..":
            if parts:
                parts.pop()
            continue
        parts.append(p)
    return "/".join(parts)


def _lookup(ref: str, files: dict):
    clean = _normalize(ref)
    if not clean:
        return None
    if clean in files:
        return files[clean]
    for name, content in files.items():
        if _normalize(name) == clean:
            return content
    base = os.path.basename(clean)
    for name, content in files.items():
        if os.path.basename(name) == base:
            return content
    return None


def _text(content) -> str:
    if isinstance(content, (bytes, bytearray)):
        return bytes(content).decode("utf-8", errors="replace")
    return str(content)


def _data_uri(path: str, files: dict) -> str | None:
    content = _lookup(path, files)
    if content is None:
        return None
    mime = mimetypes.guess_type(_normalize(path))[0] or "application/octet-stream"
    if isinstance(content, str):
        content = content.encode("utf-8")
    encoded = base64.b64encode(bytes(content)).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _escape_closing(text: str, tag: str) -> str:
    """Stop inlined content from terminating its own <script>/<style> tag."""
    return re.sub(rf"</({tag})", r"<\\/\1", text, flags=re.IGNORECASE)


def _inline_css_assets(css: str, files: dict) -> str:
    def _url(m):
        ref = m.group(2).strip()
        if not _is_local(ref):
            return m.group(0)
        uri = _data_uri(ref, files)
        return f"url({uri})" if uri else m.group(0)

    return _CSS_URL_RE.sub(_url, css)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def build_preview_html(files: dict) -> str:
    if not files:
        return "<!doctype html><html><body style='font-family:system-ui;padding:2rem;color:#666'>No preview available.</body></html>"

    entry = "index.html" if "index.html" in files else next(
        (f for f in files if f.lower().endswith((".html", ".htm"))), None
    )
    if entry is None:
        return "<!doctype html><html><body style='font-family:system-ui;padding:2rem;color:#666'>No HTML entry file was generated.</body></html>"

    html = _text(files[entry])

    # 1. Local media (<img src>, <source src>, <video poster>, ...) -> data URIs.
    def _media_tag(tag_m):
        def _attr(m):
            ref = m.group(2).strip()
            if not _is_local(ref):
                return m.group(0)
            uri = _data_uri(ref, files)
            return f"{m.group(1)}{uri}{m.group(3)}" if uri else m.group(0)

        return _SRC_ATTR_RE.sub(_attr, tag_m.group(0))

    html = _MEDIA_TAG_RE.sub(_media_tag, html)

    # 2. url(...) in inline <style> blocks and style="" attributes (local only).
    #    Unquoted data URIs are safe: base64 has no quotes, spaces or parentheses,
    #    so this also works inside a double-quoted style="" attribute.
    def _css_url(m):
        ref = m.group(2).strip()
        if not _is_local(ref):
            return m.group(0)
        uri = _data_uri(ref, files)
        return f"url({uri})" if uri else m.group(0)

    html = _CSS_URL_RE.sub(_css_url, html)

    # 3. Multi-page nav links won't resolve inside a single srcdoc frame.
    def _anchor(m):
        href = m.group(2)
        if _is_local(href):
            frag = href.split("#", 1)[1] if "#" in href else ""
            return f"{m.group(1)}#{frag}{m.group(3)}"
        return m.group(0)

    html = _A_HREF_RE.sub(_anchor, html)

    # 4. Local <link> tags: stylesheets become <style>, icons become data URIs.
    def _link(m):
        tag = m.group(0)
        href_m = _HREF_RE.search(tag)
        if not href_m:
            return tag
        href = href_m.group(1).strip()
        if not _is_local(href):
            return tag
        rel_m = _REL_RE.search(tag)
        rel = rel_m.group(1).lower() if rel_m else ""
        is_css = href.lower().split("?")[0].split("#")[0].endswith(".css") or "stylesheet" in rel
        if is_css:
            css = _lookup(href, files)
            if css is None:
                return tag
            css = _escape_closing(_inline_css_assets(_text(css), files), "style")
            media_m = _MEDIA_RE.search(tag)
            media_attr = f' media="{media_m.group(1)}"' if media_m else ""
            return f"<style{media_attr}>\n{css}\n</style>"
        uri = _data_uri(href, files)
        if uri is None:
            return tag
        return tag.replace(href_m.group(0), f'href="{uri}"', 1)

    html = _LINK_RE.sub(_link, html)

    # 5. Local scripts. Done last so the inlined JS is never rewritten by the
    #    regex passes above. Inline scripts ignore `defer`, so classic deferred
    #    scripts are moved to the end of <body> (same ordering semantics).
    #    type="module" is preserved (inline module scripts are deferred natively).
    deferred: list[str] = []

    def _script(m):
        attrs = m.group(1)
        src_m = _SRC_IN_ATTRS_RE.search(attrs)
        if not src_m:
            return m.group(0)
        src = src_m.group(1).strip()
        if not _is_local(src):
            return m.group(0)
        js = _lookup(src, files)
        if js is None:
            return m.group(0)
        js = _escape_closing(_text(js), "script")
        type_m = _TYPE_IN_ATTRS_RE.search(attrs)
        type_value = type_m.group(1) if type_m else ""
        type_attr = f' type="{type_value}"' if type_value else ""
        tag = f"<script{type_attr}>\n{js}\n</script>"
        if _DEFER_RE.search(attrs) and type_value.lower() != "module":
            deferred.append(tag)
            return ""
        return tag

    html = _SCRIPT_RE.sub(_script, html)

    if deferred:
        block = "\n" + "\n".join(deferred) + "\n"
        idx = html.lower().rfind("</body>")
        html = html[:idx] + block + html[idx:] if idx != -1 else html + block

    # 6. Make sure the preview is mobile-responsive.
    if "<head" in html.lower() and not _VIEWPORT_RE.search(html):
        html = re.sub(
            r"(<head\b[^>]*>)",
            lambda m: m.group(1) + _VIEWPORT_TAG,
            html,
            count=1,
            flags=re.IGNORECASE,
        )

    return html
