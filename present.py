"""Turn tool results into listing cards, and store saved listings.

The agent prompt is unchanged. This module only reads what a turn already
returned and the rental database, then decides whether the page shows a grid,
one listing, or neither.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from google.api_core.exceptions import GoogleAPICallError

import accounts
import followups
from scripts import bq

ROOT = Path(__file__).parent
RENTALS_DB = ROOT / "scripts" / "rentals.db"
SESSIONS_DB = ROOT / "conversations.db"
UI_DB = ROOT / "ui.db"
STATIC_DIR = ROOT / "static"

# Background column load for a new chat. The model does not see this call.
# The page attaches it to the user turn that follows it.
PREFETCH_MAPPINGS_CALL_ID = "prefetch-read-mappings"

LISTING_TOOLS = {
    "search_listings",
    "cheapest_in_neighborhood",
    "get_deals",
    "best_deals_in_neighborhood",
    "commute_from_listing",
}

SORTS = {"recent", "rent_asc", "rent_desc", "neighborhood", "beds", "deal"}

# A singular ask wins even when the sentence also says "show me".
_SINGULAR = re.compile(
    r"\b("
    r"the cheapest(?!\s+(apartments|listings|units|options|studios|deals)\b)|"
    r"cheapest (apartment|unit|listing|studio|one)\b|"
    r"the most expensive(?!\s+(apartments|listings|units|options|studios)\b)|"
    r"most expensive (apartment|unit|listing|studio)\b|"
    r"the best deal(?!s\b)|"
    r"best deal(?!s\b)|"
    r"top deal(?!s\b)|"
    r"this apartment|this unit|this listing|"
    r"that apartment|that unit|"
    r"tell me about|"
    r"an example"
    r")\b",
    re.IGNORECASE,
)
_OPTIONS = re.compile(
    r"\b(apartments|listings|units|options|studios|places|deals)\b|"
    r"\b(show me|find me|find|list|compare)\b",
    re.IGNORECASE,
)
_UNIT = re.compile(r"(?:#\s*|unit\s+)([A-Za-z0-9]+)", re.IGNORECASE)
_CHEAP = re.compile(r"\b(cheapest|least expensive|lowest rent)\b", re.IGNORECASE)
_EXPENSIVE = re.compile(r"\b(most expensive|highest rent|priciest)\b", re.IGNORECASE)
_DEAL = re.compile(r"\b(best deal|top deal|deal score)\b", re.IGNORECASE)

_ui_lock = threading.Lock()
_tls = threading.local()


def init_ui() -> None:
    accounts.ensure_schema()


def _rentals():
    """Read-only connection reused on this thread.

    Opening SQLite for every card was most of the wait when a chat or the
    saved list rendered. The connection stays read-only.
    """
    conn = getattr(_tls, "rentals", None)
    if conn is not None:
        return conn
    uri = RENTALS_DB.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    _tls.rentals = conn
    return conn


def _drop_rentals(conn) -> None:
    if getattr(_tls, "rentals", None) is conn:
        _tls.rentals = None
    try:
        conn.close()
    except sqlite3.Error:
        pass


def _ui():
    conn = sqlite3.connect(UI_DB)
    conn.row_factory = sqlite3.Row
    return conn


def _sessions():
    conn = sqlite3.connect(SESSIONS_DB, timeout=5)
    conn.row_factory = sqlite3.Row
    return conn


def _rentals_ready() -> bool:
    return bq.prod() or RENTALS_DB.exists()


def _ui_ready() -> bool:
    return bq.prod() or UI_DB.exists()


def _sessions_ready() -> bool:
    return bq.prod() or SESSIONS_DB.exists()


def _rows(connect, sql: str, params: tuple | list = ()) -> list[dict]:
    if bq.prod():
        return bq.query_dicts(sql, params)
    conn = connect()
    try:
        return [dict(row) for row in conn.execute(sql, params)]
    except sqlite3.Error:
        if connect is not _rentals:
            raise
        # A replaced rentals.db leaves this thread holding the old file.
        _drop_rentals(conn)
        return [dict(row) for row in _rentals().execute(sql, params)]
    finally:
        if connect is not _rentals:
            conn.close()


def favorite_ids(account_id: str | None) -> set[str]:
    if not account_id or not _ui_ready():
        return set()
    return {
        row["listing_id"]
        for row in _rows(
            _ui,
            "SELECT listing_id FROM favorites WHERE account_id = ?",
            (account_id,),
        )
    }


def _clip(text, limit: int = 320) -> str | None:
    if not text:
        return None
    text = " ".join(str(text).split())
    if not text:
        return None
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _photo_url(url: str | None) -> str | None:
    """Card image. Local files are only for scoring; the page uses the CDN link."""
    if not url:
        return None
    parsed = urlparse(str(url).strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    if parsed.netloc.lower() == "undefined":
        return None
    return parsed.geturl()


def _number(value):
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number.is_integer():
        return int(number)
    return number


def _cards(ids: list[str], saved: set[str] | None = None) -> list[dict]:
    if not ids or not _rentals_ready():
        return []
    saved = set() if saved is None else saved
    placeholders = ",".join("?" * len(ids))
    # The first-photo aggregate is limited to these ids. Grouping every photo
    # in listing_images made each Saved click scan the whole table in prod.
    rows = _rows(
        _rentals,
            f"""
            SELECT l.listing_id, l.name AS building, l.street, l.unit, l.neighborhood,
                   l.beds, l.baths, l.sqft, l.rent, l.url,
                   l.lat, l.lng, l.description, r.deal_score, i.image_url
            FROM listings l
            LEFT JOIN regression_results r ON r.listing_id = l.listing_id
            LEFT JOIN (
                SELECT listing_id, MIN(position) AS position
                FROM listing_images
                WHERE listing_id IN ({placeholders})
                GROUP BY listing_id
            ) first_image ON first_image.listing_id = l.listing_id
            LEFT JOIN listing_images i
                ON i.listing_id = first_image.listing_id
               AND i.position = first_image.position
            WHERE l.listing_id IN ({placeholders})
            """,
            (*ids, *ids),
    )
    by_id = {row["listing_id"]: row for row in rows}
    cards = []
    for listing_id in ids:
        row = by_id.get(listing_id)
        if row is None:
            continue
        link = row["url"] or None
        cards.append({
            "listing_id": listing_id,
            "building": row["building"],
            "street": row["street"],
            "unit": row["unit"],
            "neighborhood": row["neighborhood"],
            "lat": _number(row["lat"]),
            "lng": _number(row["lng"]),
            "beds": _number(row["beds"]),
            "baths": _number(row["baths"]),
            "sqft": _number(row["sqft"]),
            "rent": _number(row["rent"]),
            "url": link,
            "deal_score": _number(row["deal_score"]),
            "image": _photo_url(row["image_url"]),
            "description": _clip(row["description"]),
            "favorited": listing_id in saved,
        })
    return cards


def cards_for(ids: list[str], account_id: str | None = None) -> list[dict]:
    seen = []
    for listing_id in ids:
        if listing_id and listing_id not in seen:
            seen.append(str(listing_id))
    return _cards(seen, saved=favorite_ids(account_id))


def _parse_result(result) -> object | None:
    if isinstance(result, (dict, list)):
        return result
    if not isinstance(result, str) or not result:
        return None
    try:
        return json.loads(result)
    except json.JSONDecodeError:
        return None


def _refs_from_call(call: dict) -> list[dict]:
    data = _parse_result(call.get("result"))
    if not isinstance(data, dict) or data.get("error"):
        return []
    name = call.get("name")
    if name in LISTING_TOOLS:
        refs = []
        for row in data.get("listings") or []:
            if isinstance(row, dict) and row.get("listing_id"):
                refs.append({"listing_id": str(row["listing_id"])})
        return refs
    if name == "show_listing_map" and data.get("listing_id"):
        return [{"listing_id": str(data["listing_id"])}]
    if name != "run_sql":
        return []
    columns = [str(column).lower() for column in data.get("columns") or []]
    rows = data.get("rows") or []
    if not columns or not isinstance(rows, list):
        return []

    def index(*names: str) -> int:
        for candidate in names:
            if candidate in columns:
                return columns.index(candidate)
        return -1

    id_at = index("listing_id")
    url_at = index("url")
    name_at = index("name", "building")
    unit_at = index("unit")
    refs = []
    for row in rows:
        if not isinstance(row, (list, tuple)):
            continue
        if id_at >= 0 and id_at < len(row) and row[id_at]:
            refs.append({"listing_id": str(row[id_at])})
        elif url_at >= 0 and url_at < len(row) and row[url_at]:
            refs.append({"url": str(row[url_at])})
        elif (
            name_at >= 0
            and unit_at >= 0
            and name_at < len(row)
            and unit_at < len(row)
            and row[name_at]
            and row[unit_at] not in (None, "")
        ):
            refs.append({"name": str(row[name_at]), "unit": str(row[unit_at])})
    return refs


def _resolve_refs(refs: list[dict]) -> list[str]:
    if not refs or not _rentals_ready():
        return []
    wanted_ids = [ref["listing_id"] for ref in refs if ref.get("listing_id")]
    wanted_urls = [ref["url"] for ref in refs if ref.get("url")]
    pairs = [(ref["name"], ref["unit"]) for ref in refs if ref.get("name") and ref.get("unit") is not None]
    known = set()
    if wanted_ids:
        marks = ",".join("?" * len(wanted_ids))
        known = {
            row["listing_id"]
            for row in _rows(
                _rentals,
                f"SELECT listing_id FROM listings WHERE listing_id IN ({marks})",
                wanted_ids,
            )
        }
    url_map = {}
    if wanted_urls:
        marks = ",".join("?" * len(wanted_urls))
        url_map = {
            row["url"]: row["listing_id"]
            for row in _rows(
                _rentals,
                f"SELECT listing_id, url FROM listings WHERE url IN ({marks})",
                wanted_urls,
            )
        }
    pair_map = {}
    for building, unit in pairs:
        found = _rows(
            _rentals,
            """
            SELECT listing_id FROM listings
            WHERE lower(name) = lower(?) AND lower(unit) = lower(?)
            ORDER BY listing_id
            LIMIT 1
            """,
            (building, unit),
        )
        if found:
            pair_map[(building.casefold(), unit.casefold())] = found[0]["listing_id"]

    ordered = []
    seen = set()
    for ref in refs:
        listing_id = None
        if ref.get("listing_id") and ref["listing_id"] in known:
            listing_id = ref["listing_id"]
        elif ref.get("url"):
            listing_id = url_map.get(ref["url"])
        elif ref.get("name") and ref.get("unit") is not None:
            listing_id = pair_map.get((ref["name"].casefold(), ref["unit"].casefold()))
        if listing_id and listing_id not in seen:
            seen.add(listing_id)
            ordered.append(listing_id)
    return ordered


def classify(question: str) -> str:
    """Return 'single', 'grid', or 'auto' from the wording of the question."""
    if _SINGULAR.search(question or ""):
        return "single"
    if _OPTIONS.search(question or ""):
        return "grid"
    return "auto"


def _superlative(question: str) -> str | None:
    if _EXPENSIVE.search(question or ""):
        return "rent_desc"
    if _DEAL.search(question or ""):
        return "deal"
    if _CHEAP.search(question or ""):
        return "rent_asc"
    return None


def _metrics(ids: list[str]) -> dict[str, dict]:
    if not ids or not _rentals_ready():
        return {}
    marks = ",".join("?" * len(ids))
    rows = _rows(
        _rentals,
        f"""
        SELECT l.listing_id, l.unit, l.rent, r.deal_score
        FROM listings l
        LEFT JOIN regression_results r ON r.listing_id = l.listing_id
        WHERE l.listing_id IN ({marks})
        """,
        ids,
    )
    return {row["listing_id"]: row for row in rows}


def _choose_single(question: str, groups: list[list[str]], metrics: dict[str, dict] | None = None) -> str:
    for group in reversed(groups):
        if len(group) == 1:
            return group[0]
    pool = max(groups, key=len)
    ordered = []
    seen = set()
    for group in groups:
        for listing_id in group:
            if listing_id not in seen:
                seen.add(listing_id)
                ordered.append(listing_id)
    if metrics is None:
        metrics = _metrics(ordered)
    unit_match = _UNIT.search(question or "")
    if unit_match:
        token = unit_match.group(1).casefold()
        for listing_id in ordered:
            unit = str((metrics.get(listing_id) or {"unit": ""})["unit"] or "").casefold()
            if unit == token or unit.lstrip("0") == token.lstrip("0"):
                return listing_id
    kind = _superlative(question)
    ranked = [listing_id for listing_id in pool if listing_id in metrics] or pool

    def rent(listing_id: str):
        value = metrics[listing_id]["rent"] if listing_id in metrics else None
        return value

    def deal(listing_id: str):
        value = metrics[listing_id]["deal_score"] if listing_id in metrics else None
        return value

    if kind == "rent_desc":
        priced = [listing_id for listing_id in ranked if rent(listing_id) is not None]
        if priced:
            return max(priced, key=rent)
    elif kind == "deal":
        scored = [listing_id for listing_id in ranked if deal(listing_id) is not None]
        if scored:
            return max(scored, key=deal)
    elif kind == "rent_asc":
        priced = [listing_id for listing_id in ranked if rent(listing_id) is not None]
        if priced:
            return min(priced, key=rent)
    return ranked[0]


def _mentioned(answer: str, cards: list[dict]) -> list[dict]:
    """Listings whose name the written answer actually uses, in that order."""
    folded = (answer or "").casefold()
    if not folded:
        return []
    found = []
    for card in cards:
        name = str(card.get("building") or "").strip()
        if len(name) < 6:
            continue
        at = folded.find(name.casefold())
        if at >= 0:
            found.append((at, card))
    found.sort(key=lambda item: item[0])
    return [card for _, card in found]


def _pin(label, lat, lng, kind: str, listing_id: str | None = None) -> dict | None:
    if lat is None or lng is None:
        return None
    pin = {"label": label or "Place", "lat": lat, "lng": lng, "kind": kind}
    if listing_id:
        pin["listing_id"] = listing_id
    return pin


def _visuals(tool_calls: list[dict]) -> tuple[list[dict], dict]:
    charts = []
    pins = []
    circles = []
    routes = []
    for call in tool_calls or []:
        data = _parse_result(call.get("result"))
        if not isinstance(data, dict) or data.get("error"):
            continue
        chart = data.get("chart")
        if isinstance(chart, dict) and chart.get("points"):
            charts.append(chart)
            if chart.get("type") == "map":
                for point in chart.get("points") or []:
                    if isinstance(point, dict) and point.get("lat") is not None:
                        circles.append(point)
        name = call.get("name")
        if name in {"neighborhood_activities", "search_places"}:
            for place in data.get("places") or []:
                if not isinstance(place, dict):
                    continue
                pin = _pin(place.get("name") or place.get("address"), place.get("lat"), place.get("lng"), "place")
                if pin:
                    pins.append(pin)
        if name == "show_listing_map":
            pin = _pin(data.get("street") or data.get("building"), data.get("lat"), data.get("lng"), "listing", data.get("listing_id"))
            if pin:
                pins.append(pin)
        if name == "commute_from_listing":
            for row in data.get("listings") or []:
                if not isinstance(row, dict) or row.get("error"):
                    continue
                pin = _pin(row.get("street") or row.get("building"), row.get("lat"), row.get("lng"), "listing", row.get("listing_id"))
                if pin:
                    pins.append(pin)
                if row.get("encoded_polyline"):
                    routes.append({
                        "listing_id": row.get("listing_id"),
                        "origin": row.get("origin"),
                        "destination": row.get("destination") or data.get("destination"),
                        "minutes": row.get("duration_minutes"),
                        "polyline": row.get("encoded_polyline"),
                    })
    return charts, {"pins": pins, "circles": circles, "routes": routes}


def _with_listing_pins(payload: dict, listings: list[dict], charts: list[dict]) -> dict | None:
    pins = list(payload["pins"])
    heat = any(chart.get("type") == "map" for chart in charts)
    if not heat:
        seen = {pin.get("listing_id") for pin in pins if pin.get("listing_id")}
        for card in listings:
            if card.get("lat") is None or card["listing_id"] in seen:
                continue
            pin = _pin(card.get("street") or card.get("building"), card.get("lat"), card.get("lng"), "listing", card["listing_id"])
            if pin:
                pins.append(pin)
                seen.add(card["listing_id"])
    if not pins and not payload["circles"] and not payload["routes"]:
        return None
    payload = dict(payload)
    payload["pins"] = pins[:25]
    return payload


def resolve_display(
    question: str,
    tool_calls: list[dict],
    answer: str | None = None,
    profile: dict | None = None,
    account_id: str | None = None,
) -> dict:
    """Decide the card layout for one turn and load the listing cards."""
    charts, map_payload = _visuals(tool_calls)
    listings: list[dict] = []
    display = "none"
    try:
        groups = []
        for call in tool_calls or []:
            ids = _resolve_refs(_refs_from_call(call))
            if ids:
                groups.append(ids)
        if groups:
            mode = classify(question)
            unique = []
            seen = set()
            for group in groups:
                for listing_id in group:
                    if listing_id not in seen:
                        seen.add(listing_id)
                        unique.append(listing_id)
            by_id = {card["listing_id"]: card for card in _cards(unique, saved=favorite_ids(account_id))}
            named = _mentioned(answer or "", [by_id[listing_id] for listing_id in unique if listing_id in by_id])
            # A singular question can still be answered with several apartments.
            # Show a card for each one the reply names.
            if len(named) >= 2:
                display, listings = "paired", named
            else:
                single = mode == "single" or (mode == "auto" and len(unique) == 1)
                if single:
                    if named:
                        cards = named[:1]
                    else:
                        pick = _choose_single(question, groups, by_id)
                        cards = [by_id[pick]] if pick in by_id else []
                    if cards:
                        display, listings = "single", cards[:1]
                else:
                    largest = max(groups, key=len)
                    # A later set of the same size is the refined search.
                    for group in groups:
                        if len(group) == len(largest):
                            largest = group
                    cards = [by_id[listing_id] for listing_id in largest if listing_id in by_id]
                    if cards:
                        display, listings = "grid", cards
    except (sqlite3.Error, GoogleAPICallError):
        display, listings = "none", []
    shown = _with_listing_pins(map_payload, listings, charts)
    suggestions = followups.suggest(question, tool_calls, listings, charts, profile)
    return {
        "display": display,
        "listings": listings,
        "charts": [chart for chart in charts if chart.get("type") != "map"],
        "map": shown,
        "follow_ups": suggestions,
    }


def _text_content(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                parts.append(str(part.get("text") or ""))
        return "\n".join(part for part in parts if part)
    return ""


def _load_items(session_id: str, user_id: str) -> list[dict]:
    if not _sessions_ready():
        return []
    rows = _rows(
        _sessions,
        """
        SELECT m.message_data
        FROM agent_messages m
        JOIN agent_sessions s ON s.session_id = m.session_id
        WHERE m.session_id = ? AND s.user_id = ?
        ORDER BY m.id
        """,
        (session_id, user_id),
    )
    items = []
    for row in rows:
        try:
            items.append(json.loads(row["message_data"]))
        except json.JSONDecodeError:
            continue
    return items


def _call_from(item: dict) -> dict:
    args = item.get("arguments") or "{}"
    if isinstance(args, str):
        try:
            args = json.loads(args) if args else {}
        except json.JSONDecodeError:
            args = {"query": args} if item.get("name") == "run_sql" else {}
    return {
        "name": item.get("name") or "tool",
        "args": args if isinstance(args, dict) else {},
        "result": "",
    }


def _turns(items: list[dict], account_id: str | None = None, profile: dict | None = None) -> list[dict]:
    turns = []
    current = None
    pending: dict[str, dict] = {}
    # The column catalog is stored before the user message it belongs to.
    leading: list[dict] = []

    def close():
        nonlocal current
        if current is None:
            return
        presented = resolve_display(
            current["user"], current["tool_calls"], current["response"], profile, account_id
        )
        turns.append({
            "user": current["user"],
            "response": current["response"],
            "tool_calls": current["tool_calls"],
            "display": presented["display"],
            "listings": presented["listings"],
            "charts": presented["charts"],
            "map": presented["map"],
            "follow_ups": presented["follow_ups"],
        })
        current = None

    for item in items:
        kind = item.get("type")
        if kind == "function_call":
            call = _call_from(item)
            call_id = item.get("call_id")
            if call_id == PREFETCH_MAPPINGS_CALL_ID:
                leading.append(call)
                pending[call_id] = call
                continue
            if current is None:
                current = {"user": "", "response": "", "tool_calls": []}
            current["tool_calls"].append(call)
            if call_id:
                pending[call_id] = call
            continue
        if kind == "function_call_output":
            call = pending.get(item.get("call_id"))
            if call is not None:
                call["result"] = item.get("output") or ""
                # A model message before a tool ran was a draft, not the final answer.
                if current is not None and item.get("call_id") != PREFETCH_MAPPINGS_CALL_ID:
                    current["response"] = ""
            continue
        if item.get("role") == "user":
            close()
            current = {
                "user": _text_content(item.get("content")),
                "response": "",
                "tool_calls": leading,
            }
            leading = []
            continue
        if item.get("role") == "assistant" or kind == "message":
            if current is None:
                current = {"user": "", "response": "", "tool_calls": []}
            text = _text_content(item.get("content"))
            current["response"] = (current["response"] + "\n\n" + text).strip() if current["response"] else text
    if current is None and leading:
        current = {"user": "", "response": "", "tool_calls": leading}
    close()
    return [turn for turn in turns if turn["user"] or turn["response"] or turn["tool_calls"]]


def _title_from(text: str) -> str:
    text = " ".join((text or "").split())
    if not text:
        return "Chat"
    if len(text) > 72:
        return text[:71].rstrip() + "…"
    return text


def _user_title(blob: str | None) -> str | None:
    if not blob:
        return None
    try:
        item = json.loads(blob)
    except (json.JSONDecodeError, TypeError):
        return None
    if isinstance(item, dict) and item.get("role") == "user":
        return _title_from(_text_content(item.get("content")))
    return None


def _title_from_messages(session_id: str, first_blob: str | None) -> str:
    """Title from the first user message, without reading later tool payloads."""
    title = _user_title(first_blob)
    if title:
        return title
    # The first stored row is the question. Scan this session only when it is not.
    if not first_blob:
        return "Chat"
    try:
        json.loads(first_blob)
    except (json.JSONDecodeError, TypeError):
        return "Chat"
    rows = _rows(
        _sessions,
        "SELECT message_data FROM agent_messages WHERE session_id = ? ORDER BY id",
        (session_id,),
    )
    for row in rows:
        title = _user_title(row["message_data"])
        if title:
            return title
    return "Chat"


def list_threads(user_id: str) -> list[dict]:
    if not user_id or not _sessions_ready():
        return []
    from session_store import ensure_session_schema

    ensure_session_schema()
    # The first message is joined through a grouped id, not a subquery in ON.
    # BigQuery rejects that subquery ("Unsupported subquery with table in join
    # predicate"), so /threads 500s in prod and the sidebar stays empty.
    # user_id keeps one browser's chats out of every other browser's sidebar.
    rows = _rows(
        _sessions,
        """
        SELECT s.session_id, s.updated_at, m.message_data
        FROM agent_sessions s
        JOIN agent_messages m ON m.session_id = s.session_id
        JOIN (
            SELECT session_id, MIN(id) AS id
            FROM agent_messages
            GROUP BY session_id
        ) first_msg ON first_msg.session_id = m.session_id AND first_msg.id = m.id
        WHERE s.user_id = ?
        ORDER BY s.updated_at DESC
        """,
        (user_id,),
    )
    return [
        {
            "session_id": row["session_id"],
            "title": _title_from_messages(row["session_id"], row["message_data"]),
            "updated_at": row["updated_at"],
        }
        for row in rows
    ]


def load_thread(session_id: str, user_id: str) -> dict | None:
    if not user_id or not _sessions_ready():
        return None
    from session_store import ensure_session_schema

    ensure_session_schema()
    found = _rows(
        _sessions,
        """
        SELECT session_id FROM agent_sessions
        WHERE session_id = ? AND user_id = ?
        """,
        (session_id, user_id),
    )
    if not found:
        return None
    turns = _turns(_load_items(session_id, user_id), user_id, accounts.get_profile(user_id))
    title = _title_from(next((turn["user"] for turn in turns if turn["user"]), ""))
    return {"session_id": session_id, "title": title, "turns": turns}


def _missing_last(value):
    return (value is None, value)


def list_favorites(account_id: str, sort: str) -> dict:
    chosen = sort if sort in SORTS else "recent"
    if not account_id or not _ui_ready() or not _rentals_ready():
        return {"sort": chosen, "listings": []}
    stamps = {
        row["listing_id"]: row["favorited_at"]
        for row in _rows(
            _ui,
            "SELECT listing_id, favorited_at FROM favorites WHERE account_id = ?",
            (account_id,),
        )
    }
    if not stamps:
        return {"sort": chosen, "listings": []}
    cards = _cards(list(stamps), saved=set(stamps))

    def neighborhood(card):
        return (card.get("neighborhood") or "", card.get("building") or "")

    def beds(card):
        return (card.get("beds") is None, card.get("beds") if card.get("beds") is not None else 0, card.get("rent") is None, card.get("rent") or 0)

    if chosen == "rent_asc":
        cards.sort(key=lambda card: _missing_last(card.get("rent")))
    elif chosen == "rent_desc":
        cards.sort(key=lambda card: (card.get("rent") is None, -(card.get("rent") or 0)))
    elif chosen == "neighborhood":
        cards.sort(key=neighborhood)
    elif chosen == "beds":
        cards.sort(key=beds)
    elif chosen == "deal":
        cards.sort(key=lambda card: (card.get("deal_score") is None, -(card.get("deal_score") or 0)))
    else:
        cards.sort(key=lambda card: stamps.get(card["listing_id"]) or "", reverse=True)
    return {"sort": chosen, "listings": cards}


def _saved_amenities(ids: list[str]) -> dict[str, list[str]]:
    placeholders = ",".join("?" * len(ids))
    by_id: dict[str, list[str]] = {}
    for row in _rows(
        _rentals,
        f"SELECT listing_id, amenity FROM listing_amenities WHERE listing_id IN ({placeholders}) "
        "ORDER BY listing_id, amenity",
        tuple(ids),
    ):
        by_id.setdefault(row["listing_id"], []).append(row["amenity"])
    return by_id


def _tally(values) -> str:
    counts: dict = {}
    for value in values:
        if value is not None and value != "":
            counts[value] = counts.get(value, 0) + 1
    ranked = sorted(counts.items(), key=lambda item: (-item[1], str(item[0])))
    return ", ".join(f"{value} ({count})" for value, count in ranked)


def _saved_line(card: dict) -> str:
    place = ", ".join(part for part in (card.get("building"), card.get("neighborhood")) if part)
    facts = []
    if card.get("beds") is not None:
        facts.append("studio" if card["beds"] == 0 else f"{card['beds']} bed")
    if card.get("baths") is not None:
        facts.append(f"{card['baths']} bath")
    if card.get("sqft"):
        facts.append(f"{card['sqft']} sqft")
    if card.get("rent") is not None:
        facts.append(f"${card['rent']:,}/mo")
    if card.get("deal_score") is not None:
        facts.append(f"deal score {card['deal_score']}")
    return f"- {card['listing_id']}: {place}. {', '.join(facts)}."


def saved_listings_text(account_id: str | None, limit: int = 20) -> str:
    """Saved listings as a prompt block: what this account is looking for across chats."""
    if not account_id or not _ui_ready() or not _rentals_ready():
        return ""
    try:
        stamps = _rows(
            _ui,
            "SELECT listing_id, favorited_at FROM favorites WHERE account_id = ?",
            (account_id,),
        )
        recent = sorted(stamps, key=lambda row: row["favorited_at"] or "", reverse=True)[:limit]
        ids = [row["listing_id"] for row in recent]
        if not ids:
            return ""
        cards = _cards(ids, saved=set(ids))
        amenities = _saved_amenities(ids)
    except (sqlite3.Error, GoogleAPICallError):
        return ""
    if not cards:
        return ""

    rents = sorted(card["rent"] for card in cards if card.get("rent") is not None)
    summary = []
    if rents:
        median = rents[len(rents) // 2] if len(rents) % 2 else round((rents[len(rents) // 2 - 1] + rents[len(rents) // 2]) / 2)
        summary.append(f"Rent ${rents[0]:,} to ${rents[-1]:,}, median ${median:,}.")
    neighborhoods = _tally(card.get("neighborhood") for card in cards)
    if neighborhoods:
        summary.append(f"Neighborhoods: {neighborhoods}.")
    beds = _tally("studio" if card.get("beds") == 0 else card.get("beds") for card in cards)
    if beds:
        summary.append(f"Bedrooms: {beds}.")
    shared = _tally(name for card in cards for name in amenities.get(card["listing_id"], []))
    if shared:
        summary.append(f"Amenities, by how many saved listings have them: {shared}.")

    shown = f"{len(cards)} most recent of {len(stamps)}" if len(stamps) > len(cards) else str(len(cards))
    return (
        f"Saved listings for this signed-in account ({shown}, newest first). "
        "They show what the user is looking for: rent, neighborhoods, size, and amenities. "
        "When a request leaves any of those open, or says \"my budget\", \"my neighborhoods\", "
        "or \"like the ones I saved\", fill them in from these listings and say in one short "
        "clause what you assumed. A criterion the user states in the message wins. "
        "Do not ask the user to save or confirm a preference.\n"
        + " ".join(summary)
        + "\n"
        + "\n".join(_saved_line(card) for card in cards)
    )


def add_favorite(account_id: str, listing_id: str) -> dict | None:
    if not account_id:
        return None
    init_ui()
    cards = _cards([listing_id], saved={listing_id})
    if not cards:
        return None
    stamp = datetime.now(timezone.utc).isoformat()
    # BigQuery rejects overlapping writes to favorites. One instance queues
    # them here; other instances retry inside the BigQuery call.
    with _ui_lock:
        if bq.prod():
            bq.upsert_favorite(account_id, listing_id, stamp)
        else:
            conn = _ui()
            try:
                conn.execute(
                    """
                    INSERT INTO favorites (account_id, listing_id, favorited_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(account_id, listing_id) DO UPDATE SET favorited_at = excluded.favorited_at
                    """,
                    (account_id, listing_id, stamp),
                )
                conn.commit()
            finally:
                conn.close()
    cards[0]["favorited"] = True
    return cards[0]


def remove_favorite(account_id: str, listing_id: str) -> bool:
    if not account_id:
        return False
    if bq.prod():
        with _ui_lock:
            return bq.delete_favorite(account_id, listing_id)
    if not UI_DB.exists():
        return False
    with _ui_lock:
        conn = _ui()
        try:
            cursor = conn.execute(
                "DELETE FROM favorites WHERE account_id = ? AND listing_id = ?",
                (account_id, listing_id),
            )
            conn.commit()
            return cursor.rowcount > 0
        finally:
            conn.close()
