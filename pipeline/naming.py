"""Choose one public name for every stop, and say which names need a person.

The first rule that applies wins:

    1. an override in the names CSV (final, and never flagged);
    2. the source's own name, if it is not in the local script;
    3. the English name tag, unless it is generic ("Bus Stop");
    4. the English name tag of another stop with the same local name;
    5. a saved address lookup, shown as "Near ...";
    6. transliteration, always flagged.

Looked-up names are never numbered. Where two share a road name, the lookup's
locality is added if it tells them apart. Names that are still the same stay the
same: stop_id keeps the stops distinct.

A generic name ("Bus Stop") does not say where a stop is, so the locality from
the stop's saved lookup is added to it. This applies to any source but an
override.

Every name except an override is then put in title case by the config's rule.

Review notes (readings, extra flags and suggested names) are written by hand.
They are shown for approval and never change a name. An approved suggestion
becomes an override. A name accepted as it is gets recorded as settled, with the
reasons it was flagged for. If the name or those reasons change, it is flagged
again.
"""

from __future__ import annotations

import csv
import io
import re
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from pipeline.translit import transliterate

CACHE_COLUMNS = ["stop_id", "lon", "lat", "zoom", "label", "detail", "detail_truncated",
                 "provider"]
REVIEW_COLUMNS = ["stop_id", "reading", "flag", "suggestion", "settled_name",
                  "settled_reasons"]
CACHE_MATCH_DEG = 0.00005       # about 5 m: a lookup for a moved stop is not reused
NOMINATIM_URL = "https://nominatim.openstreetmap.org/reverse"
USER_AGENT = "transit-shade-pipeline/1.0"       # no personal details
REQUEST_GAP_S = 1.1             # Nominatim allows at most one request a second


class NamingError(Exception):
    """The names cannot be built."""


@dataclass
class Named:
    stop_id: str
    mode: str
    current: str            # the imported name, empty if the stop has none
    name: str               # empty only if there is nothing to go on
    source: str
    reasons: list = field(default_factory=list)
    suggestion: str = ""
    reading: str = ""
    settled: bool = False   # accepted as it is, so no longer flagged


# ── Small tests on names ────────────────────────────────────────────────────

def squash(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text or "").split())


def same_text(a: str, b: str) -> bool:
    return squash(a).casefold() == squash(b).casefold()


def in_script(text: str, script: dict | None) -> bool:
    if not script or not text:
        return False
    low, high = script["unicode_range"]
    return any(low <= ord(c) <= high for c in text)


def is_generic(text: str, rules: dict) -> bool:
    return any(same_text(text, g) for g in rules["generic_names"])


def title_case(name: str, rules: dict) -> str:
    """Plain title case and comma spacing. Spelling is left alone.

    - A word written wholly in lowercase gets a capital, except a connecting word
      after the first.
    - A listed acronym is written in capitals, however the source typed it. It
      must be a whole word: "P.Orr" is not the acronym ORR.
    - Other capitals are kept. Only a phrase that is all capitals and has a long
      word ("MGR STATUE") is lowered, never an abbreviation like "IIT/CLRI".
    """
    settings = rules["title_case"]
    acronyms = {a.upper() for a in settings["acronyms"]}
    connecting = {w.casefold() for w in settings["lowercase_words"]}
    fixed = re.sub(r"\s+([,])", r"\1", squash(name))
    fixed = re.sub(r",(?=[^\s\d])", ", ", fixed)
    shouting = (fixed.isupper() and len(fixed.split()) > 1
                and any(len(part) > 4 for part in re.findall(r"[^\W\d_]+", fixed)))

    parts = re.split(r"([\s/\-(),&]+)", fixed)      # words at the even positions
    first = True
    for i in range(0, len(parts), 2):
        word = parts[i]
        if not word:
            continue
        bare = word.strip(".'")
        if bare.upper() in acronyms:
            word = word.replace(bare, bare.upper())
        elif shouting and len(re.sub(r"\W", "", word)) > 3:
            word = word.capitalize()
        elif word.islower() and word[0].isalpha() and (first or word not in connecting):
            word = word[0].upper() + word[1:]
        parts[i], first = word, False
    return "".join(parts)


# ── Saved lookups ───────────────────────────────────────────────────────────

def read_csv(path: Path, columns: list) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle, strict=True))
    if not rows or rows[0] != columns:
        raise NamingError(f"{path.name}: first line must be '{','.join(columns)}'")
    out = []
    for number, row in enumerate(rows[1:], start=2):
        if not row:
            continue
        if len(row) != len(columns):
            raise NamingError(f"{path.name} row {number}: has {len(row)} columns, "
                              f"expected {len(columns)}")
        out.append(dict(zip(columns, (cell.strip() for cell in row))))
    repeated = sorted(i for i, n in Counter(r["stop_id"] for r in out).items() if n > 1)
    if repeated:
        raise NamingError(f"{path.name}: more than one row for {', '.join(repeated)}")
    return out


def csv_text(columns: list, rows: list[dict]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def cached_for(stop: dict, cache: dict) -> dict | None:
    row = cache.get(stop["stop_id"])
    if row is None or abs(float(row["lon"]) - stop["lon"]) > CACHE_MATCH_DEG \
            or abs(float(row["lat"]) - stop["lat"]) > CACHE_MATCH_DEG:
        return None
    return row


def parse_lookup(row: dict, rules: dict) -> dict:
    """Split a saved lookup into the road (or None), the suburb its label keeps,
    a locality (a place name, and whether it is an administrative area), and the
    neighbourhood its address names ahead of any ward or zone (or None)."""
    geocode = rules["reverse_geocode"]

    def rejected(part: str) -> bool:
        return part.isdigit() or any(re.search(p, part) for p in geocode["reject_patterns"])

    def admin_name(part: str) -> str | None:
        """The place name inside an administrative area such as a numbered zone."""
        for pattern in geocode["admin_area_patterns"]:
            if found := re.search(pattern, part):
                return found.group(1).strip()
        return None

    def split(text: str) -> list[str]:
        return [p for p in (squash(p) for p in text.split(",")) if p]

    label, detail = split(row["label"]), split(row["detail"])
    if row["detail_truncated"] == "yes":
        detail = detail[:-1]                    # the last part is cut short
    if not label:
        raise NamingError(f"{row['stop_id']}: the saved lookup is empty")

    head = label[0]
    road = None if rejected(head) or admin_name(head) else head

    def first_place(parts: list[str]) -> tuple[str, bool] | None:
        for part in parts:
            if rejected(part) or (road and same_text(part, road)):
                continue
            inside = admin_name(part)
            return (inside, True) if inside else (part, False)
        return None

    locality = first_place(label[1:]) or first_place(detail[1:])
    suburb = next((p for p in label[1:2] if not rejected(p) and not admin_name(p)), None)
    # Only a part followed by a ward or zone counts: later parts are wider areas,
    # such as the city.
    neighbourhood = None
    candidate = None
    for part in detail[1:]:
        if rejected(part) or admin_name(part):
            neighbourhood = candidate
            break
        if candidate is None and not (road and same_text(part, road)):
            candidate = part
    return {"road": road, "locality": locality, "suburb": suburb,
            "neighbourhood": neighbourhood}


def with_place(road: str, place: str | None) -> str:
    if not place or place.casefold() in road.casefold():
        return road
    return f"{road}, {place}"


def lookup_label(answer: dict) -> str:
    """April 2026's choice from a Nominatim answer: a name, an amenity or a road,
    then the suburb."""
    address = answer.get("address", {})
    road = address.get("road", "")
    suburb = next((address[k] for k in ("suburb", "neighbourhood", "quarter", "village")
                   if address.get(k)), "")
    amenity = next((address[k] for k in ("amenity", "shop", "tourism") if address.get(k)), "")
    name = answer.get("name", "")
    base = (name if name and name != road else amenity or road) \
        or answer.get("display_name", "").split(",")[0]
    return with_place(base, suburb) if base else ""


def nominatim(lat: float, lon: float, zoom: int) -> dict:
    import requests
    response = requests.get(
        NOMINATIM_URL, timeout=30, headers={"User-Agent": USER_AGENT},
        params={"lat": lat, "lon": lon, "zoom": zoom, "format": "json",
                "addressdetails": 1, "accept-language": "en"})
    response.raise_for_status()
    return response.json()


def look_up(stop: dict, rules: dict, fetch=nominatim, wait=time.sleep) -> dict | None:
    """Ask at each zoom level until the answer names a road. Keeps the first
    answer with anything at all if none does."""
    fallback = None
    for zoom in rules["reverse_geocode"]["zooms"]:
        wait(REQUEST_GAP_S)
        answer = fetch(stop["lat"], stop["lon"], zoom)
        label = lookup_label(answer)
        if not label:
            continue
        row = {"stop_id": stop["stop_id"], "lon": f"{stop['lon']:.7f}",
               "lat": f"{stop['lat']:.7f}", "zoom": str(zoom), "label": label,
               "detail": answer.get("display_name", ""), "detail_truncated": "no",
               "provider": "nominatim"}
        if parse_lookup(row, rules)["road"]:
            return row
        fallback = fallback or row
    return fallback


# ── The rules ───────────────────────────────────────────────────────────────

def needs_lookup(stop: dict, rules: dict) -> bool:
    """True if naming the stop uses an address: it has no usable name, or its
    name is generic."""
    if is_generic(stop["source_name"], rules):
        return True
    english = stop["name_en"]
    return not stop["source_name"] and (
        not english or is_generic(english, rules) or in_script(english, rules["local_script"]))


def resolve(stops: list[dict], overrides, cache: dict, notes: dict, rules: dict) -> list[Named]:
    """`stops` hold stop_id, mode, lon, lat, stop_name, source_name and name_en."""
    script = rules["local_script"]
    by_id = {o.stop_id: o for o in overrides if o.stop_id}
    by_name = {(o.mode, o.source_name): o for o in overrides if o.source_name}
    known = {s["stop_id"] for s in stops}
    if unknown := sorted(set(by_id) - known):
        raise NamingError(f"overrides name stops that do not exist: {', '.join(unknown)}")

    def english_of(stop):
        english = squash(stop["name_en"])
        return "" if in_script(english, script) else english

    # English spellings used elsewhere for each local name.
    spellings: dict[str, Counter] = defaultdict(Counter)
    for stop in stops:
        if in_script(stop["source_name"], script) and english_of(stop):
            if not is_generic(english_of(stop), rules):
                spellings[squash(stop["source_name"])][english_of(stop)] += 1

    results, geocoded, generic = [], {}, {}
    for stop in sorted(stops, key=lambda s: s["stop_id"]):
        source, english = squash(stop["source_name"]), english_of(stop)
        item = Named(stop["stop_id"], stop["mode"], stop["stop_name"] or "", "", "")
        results.append(item)
        override = by_id.get(item.stop_id) or by_name.get((item.mode, stop["source_name"]))
        if override:
            item.name, item.source = override.name, "override"
            continue
        usable = "" if is_generic(english, rules) else english
        local = in_script(source, script)
        if english and not usable and (not source or local):
            item.reasons.append(f"generic English name ignored ({english})")
        if source and not local:
            item.name, item.source = source, "name"
            if is_generic(source, rules):
                row = cached_for(stop, cache) if rules["reverse_geocode"]["enabled"] else None
                generic[item.stop_id] = parse_lookup(row, rules) if row else None
            if english and not same_text(english, source):
                item.reasons.append(f"English name tag differs ({english})")
        elif usable:
            item.name, item.source = usable, "name:en"
            if local and len({squash(s).casefold() for s in spellings[source]}) > 1:
                others = ", ".join(sorted(spellings[source]))
                item.reasons.append(f"one local name has several English spellings ({others})")
        elif local and spellings.get(source):
            # The commonest spelling; ties go to the first in alphabetical order.
            item.name = min(spellings[source].items(), key=lambda kv: (-kv[1], kv[0]))[0]
            item.source = "borrowed name:en"
            item.reasons.append("English name borrowed from another stop with the same local name")
        elif local:
            item.name = transliterate(source, script["id"])
            item.source = "transliteration"
            item.reasons.append("transliterated: no English name")
        else:
            item.source = "lookup"
            row = cached_for(stop, cache) if rules["reverse_geocode"]["enabled"] else None
            if row is None:
                item.source = "none"
                item.reasons.append("no saved lookup (run with --geocode)")
            else:
                geocoded[item.stop_id] = parse_lookup(row, rules)

    _name_lookups(results, geocoded, rules)
    _place_generic_names(results, generic, rules)

    for item in results:
        if item.source != "override" and item.name:
            if item.source in ("name:en", "borrowed name:en") \
                    and len(item.name) > rules["max_name_length"]:
                item.reasons.append("long name")
            item.name = title_case(item.name, rules)

    for stop_id, note in notes.items():
        if stop_id not in known:
            raise NamingError(f"review notes name a stop that does not exist: {stop_id}")
    for item in results:
        note = notes.get(item.stop_id)
        if note is None:
            continue
        item.reading = note["reading"]
        if item.source == "override":
            continue                    # the override has settled it
        if note["flag"]:
            item.reasons.append(note["flag"])
        if note["suggestion"]:
            item.suggestion = note["suggestion"]
    for item in results:
        if (note := notes.get(item.stop_id)) and item.source != "override":
            _settle(item, note)
    return results


def _settle(item: Named, note: dict) -> None:
    """Clear the flags of a name that was accepted, if nothing has changed."""
    if not note["settled_name"]:
        return
    if item.name != note["settled_name"]:
        item.reasons.append(f"the name changed since it was settled (was {note['settled_name']})")
    elif "; ".join(item.reasons) == note["settled_reasons"]:
        item.reasons, item.suggestion, item.settled = [], "", True


def _place_generic_names(results: list[Named], generic: dict, rules: dict) -> None:
    """Add the saved locality to each generic name."""
    for item in results:
        if item.stop_id not in generic:
            continue
        parsed = generic[item.stop_id]
        locality = parsed and parsed["locality"]
        if not locality:
            item.reasons.append("the name is generic, and no saved lookup gives a locality")
            continue
        place, administrative = locality
        if administrative and parsed["neighbourhood"]:
            place, administrative = parsed["neighbourhood"], False
        if in_script(place, rules["local_script"]):
            place = transliterate(place, rules["local_script"]["id"])
            item.reasons.append("the locality is in the local script; transliterated")
        if administrative:
            item.reasons.append("locality is an administrative zone, which may be wider "
                                "than the neighbourhood")
        item.name = rules["generic_format"].format(name=item.name, locality=place)


def _name_lookups(results: list[Named], geocoded: dict, rules: dict) -> None:
    """Turn parsed lookups into names, using localities only to tell repeats apart."""
    script = rules["local_script"]
    roads: dict[str, list] = defaultdict(list)
    for stop_id, parsed in geocoded.items():
        if parsed["road"]:
            roads[parsed["road"].casefold()].append(parsed)
    for members in roads.values():
        localities = {(p["locality"] or ("", False))[0].casefold() for p in members}
        for parsed in members:
            parsed["tell_apart"] = len(members) > 1 and len(localities) > 1

    for item in results:
        parsed = geocoded.get(item.stop_id)
        if parsed is None:
            continue
        road, locality = parsed["road"], parsed["locality"]
        if road is None:
            if locality is None:
                item.source = "none"
                item.reasons.append("the saved lookup names no road or area")
                continue
            base = locality[0]
            item.reasons.append("no road name in the lookup; area only")
        elif parsed["tell_apart"]:
            base = with_place(road, locality[0] if locality else None)
            if locality and locality[1] and base != road:
                item.reasons.append("locality is an administrative zone, which may be wider "
                                    "than the neighbourhood")
        else:
            base = with_place(road, parsed["suburb"])
        if in_script(base, script):
            base = transliterate(base, script["id"])
            item.reasons.append("lookup result is in the local script; transliterated")
        form = rules["reverse_geocode"]["name_format"]
        item.name = form.format(name=base)
