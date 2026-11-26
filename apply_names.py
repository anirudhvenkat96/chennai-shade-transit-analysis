import sys, json, re, csv
sys.stdout.reconfigure(encoding='utf-8')

STATIONS_FILE   = 'outputs/stations.geojson'
SUGGESTIONS_CSV = 'outputs/name_suggestions.csv'

# ── Tamil transliterator (same mapping as transliterate_names.py) ──────────
CONSONANTS = {
    '\u0B95':'k','\u0B99':'ng','\u0B9A':'ch','\u0B9E':'ny','\u0B9F':'t',
    '\u0BA3':'n','\u0BA4':'th','\u0BA8':'n','\u0BA9':'n','\u0BAA':'p',
    '\u0BAE':'m','\u0BAF':'y','\u0BB0':'r','\u0BB1':'tr','\u0BB2':'l',
    '\u0BB3':'l','\u0BB4':'zh','\u0BB5':'v','\u0BB6':'sh','\u0BB7':'sh',
    '\u0BB8':'s','\u0BB9':'h','\u0B9C':'j',
}
INDEPENDENT_VOWELS = {
    '\u0B85':'a','\u0B86':'aa','\u0B87':'i','\u0B88':'ii','\u0B89':'u',
    '\u0B8A':'uu','\u0B8E':'e','\u0B8F':'ee','\u0B90':'ai','\u0B92':'o',
    '\u0B93':'oo','\u0B94':'au',
}
VOWEL_SIGNS = {
    '\u0BBE':'aa','\u0BBF':'i','\u0BC0':'ii','\u0BC1':'u','\u0BC2':'uu',
    '\u0BC6':'e','\u0BC7':'ee','\u0BC8':'ai','\u0BCA':'o','\u0BCB':'oo',
    '\u0BCC':'au',
}
VIRAMA = '\u0BCD'

def transliterate_tamil(text):
    result, chars, i = [], list(text), 0
    while i < len(chars):
        c = chars[i]
        if c in CONSONANTS:
            roman = CONSONANTS[c]
            if i + 1 < len(chars):
                nxt = chars[i+1]
                if nxt == VIRAMA:
                    result.append(roman); i += 2; continue
                if nxt in VOWEL_SIGNS:
                    result.append(roman + VOWEL_SIGNS[nxt]); i += 2; continue
            result.append(roman + 'a')
        elif c in INDEPENDENT_VOWELS:
            result.append(INDEPENDENT_VOWELS[c])
        elif c in VOWEL_SIGNS:
            result.append(VOWEL_SIGNS[c])
        elif c == VIRAMA:
            pass
        elif c == '\u0B82':
            result.append('m')
        else:
            result.append(c)
        i += 1
    return ' '.join(w.capitalize() for w in ''.join(result).strip().split())

def has_tamil(s):
    return any('\u0B80' <= c <= '\u0BFF' for c in s)

# ── Cleanup rules ──────────────────────────────────────────────────────────
# Matches ", Zone N Neighbourhood" or ", Zone NN Neighbourhood"
ZONE_SUFFIX  = re.compile(r',\s*Zone\s+\d+\s+\w[\w\s]*$', re.IGNORECASE)
# CMWSSB/administrative fallbacks — not useful as stop names
BAD_PATTERNS = re.compile(r'^CMWSSB Division \d+', re.IGNORECASE)

def clean_suggestion(raw):
    """Strip zone suffix; transliterate Tamil; drop CMWSSB noise."""
    if not raw:
        return None

    # Transliterate Tamil portions
    if has_tamil(raw):
        # Split on comma, transliterate each part, rejoin
        parts = [transliterate_tamil(p.strip()) if has_tamil(p) else p.strip()
                 for p in raw.split(',')]
        raw = ', '.join(p for p in parts if p)

    # Remove ", Zone N ..." suffix
    cleaned = ZONE_SUFFIX.sub('', raw).strip().rstrip(',').strip()

    # Reject pure CMWSSB division names — fall back to raw road only
    if BAD_PATTERNS.match(cleaned):
        return None

    return cleaned if cleaned else None

# ── Load suggestions ───────────────────────────────────────────────────────
rows = []
with open(SUGGESTIONS_CSV, encoding='utf-8', newline='') as f:
    for row in csv.DictReader(f):
        rows.append(row)

# Build stop_id → cleaned suggestion
suggestions = {}
for row in rows:
    sid     = int(row['stop_id'])
    cleaned = clean_suggestion(row['suggestion'])
    suggestions[sid] = cleaned

# ── Deduplicate: append sequential number where multiple stops share a name ─
from collections import Counter, defaultdict

name_count   = Counter(v for v in suggestions.values() if v)
name_seen    = defaultdict(int)
final_names  = {}

for sid, name in suggestions.items():
    if name and name_count[name] > 1:
        name_seen[name] += 1
        final_names[sid] = f'{name} {name_seen[name]}'
    else:
        final_names[sid] = name

# ── Load stations.geojson and apply ───────────────────────────────────────
with open(STATIONS_FILE, encoding='utf-8') as f:
    geojson = json.load(f)

COORD_PAT = re.compile(r'^bus_\d+\.\d+_\d+\.\d+$')

applied   = []
skipped   = []

for feat in geojson['features']:
    props = feat['properties']
    if not COORD_PAT.match(props.get('stop_name', '')):
        continue
    sid       = int(props['stop_id'])
    new_name  = final_names.get(sid)
    if new_name:
        applied.append((props['stop_name'], new_name))
        props['stop_name'] = new_name
    else:
        skipped.append(props['stop_name'])

with open(STATIONS_FILE, 'w', encoding='utf-8') as f:
    json.dump(geojson, f, indent=2, ensure_ascii=False)

# ── Print before/after ─────────────────────────────────────────────────────
col = 42
print(f"{'BEFORE':<{col}} AFTER")
print('-' * (col * 2 + 2))
for before, after in applied:
    print(f'{before:<{col}} {after}')

print(f'\n{"="*70}')
print(f'Applied : {len(applied)} names')
print(f'Skipped : {len(skipped)} (no usable suggestion)')
if skipped:
    for s in skipped:
        print(f'  {s}')
print(f'Saved   : {STATIONS_FILE}')
