import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import json

STATIONS_FILE = 'outputs/stations.geojson'

# ── Tamil Unicode → Roman mapping ──────────────────────────────────────────
# Consonants (base form without vowel; inherent vowel 'a' added in logic)
CONSONANTS = {
    '\u0B95': 'k',   # க
    '\u0B99': 'ng',  # ங
    '\u0B9A': 'ch',  # ச
    '\u0B9E': 'ny',  # ஞ
    '\u0B9F': 't',   # ட
    '\u0BA3': 'n',   # ண
    '\u0BA4': 'th',  # த
    '\u0BA8': 'n',   # ந
    '\u0BA9': 'n',   # ன
    '\u0BAA': 'p',   # ப
    '\u0BAE': 'm',   # ம
    '\u0BAF': 'y',   # ய
    '\u0BB0': 'r',   # ர
    '\u0BB1': 'tr',  # ற
    '\u0BB2': 'l',   # ல
    '\u0BB3': 'l',   # ள
    '\u0BB4': 'zh',  # ழ
    '\u0BB5': 'v',   # வ
    '\u0BB6': 'sh',  # ஶ
    '\u0BB7': 'sh',  # ஷ
    '\u0BB8': 's',   # ஸ
    '\u0BB9': 'h',   # ஹ
    '\u0B9C': 'j',   # ஜ
}

INDEPENDENT_VOWELS = {
    '\u0B85': 'a',   # அ
    '\u0B86': 'aa',  # ஆ
    '\u0B87': 'i',   # இ
    '\u0B88': 'ii',  # ஈ
    '\u0B89': 'u',   # உ
    '\u0B8A': 'uu',  # ஊ
    '\u0B8E': 'e',   # எ
    '\u0B8F': 'ee',  # ஏ
    '\u0B90': 'ai',  # ஐ
    '\u0B92': 'o',   # ஒ
    '\u0B93': 'oo',  # ஓ
    '\u0B94': 'au',  # ஔ
}

VOWEL_SIGNS = {
    '\u0BBE': 'aa',  # ா
    '\u0BBF': 'i',   # ி
    '\u0BC0': 'ii',  # ீ
    '\u0BC1': 'u',   # ு
    '\u0BC2': 'uu',  # ூ
    '\u0BC6': 'e',   # ெ
    '\u0BC7': 'ee',  # ே
    '\u0BC8': 'ai',  # ை
    '\u0BCA': 'o',   # ொ
    '\u0BCB': 'oo',  # ோ
    '\u0BCC': 'au',  # ௌ
}

VIRAMA = '\u0BCD'   # ்  removes inherent vowel


def transliterate_tamil(text):
    """Convert Tamil Unicode text to Roman script character by character."""
    result = []
    chars  = list(text)
    i      = 0
    while i < len(chars):
        c = chars[i]
        if c in CONSONANTS:
            roman = CONSONANTS[c]
            if i + 1 < len(chars):
                nxt = chars[i + 1]
                if nxt == VIRAMA:
                    result.append(roman)
                    i += 2
                    continue
                if nxt in VOWEL_SIGNS:
                    result.append(roman + VOWEL_SIGNS[nxt])
                    i += 2
                    continue
            result.append(roman + 'a')   # inherent vowel
        elif c in INDEPENDENT_VOWELS:
            result.append(INDEPENDENT_VOWELS[c])
        elif c in VOWEL_SIGNS:
            result.append(VOWEL_SIGNS[c])
        elif c == VIRAMA:
            pass
        elif c == '\u0B82':   # anusvara
            result.append('m')
        elif c == '\u0B83':   # visarga
            result.append('h')
        else:
            result.append(c)  # ASCII, spaces, digits — pass through
        i += 1
    return ' '.join(w.capitalize() for w in ''.join(result).strip().split())


def has_tamil(s):
    return any('\u0B80' <= c <= '\u0BFF' for c in s)


# ── Load, transliterate, save ───────────────────────────────────────────────
print("Loading stations.geojson...")
with open(STATIONS_FILE, encoding='utf-8') as f:
    geojson = json.load(f)

changes   = []
unchanged = 0

for feat in geojson['features']:
    props    = feat['properties']
    original = props['stop_name']

    if has_tamil(original):
        roman = transliterate_tamil(original)
        changes.append((original, roman, props.get('transit_type', '')))
        props['stop_name'] = roman
    else:
        unchanged += 1

with open(STATIONS_FILE, 'w', encoding='utf-8') as f:
    json.dump(geojson, f, indent=2, ensure_ascii=False)

# ── Print sample of 20 ──────────────────────────────────────────────────────
print(f"\nNames changed: {len(changes)}  |  Unchanged (already ASCII): {unchanged}")
print(f"\nSample conversions (all {len(changes)} changed names):")
print(f"{'BEFORE':<45} {'AFTER':<45} TYPE")
print("-" * 105)
for before, after, ttype in changes[:20]:
    print(f"{before:<45} {after:<45} {ttype}")

if len(changes) > 20:
    print(f"  ... and {len(changes) - 20} more")

print(f"\nSaved: {STATIONS_FILE}")
