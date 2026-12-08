# Station import report: Ahmedabad

## Stops per mode

| Mode | Stops | Renamed | Unnamed |
| --- | --- | --- | --- |
| brts | 195 | 0 | 0 |
| amts | 6500 | 0 | 0 |
| metro | 54 | 0 | 0 |
| **total** | 6749 | 0 | 0 |

## Warnings

None.

## Steps per source

### brts

| Step | Removed | Remaining |
| --- | --- | --- |
| raw rows | 0 | 196 |
| outside the bbox | 0 | 196 |
| unnamed | 0 | 196 |

### amts

| Step | Removed | Remaining |
| --- | --- | --- |
| raw rows | 0 | 7270 |
| outside the bbox | 762 | 6508 |
| unnamed | 0 | 6508 |

### metro

| Step | Removed | Remaining |
| --- | --- | --- |
| raw rows | 0 | 53 |
| outside the bbox | 0 | 53 |
| unnamed | 0 | 53 |
| added by config (+1) | 0 | 54 |

## Merged stops

The span is the largest distance between two members of a group.

None.

## Rows with the same name

None.

## Excluded by name filters

Unnamed and out-of-bbox rows are counted above but not listed.

None.

## Station rules

For `exclude`, the result is the ID the stop would have had.

| Source | Rule | Station | Result | Reason |
| --- | --- | --- | --- | --- |
| metro | add | Sabarmati Railway Station | metro | Red Line station, opened 28 November 2026 (GMRC press note of 27 November 2026) |

## Excluded stops

Listed in `exclude_stops` in the config and removed last, so the steps per source above still include them.

None.

## Flagged stations

| ID | Station | OSM object | Lon | Lat | Flag |
| --- | --- | --- | --- | --- | --- |
| metro-n7944287422 | Sabarmati Railway Station | node/7944287422 | 72.5864485 | 23.0696747 | OSM still tags this node railway=construction (checked 2026-12-08), and it is in no route relation. The opening date is taken from GMRC and from the project owner; coordinates are the OSM node. |

## Duplicate coordinates

| Dropped | Dropped ID | Kept | Kept ID |
| --- | --- | --- | --- |
| Naroda S T Workshop CABIN | brts-196 | Naroda S. T. Workshop | brts-60 |
| Swagat City | amts-1663 | Swagat City | brts-193 |
| Krushnanagar (BRTS) | amts-8631 | Krishna nagar | brts-58 |
| L Colony (BRTS) | amts-8667 | L Colony | brts-112 |
| C.T.M. Cross Road (BRTS) | amts-8704 | CTM Cross Road | brts-44 |
| Express Highway Juction (BRTS) | amts-8706 | Express Highway Junction | brts-43 |
| Jashodanagar Cross Road (BRTS) | amts-8708 | Jashodanagar Char Rasta | brts-42 |
| Ghodasar (BRTS) | amts-8710 | Ghodasar | brts-41 |
| Isanpur (BRTS) | amts-8712 | Isanpur | brts-40 |

## Name overrides applied

None.

## Unnamed stops

0 stops have no name. 0 of them have a `name:en` tag. The import leaves `stop_name` empty; naming is a later step.

None.
