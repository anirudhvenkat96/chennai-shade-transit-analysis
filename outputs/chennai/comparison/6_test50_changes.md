# Step 6, 50 test stops: why the scores changed from 5b

Per-stop figures are in `6_test50_vs_5b.md`. This file explains the 5 largest drops and rises. Changes are step 6 minus 5b, in percentage points.

## By mode

| Mode | Stops | 5b mean | Step 6 mean | Mean change |
|---|---|---|---|---|
| bus | 36 | 28.58 | 22.18 | -6.39 |
| metro | 4 | 10.62 | 9.45 | -1.18 |
| mrts | 5 | 19.94 | 18.66 | -1.28 |
| suburban_rail | 5 | 15.58 | 10.52 | -5.06 |
| All | 50 | 24.98 | 19.65 | -5.33 |

39 stops fell and 11 rose. The rail groups have only 4 or 5 stops each. The 50 are a chosen test set, so these means are not city estimates.

## What changed

- 5b counted 16,821 streets over these stops (a street near two stops counts twice); step 6 counts 8,098.
- Untrimmed streets in both runs have identical NDVI. 1,409 shared streets are trimmed in step 6; across all shared streets, 111 changed between shaded and unshaded.
- 208 streets are only in step 6. All are trimmed. The likely reason they are missing from 5b: its square cut removes a whole street when one end is outside the square. 135 reach within 100 m of the square's edge or beyond. This was not confirmed street by street.

So most of each change comes from **which streets count**: step 6 drops streets in 5b's square that are not within a 600 m walk.

## How to read the tables

Each group's points are measured against the stop's 5b share. A removed group raises the score if it was less shaded than that share, and lowers it if more shaded. The groups add up to the change, within rounding.

"Not reached on foot" means within 600 m in a straight line, but either over 600 m on foot or not connected. The saved files cannot separate those two. "Wholly over 600 m away" is measured from step 6's start point.

## 5 largest drops

| Stop | 5b → step 6 | Streets | Far (straight line) | Not reached on foot | Only in step 6 | Trimmed colour changes |
|---|---|---|---|---|---|---|
| `bus-n9860380970` (unnamed) | 83.2 → 54.5 (-28.7) | 101 → 33 | -3.6 | -17.9 | -7.1 | 0.0 |
| Varadharajapuram-Kishkinda | 36.5 → 7.9 (-28.6) | 85 → 38 | +0.2 | -26.7 | -2.2 | 0.0 |
| `bus-n9865115252` (unnamed) | 75.0 → 50.0 (-25.0) | 100 → 46 | -1.6 | -16.8 | -4.3 | -2.2 |
| `bus-n9865222174` (unnamed) | 62.3 → 37.8 (-24.5) | 260 → 37 | -0.8 | -20.6 | -3.0 | 0.0 |
| Women's polytechnic | 62.9 → 41.3 (-21.6) | 229 → 75 | -8.4 | -9.5 | -1.0 | -2.7 |

1. **`bus-n9860380970`:** 68 of 101 streets are gone on balance. Those not reached on foot were 94% shaded, against 83% for the stop. With only 33 streets left, each is worth 3 points.
2. **Varadharajapuram-Kishkinda:** almost the whole drop is 49 streets not reached on foot, 28 of them shaded (57%, against the stop's 36.5%).
3. **`bus-n9865115252`:** the 55 streets not reached on foot were 89% shaded.
4. **`bus-n9865222174`:** the largest loss of streets, 260 to 37. **Worth a map check:** 45 of the shaded streets that are gone come within 300 m of the start in a straight line, yet are not within a 600 m walk. That could be a real barrier or a missing link in OSM; the saved files cannot tell which.
5. **Women's polytechnic:** shaded streets were lost both beyond 600 m (22 of 25 shaded) and within it (92 of 135). It is also flagged for an ambiguous side (a street needing a 508 m walk).

## 5 largest rises

| Stop | 5b → step 6 | Streets | Far (straight line) | Not reached on foot | Only in step 6 | Trimmed colour changes |
|---|---|---|---|---|---|---|
| Sri Chelliamman Temple | 56.1 → 71.7 (+15.6) | 123 → 46 | +0.4 | +16.5 | +1.0 | -2.2 |
| Thirumayilai | 40.8 → 49.6 (+8.8) | 373 → 135 | -0.6 | +9.0 | +0.4 | 0.0 |
| Puzhuthivakkam | 9.6 → 13.4 (+3.8) | 477 → 97 | -1.3 | +1.1 | -0.2 | +4.1 |
| Thabal Petti | 20.0 → 23.2 (+3.2) | 395 → 211 | +1.1 | +1.4 | -0.3 | +0.9 |
| கஸ்தூரிபாய் மருத்துவமனை | 13.1 → 16.1 (+3.0) | 428 → 292 | +0.4 | +2.6 | +0.7 | -0.7 |

1. **Sri Chelliamman Temple:** the streets not reached on foot were less shaded (45%) than the stop's 5b share.
2. **Thirumayilai:** the same pattern: 187 streets not reached on foot, 34% shaded against 40.8%.
3. **Puzhuthivakkam:** the main cause is trimming. Five streets became shaded when only the reached part was sampled, and one became unshaded.
4. **Thabal Petti:** small gains from several groups.
5. **கஸ்தூரிபாய் மருத்துவமனை:** mostly the loss of less shaded streets (6% shaded).

## Short trimmed pieces (relevant to step 7)

Under segment weighting, a street with under 10 m reached counts as much as a long one. There are 707 such streets over the 50 stops.

- Leaving them out would change scores by +0.08 on average. This is a sensitivity check, not a proposed method.
- 5 stops would move by 2 points or more; the largest is +4.7.
- Among the ten above, Thirumayilai would be 52.8% instead of 49.6%, and கஸ்தூரிபாய் மருத்துவமனை 16.9% instead of 16.1%.

The share of **reached length** that is shaded can differ much more from the segment score. For example, Sri Chelliamman Temple is 81.1% by length against 71.7%, and `bus-n9865222174` is 58.1% against 37.8%. These are not step 7 results, but suggest step 7 will move some scores a lot.
