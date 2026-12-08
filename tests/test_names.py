"""Tests for the naming rules, on made-up stops. No network is used."""

from __future__ import annotations

import importlib
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import naming  # noqa: E402
from pipeline.config import NameOverride, load_config  # noqa: E402
from pipeline.translit import transliterate  # noqa: E402

names_cli = importlib.import_module("pipeline.07_names")

PORUR = "போரூர்"
RULES = {
    "local_script": {"id": "tamil", "unicode_range": [0x0B80, 0x0BFF]},
    "generic_names": ["bus stop", "main road"],
    "generic_format": "{name}, {locality}",
    "title_case": {"acronyms": ["ITC", "TCS", "CLRI", "IT", "ORR", "HM"],
                   "lowercase_words": ["of", "or", "e"]},
    "max_name_length": 40,
    "reverse_geocode": {
        "enabled": True, "zooms": [17, 14, 12], "name_format": "Near {name}",
        "admin_area_patterns": [r"^Zone\s+\d+\s+(.+)$"],
        "reject_patterns": [r"^CMWSSB Division \d+", r"^Ward \d+"]},
}


def stop(stop_id, source="", english="", mode="bus", lon=80.2, lat=13.0):
    return {"stop_id": stop_id, "mode": mode, "stop_name": source, "source_name": source,
            "name_en": english, "lon": lon, "lat": lat}


def lookup(stop_id, label, detail="", truncated="no"):
    return {"stop_id": stop_id, "lon": "80.2000000", "lat": "13.0000000", "zoom": "17",
            "label": label, "detail": detail or label, "detail_truncated": truncated,
            "provider": "test"}


def note(stop_id, **values):
    return {**dict.fromkeys(naming.REVIEW_COLUMNS, ""), "stop_id": stop_id, **values}


def run(stops, cache=(), overrides=(), notes=()):
    results = naming.resolve(stops, overrides, {r["stop_id"]: r for r in cache},
                             {n["stop_id"]: n for n in notes}, RULES)
    return {r.stop_id: r for r in results}


def looked_up(*pairs):
    """Unnamed stops a, b, c... with the given (label, detail) lookups."""
    ids = [f"bus-{chr(97 + i)}" for i in range(len(pairs))]
    cache = [lookup(i, *pair) for i, pair in zip(ids, pairs)]
    return [run([stop(i) for i in ids], cache)[i] for i in ids]


class OrderTest(unittest.TestCase):
    def test_a_latin_name_beats_the_english_tag_and_the_difference_is_flagged(self):
        item = run([stop("bus-a", "Halcyon Technologies", "T.Nagar")])["bus-a"]
        self.assertEqual((item.name, item.source), ("Halcyon Technologies", "name"))
        self.assertEqual(item.reasons, ["English name tag differs (T.Nagar)"])
        same = run([stop("bus-a", "Adyar", "adyar ")])["bus-a"]
        self.assertEqual(same.reasons, [])

    def test_an_override_is_final_and_settles_every_flag(self):
        stops = [stop("metro-a", "Washermanpet", "Other", mode="metro"),
                 stop("bus-b", PORUR, "bus stop")]
        results = run(stops, overrides=[
            NameOverride("metro", "Washermanpet", "washermenpet", ""),
            NameOverride("bus", "", "Porur", "", "bus-b")],
            notes=[note("bus-b", reading="Porur", flag="x", suggestion="y")])
        self.assertEqual(results["metro-a"].name, "washermenpet")
        self.assertEqual((results["bus-b"].name, results["bus-b"].source), ("Porur", "override"))
        self.assertEqual([r.reasons for r in results.values()], [[], []])

    def test_the_english_tag_names_a_local_or_unnamed_stop_unless_it_is_generic(self):
        stops = [stop("bus-a", PORUR, "Porur"), stop("bus-b", english="Gemini"),
                 stop("bus-c", english="Bus stop")]
        results = run(stops, [lookup("bus-c", "Besant Road")])
        self.assertEqual([results[i].name for i in ("bus-a", "bus-b", "bus-c")],
                         ["Porur", "Gemini", "Near Besant Road"])
        self.assertEqual(results["bus-c"].reasons, ["generic English name ignored (Bus stop)"])

    def test_a_missing_english_name_is_borrowed_then_transliterated_as_a_last_resort(self):
        borrowed = run([stop("bus-a", PORUR, "Porur"), stop("bus-b", PORUR)])["bus-b"]
        self.assertEqual((borrowed.name, borrowed.source), ("Porur", "borrowed name:en"))
        alone = run([stop("bus-b", PORUR)])["bus-b"]
        self.assertEqual(alone.source, "transliteration")
        self.assertFalse(naming.in_script(alone.name, RULES["local_script"]))
        self.assertTrue(alone.reasons)

    def test_a_gujarati_only_name_is_kept_and_flagged_for_review(self):
        rules = dict(RULES, local_script={"id": "gujarati", "unicode_range": [0x0A80, 0x0AFF]})
        gujarati = "અમદાવાદ"
        item = naming.resolve([stop("bus-g", gujarati)], [], {}, {}, rules)[0]  # same call as run()
        self.assertEqual((item.name, item.source), (gujarati, "transliteration"))
        self.assertTrue(item.reasons)

    def test_a_vowel_sign_typed_in_two_parts_reads_the_same(self):
        apart = unicodedata.normalize("NFD", PORUR)
        self.assertNotEqual(apart, PORUR)
        self.assertEqual(transliterate(apart, "tamil"), transliterate(PORUR, "tamil"))


class GenericNameTest(unittest.TestCase):
    def test_a_generic_name_gets_the_saved_locality(self):
        stops = [stop("bus-a", "Bus stop"), stop("bus-b", "Main Road")]
        results = run(stops, [lookup("bus-a", "Gandhi Road, Kotturpuram"),
                              lookup("bus-b", "X Road", "X Road, Nazarathpet, India")])
        self.assertEqual([results[i].name for i in ("bus-a", "bus-b")],
                         ["Bus Stop, Kotturpuram", "Main Road, Nazarathpet"])
        self.assertEqual([r.reasons for r in results.values()], [[], []])

    def test_a_zone_used_as_the_locality_is_flagged(self):
        item = run([stop("bus-a", "Bus Stop")],
                   [lookup("bus-a", "X Road, Zone 9 Teynampet")])["bus-a"]
        self.assertEqual(item.name, "Bus Stop, Teynampet")
        self.assertIn("administrative zone", item.reasons[0])

    def test_a_neighbourhood_in_the_address_is_preferred_to_a_zone(self):
        for detail, name in [
                ("X Road, Abhiramapuram, Ward 123, Zone 9 Teynampet, Chennai",
                 "Bus Stop, Abhiramapuram"),
                # Nothing before the ward and zone: the city after them is no help.
                ("X Road, Ward 123, Zone 9 Teynampet, Chennai", "Bus Stop, Teynampet")]:
            with self.subTest(detail=detail):
                item = run([stop("bus-a", "Bus Stop")],
                           [lookup("bus-a", "X Road, Zone 9 Teynampet", detail)])["bus-a"]
                self.assertEqual(item.name, name)
                self.assertEqual(bool(item.reasons), name.endswith("Teynampet"))

    def test_without_a_locality_the_name_is_kept_and_flagged(self):
        for cache in ([], [lookup("bus-a", "Lonely Road")]):
            with self.subTest(cache=cache):
                item = run([stop("bus-a", "Bus Stop")], cache)["bus-a"]
                self.assertEqual(item.name, "Bus Stop")
                self.assertIn("generic", item.reasons[0])

    def test_other_names_and_overrides_are_left_alone(self):
        stops = [stop("bus-a", "Camp Road Bus Stop"), stop("bus-b", "Bus Stop")]
        results = run(stops, [lookup(i, "Y Road, Adyar") for i in ("bus-a", "bus-b")],
                      [NameOverride("bus", "", "Bus Stop", "", "bus-b")])
        self.assertEqual([results[i].name for i in ("bus-a", "bus-b")],
                         ["Camp Road Bus Stop", "Bus Stop"])

    def test_a_generic_name_is_one_that_needs_a_lookup(self):
        self.assertTrue(naming.needs_lookup(stop("bus-a", "BUS STOP"), RULES))
        self.assertFalse(naming.needs_lookup(stop("bus-a", "Adyar"), RULES))


class LookupNameTest(unittest.TestCase):
    ZONE = "Arcot Road, Zone 10 Kodambakkam"

    def test_a_zone_is_dropped_from_a_name_and_another_suburb_is_kept(self):
        zone, suburb = looked_up((self.ZONE,), ("Camp Road, Selaiyur",))
        self.assertEqual((zone.name, suburb.name), ("Near Arcot Road", "Near Camp Road, Selaiyur"))
        self.assertEqual(zone.reasons + suburb.reasons, [])

    def test_repeats_that_nothing_tells_apart_stay_identical_and_unnumbered(self):
        first, second = looked_up((self.ZONE,), (self.ZONE,))
        self.assertEqual({first.name, second.name}, {"Near Arcot Road"})
        self.assertEqual(first.reasons + second.reasons, [])

    def test_the_saved_locality_is_added_only_where_it_tells_repeats_apart(self):
        results = looked_up(
            ("ORR Service Road, Mudichur",),
            ("ORR Service Road", "ORR Service Road, Morai, Ambattur, India"),
            ("ORR Service Road", "ORR Service Road, Morai, Ambattur, India"))
        self.assertEqual([r.name for r in results], [
            "Near ORR Service Road, Mudichur", "Near ORR Service Road, Morai",
            "Near ORR Service Road, Morai"])

    def test_a_zone_used_to_tell_repeats_apart_is_flagged(self):
        a, b = looked_up(("RK Road, Zone 9 Teynampet",), ("RK Road, Zone 13 Adyar",))
        self.assertEqual((a.name, b.name), ("Near RK Road, Teynampet", "Near RK Road, Adyar"))
        self.assertIn("administrative zone", a.reasons[0])

    def test_a_cut_off_last_part_is_not_used_as_a_locality(self):
        ids = ["bus-a", "bus-b"]
        cache = [lookup("bus-a", "X Road", "X Road, Mor", truncated="yes"),
                 lookup("bus-b", "X Road", "X Road, Avadi, Ind", truncated="yes")]
        results = run([stop(i) for i in ids], cache)
        self.assertEqual([results[i].name for i in ids], ["Near X Road", "Near X Road, Avadi"])

    def test_an_answer_with_no_road_gives_the_area_and_a_flag(self):
        item, = looked_up(("CMWSSB Division 102, Zone 8 Anna Nagar",))
        self.assertEqual(item.name, "Near Anna Nagar")
        self.assertEqual(item.reasons, ["no road name in the lookup; area only"])

    def test_a_lookup_in_the_local_script_is_transliterated_and_flagged(self):
        item, = looked_up((PORUR,))
        self.assertFalse(naming.in_script(item.name, RULES["local_script"]))
        self.assertIn("local script", item.reasons[0])

    def test_no_lookup_or_one_for_a_moved_stop_leaves_the_name_empty_and_flagged(self):
        moved = run([stop("bus-a", lon=80.3)], [lookup("bus-a", "Camp Road")])["bus-a"]
        self.assertEqual((moved.name, moved.source), ("", "none"))
        self.assertTrue(moved.reasons)


class ReviewTest(unittest.TestCase):
    def test_title_case(self):
        for before, after in [
                ("gandhi park bus stop", "Gandhi Park Bus Stop"),
                ("Tcs bus stop", "TCS Bus Stop"),
                ("Ascendas IT park", "Ascendas IT Park"),
                ("itc bus Stop", "ITC Bus Stop"),
                ("Birla planetarium / clri", "Birla Planetarium / CLRI"),
                ("Moulivakkam (Bai kadai)", "Moulivakkam (Bai Kadai)"),
                ("HM Hospital or kaliappa bus stop", "HM Hospital or Kaliappa Bus Stop"),
                ("quaid e millath", "Quaid e Millath"),
                ("of or north", "Of or North"),
                ("Women's polytechnic", "Women's Polytechnic"),
                ("MGR STATUE", "MGR Statue"),
                ("a road,b end", "A Road, B End")]:
            with self.subTest(before=before):
                self.assertEqual(naming.title_case(before, RULES), after)

    def test_title_case_keeps_what_it_should(self):
        for name in ("IIT/CLRI", "CMBT", "SIDCO Nagar", "P.Orr & Sons", "1st Street",
                     "Hospital or Depot", "National Institute Of Design", "100 Feet Road"):
            with self.subTest(name=name):
                self.assertEqual(naming.title_case(name, RULES), name)

    def test_title_case_applies_to_every_source_but_an_override(self):
        stops = [stop("bus-a", "tidel park"), stop("bus-b", english="thousand lights"),
                 stop("bus-c"), stop("bus-d", "kept as typed")]
        results = run(stops, [lookup("bus-c", "perumal koil lane")],
                      [NameOverride("bus", "", "kept as typed", "", "bus-d")])
        self.assertEqual([results[f"bus-{x}"].name for x in "abcd"],
                         ["Tidel Park", "Thousand Lights", "Near Perumal Koil Lane",
                          "kept as typed"])
        self.assertEqual([r.reasons for r in results.values()], [[]] * 4)

    def test_a_settled_name_is_unflagged_until_its_name_or_reasons_change(self):
        settled = note("bus-a", settled_name="Vettuvankeni",
                       settled_reasons="English name tag differs (Neelankarai)")

        def item(source, english):
            return run([stop("bus-a", source, english)], notes=[settled])["bus-a"]

        same = item("Vettuvankeni", "Neelankarai")
        self.assertEqual((same.reasons, same.settled), ([], True))
        new_reason = item("Vettuvankeni", "Somewhere Else")
        self.assertEqual(new_reason.reasons, ["English name tag differs (Somewhere Else)"])
        renamed = item("Vettuvankeni North", "Neelankarai")
        self.assertIn("the name changed since it was settled", renamed.reasons[-1])
        self.assertFalse(renamed.settled)

    def test_a_note_adds_a_flag_and_a_suggestion_but_never_renames(self):
        item = run([stop("bus-a", PORUR, "Police Booth")], notes=[
            note("bus-a", reading="Porur", flag="different meaning",
                 suggestion="Porur")])["bus-a"]
        self.assertEqual((item.name, item.suggestion, item.reading),
                         ("Police Booth", "Porur", "Porur"))
        self.assertEqual(item.reasons, ["different meaning"])

    def test_notes_and_overrides_for_unknown_stops_are_refused(self):
        with self.assertRaises(naming.NamingError):
            run([stop("bus-a", "A")], notes=[note("bus-z")])
        with self.assertRaises(naming.NamingError):
            run([stop("bus-a", "A")], overrides=[NameOverride("bus", "", "B", "", "bus-z")])


class GeocodeTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cache_path = Path(folder.name) / "cache.csv"

    def test_only_unsaved_unnamed_stops_are_asked_and_each_answer_is_saved(self):
        asked, waits = [], []

        def fetch(lat, lon, zoom):
            asked.append(zoom)
            if zoom == 17:      # no road here, so the next zoom is tried
                return {"display_name": "CMWSSB Division 1, Zone 8 Anna Nagar"}
            return {"address": {"road": "Camp Road", "suburb": "Selaiyur"},
                    "display_name": "Camp Road, Selaiyur, India"}

        stops = [stop("bus-a"), stop("bus-b", "Named"), stop("bus-c", english="Gemini"),
                 stop("bus-d")]
        cache = {"bus-d": lookup("bus-d", "Saved Road")}
        saved, failures = names_cli.geocode_missing(stops, cache, self.cache_path, RULES,
                                                    fetch, waits.append)
        self.assertEqual((saved, failures, asked), (1, [], [17, 14]))
        self.assertEqual(waits, [naming.REQUEST_GAP_S] * 2)
        written = naming.read_csv(self.cache_path, naming.CACHE_COLUMNS)
        self.assertEqual([r["stop_id"] for r in written], ["bus-a", "bus-d"])
        self.assertEqual(run(stops, written)["bus-a"].name, "Near Camp Road, Selaiyur")

    def test_it_stops_after_five_failures(self):
        def fetch(*_):
            raise OSError("busy")

        saved, failures = names_cli.geocode_missing(
            [stop(f"bus-{i}") for i in range(9)], {}, self.cache_path, RULES, fetch,
            lambda _: None)
        self.assertEqual((saved, len(failures)), (0, 6))

    def test_requests_carry_no_personal_details(self):
        self.assertNotIn("@", naming.USER_AGENT)


class ChennaiTest(unittest.TestCase):
    """The committed Chennai inputs, without the network."""

    @classmethod
    def setUpClass(cls):
        config = load_config("chennai")
        rules = config.data["naming"]
        path = config.path("outputs/chennai/stations_input.geojson")
        cache = {r["stop_id"]: r for r in naming.read_csv(
            config.path(rules["reverse_geocode"]["cache"]), naming.CACHE_COLUMNS)}
        notes = {r["stop_id"]: r for r in naming.read_csv(
            config.path(rules["review_notes"]), naming.REVIEW_COLUMNS)}
        cls.rules = rules
        cls.results = naming.resolve(names_cli.read_stops(path), config.name_overrides,
                                     cache, notes, rules)

    def test_every_stop_has_a_name_in_latin_letters_without_a_new_lookup(self):
        self.assertEqual(len(self.results), 1165)
        self.assertEqual([r.stop_id for r in self.results if not r.name], [])
        self.assertEqual([r.name for r in self.results
                          if naming.in_script(r.name, self.rules["local_script"])], [])

    def test_approved_names_are_applied(self):
        names = {r.stop_id: r.name for r in self.results}
        for stop_id, name in [
                ("bus-n4666745989", "Cowl Bazaar"),
                ("bus-n6031412486", "Tambaram Bus Station"),
                ("bus-n319473140", "Near Pantheon Road"),
                ("bus-n318069500", "Thiruvanmiyur ECR Mofussil Bus Stop"),
                ("bus-n246866326", "Thiruvanmiyur Mofussil Bus Stop"),
                ("bus-n10297987466", "TCS Bus Stop"),
                ("bus-n5356742026", "Thousand Lights")]:
            with self.subTest(stop_id=stop_id):
                self.assertEqual(names[stop_id], name)

    def test_only_the_unapproved_names_and_a_zone_only_one_are_flagged(self):
        flagged = {r.stop_id: r.name for r in self.results if r.reasons}
        self.assertEqual(flagged, {
            "bus-n1453592060": "Arsasi Mandi",
            "bus-n10893145245": "Moolakkothanam",
            "bus-n4758901321": "Sothupakkam Hd Rd",
            "bus-n6518468529": "Bus Stop, Anna Nagar"})

    def test_no_name_is_only_a_generic_one(self):
        self.assertEqual([r.name for r in self.results
                          if naming.is_generic(r.name, self.rules)], [])


if __name__ == "__main__":
    unittest.main()
