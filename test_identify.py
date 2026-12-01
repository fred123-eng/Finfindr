"""Route and prompt checks for regional identification. No live xAI or iNaturalist calls."""

import io
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["FINFINDR_PREFETCH"] = "0"
os.environ.pop("SPECIES_LIST_MODE", None)

import requests
from PIL import Image

import finfindr_server
import scripts.eval_region as eval_region


def epithet(index):
    number = index + 1
    chars = []
    while number:
        number, remainder = divmod(number - 1, 26)
        chars.append(chr(ord("a") + remainder))
    return "sp" + "".join(reversed(chars))


def jpeg_bytes(width=80, height=60, gps=None):
    image = Image.new("RGB", (width, height), (20, 90, 140))
    buffer = io.BytesIO()
    if gps is None:
        image.save(buffer, format="JPEG")
        return buffer.getvalue()
    lat, lng = gps
    exif = Image.Exif()
    gps_ifd = exif.get_ifd(0x8825)

    def dms(value):
        absolute = abs(value)
        degrees = int(absolute)
        minutes_float = (absolute - degrees) * 60
        minutes = int(minutes_float)
        seconds = round((minutes_float - minutes) * 60, 4)
        return (degrees, minutes, seconds)

    gps_ifd[1] = "S" if lat < 0 else "N"
    gps_ifd[2] = dms(lat)
    gps_ifd[3] = "W" if lng < 0 else "E"
    gps_ifd[4] = dms(lng)
    image.save(buffer, format="JPEG", exif=exif)
    return buffer.getvalue()


class FakeResponse:
    def __init__(self, payload, status=200):
        self.status_code = status
        self.ok = 200 <= status < 300
        self._payload = payload
        self.text = json.dumps(payload)
        self.headers = {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if not self.ok:
            raise requests.HTTPError(response=self)


def _one_species(name, common, count):
    return {
        "total_results": 1,
        "results": [
            {
                "count": count,
                "taxon": {
                    "name": name,
                    "rank": "species",
                    "preferred_common_name": common,
                },
            }
        ],
    }


def species_payload(params):
    per_page = int(params.get("per_page") or 1)
    page = int(params.get("page") or 1)
    taxon_id = params.get("taxon_id")
    if taxon_id:
        taxon_id = int(taxon_id)
        if taxon_id == 492346:
            return _one_species("Hydrophis platurus", "Yellow-bellied Sea Snake", 2)
        if taxon_id == 372234:
            return _one_species("Chelonia mydas", "not the curated name", 40)
        if taxon_id == 47549:
            return _one_species("Phataria unifascialis", "not the curated name", 5)
        if taxon_id != 47178:
            return _one_species(f"Groupus {epithet(taxon_id)}", f"Group {taxon_id}", 3)
    total = 600
    start = (page - 1) * per_page
    results = []
    for index in range(start, min(start + per_page, total)):
        results.append(
            {
                "count": total - index,
                "taxon": {
                    "name": f"Fishus {epithet(index)}",
                    "rank": "species",
                    "preferred_common_name": f"Fish {index}",
                },
            }
        )
    if page == 1 and results:
        results[0] = {
            "count": 10000,
            "taxon": {
                "name": "Thalassoma lucasanum",
                "rank": "species",
                "preferred_common_name": "wrong common",
            },
        }
    return {"total_results": total, "results": results}


class IdentifyTests(unittest.TestCase):
    def setUp(self):
        os.environ["XAI_API_KEY"] = "test-key"
        os.environ.pop("SPECIES_LIST_MODE", None)
        os.environ.pop("XAI_MODEL", None)
        os.environ.pop("XAI_FALLBACK_MODEL", None)
        os.environ.pop("XAI_PRIMARY_TIMEOUT", None)
        os.environ.pop("XAI_FALLBACK_TIMEOUT", None)
        os.environ.pop("FINFINDR_TIME_BUDGET", None)
        os.environ.pop("MAX_IMAGE_PX", None)
        os.environ.pop("FINFINDR_DISCOVERY", None)
        os.environ.pop("FINFINDR_RANGE_KM", None)
        os.environ.pop("FINFINDR_RANGE_MAX", None)
        os.environ.pop("FINFINDR_VERIFY", None)
        os.environ.pop("FINFINDR_VERIFY_TIMEOUT", None)
        os.environ.pop("FINFINDR_VERIFY_IMAGE_PX", None)
        os.environ.pop("FINFINDR_LAND_NOT_MARINE", None)
        os.environ["FINFINDR_INAT_MIN_INTERVAL"] = "0"
        finfindr_server._SPECIES_CACHE.clear()
        finfindr_server._INAT_JSON_CACHE.clear()
        finfindr_server._INAT_NEXT_AT = 0.0
        finfindr_server._SPECIES_INFLIGHT.clear()
        finfindr_server._inat_cache.clear()
        finfindr_server._PHOTO_CACHE.clear()
        with finfindr_server._VERIFY_STATS_LOCK:
            finfindr_server._VERIFY_STATS["attempts"] = 0
            finfindr_server._VERIFY_STATS["ok"] = 0
        self.inat_handler = None
        self.client = finfindr_server.app.test_client()
        self.captured = {}
        self.fail_timeout = set()
        self.fail_status = {}
        self.species_calls = []
        self._calls_lock = threading.Lock()
        self.get_patch = patch("finfindr_server.http.get", side_effect=self.fake_get)
        self.post_patch = patch("finfindr_server.http.post", side_effect=self.fake_post)
        self.get_patch.start()
        self.post_patch.start()

    def tearDown(self):
        self.get_patch.stop()
        self.post_patch.stop()

    def fake_get(self, url, params=None, **kwargs):
        params = params or {}
        if "species_counts" in url:
            with self._calls_lock:
                self.species_calls.append(params)
            return FakeResponse(species_payload(params))
        if self.inat_handler:
            handled = self.inat_handler(url, params)
            if handled is not None:
                return handled
        return FakeResponse({"results": []})

    def fake_post(self, url, json=None, **kwargs):
        self.captured["url"] = url
        self.captured["json"] = json
        self.captured.setdefault("calls", []).append({
            "model": (json or {}).get("model"),
            "timeout": kwargs.get("timeout"),
        })
        model = (json or {}).get("model")
        prompt = ""
        try:
            content = (json or {})["input"][0]["content"]
            prompt = next(part.get("text", "") for part in content if part.get("type") == "input_text")
        except (KeyError, IndexError, StopIteration, TypeError):
            prompt = ""
        if model in self.fail_timeout:
            raise requests.Timeout("slow")
        if model in self.fail_status:
            return FakeResponse({"error": "upstream"}, status=self.fail_status[model])
        if self.captured.get("delay"):
            time.sleep(self.captured["delay"])
        if "The first image is the animal" in prompt and self.captured.get("verify_raises") == "timeout":
            raise requests.Timeout("verify slow")
        if "The first image is the animal" in prompt and self.captured.get("verify_text"):
            text = self.captured["verify_text"]
        else:
            text = self.captured.get(
                "model_text",
                "Common name: Wrong\nScientific name: Thalassoma lucasanum\n"
                "Group: wrasse\nAlternative group considered: none\n"
                "Confidence: high\nNotes: A reef wrasse.",
            )
        body = {
            "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
            "usage": {"input_tokens": 4321, "output_tokens": 30, "total_tokens": 4351},
        }
        return FakeResponse(body)

    def post_photo(self, **fields):
        data = {"image": (io.BytesIO(jpeg_bytes()), "reef.jpg")}
        data.update(fields)
        return self.client.post("/identify", data=data, content_type="multipart/form-data")

    def prompt(self):
        content = self.captured["json"]["input"][0]["content"]
        return next(part["text"] for part in content if part["type"] == "input_text")

    def test_index_has_region_selector_and_existing_upload_ui(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        page = response.get_data(as_text=True)
        self.assertIn("Sea of Cortez / La Paz", page)
        self.assertIn("Caribbean", page)
        self.assertIn("Use my location", page)
        self.assertIn("Great Barrier Reef", page)
        self.assertIn('value="my-location"', page)
        self.assertIn("Drop a photo here", page)
        self.assertIn("Try another photo", page)
        self.assertIn("spinner", page)
        self.assertIn("finfindr.region", page)
        self.assertIn("function resultLines", page)
        self.assertIn("Testing: species list size", page)
        self.assertIn('id="speciesListOptions"', page)
        self.assertIn('class="test-options" hidden', page)
        self.assertIn('params.get("debug") === "1"', page)
        self.assertIn('id="modelInput"', page)
        self.assertIn("Checking reference photos", page)
        self.assertIn("Usually 30–90 seconds", page)
        self.assertIn("object-fit:contain", page)
        self.assertIn("function applySavedLocation", page)
        self.assertIn('if (regionSelect.value === "my-location") applySavedLocation();', page)
        self.assertIn("Nearest known record:", page)
        self.assertIn("inat-submit", page)
        self.assertIn('rel="icon"', page)
        self.assertIn("Common name unavailable", page)

    def test_missing_and_invalid_photos_stay_json(self):
        missing = self.client.post("/identify", data={})
        self.assertEqual(missing.status_code, 400)
        self.assertIn("error", missing.get_json())

        tiny = self.client.post(
            "/identify",
            data={"image": (io.BytesIO(jpeg_bytes(8, 8)), "tiny.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(tiny.status_code, 400)
        self.assertEqual(tiny.get_json()["error"], "Please upload a valid photo")
        self.assertFalse(self.captured)

    def test_default_region_prompt_newlines_temperature_and_meta(self):
        response = self.post_photo()
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        prompt = self.prompt()
        self.assertIn("\n", prompt)
        self.assertNotIn("\\n", prompt)
        self.assertIn("Sea of Cortez", prompt)
        self.assertIn("Cirrhitus rivulatus", prompt)
        self.assertIn("Pentaceraster cumingi", prompt)
        self.assertIn("Nidorellia armata", prompt)
        self.assertIn("Thalassoma lucasanum", prompt)
        self.assertIn("Bodianus diplotaenia", prompt)
        self.assertIn("Sphoeroides annulatus", prompt)
        self.assertIn("Thalassoma lucasanum (Cortez Rainbow Wrasse)", prompt)
        self.assertIn("Chelonia mydas (Green Sea Turtle)", prompt)
        self.assertIn("Hydrophis platurus", prompt)
        self.assertIn("Phataria unifascialis", prompt)
        self.assertIn("slender cylindrical arms", prompt)
        self.assertIn("thick inflated body", prompt)
        self.assertIn("hint, not a menu", prompt)
        self.assertIn("propose up to 2 off_list species", prompt)
        self.assertEqual(self.captured["json"]["temperature"], 0)
        self.assertEqual(self.captured["json"]["model"], "grok-4.7")
        self.assertEqual(body["meta"]["model"], "grok-4.7")
        self.assertEqual(body["meta"]["image_px"], "80x60")
        self.assertEqual(body["certainty"], "likely")
        self.assertEqual(body["meta"]["verify_skipped"], "no_photos")
        self.assertFalse(body["meta"]["verify_used"])
        self.assertFalse(body["meta"]["verify_succeeded"])
        self.assertEqual(body["candidates"][0]["scientific_name"], "Thalassoma lucasanum")
        self.assertEqual(body["region_label"], "Sea of Cortez / La Paz")
        self.assertIn("Cortez Rainbow Wrasse", body["result_text"])
        self.assertNotIn("Wrong", body["result_text"])
        meta = body["meta"]
        self.assertEqual(meta["species_list_mode"], "short")
        self.assertLessEqual(meta["species_sent"], 250)
        self.assertGreater(meta["species_available"], meta["species_sent"])
        self.assertFalse(meta["species_truncated"])
        self.assertEqual(meta["list_source"], "inaturalist")
        self.assertEqual(meta["prompt_tokens"], 4321)
        self.assertEqual(meta["prompt_tokens_source"], "usage")
        self.assertGreaterEqual(meta["list_fetch_ms"], 0)
        self.assertGreaterEqual(meta["model_call_ms"], 0)
        fish_calls = [call for call in self.species_calls if int(call.get("taxon_id") or 0) == 47178]
        self.assertTrue(fish_calls)
        self.assertEqual(fish_calls[0]["place_id"], 122897)
        self.assertLessEqual(int(fish_calls[0]["per_page"]), 80)
        snake_calls = [call for call in self.species_calls if int(call.get("taxon_id") or 0) == 492346]
        self.assertTrue(snake_calls)

    def test_caribbean_skips_cortez_lookalikes_and_uses_its_bounds(self):
        response = self.post_photo(region="caribbean")
        self.assertEqual(response.status_code, 200)
        prompt = self.prompt()
        self.assertIn("Caribbean Sea", prompt)
        self.assertNotIn("Cirrhitus rivulatus", prompt)
        self.assertNotIn("Sphoeroides annulatus", prompt)
        self.assertNotIn("slender cylindrical arms", prompt)
        self.assertEqual(response.get_json()["region_label"], "Caribbean")
        located = [call for call in self.species_calls if "swlat" in call]
        self.assertTrue(located)
        self.assertEqual(float(located[0]["swlat"]), 9.0)
        self.assertNotIn("place_id", located[0])

    def test_species_list_full_pages_and_env_default(self):
        response = self.post_photo(species_list="full")
        body = response.get_json()
        self.assertEqual(body["meta"]["species_list_mode"], "full")
        self.assertGreater(body["meta"]["species_sent"], 250)
        self.assertFalse(body["meta"]["species_truncated"])
        main_calls = [call for call in self.species_calls if "taxon_id" not in call]
        self.assertTrue(any(int(call["page"]) == 2 for call in main_calls))
        self.assertTrue(all(int(call["per_page"]) == 500 for call in main_calls))

        finfindr_server._SPECIES_CACHE.clear()
        self.species_calls.clear()
        os.environ["SPECIES_LIST_MODE"] = "full"
        try:
            response = self.post_photo(region="hawaii")
        finally:
            os.environ.pop("SPECIES_LIST_MODE", None)
        self.assertEqual(response.get_json()["meta"]["species_list_mode"], "full")
        self.assertEqual(response.get_json()["region_label"], "Hawaii")
        main = next(call for call in self.species_calls if "taxon_id" not in call)
        self.assertEqual(main["place_id"], 11)

        finfindr_server._SPECIES_CACHE.clear()
        response = self.post_photo(species_list="nope")
        self.assertEqual(response.get_json()["meta"]["species_list_mode"], "short")

    def test_my_location_uses_browser_or_exif_coordinates(self):
        response = self.post_photo(region="my-location", lat="21.30", lng="-157.80")
        self.assertEqual(response.status_code, 200)
        prompt = self.prompt()
        self.assertIn("21.3000", prompt)
        self.assertIn("-157.8000", prompt)
        self.assertIn("Hawaii", response.get_json()["region_label"])
        located = next(call for call in self.species_calls if "radius" in call)
        self.assertEqual(float(located["lat"]), 21.3)
        self.assertEqual(float(located["lng"]), -157.8)
        self.assertEqual(int(located["radius"]), 100)

        finfindr_server._SPECIES_CACHE.clear()
        self.species_calls.clear()
        photo = jpeg_bytes(gps=(24.1426, -110.3128))
        found = finfindr_server.extract_gps(photo)
        self.assertAlmostEqual(found[0], 24.1426, places=2)
        self.assertAlmostEqual(found[1], -110.3128, places=2)
        response = self.client.post(
            "/identify",
            data={"image": (io.BytesIO(photo), "lapaz.jpg"), "region": "my-location"},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("Sea of Cortez", response.get_json()["region_label"])
        self.assertIn("Cirrhitus rivulatus", self.prompt())
        located = next(call for call in self.species_calls if "radius" in call)
        self.assertNotIn("place_id", located)

    def test_selected_region_wins_when_photo_gps_is_elsewhere(self):
        photo = jpeg_bytes(gps=(21.3, -157.8))
        response = self.client.post(
            "/identify",
            data={"image": (io.BytesIO(photo), "hawaii.jpg"), "region": "sea-of-cortez"},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.get_json()["region_label"], "Sea of Cortez / La Paz")
        prompt = self.prompt()
        self.assertIn("outside the selected region", prompt)
        self.assertIn("coordinates as the place", prompt)
        self.assertIn("Cirrhitus rivulatus", prompt)
        located = next(call for call in self.species_calls if "radius" in call)
        self.assertAlmostEqual(float(located["lat"]), 21.3, places=1)
        self.assertAlmostEqual(float(located["lng"]), -157.8, places=1)

    def test_inaturalist_failure_falls_back_without_blocking_identification(self):
        self.get_patch.stop()
        with patch("finfindr_server.http.get", side_effect=requests.ConnectionError("down")):
            cortez = self.post_photo(region="sea-of-cortez")
            cortez_prompt = self.prompt()
            caribbean = self.post_photo(region="caribbean")
            caribbean_prompt = self.prompt()
        self.get_patch.start()
        self.assertEqual(cortez.status_code, 200)
        self.assertIn("Phataria unifascialis", cortez_prompt)
        self.assertEqual(cortez.get_json()["meta"]["list_source"], "curated")
        self.assertIn("Cirrhitus rivulatus", cortez_prompt)
        self.assertEqual(caribbean.status_code, 200)
        self.assertIn("No regional species list was available", caribbean_prompt)
        self.assertEqual(caribbean.get_json()["meta"]["list_source"], "none")
        self.assertEqual(caribbean.get_json()["meta"]["species_sent"], 0)

    def test_literal_newlines_from_the_model_still_resolve_common_names(self):
        self.captured["model_text"] = (
            "Common name: Wrong\\nScientific name: Thalassoma lucasanum\\n"
            "Group: wrasse\\nAlternative group considered: none\\n"
            "Confidence: high\\nNotes: A reef wrasse."
        )
        response = self.post_photo()
        text = response.get_json()["result_text"]
        self.assertIn("Cortez Rainbow Wrasse", text)
        self.assertIn("\n", text)
        self.assertNotIn("\\n", text)

    def test_token_estimate_when_usage_is_missing(self):
        def post_without_usage(url, json=None, **kwargs):
            self.captured["json"] = json
            return FakeResponse(
                {"output": [{"type": "message", "content": [{"type": "output_text", "text": "Common name: Fish"}]}]}
            )

        self.post_patch.stop()
        with patch("finfindr_server.http.post", side_effect=post_without_usage):
            response = self.post_photo(region="red-sea")
        self.post_patch.start()
        meta = response.get_json()["meta"]
        self.assertEqual(meta["prompt_tokens_source"], "estimate")
        self.assertEqual(meta["prompt_tokens"], finfindr_server.estimate_text_tokens(self.prompt()))
        self.assertEqual(response.get_json()["region_label"], "Red Sea")

    def test_prompt_stays_within_token_budget(self):
        species = [
            {"scientific": f"Genus {'longname' * 8}{index}", "common": "common " * 12, "count": 10000 - index}
            for index in range(8000)
        ]
        prompt, sent, trimmed = finfindr_server.prompt_for_species("the test sea", species, False, None, None)
        self.assertTrue(trimmed)
        self.assertLess(sent, 8000)
        self.assertLessEqual(finfindr_server.estimate_text_tokens(prompt), finfindr_server.MAX_PROMPT_TEXT_TOKENS)
        self.assertNotIn("\\n", prompt)

    def test_other_without_coordinates_has_no_species_list(self):
        response = self.post_photo(region="other")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["region_label"], "Other")
        self.assertEqual(response.get_json()["meta"]["species_sent"], 0)
        self.assertEqual(response.get_json()["meta"]["list_source"], "none")
        self.assertIn("unspecified coast or ocean", self.prompt())
        self.assertNotIn("Cirrhitus rivulatus", self.prompt())
        self.assertEqual(self.species_calls, [])

    def test_short_quotas_keep_uncommon_groups(self):
        fish = [
            {"count": 5000, "taxon": {"name": "Fishus alpha", "rank": "species", "preferred_common_name": "Alpha"}},
            {"count": 4000, "taxon": {"name": "Fishus beta", "rank": "species", "preferred_common_name": "Beta"}},
            {"count": 3000, "taxon": {"name": "Fishus gamma", "rank": "species", "preferred_common_name": "Gamma"}},
        ]
        snakes = [
            {
                "count": 2,
                "taxon": {
                    "name": "Hydrophis platurus",
                    "rank": "species",
                    "preferred_common_name": "Yellow-bellied Sea Snake",
                },
            }
        ]
        species = finfindr_server.assemble_quota_list([
            {"label": "Ray-finned fishes", "quota": 2, "rows": fish},
            {"label": "Marine reptiles", "quota": 5, "rows": snakes},
        ])
        names = [item["scientific"] for item in species]
        self.assertEqual(names.count("Fishus alpha") + names.count("Fishus beta"), 2)
        self.assertNotIn("Fishus gamma", names)
        self.assertIn("Hydrophis platurus", names)
        self.assertEqual(sum(group["quota"] for group in finfindr_server.SHORT_GROUPS), finfindr_server.SHORT_LIMIT)

    def test_location_without_coordinates_uses_the_default_region(self):
        response = self.post_photo(region="my-location")
        body = response.get_json()
        self.assertEqual(body["region_label"], "Sea of Cortez / La Paz (location unavailable)")
        prompt = self.prompt()
        self.assertIn("Sea of Cortez", prompt)
        self.assertIn("default region", prompt)
        self.assertNotIn("unknown spot", prompt)
        self.assertIn("Hydrophis platurus", prompt)
        self.assertIn("Cirrhitus rivulatus", prompt)
        self.assertTrue(any(call.get("place_id") == 122897 for call in self.species_calls))

    def test_model_and_image_size_are_configurable(self):
        wide = jpeg_bytes(2000, 1000)
        response = self.client.post(
            "/identify",
            data={"image": (io.BytesIO(wide), "wide.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.get_json()["meta"]["image_px"], "1536x768")
        self.assertEqual(self.captured["json"]["model"], "grok-4.7")

        os.environ["MAX_IMAGE_PX"] = "800"
        os.environ["XAI_MODEL"] = "grok-4.5"
        try:
            ignored = self.post_photo(model="grok-4.3")
            self.assertEqual(self.captured["json"]["model"], "grok-4.5")
            self.assertEqual(ignored.get_json()["meta"]["model"], "grok-4.5")
            chosen = self.post_photo(model="grok-4.3", debug="1")
            self.assertEqual(self.captured["json"]["model"], "grok-4.3")
            self.assertEqual(chosen.get_json()["meta"]["model"], "grok-4.3")
            rejected = self.post_photo(model="not a model", debug="1")
            self.assertEqual(self.captured["json"]["model"], "grok-4.5")
            sized = self.client.post(
                "/identify",
                data={"image": (io.BytesIO(wide), "wide.jpg")},
                content_type="multipart/form-data",
            )
            self.assertEqual(sized.get_json()["meta"]["image_px"], "800x400")
        finally:
            os.environ.pop("MAX_IMAGE_PX", None)
            os.environ.pop("XAI_MODEL", None)

        os.environ["XAI_MODEL"] = "bad model"
        try:
            fallback = self.post_photo()
            self.assertEqual(fallback.get_json()["meta"]["model"], "grok-4.7")
        finally:
            os.environ.pop("XAI_MODEL", None)

    def test_common_names_fetch_together_and_cache(self):
        calls = []

        def slow_get(url, params=None, **kwargs):
            calls.append(params["q"])
            time.sleep(0.25)
            name = params["q"]
            epithet = name.split()[-1]
            return FakeResponse({
                "results": [{
                    "name": name,
                    "rank": "species",
                    "preferred_common_name": "Common " + epithet,
                }]
            })

        self.get_patch.stop()
        finfindr_server._inat_cache.clear()
        try:
            with patch("finfindr_server.http.get", side_effect=slow_get):
                started = time.perf_counter()
                found = finfindr_server.resolve_common_names([
                    "Thalassoma lucasanum",
                    "Zanclus imaginatus",
                    "Abudefduf fictus",
                ])
                elapsed = time.perf_counter() - started
        finally:
            self.get_patch.start()
        self.assertLess(elapsed, 0.45)
        self.assertEqual(found["Thalassoma lucasanum"], "Cortez Rainbow Wrasse")
        self.assertEqual(found["Zanclus imaginatus"], "Common imaginatus")
        self.assertEqual(found["Abudefduf fictus"], "Common fictus")
        self.assertNotIn("Thalassoma lucasanum", calls)
        listed = finfindr_server.resolve_common_names(
            ["Fishus alpha"],
            species=[{"scientific": "Fishus alpha", "common": "Alpha Fish"}],
        )
        self.assertEqual(listed["Fishus alpha"], "Alpha Fish")
        started = time.perf_counter()
        cached = finfindr_server.resolve_common_names(["Zanclus imaginatus"])
        self.assertLess(time.perf_counter() - started, 0.1)
        self.assertEqual(cached["Zanclus imaginatus"], "Common imaginatus")

    def test_primary_timeout_falls_back_within_budget(self):
        self.fail_timeout = {"grok-4.7"}
        response = self.post_photo()
        body = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(body["meta"]["model"], "grok-4")
        self.assertTrue(body["meta"]["fallback_used"])
        self.assertEqual([item["model"] for item in body["meta"]["attempts"]], ["grok-4.7", "grok-4"])
        self.assertFalse(body["meta"]["attempts"][0]["ok"])
        self.assertEqual(body["meta"]["attempts"][0]["error"], "timeout")
        self.assertTrue(body["meta"]["attempts"][1]["ok"])
        self.assertGreaterEqual(self.captured["calls"][0]["timeout"], 45)
        self.assertLessEqual(self.captured["calls"][0]["timeout"], 60)
        self.assertLessEqual(self.captured["calls"][0]["timeout"] + 25 + 25, 110)
        self.assertLessEqual(self.captured["calls"][1]["timeout"], 25)
        self.assertIn("Cortez Rainbow Wrasse", body["result_text"])

    def test_both_models_timing_out_stays_json(self):
        self.fail_timeout = {"grok-4.7", "grok-4"}
        response = self.post_photo()
        self.assertEqual(response.status_code, 504)
        body = response.get_json()
        self.assertIn("taking too long", body["error"])
        self.assertTrue(body["meta"]["fallback_used"])
        self.assertEqual(len(body["meta"]["attempts"]), 2)

    def test_client_error_does_not_fall_back(self):
        self.fail_status = {"grok-4.7": 400}
        response = self.post_photo()
        self.assertEqual(response.status_code, 502)
        self.assertEqual(len(self.captured["calls"]), 1)
        self.assertFalse(response.get_json()["meta"]["fallback_used"])
        self.assertIn("try another", response.get_json()["error"])

    def test_fallback_model_can_be_disabled(self):
        os.environ["XAI_FALLBACK_MODEL"] = ""
        self.fail_timeout = {"grok-4.7"}
        try:
            response = self.post_photo()
        finally:
            os.environ.pop("XAI_FALLBACK_MODEL", None)
        self.assertEqual(response.status_code, 504)
        self.assertEqual(len(self.captured["calls"]), 1)
        self.assertFalse(response.get_json()["meta"]["fallback_used"])

    def test_short_list_is_stable_and_incomplete_lists_are_not_cached(self):
        query = finfindr_server.species_query_for(
            finfindr_server._REGIONS_BY_ID["sea-of-cortez"], None, None
        )
        first = finfindr_server.load_species_list(query, "short", 5)
        self.assertTrue(first["complete"])
        calls = len(self.species_calls)
        second = finfindr_server.load_species_list(query, "short", 5)
        self.assertEqual(len(self.species_calls), calls)
        self.assertEqual(
            [item["scientific"] for item in first["species"]],
            [item["scientific"] for item in second["species"]],
        )

        def flaky(url, params=None, **kwargs):
            if int((params or {}).get("taxon_id") or 0) == 47178:
                raise requests.ConnectionError("fish down")
            return self.fake_get(url, params, **kwargs)

        self.get_patch.stop()
        finfindr_server._SPECIES_CACHE.clear()
        finfindr_server._SPECIES_WAIT_RESULT.clear()
        finfindr_server._INAT_JSON_CACHE.clear()
        seen = {"n": 0}

        def counting(url, params=None, **kwargs):
            seen["n"] += 1
            return flaky(url, params, **kwargs)

        try:
            with patch("finfindr_server.http.get", side_effect=counting):
                partial = finfindr_server.load_species_list(query, "short", 5)
                self.assertTrue(partial["complete"])
                self.assertEqual(partial["source"], "curated")
                names = [item["scientific"] for item in partial["species"]]
                self.assertIn("Thalassoma lucasanum", names)
                self.assertIn("Hydrophis platurus", names)
                cached = finfindr_server._species_cache_get(("short", query["key"]))
                self.assertTrue(cached and cached.get("source") == "curated")
                before = seen["n"]
                finfindr_server.load_species_list(query, "short", 5)
                self.assertEqual(seen["n"], before)
        finally:
            self.get_patch.start()

    def test_prefetch_warms_short_lists_and_survives_errors(self):
        finfindr_server._SPECIES_CACHE.clear()
        finfindr_server._prefetch_species_lists()
        warmed = finfindr_server._species_cache_get(("short", "place:122897"))
        self.assertTrue(warmed and warmed.get("species"))
        self.assertIsNone(finfindr_server._species_cache_get(("full", "place:122897")))

        self.get_patch.stop()
        try:
            with patch("finfindr_server.http.get", side_effect=requests.ConnectionError("down")):
                finfindr_server._prefetch_species_lists()
        finally:
            self.get_patch.start()

    def test_prefetch_starts_once_per_process(self):
        os.environ["FINFINDR_PREFETCH"] = "1"
        finfindr_server._prefetch_pid = None
        try:
            with patch("finfindr_server.threading.Thread") as thread_cls:
                self.assertTrue(finfindr_server._start_species_prefetch())
                self.assertFalse(finfindr_server._start_species_prefetch())
                self.assertEqual(thread_cls.call_count, 1)
        finally:
            os.environ["FINFINDR_PREFETCH"] = "0"
            finfindr_server._prefetch_pid = None

    def test_candidates_and_verification_toggle(self):
        text = (
            "Common name: Cortez damselfish\n"
            "Scientific name: Stegastes rectifraenum\n"
            "Confidence: high\n"
            "Candidate 1: Stegastes rectifraenum | Cortez damselfish | high | yellow tail on a dark body\n"
            "Candidate 2: Microspathodon dorsalis | Giant damselfish | medium | taller body and a bump on the forehead\n"
        )
        candidates = finfindr_server.parse_model_candidates(text)
        self.assertEqual(candidates[0]["scientific_name"], "Stegastes rectifraenum")
        self.assertEqual(candidates[1]["scientific_name"], "Microspathodon dorsalis")
        self.assertEqual(finfindr_server.certainty_for(candidates, None), "likely")
        unsure = finfindr_server._parse_verification("Decision: UNSURE\nCertainty: unsure\nTrait: the tail is hidden", candidates)
        self.assertEqual(finfindr_server.certainty_for(candidates, unsure), "unsure")
        agreed = finfindr_server._parse_verification(
            "Decision: Microspathodon dorsalis\nCertainty: confident\nTrait: bump on the forehead",
            candidates,
        )
        self.assertEqual(finfindr_server.certainty_for(candidates, agreed), "confident")
        self.assertFalse(finfindr_server.candidates_far_apart(candidates))
        self.assertTrue(finfindr_server.candidates_far_apart(candidates[:1]))
        shown = finfindr_server.public_candidates(
            [{"scientific_name": "Microspathodon dorsalis", "common_name": "", "confidence": "medium", "trait": "forehead bump", "reference_photo": None}],
            None,
        )
        self.assertEqual(shown[0]["common_name"], "Giant Damselfish")
        self.assertEqual(shown[0]["scientific_name"], "Microspathodon dorsalis")
        self.assertTrue(finfindr_server.verification_enabled(False, None))
        self.assertFalse(finfindr_server.verification_enabled(True, "0"))
        os.environ["FINFINDR_VERIFY"] = "0"
        try:
            self.assertFalse(finfindr_server.verification_enabled(False, "1"))
            self.assertTrue(finfindr_server.verification_enabled(True, "1"))
        finally:
            os.environ.pop("FINFINDR_VERIFY", None)

    def test_reference_photos_skip_the_same_observation(self):
        def fake_get(url, params=None, **kwargs):
            if url.endswith("/taxa"):
                return FakeResponse({"results": [{
                    "id": 9,
                    "name": "Sphoeroides annulatus",
                    "rank": "species",
                    "default_photo": {
                        "id": 1,
                        "url": "https://inaturalist-open-data.s3.amazonaws.com/photos/1/square.jpg",
                        "attribution": "Sam Example",
                        "license_code": "cc-by",
                        "observation_id": 50,
                    },
                }]})
            return FakeResponse({"results": [{
                "id": 50,
                "photos": [{
                    "id": 1,
                    "url": "https://inaturalist-open-data.s3.amazonaws.com/photos/1/square.jpg",
                    "attribution": "Sam Example",
                    "license_code": "cc-by",
                }],
            }, {
                "id": 77,
                "photos": [{
                    "id": 2,
                    "url": "https://static.inaturalist.org/photos/2/square.jpg",
                    "attribution": "Alex Example",
                    "license_code": "cc-by-nc",
                }],
            }]})

        finfindr_server._PHOTO_CACHE.clear()
        with patch("finfindr_server.http.get", side_effect=fake_get):
            photos = finfindr_server.fetch_reference_photos("Sphoeroides annulatus", 24.1, -110.3, "50")
        self.assertTrue(photos)
        self.assertEqual(photos[0]["attribution"], "Alex Example")
        self.assertIn("small.jpg", photos[0]["url"])
        self.assertEqual(photos[0]["license"], "CC BY-NC")
        self.assertTrue(photos[0]["source_url"].startswith("https://www.inaturalist.org/photos/"))

    def test_favicon_and_identify_errors_are_not_html(self):
        favicon = self.client.get("/favicon.ico")
        self.assertEqual(favicon.status_code, 204)
        self.assertNotIn(b"<html", favicon.data.lower())
        self.assertIn("geolocation=(self)", favicon.headers.get("Permissions-Policy", ""))
        self.assertEqual(self.client.head("/favicon.ico").status_code, 204)
        with patch("finfindr_server.prepare_image", side_effect=RuntimeError("boom")):
            response = self.post_photo()
        self.assertEqual(response.status_code, 500)
        self.assertTrue(response.is_json)
        self.assertEqual(response.get_json()["error"], "Something went wrong. Please try again.")

    def test_missing_api_key_is_json(self):
        os.environ.pop("XAI_API_KEY", None)
        response = self.post_photo()
        self.assertEqual(response.status_code, 500)
        body = response.get_json()
        self.assertIn("error", body)
        self.assertEqual(body["region_label"], "Sea of Cortez / La Paz")
        self.assertNotIn("json", self.captured)

    def test_photo_quality_blocks_discovery(self):
        self.captured["model_text"] = (
            "Photo quality: invalid\n"
            "Photo issue: it is a drawing, not a living animal\n"
            "Scientific name: Thalassoma lucasanum\n"
            "Confidence: high\n"
        )
        response = self.post_photo(lat="24.2", lng="-110.3")
        body = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(body["photo_quality"], "invalid")
        self.assertEqual(body["message"], "Can't identify from this photo.")
        self.assertIsNone(body["discovery"])
        self.assertEqual(body["candidates"], [])
        self.assertEqual(body["certainty"], "unsure")
        self.assertIn("photo_invalid", body["meta"]["evidence"])
        prompt = self.prompt()
        self.assertIn("Never reject a species only because it is unrecorded", prompt)
        self.assertIn("Photo quality:", prompt)

    def test_range_extension_requires_no_records_within_100_km_and_verification(self):
        self.obs_calls = []

        def handler(url, params):
            if "obis.org" in url:
                return FakeResponse({"total": 0, "results": []})
            if "fishbase" in url:
                return FakeResponse({"data": []})
            if "observations" in url:
                self.obs_calls.append(params)
                if str(params.get("per_page")) == "1":
                    return FakeResponse({"total_results": 0, "results": []})
                return FakeResponse({"total_results": 1, "results": [{
                    "id": 321,
                    "geojson": {"coordinates": [-109.2, 26.4]},
                    "place_guess": "Bahia de los Angeles",
                    "observed_on": "2019-06-01",
                }]})
            if "taxa" in url:
                name = params.get("q") or "Zebrasoma xanthurum"
                return FakeResponse({"results": [{
                    "name": name,
                    "rank": "species",
                    "preferred_common_name": "Yellowtail tang",
                    "default_photo": {
                        "id": 4,
                        "url": "https://inaturalist-open-data.s3.amazonaws.com/photos/4/square.jpg",
                        "attribution": "Riley Example",
                        "license_code": "cc-by",
                    },
                }]})
            return None

        self.inat_handler = handler
        self.captured["model_text"] = (
            "Photo quality: good\n"
            "Photo issue: none\n"
            "Common name: Yellowtail tang\n"
            "Scientific name: Zebrasoma xanthurum\n"
            "Group: surgeonfish\n"
            "Alternative group considered: none\n"
            "Confidence: high\n"
            "Notes: A surgeonfish.\n"
            "Candidate 1: Zebrasoma xanthurum | Yellowtail tang | high | yellow tail\n"
            "Candidate 2: Acanthurus nigricans | Whitecheek surgeonfish | medium | pale cheek\n"
        )
        self.captured["verify_text"] = (
            "Decision: Zebrasoma xanthurum\n"
            "Certainty: confident\n"
            "Trait: yellow tail on a round body\n"
        )
        response = self.post_photo(lat="24.2", lng="-110.3", region="sea-of-cortez")
        body = response.get_json()
        self.assertEqual(response.status_code, 200)
        discovery = body["discovery"]
        self.assertEqual(discovery["type"], "possible_range_extension")
        self.assertEqual(discovery["scientific_name"], "Zebrasoma xanthurum")
        self.assertEqual(discovery["records_in_region"], 0)
        self.assertEqual(discovery["radius_km"], 100)
        self.assertEqual(discovery["rule"]["max_records"], 0)
        self.assertIn("within 100 km", discovery["rule"]["text"])
        self.assertTrue(discovery["traits"])
        self.assertEqual(discovery["nearest_records"][0]["place"], "Bahia de los Angeles")
        self.assertGreater(discovery["nearest_records"][0]["distance_km"], 0)
        self.assertIn("https://www.inaturalist.org/observations/321", discovery["nearest_records"][0]["url"])
        self.assertEqual(body["meta"]["range_km"], 100)
        self.assertEqual(body["meta"]["range_max"], 0)
        count_calls = [call for call in self.obs_calls if str(call.get("per_page")) == "1"]
        self.assertTrue(count_calls)
        self.assertEqual(int(float(count_calls[0]["radius"])), 100)
        page = self.client.get("/").get_data(as_text=True)
        self.assertIn("Possible range extension", page)
        self.assertIn("Submit to iNaturalist for expert confirmation", page)
        self.assertIn("Can't identify from this photo", page)
        self.assertIn("Range rule:", page)

    def test_records_inside_the_radius_are_not_a_range_extension(self):
        def handler(url, params):
            if "observations" in url and str(params.get("per_page")) == "1":
                return FakeResponse({"total_results": 6, "results": []})
            if "taxa" in url:
                return FakeResponse({"results": [{
                    "name": params.get("q") or "Zebrasoma xanthurum",
                    "rank": "species",
                    "preferred_common_name": "Yellowtail tang",
                    "default_photo": {
                        "id": 4,
                        "url": "https://inaturalist-open-data.s3.amazonaws.com/photos/4/square.jpg",
                        "attribution": "Riley Example",
                        "license_code": "cc-by",
                    },
                }]})
            return None

        self.inat_handler = handler
        self.captured["model_text"] = (
            "Photo quality: good\n"
            "Scientific name: Zebrasoma xanthurum\n"
            "Confidence: high\n"
            "Candidate 1: Zebrasoma xanthurum | Yellowtail tang | high | yellow tail\n"
            "Candidate 2: Acanthurus nigricans | Whitecheek surgeonfish | medium | pale cheek\n"
        )
        self.captured["verify_text"] = (
            "Decision: Zebrasoma xanthurum\nCertainty: confident\nTrait: yellow tail\n"
        )
        body = self.post_photo(lat="24.2", lng="-110.3").get_json()
        self.assertIsNone(body["discovery"])
        self.assertEqual(body["certainty"], "confident")
        self.assertEqual(body["notable_note"], "")

    def test_weak_evidence_does_not_flag_a_range_extension(self):
        def handler(url, params):
            if "observations" in url and str(params.get("per_page")) == "1":
                return FakeResponse({"total_results": 0, "results": []})
            return None

        self.inat_handler = handler
        self.captured["model_text"] = (
            "Photo quality: good\n"
            "Common name: Yellowtail tang\n"
            "Scientific name: Zebrasoma xanthurum\n"
            "Confidence: high\n"
            "Notes: A surgeonfish.\n"
        )
        body = self.post_photo(lat="24.2", lng="-110.3").get_json()
        self.assertIsNone(body["discovery"])
        self.assertEqual(body["certainty"], "unsure")
        self.assertIn("notable if the identification is confirmed", body["notable_note"])
        self.assertTrue(body["candidates"])

    def test_no_match_does_not_force_a_species(self):
        def handler(url, params):
            if "taxa" in url:
                return FakeResponse({"results": [{
                    "name": params.get("q") or "Zebrasoma xanthurum",
                    "rank": "species",
                    "preferred_common_name": "Yellowtail tang",
                    "default_photo": {
                        "id": 4,
                        "url": "https://inaturalist-open-data.s3.amazonaws.com/photos/4/square.jpg",
                        "attribution": "Riley Example",
                        "license_code": "cc-by",
                    },
                }]})
            return None

        self.inat_handler = handler
        self.captured["model_text"] = (
            "Photo quality: good\n"
            "Scientific name: Zebrasoma xanthurum\n"
            "Confidence: medium\n"
            "Candidate 1: Zebrasoma xanthurum | Yellowtail tang | medium | yellow tail\n"
            "Candidate 2: Acanthurus nigricans | Whitecheek surgeonfish | medium | pale cheek\n"
        )
        self.captured["verify_text"] = (
            "Decision: NO_MATCH\nCertainty: unsure\nTrait: the tail spine is different from both\n"
        )
        body = self.post_photo(lat="24.2", lng="-110.3").get_json()
        self.assertEqual(body["discovery"]["type"], "no_match")
        self.assertEqual(body["discovery"]["genus"], "Zebrasoma")
        self.assertTrue(body["discovery"]["closest_relatives"])
        self.assertEqual(body["candidates"], [])
        self.assertEqual(body["certainty"], "unsure")
        self.assertIsNone(body["message"] if "message" in body else None)

    def test_discovery_can_be_turned_off(self):
        def handler(url, params):
            if "observations" in url and str(params.get("per_page")) == "1":
                return FakeResponse({"total_results": 0, "results": []})
            if "taxa" in url:
                return FakeResponse({"results": [{
                    "name": params.get("q") or "Zebrasoma xanthurum",
                    "rank": "species",
                    "default_photo": {
                        "id": 4,
                        "url": "https://static.inaturalist.org/photos/4/square.jpg",
                        "attribution": "Riley Example",
                        "license_code": "cc-by",
                    },
                }]})
            return None

        self.inat_handler = handler
        self.captured["model_text"] = (
            "Photo quality: good\n"
            "Scientific name: Zebrasoma xanthurum\n"
            "Confidence: high\n"
            "Candidate 1: Zebrasoma xanthurum | Yellowtail tang | high | yellow tail\n"
            "Candidate 2: Acanthurus nigricans | Whitecheek surgeonfish | medium | pale cheek\n"
        )
        self.captured["verify_text"] = (
            "Decision: Zebrasoma xanthurum\nCertainty: confident\nTrait: yellow tail\n"
        )
        body = self.post_photo(lat="24.2", lng="-110.3", debug="1", discovery="0").get_json()
        self.assertIsNone(body["discovery"])
        self.assertEqual(body["certainty"], "confident")
        self.assertFalse(body["meta"]["discovery_checked"])

    def test_range_radius_follows_the_environment(self):
        os.environ["FINFINDR_RANGE_KM"] = "40"
        os.environ["FINFINDR_RANGE_MAX"] = "0"
        self.obs_calls = []

        def handler(url, params):
            if "observations" in url:
                self.obs_calls.append(params)
                return FakeResponse({"total_results": 3, "results": []})
            return None

        self.inat_handler = handler
        try:
            self.assertEqual(finfindr_server.range_km(), 40)
            self.assertEqual(finfindr_server.range_record_limit(), 0)
            self.post_photo(lat="24.2", lng="-110.3")
        finally:
            os.environ.pop("FINFINDR_RANGE_KM", None)
            os.environ.pop("FINFINDR_RANGE_MAX", None)
        count_calls = [call for call in self.obs_calls if str(call.get("per_page")) == "1"]
        self.assertTrue(count_calls)
        self.assertEqual(int(float(count_calls[0]["radius"])), 40)


    def _taxon_photos(self, url, params):
        if "taxa" in url:
            return FakeResponse({"results": [{
                "name": params.get("q") or "Zebrasoma xanthurum",
                "rank": "species",
                "preferred_common_name": "Yellowtail tang",
                "default_photo": {
                    "id": 4,
                    "url": "https://inaturalist-open-data.s3.amazonaws.com/photos/4/square.jpg",
                    "attribution": "Riley Example",
                    "license_code": "cc-by",
                },
            }]})
        if "observations" in url and str(params.get("per_page")) == "1":
            return FakeResponse({"total_results": 4, "results": []})
        return None

    def test_confident_requires_a_passing_reference_check(self):
        """No path may return confident unless verification ran and agreed."""
        lone = (
            "Photo quality: good\n"
            "Common name: Yellowtail tang\n"
            "Scientific name: Zebrasoma xanthurum\n"
            "Confidence: high\n"
            "Notes: A surgeonfish.\n"
        )
        self.captured["model_text"] = lone
        self.inat_handler = None
        skipped = self.post_photo(lat="24.2", lng="-110.3").get_json()
        self.assertNotEqual(skipped["certainty"], "confident")
        self.assertEqual(skipped["certainty"], "likely")
        self.assertFalse(skipped["meta"]["verify_used"])
        self.assertEqual(skipped["meta"]["verify_skipped"], "no_photos")
        self.assertIsNone(skipped["discovery"])

        self.inat_handler = self._taxon_photos
        self.captured["verify_text"] = (
            "Decision: Zebrasoma xanthurum\nCertainty: confident\nTrait: yellow tail\n"
        )
        finfindr_server._PHOTO_CACHE.clear()
        finfindr_server._INAT_JSON_CACHE.clear()
        agreed = self.post_photo(lat="24.2", lng="-110.3").get_json()
        self.assertEqual(agreed["certainty"], "confident")
        self.assertTrue(agreed["meta"]["verify_used"])
        self.assertTrue(agreed["meta"]["verify_succeeded"])
        self.assertEqual(agreed["meta"]["verify_success_rate"], 1)
        self.assertEqual(agreed["meta"]["verify_timeout_s"], 25)
        self.assertEqual(agreed["meta"]["verify_skipped"], "")

        self.captured["verify_text"] = (
            "Decision: Zebrasoma xanthurum\nCertainty: likely\nTrait: yellow tail\n"
        )
        finfindr_server._PHOTO_CACHE.clear()
        hedged = self.post_photo(lat="24.2", lng="-110.3").get_json()
        self.assertEqual(hedged["certainty"], "unsure")
        self.assertTrue(hedged["meta"]["verify_used"])
        self.assertFalse(hedged["meta"]["verify_succeeded"])
        self.assertIsNone(hedged["discovery"])

        os.environ["FINFINDR_VERIFY_TIMEOUT"] = "18"
        self.captured["verify_raises"] = "timeout"
        finfindr_server._PHOTO_CACHE.clear()
        try:
            timed = self.post_photo(lat="24.2", lng="-110.3").get_json()
        finally:
            os.environ.pop("FINFINDR_VERIFY_TIMEOUT", None)
            self.captured.pop("verify_raises", None)
        self.assertEqual(timed["meta"]["verify_skipped"], "timeout")
        self.assertTrue(timed["meta"]["verify_attempted"])
        self.assertFalse(timed["meta"]["verify_used"])
        self.assertNotEqual(timed["certainty"], "confident")
        self.assertIsNone(timed["discovery"])
        verify_calls = [
            call for call in self.captured["calls"]
            if call.get("timeout") is not None and call["timeout"] <= 18
        ]
        self.assertTrue(verify_calls)
        self.assertEqual(verify_calls[-1]["timeout"], 18)

        wide = Image.new("RGB", (1200, 800), (10, 40, 80))
        buffer = io.BytesIO()
        wide.save(buffer, format="JPEG")
        smaller = finfindr_server._shrink_jpeg(buffer.getvalue(), 768)
        with Image.open(io.BytesIO(smaller)) as image:
            self.assertLessEqual(max(image.size), 768)
        self.assertFalse(finfindr_server.passing_verification(None))
        self.assertFalse(finfindr_server.passing_verification({"decision": "UNSURE", "certainty": "confident", "scientific_name": ""}))
        self.assertTrue(finfindr_server.candidates_far_apart([{
            "scientific_name": "Zebrasoma xanthurum",
            "confidence": "high",
        }]))
        self.assertEqual(
            finfindr_server.certainty_for(
                [{"scientific_name": "Zebrasoma xanthurum", "confidence": "high"}],
                None,
            ),
            "likely",
        )


    def test_discovery_stays_on_when_the_host_does_not_set_it(self):
        os.environ.pop("FINFINDR_DISCOVERY", None)
        self.assertTrue(finfindr_server.discovery_enabled(False, None))
        self.assertTrue(finfindr_server.discovery_enabled(False, ""))
        os.environ["FINFINDR_DISCOVERY"] = "0"
        try:
            self.assertFalse(finfindr_server.discovery_enabled(False, None))
            self.assertTrue(finfindr_server.discovery_enabled(True, "1"))
        finally:
            os.environ.pop("FINFINDR_DISCOVERY", None)

    def test_failed_verification_is_unsure_and_color_mismatch_is_no_match(self):
        def handler(url, params):
            if "taxa" in url:
                return FakeResponse({"results": [{
                    "name": params.get("q") or "Phataria unifascialis",
                    "rank": "species",
                    "preferred_common_name": "Blue Sea Star",
                    "default_photo": {
                        "id": 4,
                        "url": "https://inaturalist-open-data.s3.amazonaws.com/photos/4/square.jpg",
                        "attribution": "Riley Example",
                        "license_code": "cc-by",
                    },
                }]})
            return None

        self.inat_handler = handler
        self.captured["model_text"] = (
            "Photo quality: good\n"
            "Scientific name: Phataria unifascialis\n"
            "Common name: Blue Sea Star\n"
            "Confidence: high\n"
            "Candidate 1: Phataria unifascialis | Blue Sea Star | high | blue body\n"
            "Candidate 2: Pentaceraster cumingi | Panamic cushion star | medium | thick body\n"
        )
        self.captured["verify_text"] = (
            "Decision: UNSURE\nCertainty: unsure\nTrait: the arms are hidden\n"
        )
        unsure = self.post_photo(lat="24.2", lng="-110.3").get_json()
        self.assertEqual(unsure["certainty"], "unsure")
        self.assertIsNone(unsure["discovery"])
        self.assertTrue(unsure["candidates"])
        self.assertNotEqual(unsure["candidates"][0]["confidence"], "high")

        self.captured["verify_text"] = (
            "Decision: Phataria unifascialis\n"
            "Certainty: unsure\n"
            "Trait: the main color does not match the blue reference\n"
        )
        finfindr_server._PHOTO_CACHE.clear()
        mismatch = self.post_photo(lat="24.2", lng="-110.3").get_json()
        self.assertEqual(mismatch["certainty"], "unsure")
        self.assertEqual(mismatch["discovery"]["type"], "no_match")

    def test_off_list_species_can_be_a_range_extension_but_not_a_local_confident_match(self):
        def handler(url, params):
            if "obis.org" in url:
                return FakeResponse({"total": 0, "results": []})
            if "fishbase" in url:
                return FakeResponse({"data": []})
            if "taxa" in url:
                name = params.get("q") or ""
                if name.lower().startswith("notareal"):
                    return FakeResponse({"results": []})
                return FakeResponse({"results": [{
                    "name": name,
                    "rank": "species",
                    "preferred_common_name": "Red octopus",
                    "default_photo": {
                        "id": 8,
                        "url": "https://inaturalist-open-data.s3.amazonaws.com/photos/8/square.jpg",
                        "attribution": "Riley Example",
                        "license_code": "cc-by",
                    },
                }]})
            if "observations" in url and str(params.get("per_page")) == "1":
                return FakeResponse({"total_results": self.record_count, "results": []})
            if "observations" in url:
                return FakeResponse({"total_results": 1, "results": [{
                    "id": 88,
                    "geojson": {"coordinates": [-122.4, 37.8]},
                    "place_guess": "Monterey",
                    "observed_on": "2021-04-01",
                }]})
            return None

        self.inat_handler = handler
        self.record_count = 0
        self.captured["model_text"] = (
            "Photo quality: good\n"
            "Scientific name: Octopus rubescens\n"
            "Common name: Red octopus\n"
            "Confidence: medium\n"
            "Candidate 1: Phataria unifascialis | Blue Sea Star | medium | blue body\n"
            "Off-list 1: Octopus rubescens | Red octopus | reddish body and eight arms\n"
            "Off-list 2: Notareal animalis | Invented | not a real animal\n"
        )
        self.captured["verify_text"] = (
            "Decision: Octopus rubescens\nCertainty: confident\nTrait: eight arms and a reddish body\n"
        )
        body = self.post_photo(lat="24.2", lng="-110.3").get_json()
        self.assertEqual(body["discovery"]["type"], "possible_range_extension")
        self.assertEqual(body["discovery"]["scientific_name"], "Octopus rubescens")
        self.assertIsNotNone(body["discovery"]["nearest_known_record_km"])
        self.assertEqual(body["discovery"]["nearest_known_record_source"], "iNaturalist")
        self.assertTrue(body["discovery"]["nearest_records"])
        self.assertNotIn("Notareal animalis", json.dumps(body["candidates"]))

        self.record_count = 12
        finfindr_server._PHOTO_CACHE.clear()
        finfindr_server._INAT_JSON_CACHE.clear()
        local = self.post_photo(lat="24.2", lng="-110.3").get_json()
        self.assertIsNone(local["discovery"])
        self.assertNotEqual(local["certainty"], "confident")
        self.assertTrue(any(item.get("off_list") for item in local["candidates"]))

    def test_identify_returns_inside_the_time_budget(self):
        def slow_post(*args, **kwargs):
            time.sleep(2)
            raise requests.Timeout("still going")

        started = time.perf_counter()
        with patch("finfindr_server.http.post", side_effect=slow_post):
            result = finfindr_server._call_vision_model(b"jpeg", "prompt", "grok-4.7", 0.4, "key")
        elapsed = time.perf_counter() - started
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "timeout")
        self.assertLess(elapsed, 1.5)

        response = self.post_photo()
        body = response.get_json()
        self.assertIn("total_ms", body["meta"])
        self.assertIsInstance(body["meta"]["total_ms"], int)
        self.assertLess(body["meta"]["total_ms"], 110000)
        self.assertEqual(body["meta"]["budget_s"], 110)


    def test_inat_throttle_and_retry_after(self):
        os.environ["FINFINDR_INAT_MIN_INTERVAL"] = "0.2"
        finfindr_server._INAT_NEXT_AT = 0.0
        calls = {"n": 0}

        def paced(url, params=None, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                response = FakeResponse({}, status=429)
                response.headers = {"Retry-After": "0"}
                return response
            return FakeResponse({"total_results": 3, "results": []})

        started = time.perf_counter()
        try:
            with patch("finfindr_server.http.get", side_effect=paced):
                payload = finfindr_server._inat_get(
                    "https://api.inaturalist.org/v1/observations",
                    {"taxon_name": "Abudefduf troschelii", "per_page": 1},
                    (3, 8),
                    {"Accept": "application/json"},
                )
                finfindr_server._inat_get(
                    "https://api.inaturalist.org/v1/taxa",
                    {"q": "Abudefduf troschelii"},
                    (3, 8),
                    {"Accept": "application/json"},
                )
        finally:
            os.environ["FINFINDR_INAT_MIN_INTERVAL"] = "0"
        self.assertEqual(payload["total_results"], 3)
        self.assertGreaterEqual(calls["n"], 3)
        self.assertGreaterEqual(time.perf_counter() - started, 0.2)

    def test_exclude_observation_id_is_sent_as_not_id(self):
        response = self.post_photo(lat="24.2", lng="-110.3", exclude_observation_id="4242")
        self.assertEqual(response.status_code, 200)
        listed = [call for call in self.species_calls if str(call.get("not_id") or "") == "4242"]
        self.assertTrue(listed)

    def test_infrastructure_failure_keeps_the_model_confidence(self):
        self.captured["model_text"] = (
            "Photo quality: good\n"
            "Scientific name: Abudefduf troschelii\n"
            "Common name: Panamic sergeant major\n"
            "Confidence: high\n"
            "Candidate 1: Abudefduf troschelii | Panamic sergeant major | high | five black bars\n"
            "Candidate 2: Abudefduf saxatilis | Sergeant major | medium | a yellow back\n"
        )
        self.inat_handler = self._taxon_photos
        self.captured["verify_raises"] = "timeout"
        try:
            body = self.post_photo(lat="24.2", lng="-110.3").get_json()
        finally:
            self.captured.pop("verify_raises", None)
        self.assertEqual(body["meta"]["verify_skipped"], "timeout")
        self.assertEqual(body["certainty"], "likely")
        self.assertEqual(body["candidates"][0]["confidence"], "high")
        self.assertIsNone(body["discovery"])
        self.assertEqual(body["candidates"][0]["scientific_name"], "Abudefduf troschelii")

    def test_color_contradiction_becomes_no_match(self):
        self.captured["model_text"] = (
            "Photo quality: good\n"
            "Scientific name: Phataria unifascialis\n"
            "Common name: Blue Sea Star\n"
            "Confidence: high\n"
            "Notes: A red mesh star.\n"
            "Candidate 1: Phataria unifascialis | Blue Sea Star | high | red mesh pattern\n"
        )
        body = self.post_photo().get_json()
        self.assertEqual(body["discovery"]["type"], "no_match")
        self.assertEqual(body["certainty"], "unsure")
        self.assertTrue(finfindr_server.colors_contradict("red mesh pattern", "Blue Sea Star"))
        self.assertFalse(finfindr_server.colors_contradict("blue arms", "Blue Sea Star"))

    def test_candidates_are_sorted_by_confidence(self):
        shown = finfindr_server.public_candidates([
            {"scientific_name": "Aaa aaa", "common_name": "Low fish", "confidence": "low", "trait": "plain"},
            {"scientific_name": "Bbb bbb", "common_name": "Medium fish", "confidence": "medium", "trait": "barred"},
        ], None)
        self.assertEqual([item["scientific_name"] for item in shown], ["Bbb bbb", "Aaa aaa"])

    def test_fallback_model_cannot_be_confident(self):
        self.fail_timeout = {"grok-4.7"}
        self.inat_handler = self._taxon_photos
        self.captured["model_text"] = (
            "Photo quality: good\n"
            "Scientific name: Thalassoma lucasanum\n"
            "Confidence: high\n"
            "Candidate 1: Thalassoma lucasanum | Cortez Rainbow Wrasse | high | yellow tail\n"
            "Candidate 2: Bodianus diplotaenia | Mexican hogfish | medium | red head\n"
        )
        self.captured["verify_text"] = (
            "Decision: Thalassoma lucasanum\nCertainty: confident\nTrait: a yellow tail unlike the red head\n"
        )
        body = self.post_photo(lat="24.2", lng="-110.3").get_json()
        self.assertTrue(body["meta"]["fallback_used"])
        self.assertNotEqual(body["certainty"], "confident")
        self.assertFalse(finfindr_server.passing_verification({
            "decision": "Thalassoma lucasanum",
            "scientific_name": "Thalassoma lucasanum",
            "certainty": "confident",
            "trait": "similar",
        }))

    def test_get_identify_is_json_405(self):
        response = self.client.get("/identify")
        self.assertEqual(response.status_code, 405)
        self.assertTrue(response.is_json)
        self.assertIn("error", response.get_json())

    def test_model_timeouts_leave_room_for_fallback_and_verification(self):
        primary, fallback = finfindr_server.plan_model_timeouts(110, 80, 25, 25, True)
        self.assertGreater(primary, 0)
        self.assertGreater(fallback, 0)
        self.assertLessEqual(primary + fallback + 25, 110)

    # --- FF-36 live port (attempted change): land animals NOT_MARINE, ON by default ---
    FF36_LAND_NAMES = [
        ("Canis lupus familiaris", "Domestic Dog"), ("Canis familiaris", "Domestic Dog"),
        ("Marmota monax", "Woodchuck"), ("Felis catus", "Domestic Cat"),
        ("Sceloporus occidentalis", "Western Fence Lizard"), ("Reithrodontomys megalotis", "Western Harvest Mouse"),
        ("Cardinalis cardinalis", "Northern Cardinal"), ("Caracara cheriway", "Crested Caracara"),
        ("Caracara plancus", "Crested Caracara"), ("Buteo jamaicensis", "Red-tailed Hawk"),
        ("Nucifraga columbiana", "Clark's Nutcracker"), ("Mimus polyglottos", "Northern Mockingbird"),
        ("Corvus corax", "Common Raven"), ("Tyrannus crassirostris", "Thick-billed Kingbird"),
        ("Streptopelia decaocto", "Eurasian Collared-Dove"), ("Phalaenoptilus nuttallii", "Common Poorwill"),
    ]
    FF36_IN_SCOPE_NAMES = [
        ("Ardea herodias", "Great Blue Heron"), ("Egretta thula", "Snowy Egret"),
        ("Pelecanus occidentalis", "Brown Pelican"), ("Fregata magnificens", "Magnificent Frigatebird"),
        ("Sula nebouxii", "Blue-footed Booby"), ("Sula leucogaster", "Brown Booby"),
        ("Zalophus californianus", "California Sea Lion"), ("Mirounga angustirostris", "Northern Elephant Seal"),
        ("Phoca vitulina", "Harbor Seal"), ("Enhydra lutris", "Sea Otter"), ("Ursus maritimus", "Polar Bear"),
        ("Ocypode occidentalis", "Pacific Ghost Crab"), ("Grapsus grapsus", "Sally Lightfoot Crab"),
        ("Thalassoma lucasanum", "Cortez Rainbow Wrasse"), ("Carassius auratus", "Goldfish"),
        ("Micropterus salmoides", "Largemouth Bass"), ("Amblyrhynchus cristatus", "Marine Iguana"),
    ]
    FF36_WATER_BIRD_NAMES = [
        ("Anas platyrhynchos", "Mallard", "Anatidae"),
        ("Podiceps nigricollis", "Eared Grebe", "Podicipedidae"),
        ("Pandion haliaetus", "Osprey", "Pandionidae"),
        ("Megaceryle alcyon", "Belted Kingfisher", "Alcedinidae"),
        ("Fulica americana", "American Coot", "Rallidae"),
        ("Phoenicopterus ruber", "American Flamingo", "Phoenicopteridae"),
        ("Mycteria americana", "Wood Stork", "Ciconiidae"),
        ("Gavia immer", "Common Loon", "Gaviidae"),
        ("Anhinga anhinga", "Anhinga", "Anhingidae"),
        ("Nannopterum brasilianum", "Neotropic Cormorant", "Phalacrocoracidae"),
        ("Plegadis chihi", "White-faced Ibis", "Threskiornithidae"),
    ]

    def _lookup_dead(self, url, params):
        return None

    def _post_named(self, scientific, common, trait, quality="good", issue=""):
        issue_line = f"Photo issue: {issue}\n" if issue else ""
        self.captured["model_text"] = (
            f"Photo quality: {quality}\n{issue_line}"
            f"Common name: {common}\nScientific name: {scientific}\n"
            f"Confidence: high\nNotes: {trait}\n"
            f"Candidate 1: {scientific} | {common} | high | {trait}\n"
        )
        return self.post_photo(region="sea-of-cortez", debug="1", verify="0", discovery="0").get_json()

    def test_ff36_index_shows_the_not_marine_message_before_a_poor_photo_rejection(self):
        page = self.client.get("/").get_data(as_text=True)
        self.assertIn("function showNotMarine", page)
        self.assertIn(finfindr_server.NOT_MARINE_MESSAGE, page)
        self.assertIn('data.reason === "not_marine"', page)
        reason_at = page.index('data.reason === "not_marine"')
        poor_at = page.index('data.photo_quality === "poor"')
        self.assertLess(reason_at, poor_at)

    def test_ff36_rule_is_on_by_default_and_zero_is_the_kill_switch(self):
        os.environ.pop("FINFINDR_LAND_NOT_MARINE", None)
        self.assertTrue(finfindr_server.land_not_marine_enabled())
        os.environ["FINFINDR_LAND_NOT_MARINE"] = "0"
        try:
            self.assertFalse(finfindr_server.land_not_marine_enabled())
        finally:
            os.environ.pop("FINFINDR_LAND_NOT_MARINE", None)
        os.environ["FINFINDR_LAND_NOT_MARINE"] = "false"
        try:
            self.assertFalse(finfindr_server.land_not_marine_enabled())
        finally:
            os.environ.pop("FINFINDR_LAND_NOT_MARINE", None)
        os.environ["FINFINDR_LAND_NOT_MARINE"] = "1"
        try:
            self.assertTrue(finfindr_server.land_not_marine_enabled())
        finally:
            os.environ.pop("FINFINDR_LAND_NOT_MARINE", None)
        self.inat_handler = self._lookup_dead
        dog = self._post_named("Canis lupus familiaris", "Domestic Dog", "a dark quadruped")
        self.assertEqual(dog.get("reason"), "not_marine")
        self.assertEqual(dog.get("message"), finfindr_server.NOT_MARINE_MESSAGE)
        self.assertEqual(dog["candidates"], [])
        self.assertEqual(dog["meta"]["land_rule"], {"fired": True, "genus": "canis"})
        os.environ["FINFINDR_LAND_NOT_MARINE"] = "0"
        try:
            off = self._post_named("Canis lupus familiaris", "Domestic Dog", "a dark quadruped")
        finally:
            os.environ.pop("FINFINDR_LAND_NOT_MARINE", None)
        self.assertNotEqual(off.get("reason"), "not_marine")
        self.assertNotIn("land_rule", off["meta"])
        self.assertEqual(off["candidates"][0]["scientific_name"], "Canis lupus familiaris")

    def test_ff36_poor_photo_that_names_a_land_taxon_is_not_marine_and_a_poor_gull_photo_is_not(self):
        """The photo gate used to stop first. Kill switch off: 'Can't identify'. On: NOT_MARINE for a land name only."""
        self.inat_handler = self._lookup_dead
        poor_dog = (
            "Photo quality: poor\nPhoto issue: tiny and distant\nCommon name: Domestic dog\n"
            "Scientific name: Canis lupus familiaris\nConfidence: low\n"
            "Candidate 1: Canis lupus familiaris | Domestic dog | low | dark quadruped\n"
        )
        poor_gull = (
            "Photo quality: poor\nPhoto issue: tiny and distant, not a marine animal from the listed groups\n"
            "Common name: Heermann's Gull\nScientific name: Larus heermanni\nConfidence: low\n"
            "Candidate 1: Larus heermanni | Heermann's Gull | low | dark bird on the water\n"
        )
        poor_none = (
            "Photo quality: invalid\nPhoto issue: inland roadside scene; no marine animal is present\n"
            "Common name: none\nScientific name: none\nConfidence: low\n"
            "Candidate 1: none | none | low | nothing\n"
        )
        data = {"region": "sea-of-cortez", "debug": "1", "verify": "0", "discovery": "0"}
        os.environ["FINFINDR_LAND_NOT_MARINE"] = "0"
        self.captured["model_text"] = poor_dog
        off = self.post_photo(**data).get_json()
        self.assertNotEqual(off.get("reason"), "not_marine")
        self.assertEqual(off.get("message"), "Can't identify from this photo.")
        os.environ.pop("FINFINDR_LAND_NOT_MARINE", None)
        self.captured["model_text"] = poor_dog
        on = self.post_photo(**data).get_json()
        self.assertEqual(on.get("reason"), "not_marine")
        self.assertEqual(on.get("message"), finfindr_server.NOT_MARINE_MESSAGE)
        self.assertEqual(on["candidates"], [])
        self.assertEqual(on["meta"]["land_rule"], {"fired": True, "genus": "canis"})
        self.captured["model_text"] = poor_gull
        gull = self.post_photo(**data).get_json()
        self.assertNotEqual(gull.get("reason"), "not_marine")
        self.assertEqual(gull.get("message"), "Can't identify from this photo.")
        self.captured["model_text"] = poor_none
        none = self.post_photo(**data).get_json()
        self.assertNotEqual(none.get("reason"), "not_marine")
        self.assertEqual(none.get("message"), "Can't identify from this photo.")

    def test_ff36_table_names_land_taxa_and_never_a_marine_or_water_bird_name(self):
        for scientific, _common in self.FF36_LAND_NAMES:
            self.assertTrue(finfindr_server.static_land_genus(scientific), scientific)
        for scientific, _common in self.FF36_IN_SCOPE_NAMES:
            self.assertEqual(finfindr_server.static_land_genus(scientific), "", scientific)
        self.assertEqual(finfindr_server.static_land_genus("Ursus americanus"), "ursus")
        self.assertEqual(finfindr_server.static_land_genus("cf. Canis lupus familiaris"), "canis")
        self.assertEqual(finfindr_server.static_land_genus(""), "")
        self.assertFalse(finfindr_server.LAND_GENERA & finfindr_server.LAND_RULE_KEEP_IN_SCOPE_GENERA - {"lontra"})
        self.assertFalse(finfindr_server.LAND_GENERA & finfindr_server.WATER_BIRD_GENERA)
        self.assertFalse(finfindr_server.LAND_GENERA & finfindr_server.WATER_BIRD_SCOPE_ANCESTORS)
        # FF-51 genera are not part of this live port.
        for genus in (
            "habromys", "marmosa", "milvago", "rupornis", "hyles", "kevonones",
            "venezillo", "cleidogona", "oroperipatus", "orthomorpha", "sonorella",
        ):
            self.assertNotIn(genus, finfindr_server.LAND_GENERA, genus)
            self.assertEqual(finfindr_server.static_land_genus(genus + " species"), "")

    def test_ff36_omits_myotis_buteogallus_cambarus_and_placobdella(self):
        for scientific, genus in (
            ("Myotis vivesi", "myotis"),
            ("Myotis lucifugus", "myotis"),
            ("Buteogallus anthracinus", "buteogallus"),
            ("Cambarus bartonii", "cambarus"),
            ("Placobdella parasitica", "placobdella"),
        ):
            self.assertNotIn(genus, finfindr_server.LAND_GENERA, scientific)
            self.assertEqual(finfindr_server.static_land_genus(scientific), "", scientific)
            body = self._post_named(scientific, "Animal", "a named taxon")
            self.assertNotEqual(body.get("reason"), "not_marine", scientific)
            self.assertNotIn("land_rule", body["meta"], scientific)

    def test_ff36_falco_is_in_the_land_table(self):
        self.assertEqual(finfindr_server.static_land_genus("Falco peregrinus"), "falco")
        self.assertIn("falco", finfindr_server.LAND_GENERA)
        body = self._post_named("Falco peregrinus", "Peregrine Falcon", "a pointed wing")
        self.assertEqual(body.get("reason"), "not_marine")
        self.assertEqual(body["meta"]["land_rule"], {"fired": True, "genus": "falco"})

    def test_ff36_water_birds_stay_in_scope_and_have_no_overlap_with_the_land_table(self):
        self.assertFalse(finfindr_server.LAND_GENERA & finfindr_server.WATER_BIRD_GENERA)
        self.assertFalse(finfindr_server.LAND_GENERA & finfindr_server.WATER_BIRD_SCOPE_ANCESTORS)
        self.inat_handler = self._lookup_dead
        for scientific, common, _family in self.FF36_WATER_BIRD_NAMES:
            self.assertTrue(finfindr_server.static_water_bird(scientific), scientific)
            self.assertEqual(finfindr_server.static_land_genus(scientific), "", scientific)
            body = self._post_named(scientific, common, "a water bird")
            self.assertNotEqual(body.get("reason"), "not_marine", scientific)
            self.assertEqual(body["candidates"][0]["scientific_name"], scientific)
            self.assertNotIn("land_rule", body["meta"], scientific)

    def test_ff36_dog_cat_woodchuck_lizard_mouse_are_not_marine_with_a_dead_lookup(self):
        self.inat_handler = self._lookup_dead
        for scientific, _common in self.FF36_LAND_NAMES:
            body = self._post_named(scientific, "Animal", "a clear land animal")
            self.assertEqual(body.get("reason"), "not_marine", scientific)
            self.assertEqual(body["candidates"], [], scientific)

    def test_ff36_land_bird_cardinal_is_not_marine_but_heron_pelican_booby_stay_in_scope(self):
        self.inat_handler = self._lookup_dead
        cardinal = self._post_named("Cardinalis cardinalis", "Northern Cardinal", "a red crest")
        self.assertEqual(cardinal.get("reason"), "not_marine")
        for scientific, common in (
            ("Ardea herodias", "Great Blue Heron"), ("Pelecanus occidentalis", "Brown Pelican"),
            ("Sula nebouxii", "Blue-footed Booby"), ("Fregata magnificens", "Magnificent Frigatebird"),
            ("Egretta thula", "Snowy Egret"),
        ):
            body = self._post_named(scientific, common, "a long bill")
            self.assertNotEqual(body.get("reason"), "not_marine", scientific)
            self.assertEqual(body["candidates"][0]["scientific_name"], scientific)
            self.assertNotIn("land_rule", body["meta"], scientific)

    def test_ff36_pinniped_and_sea_otter_and_crabs_and_fish_stay_in_scope(self):
        self.inat_handler = self._lookup_dead
        for scientific, common in self.FF36_IN_SCOPE_NAMES:
            body = self._post_named(scientific, common, "an in-scope animal")
            self.assertNotEqual(body.get("reason"), "not_marine", scientific)
            self.assertEqual(body["candidates"][0]["scientific_name"], scientific)
            self.assertNotIn("land_rule", body["meta"], scientific)

    def test_ff36_kill_switch_off_matches_the_existing_answers_and_makes_no_extra_model_call(self):
        self.inat_handler = self._lookup_dead
        os.environ["FINFINDR_LAND_NOT_MARINE"] = "0"
        try:
            body = self._post_named("Felis catus", "Domestic Cat", "a house cat")
            self.assertNotEqual(body.get("reason"), "not_marine")
            self.assertEqual(body["candidates"][0]["scientific_name"], "Felis catus")
            self.assertEqual(len(self.captured["calls"]), 1)
        finally:
            os.environ.pop("FINFINDR_LAND_NOT_MARINE", None)
        self.captured["calls"] = []
        on = self._post_named("Felis catus", "Domestic Cat", "a house cat")
        self.assertEqual(on.get("reason"), "not_marine")
        self.assertEqual(len(self.captured["calls"]), 1)

    def test_ff36_no_name_terrestrial_phrases_and_exceptions_are_the_published_lists(self):
        self.assertEqual(finfindr_server.CLEARLY_TERRESTRIAL_PHRASES, (
            "terrestrial mammal",
            "land mammal",
            "land animal",
            "terrestrial animal",
            "terrestrial pet",
            "terrestrial canine",
            "terrestrial feline",
            "terrestrial carnivore",
            "terrestrial bird",
            "land bird",
        ))
        self.assertNotIn("not a marine animal", finfindr_server.CLEARLY_TERRESTRIAL_PHRASES)
        self.assertNotIn("no marine animal", finfindr_server.CLEARLY_TERRESTRIAL_PHRASES)
        for bare in ("cattle", "horse", "sheep", "goat", "cow", "dog", "cat", "terrestrial"):
            self.assertNotIn(bare, finfindr_server.CLEARLY_TERRESTRIAL_PHRASES)
        for phrase in finfindr_server.CLEARLY_TERRESTRIAL_PHRASES:
            issue = f"distant small {phrase} on grass"
            self.assertEqual(finfindr_server.no_name_land_phrase(issue, issue), phrase, phrase)
            self.assertEqual(finfindr_server.clearly_terrestrial_phrase(issue), phrase, phrase)
        self.assertEqual(len(finfindr_server.CLEARLY_TERRESTRIAL_PHRASES), 10)
        for required in (
            "albatross", "frigatebird", "frigate bird", "petrel", "shearwater",
            "skua", "gannet", "kingfisher", "sandpiper", "plover",
            "oystercatcher", "turnstone", "land crab", "shore crab", "hermit crab",
        ):
            self.assertIn(required, finfindr_server.MARINE_ON_LAND_EXCEPTION_PHRASES, required)
        self.assertNotIn("ghost crab", finfindr_server.MARINE_ON_LAND_EXCEPTION_PHRASES)
        self.assertEqual(
            finfindr_server.marine_on_land_exception("a land hermit crab on the dune"),
            "hermit crab",
        )

    def test_ff36_no_name_terrestrial_phrase_is_not_marine_when_the_rule_is_on(self):
        """The 29 Nov 2026 dog issue: no name, 'terrestrial mammal' in the issue line."""
        self.inat_handler = self._lookup_dead
        dog_none = (
            "Photo quality: invalid\n"
            "Photo issue: no marine or aquatic animal; distant small terrestrial mammal on grass at a roadside gas station\n"
            "Common name: none\nScientific name: none\nGroup: none\n"
            "Alternative group considered: none\nConfidence: high\n"
            "Notes: Coordinates are inland West Virginia, and the only animal-like shape is a small dark quadruped on the lawn, not a cnidarian, crayfish, mussel, or fish.\n"
            "Candidate 1: none | none | low | no aquatic animal is visible to identify\n"
        )
        data = {"region": "other", "debug": "1", "verify": "0", "discovery": "0"}
        os.environ["FINFINDR_LAND_NOT_MARINE"] = "0"
        self.captured["model_text"] = dog_none
        off = self.post_photo(**data).get_json()
        self.assertNotEqual(off.get("reason"), "not_marine")
        self.assertNotIn("land_rule", off["meta"])
        os.environ.pop("FINFINDR_LAND_NOT_MARINE", None)
        on = self.post_photo(**data).get_json()
        self.assertEqual(on.get("reason"), "not_marine")
        self.assertEqual(on.get("message"), finfindr_server.NOT_MARINE_MESSAGE)
        self.assertEqual(on["candidates"], [])
        self.assertEqual(on["meta"]["land_rule"], {
            "fired": True,
            "no_name": True,
            "via": "terrestrial_phrase",
            "phrase": "terrestrial mammal",
        })

    def test_ff36_no_name_not_a_marine_animal_alone_is_still_not_enough(self):
        self.inat_handler = self._lookup_dead
        none = (
            "Photo quality: invalid\nPhoto issue: inland roadside scene; no marine animal is present\n"
            "Common name: none\nScientific name: none\nConfidence: low\n"
            "Candidate 1: none | none | low | nothing\n"
        )
        data = {"region": "sea-of-cortez", "debug": "1", "verify": "0", "discovery": "0"}
        self.captured["model_text"] = none
        body = self.post_photo(**data).get_json()
        self.assertNotEqual(body.get("reason"), "not_marine")
        self.assertNotIn("land_rule", body["meta"])

    def test_ff36_no_name_terrestrial_phrase_does_not_fire_on_marine_animals_on_land(self):
        """Seals, sea lions, penguins, marine iguanas, seabirds, and turtles must never be flagged."""
        self.inat_handler = self._lookup_dead
        cases = (
            ("distant terrestrial mammal hauled out on rocks, possibly a sea lion", "Group: marine mammal"),
            ("land animal on the sand, a seal resting at the tide line", "Notes: harbor seal"),
            ("terrestrial bird on the rocks; a penguin standing at the shore", "Group: penguin"),
            ("terrestrial animal on shoreline rock, a marine iguana", "Group: marine reptile"),
            ("terrestrial bird on the rocks, a gull", "Group: seabird"),
            ("land animal on the beach, a sea turtle coming ashore", "Group: marine reptile"),
            ("terrestrial mammal on a rock, looks like a walrus", ""),
            ("land animal at the waterline, a sea otter", ""),
            ("terrestrial bird? a pelican on the pier", ""),
            ("land animal on the beach, a heron", ""),
        )
        data = {"region": "other", "debug": "1", "verify": "0", "discovery": "0"}
        for issue, extra in cases:
            text = (
                "Photo quality: poor\nPhoto issue: %s\n"
                "Common name: none\nScientific name: none\n"
                "Confidence: low\n%s\n"
                "Candidate 1: none | none | low | outline only\n"
            ) % (issue, extra)
            self.captured["model_text"] = text
            body = self.post_photo(**data).get_json()
            self.assertNotEqual(body.get("reason"), "not_marine", issue)
            self.assertNotIn("land_rule", body.get("meta") or {}, issue)


    def test_ff36_anarhynchus_snowy_plover_is_kept_in_scope(self):
        """Ocean-150 photo 415752970 is Anarhynchus nivosus (Snowy Plover, split from Charadrius)."""
        self.assertNotIn("anarhynchus", finfindr_server.LAND_GENERA)
        self.assertIn("anarhynchus", finfindr_server.LAND_RULE_KEEP_IN_SCOPE_GENERA)
        self.assertIn("charadrius", finfindr_server.LAND_RULE_KEEP_IN_SCOPE_GENERA)
        self.assertEqual(finfindr_server.static_land_genus("Anarhynchus nivosus"), "")
        self.assertIsNone(finfindr_server.land_rule_decision("Anarhynchus nivosus"))
        body = self._post_named("Anarhynchus nivosus", "Snowy Plover", "a pale shorebird")
        self.assertNotEqual(body.get("reason"), "not_marine")
        self.assertEqual(body["candidates"][0]["scientific_name"], "Anarhynchus nivosus")
        self.assertNotIn("land_rule", body["meta"])

    def test_health_returns_only_commit_and_tree(self):
        """GET /health is read-only and leaks nothing beyond commit and tree."""
        saved = {
            name: os.environ.get(name)
            for name in (
                "RENDER_GIT_COMMIT", "GIT_COMMIT", "RENDER_GIT_TREE", "GIT_TREE",
                "XAI_API_KEY", "FINFINDR_EVAL_TOKEN", "FINFINDR_EVAL_OVERRIDE",
                "FINFINDR_LAND_NOT_MARINE",
            )
        }
        try:
            os.environ["RENDER_GIT_COMMIT"] = "abc123def456"
            os.environ["RENDER_GIT_TREE"] = "fedcba9876543210fedcba9876543210fedcba98"
            os.environ["XAI_API_KEY"] = "secret-key-must-not-leak"
            os.environ["FINFINDR_EVAL_TOKEN"] = "eval-token-must-not-leak"
            os.environ["FINFINDR_EVAL_OVERRIDE"] = "1"
            os.environ["FINFINDR_LAND_NOT_MARINE"] = "0"
            os.environ["GIT_COMMIT"] = "should-not-win-over-render"
            response = self.client.get("/health")
            body = response.get_json()
            payload = response.get_data(as_text=True)
            head = self.client.head("/health")
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.is_json)
        self.assertEqual(set(body.keys()), {"commit", "tree"})
        self.assertEqual(body["commit"], "abc123def456")
        self.assertEqual(body["tree"], "fedcba9876543210fedcba9876543210fedcba98")
        self.assertEqual(len(body), 2)
        for forbidden in (
            "secret-key-must-not-leak", "eval-token-must-not-leak", "LAND_NOT_MARINE",
            "XAI_API_KEY", "FINFINDR_EVAL", "flags", "model", "models", "ok",
            "fallback", "config", "environ", "should-not-win-over-render",
        ):
            self.assertNotIn(forbidden, payload)
            self.assertNotIn(forbidden, body)
        self.assertEqual(head.status_code, 200)

    def test_health_is_empty_when_commit_and_tree_are_unset_and_live_has_no_eval_path(self):
        saved = {
            name: os.environ.get(name)
            for name in ("RENDER_GIT_COMMIT", "GIT_COMMIT", "RENDER_GIT_TREE", "GIT_TREE")
        }
        try:
            for name in saved:
                os.environ.pop(name, None)
            # Force tree to empty so a local .git does not fill it in this case.
            with patch("finfindr_server.app_tree", return_value=""):
                body = self.client.get("/health").get_json()
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        self.assertEqual(body, {"commit": "", "tree": ""})
        src = Path(finfindr_server.__file__).read_text()
        self.assertNotIn("X-FinFindr-Eval", src)
        self.assertNotIn("FINFINDR_EVAL_TOKEN", src)
        self.assertNotIn("FINFINDR_EVAL_OVERRIDE", src)
        self.assertNotIn("parse_eval_flags", src)
        self.assertFalse(hasattr(finfindr_server, "parse_eval_flags"))
        self.assertFalse(hasattr(finfindr_server, "ff35_guard"))
        self.assertNotIn("FF35_TOKEN_HEADER", src)
        self.assertNotIn("ff35_guard", src)

class EvalScoreTests(unittest.TestCase):
    def test_default_targets_are_the_stricter_gates(self):
        targets, path = eval_region.load_targets()
        self.assertTrue(path.endswith("eval_targets.json"))
        self.assertEqual(targets["confident_precision"]["min"], 0.99)
        self.assertEqual(targets["false_accepts_per_100"]["max"], 1)
        self.assertEqual(targets["correct_reject_rate"]["min"], 0.98)
        self.assertEqual(targets["false_reject_rate"]["max"], 0.05)
        self.assertEqual(targets["decoy_false_flag_rate"]["max"], 0.02)
        self.assertEqual(targets["discovery_precision"]["min"], 0.99)
        self.assertEqual(targets["discovery_recall"]["min"], 0.80)
        self.assertEqual(targets["range_rule"]["radius_km"], 100)
        self.assertEqual(targets["range_rule"]["max_records"], 0)

    def test_manifest_reads_optional_range_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "qa.csv"
            csv_path.write_text(
                "photo_path,true_taxon,true_common,expected_outcome,lat,lng,region,source_url,license,key_confidence,notes,range_sources,nearest_known_record_km,nearest_known_record_source,expected_traits\n"
                "a.jpg,Zebrasoma xanthurum,Yellowtail tang,range_extension,24.2,-110.3,sea-of-cortez,https://example.test/a,cc-by,verified,local,inat;obis,180,obis,yellow tail;round body\n",
                encoding="utf-8",
            )
            items, _folder = eval_region.load_manifest(csv_path)
            json_path = Path(directory) / "qa.json"
            json_path.write_text(json.dumps([{
                "photo_path": "a.jpg",
                "true_taxon": "Zebrasoma xanthurum",
                "true_common": "Yellowtail tang",
                "expected_outcome": "range_extension",
                "lat": 24.2,
                "lng": -110.3,
                "region": "sea-of-cortez",
                "key_confidence": "verified",
                "range_sources": "inat;obis",
                "nearest_known_record_km": 180,
                "nearest_known_record_source": "obis",
                "expected_traits": "yellow tail;round body",
            }]), encoding="utf-8")
            again, _folder = eval_region.load_manifest(json_path)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["range_sources"], ["inat", "obis"])
        self.assertEqual(items[0]["nearest_known_record_km"], 180)
        self.assertEqual(items[0]["nearest_known_record_source"], "obis")
        self.assertEqual(items[0]["expected_traits"], ["yellow tail", "round body"])
        self.assertEqual(again[0]["expected_outcome"], "range_extension")
        self.assertEqual(again[0]["key_confidence"], "verified")

    def _item(self, **overrides):
        item = {
            "photo_path": "a.jpg",
            "true_taxon": "Zebrasoma xanthurum",
            "true_common": "Yellowtail tang",
            "expected_outcome": "match",
            "lat": 24.2,
            "lng": -110.3,
            "region": "sea-of-cortez",
            "source_url": "",
            "license": "",
            "key_confidence": "verified",
            "notes": "",
            "range_sources": ["inat"],
            "nearest_known_record_km": None,
            "nearest_known_record_source": "",
            "expected_traits": [],
        }
        item.update(overrides)
        return item

    def _body(self, **overrides):
        body = {
            "certainty": "confident",
            "photo_quality": "good",
            "candidates": [{
                "scientific_name": "Zebrasoma xanthurum",
                "common_name": "Yellowtail tang",
                "trait": "yellow tail",
            }],
            "discovery": None,
            "meta": {"range_km": 100, "range_max": 0, "range_rule": finfindr_server.range_rule_text(), "evidence": []},
        }
        body.update(overrides)
        return body

    def test_verified_scores_pass_and_uncertain_stays_separate(self):
        range_body = self._body(discovery={
            "type": "possible_range_extension",
            "scientific_name": "Zebrasoma xanthurum",
            "common_name": "Yellowtail tang",
            "traits": ["yellow tail", "round body"],
            "nearest_records": [{"distance_km": 175, "url": "https://www.inaturalist.org/observations/1"}],
        })
        rows = [
            eval_region.answer_from_response(self._body(), self._item(), 1, 1000),
            eval_region.answer_from_response(
                {"photo_quality": "invalid", "message": "Can't identify from this photo.", "candidates": [], "discovery": None},
                self._item(photo_path="bad.jpg", expected_outcome="reject", true_taxon="", true_common="", range_sources=[]),
                1,
                400,
            ),
            eval_region.answer_from_response(
                range_body,
                self._item(
                    photo_path="range.jpg",
                    expected_outcome="range_extension",
                    nearest_known_record_km=180,
                    nearest_known_record_source="obis",
                    expected_traits=["yellow tail", "round body"],
                    range_sources=["inat", "obis"],
                ),
                1,
                1500,
            ),
            eval_region.answer_from_response(
                self._body(),
                self._item(photo_path="decoy.jpg", notes="look-alike of a western Pacific tang"),
                1,
                900,
            ),
            eval_region.answer_from_response(
                self._body(candidates=[{
                    "scientific_name": "Acanthurus nigricans",
                    "common_name": "Whitecheek surgeonfish",
                    "trait": "pale cheek",
                }]),
                self._item(photo_path="unsure-photo.jpg", key_confidence="uncertain"),
                1,
                800,
            ),
        ]
        targets, path = eval_region.load_targets()
        report = eval_region.build_report(rows, "qa", targets, path, 1)
        self.assertEqual(report["targets_result"]["overall"], "pass")
        verified = report["verified"]
        self.assertEqual(verified["confident_precision"], 1)
        self.assertEqual(verified["false_accepts_per_100"], 0)
        self.assertEqual(verified["correct_reject_rate"], 1)
        self.assertEqual(verified["false_reject_rate"], 0)
        self.assertEqual(verified["decoy_false_flag_rate"], 0)
        self.assertEqual(verified["discovery_precision"], 1)
        self.assertEqual(verified["discovery_recall"], 1)
        self.assertEqual(verified["headline_accuracy"], 1)
        self.assertEqual(verified["nearest_record_error"]["mean_abs_km"], 5)
        self.assertEqual(verified["trait_overlap"]["mean_overlap"], 1)
        self.assertIn("inat", verified["by_range_source"])
        self.assertIn("obis", verified["by_range_source"])
        self.assertEqual(verified["by_range_source"]["obis"]["nearest_record_error"]["mean_abs_km"], 5)
        self.assertEqual(report["uncertain"]["confident_precision"], 0)
        self.assertEqual(report["uncertain"]["false_accepts_per_100"], 100)
        rendered = eval_region.markdown_report(report)
        self.assertIn("| confident_precision | >= 99% | 100.0% | pass |", rendered)
        self.assertIn("Range rule:", rendered)

    def test_wrong_discovery_flag_is_a_false_accept_and_fails_precision(self):
        flagged = self._body(discovery={
            "type": "possible_range_extension",
            "scientific_name": "Zebrasoma xanthurum",
            "common_name": "Yellowtail tang",
            "traits": ["yellow tail"],
            "nearest_records": [{"distance_km": 40, "url": "https://www.inaturalist.org/observations/9"}],
        })
        row = eval_region.answer_from_response(
            flagged,
            self._item(notes="decoy look-alike", nearest_known_record_km=20),
            1,
            1000,
        )
        self.assertTrue(row["false_accept"])
        self.assertIn("not a range extension", row["false_accept_reason"])
        self.assertEqual(row["headline_credit"], 0)
        self.assertFalse(row["flag_fully_correct"])
        targets, path = eval_region.load_targets()
        report = eval_region.build_report([row], "qa", targets, path, 1)
        self.assertEqual(report["targets_result"]["overall"], "fail")
        self.assertEqual(report["verified"]["discovery_precision"], 0)
        self.assertEqual(report["targets_result"]["checks"]["decoy_false_flag_rate"]["result"], "fail")
        self.assertEqual(len(report["verified"]["false_accepts"]), 1)

    def test_incomplete_range_flag_is_not_fully_correct(self):
        flagged = self._body(discovery={
            "type": "possible_range_extension",
            "scientific_name": "Zebrasoma xanthurum",
            "common_name": "Yellowtail tang",
            "traits": [],
            "nearest_records": [],
        })
        row = eval_region.answer_from_response(
            flagged,
            self._item(photo_path="range.jpg", expected_outcome="range_extension", expected_traits=["yellow tail"]),
            1,
            1000,
        )
        self.assertFalse(row["flag_fully_correct"])
        self.assertEqual(row["headline_credit"], 0)
        targets, path = eval_region.load_targets()
        report = eval_region.build_report([row], "qa", targets, path, 1)
        self.assertEqual(report["verified"]["discovery_recall"], 1)
        self.assertEqual(report["verified"]["discovery_precision"], 0)

    def test_discovery_flip_between_runs_is_reported(self):
        quiet = eval_region.answer_from_response(self._body(), self._item(photo_path="same.jpg", expected_outcome="range_extension"), 1, 10)
        flagged = eval_region.answer_from_response(
            self._body(discovery={
                "type": "possible_range_extension",
                "scientific_name": "Zebrasoma xanthurum",
                "common_name": "Yellowtail tang",
                "traits": ["yellow tail"],
                "nearest_records": [{"distance_km": 10, "url": "https://www.inaturalist.org/observations/2"}],
            }),
            self._item(photo_path="same.jpg", expected_outcome="range_extension", expected_traits=["yellow tail"]),
            2,
            12,
        )
        targets, path = eval_region.load_targets()
        report = eval_region.build_report([quiet, flagged], "qa", targets, path, 2)
        self.assertEqual(report["verified"]["discovery_flip_rate"], 1)
        self.assertEqual(len(report["verified"]["discovery_flips"]), 1)
        self.assertEqual(report["verified"]["discovery_precision"], 1)
        self.assertLess(report["verified"]["consistency"], 1)

    def test_synonyms_errors_and_server_range_rule(self):
        self.assertTrue(eval_region.names_equivalent("Thalassoma lucasanum", "Thalassoma lucasanum", []))
        self.assertTrue(eval_region.names_equivalent(
            "Thalassoma grammaticum", "Thalassoma lucasanum", ["Thalassoma grammaticum"]
        ))
        self.assertEqual(eval_region.observation_id_from_source(
            "https://www.inaturalist.org/observations/4242"
        ), "4242")
        item = self._item(synonyms=["Abudefduf declivifrons"], source_url="https://www.inaturalist.org/observations/99")
        row = eval_region.answer_from_response(
            self._body(candidates=[{
                "scientific_name": "Abudefduf declivifrons",
                "common_name": "Night sergeant",
                "trait": "dark bars",
            }], meta={"range_km": 100, "range_max": 0, "range_rule": "no records"}),
            item,
            1,
            10,
            status=500,
        )
        row["klass"] = "error"
        row["errored"] = True
        self.assertTrue(row["species_correct"])
        targets, path = eval_region.load_targets()
        good = eval_region.answer_from_response(self._body(), self._item(), 1, 10)
        good["server_range_km"] = 100
        good["server_range_max"] = 0
        report = eval_region.build_report([good, row], "qa", targets, path, 1)
        self.assertGreaterEqual(report["verified"]["errored"], 1)
        self.assertEqual(report["targets_result"]["checks"]["range_rule"]["result"], "pass")
        self.assertGreater(report["verified"]["false_reject_rate"], 0)


if __name__ == "__main__":
    unittest.main()
