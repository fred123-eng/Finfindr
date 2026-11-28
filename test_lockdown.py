"""FF-35: debug and eval form fields are honored only when the eval guard passes. No live calls.

These tests run the real /identify route with the same fakes as test_identify.py. The legacy
tests there run with the field guard open (a patch on ff35_fields_allowed); here the real guard is
used, so FF35_GUARD_OPEN is False. No FF-34 code is needed: nothing here reads FF-34 names.
"""
import hmac
import io
import json
import logging
import os
import time
import unittest
from unittest.mock import patch

import offline_guard

offline_guard.install()

import test_identify as ti  # noqa: E402  (module import only, so its test classes are not collected twice)
import finfindr_server  # noqa: E402

TOKEN = "ff35-test-token-not-a-secret"
BAD_TOKEN = "ff35-WRONG-token-value"
ENV = ("FINFINDR_EVAL_OVERRIDE", "FINFINDR_EVAL_TOKEN", "FINFINDR_LOOKALIKE_PASS", "FINFINDR_FIRST_GUESS")

# Every field that changes behavior or can add a paid call, with a value that would do it.
EVAL_FIELDS_ON = {
    "debug": "1", "verify": "1", "discovery": "1", "unsure_promote": "1", "not_in_region": "1",
    "lookalike": "1", "first_guess": "1", "model": "grok-3", "models": "grok-3,grok-4.7",
    "species_list": "none", "nocache": "1", "exclude_observation_id": "123456",
}


def strip_meta(body):
    return json.dumps({k: v for k, v in body.items() if k != "meta"}, sort_keys=True)


class LockdownTests(unittest.TestCase):
    FF35_GUARD_OPEN = False  # IdentifyTests.setUp reads this: do not patch the guard open

    fake_get = ti.IdentifyTests.fake_get
    fake_post = ti.IdentifyTests.fake_post
    post_photo = ti.IdentifyTests.post_photo
    _species = ti.UnsurePromoteTests._species
    _taxa = ti.UnsurePromoteTests._taxa
    _combo_wildlife_handler = ti.IdentifyTests._combo_wildlife_handler
    _taxon_photos = ti.IdentifyTests._taxon_photos
    la_reply = staticmethod(ti.IdentifyTests.la_reply)
    LA_FIRST_PASS = ti.IdentifyTests.LA_FIRST_PASS
    MORAY_COLD1_TEXT = ti.UnsurePromoteTests.MORAY_COLD1_TEXT
    _ff30_guess_text = ti.IdentifyTests._ff30_guess_text
    _ff30_compare_text = ti.IdentifyTests._ff30_compare_text

    def setUp(self):
        ti.UnsurePromoteTests.setUp(self)
        for name in ENV:
            os.environ.pop(name, None)

    def tearDown(self):
        for name in ENV:
            os.environ.pop(name, None)
        ti.UnsurePromoteTests.tearDown(self)

    # --- helpers ---
    def _open_guard(self):
        os.environ["FINFINDR_EVAL_OVERRIDE"] = "1"
        os.environ["FINFINDR_EVAL_TOKEN"] = TOKEN

    def _hdr(self, token=TOKEN):
        return {"X-FinFindr-Eval-Token": token} if token is not None else {}

    def _post(self, headers=None, json_body=False, sync=True, **fields):
        base = {"region": "sea-of-cortez", "lat": "24.2", "lng": "-110.3"}
        if sync:
            base["sync"] = "1"
        base.update(fields)
        if json_body:
            return self.client.post(
                "/identify", data=json.dumps({"image_base64": "x", **base}), content_type="application/json",
                headers=headers or {},
            )
        data = {"image": (io.BytesIO(ti.jpeg_bytes()), "reef.jpg")}
        data.update(base)
        return self.client.post("/identify", data=data, content_type="multipart/form-data", headers=headers or {})

    def _paid_calls(self):
        return {
            "lookalike": len(self.captured.get("lookalike_calls") or []),
            "first_guess": len(self.captured.get("first_guess_calls") or []),
            "first_guess_compare": len(self.captured.get("first_guess_compare_calls") or []),
        }

    @staticmethod
    def _call_shape(calls):
        # The model calls run in parallel, so compare them without their order.
        return sorted((str(c["model"]), bool(c["verify"])) for c in calls)

    def _reset_caches(self):
        finfindr_server._SPECIES_CACHE.clear()
        finfindr_server._INAT_JSON_CACHE.clear()
        finfindr_server._inat_cache.clear()
        finfindr_server._PHOTO_CACHE.clear()
        finfindr_server.clear_persisted_caches()
        finfindr_server.clear_model_cache()
        self.species_calls.clear()

    def _model_names(self):
        return sorted({c["model"] for c in self.captured.get("calls") or []})

    def _arm_paid_paths(self):
        self.captured["model_text"] = self.LA_FIRST_PASS
        self.captured["lookalike_text"] = self.la_reply("switch", "Microspathodon dorsalis")
        self.captured["first_guess_text"] = self._ff30_guess_text(
            "Thalassoma lucasanum", "Cortez Rainbow Wrasse", "a yellow tail and a steep wrasse head",
        )
        self.captured["first_guess_compare_text"] = self._ff30_compare_text("hold", "Thalassoma lucasanum", "x")

    # --- 1. debug fields ignored without the guard ---
    def test_debug_fields_ignored_without_guard(self):
        self._arm_paid_paths()
        plain = self._post()
        plain_calls = list(self.captured["calls"])
        self.assertEqual(plain.status_code, 200)
        self.captured.clear()
        self._arm_paid_paths()
        fielded = self._post(**EVAL_FIELDS_ON)
        self.assertEqual(fielded.status_code, 200)
        self.assertEqual(strip_meta(fielded.get_json()), strip_meta(plain.get_json()))
        # Same model calls, in the same shape, as a request with no debug fields at all.
        self.assertEqual(self._call_shape(self.captured["calls"]), self._call_shape(plain_calls))

    def test_each_field_alone_is_ignored_without_guard(self):
        self._arm_paid_paths()
        plain = strip_meta(self._post().get_json())
        plain_models = self._model_names()
        for name, value in EVAL_FIELDS_ON.items():
            if name == "debug":
                continue
            with self.subTest(field=name):
                self.captured.clear()
                self._arm_paid_paths()
                response = self._post(debug="1", **{name: value})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(strip_meta(response.get_json()), plain)
                self.assertEqual(self._model_names(), plain_models)
                self.assertEqual(self._paid_calls(), {"lookalike": 0, "first_guess": 0, "first_guess_compare": 0})

    def test_debug_flag_and_flag_env_defaults_are_unchanged_by_ignored_fields(self):
        body = self._post(debug="1", verify="0", discovery="0").get_json()
        self.assertNotIn("debug", body)
        verify_calls = [c for c in self.captured["calls"] if c["verify"]]
        # verify=0 was ignored, so the default verify step is still allowed to run.
        plain_verify = None
        self.captured.clear()
        self._post()
        plain_verify = [c for c in self.captured["calls"] if c["verify"]]
        self.assertEqual(len(verify_calls), len(plain_verify))

    # --- 3. no paid-call fields honored without the guard ---
    def test_no_paid_call_fields_honored_without_guard(self):
        self._arm_paid_paths()
        self._post(debug="1", lookalike="1", first_guess="1", not_in_region="1", models="grok-4.7")
        self.assertEqual(self._paid_calls(), {"lookalike": 0, "first_guess": 0, "first_guess_compare": 0})

    def test_no_paid_call_fields_honored_with_env_flags_off_even_when_token_env_is_set(self):
        # Server token is set, but the request sends no token header: still ignored.
        self._open_guard()
        self._arm_paid_paths()
        self._post(debug="1", lookalike="1", first_guess="1", models="grok-4.7")
        self.assertEqual(self._paid_calls(), {"lookalike": 0, "first_guess": 0, "first_guess_compare": 0})

    def test_model_and_models_fields_ignored_without_guard(self):
        self._post()
        plain_models = self._model_names()
        self.captured.clear()
        self._post(debug="1", model="grok-3")
        self.assertEqual(self._model_names(), plain_models)
        self.captured.clear()
        self._post(debug="1", models="grok-3")
        self.assertEqual(self._model_names(), plain_models)
        self.assertNotIn("grok-3", plain_models)

    def test_species_list_full_and_none_ignored_but_short_is_honored(self):
        self._reset_caches()
        self._post()
        plain_calls = len(self.species_calls)
        self.assertGreater(plain_calls, 0)
        for value in ("full", "none"):
            with self.subTest(value=value):
                self._reset_caches()
                self._post(debug="1", species_list=value)
                self.assertEqual(len(self.species_calls), plain_calls)
        # The public page sends short; it is never more expensive than the default, so it survives.
        with self.app_ctx(headers={}):
            kept = finfindr_server.ff35_guard_fields({"species_list": "short", "region": "x"})
            self.assertEqual(kept, {"species_list": "short", "region": "x"})
            kept = finfindr_server.ff35_guard_fields({"species_list": "full", "region": "x"})
            self.assertEqual(kept, {"region": "x"})

    def test_nocache_and_exclude_observation_id_ignored_without_guard(self):
        os.environ["FINFINDR_MODEL_CACHE"] = "1"
        self._post()
        first = len(self.captured["calls"])
        self.assertGreater(first, 0)
        self._post(debug="1", nocache="1")  # ignored, so the cache answers and no new model call is made
        self.assertEqual(len(self.captured["calls"]), first)
        os.environ["FINFINDR_MODEL_CACHE"] = "0"
        with self.app_ctx(headers={}):
            kept = finfindr_server.ff35_guard_fields({"exclude_observation_id": "5", "nocache": "1", "sync": "1"})
        self.assertEqual(kept, {"sync": "1"})

    def test_json_body_fields_are_guarded_too(self):
        with self.app_ctx(headers={}, json_body={"debug": "1", "lookalike": "1", "models": "grok-3", "region": "r"}):
            _saw, _img, fields = finfindr_server.read_identify_request()
        self.assertEqual(fields.get("region"), "r")
        for name in ("debug", "lookalike", "models"):
            self.assertNotIn(name, fields)

    def test_async_path_is_guarded_too(self):
        self._arm_paid_paths()
        response = self._post(sync=False, debug="1", lookalike="1", first_guess="1", models="grok-3")
        self.assertIn(response.status_code, (200, 202))
        self.assertEqual(response.status_code, 202)
        job_id = response.get_json()["job_id"]
        deadline = time.time() + 8
        status = None
        while time.time() < deadline:
            status = self.client.get("/identify/status/" + job_id).get_json()
            if status["status"] in ("done", "timeout"):
                break
            time.sleep(0.05)
        self.assertEqual(status["status"], "done")
        self.assertEqual(self._paid_calls(), {"lookalike": 0, "first_guess": 0, "first_guess_compare": 0})
        self.assertNotIn("grok-3", self._model_names())

    # --- 2. honored with the guard ---
    def test_fields_honored_with_guard(self):
        self._open_guard()
        self._arm_paid_paths()
        body = self._post(
            headers=self._hdr(), debug="1", verify="0", discovery="0", models="grok-4.7", lookalike="1",
        ).get_json()
        self.assertEqual(self._model_names(), ["grok-4.7"])
        self.assertEqual(len(self.captured["lookalike_calls"]), 1)
        self.assertEqual(body["meta"]["lookalike"]["outcome"], "switch")
        self.assertFalse([c for c in self.captured["calls"] if c["verify"]])

    def test_first_guess_and_model_honored_with_guard(self):
        self._open_guard()
        self._arm_paid_paths()
        self._post(headers=self._hdr(), debug="1", verify="0", discovery="0", models="grok-4.7",
                   first_guess="1", not_in_region="1")
        self.assertTrue(self.captured.get("first_guess_calls"))
        self.captured.clear()
        self._post(headers=self._hdr(), debug="1", model="grok-3", verify="0", discovery="0")
        self.assertIn("grok-3", self._model_names())

    def test_fields_dropped_when_debug_is_missing_even_with_the_guard(self):
        # With the guard open, debug-gated fields still need debug=1 (the original rule is unchanged).
        self._open_guard()
        self._arm_paid_paths()
        self._post(headers=self._hdr(), lookalike="1", first_guess="1", models="grok-3")
        self.assertEqual(self._paid_calls(), {"lookalike": 0, "first_guess": 0, "first_guess_compare": 0})
        self.assertNotIn("grok-3", self._model_names())

    # --- guard conditions ---
    def test_guard_conditions(self):
        cases = [
            ("env unset", {}, TOKEN, "override_disabled"),
            ("env 0", {"FINFINDR_EVAL_OVERRIDE": "0", "FINFINDR_EVAL_TOKEN": TOKEN}, TOKEN, "override_disabled"),
            ("env true", {"FINFINDR_EVAL_OVERRIDE": "true", "FINFINDR_EVAL_TOKEN": TOKEN}, TOKEN, "override_disabled"),
            ("env ' 1'", {"FINFINDR_EVAL_OVERRIDE": " 1", "FINFINDR_EVAL_TOKEN": TOKEN}, TOKEN, "override_disabled"),
            ("no server token", {"FINFINDR_EVAL_OVERRIDE": "1"}, TOKEN, "no_server_token"),
            ("blank server token", {"FINFINDR_EVAL_OVERRIDE": "1", "FINFINDR_EVAL_TOKEN": "   "}, "   ", "no_server_token"),
            ("empty header", {"FINFINDR_EVAL_OVERRIDE": "1", "FINFINDR_EVAL_TOKEN": TOKEN}, "", "no_token"),
            ("no header", {"FINFINDR_EVAL_OVERRIDE": "1", "FINFINDR_EVAL_TOKEN": TOKEN}, None, "no_token"),
            ("wrong header", {"FINFINDR_EVAL_OVERRIDE": "1", "FINFINDR_EVAL_TOKEN": TOKEN}, BAD_TOKEN, "bad_token"),
            ("prefix of token", {"FINFINDR_EVAL_OVERRIDE": "1", "FINFINDR_EVAL_TOKEN": TOKEN}, TOKEN[:-1], "bad_token"),
            ("token plus x", {"FINFINDR_EVAL_OVERRIDE": "1", "FINFINDR_EVAL_TOKEN": TOKEN}, TOKEN + "x", "bad_token"),
            ("ok", {"FINFINDR_EVAL_OVERRIDE": "1", "FINFINDR_EVAL_TOKEN": TOKEN}, TOKEN, ""),
        ]
        for label, env, header, reason in cases:
            with self.subTest(case=label):
                for name in ("FINFINDR_EVAL_OVERRIDE", "FINFINDR_EVAL_TOKEN"):
                    os.environ.pop(name, None)
                os.environ.update(env)
                headers = {} if header is None else {"X-FinFindr-Eval-Token": header}
                with self.app_ctx(headers=headers):
                    passes, why = finfindr_server.ff35_guard(finfindr_server.request.headers)
                self.assertEqual((passes, why), (reason == "", reason))

    def test_token_compare_uses_compare_digest(self):
        self._open_guard()
        with patch.object(hmac, "compare_digest", wraps=hmac.compare_digest) as spy:
            with self.app_ctx(headers=self._hdr()):
                finfindr_server.ff35_guard(finfindr_server.request.headers)
        self.assertEqual(spy.call_count, 1)

    def test_allowlist_is_explicit_and_unknown_fields_are_dropped_even_with_guard(self):
        self._open_guard()
        with self.app_ctx(headers=self._hdr()):
            kept = finfindr_server.ff35_guard_fields(
                {"region": "r", "debug": "1", "lookalike": "1", "some_new_paid_switch": "1", "xai_api_key": "x"}
            )
        self.assertEqual(kept, {"region": "r", "debug": "1", "lookalike": "1"})
        self.assertEqual(
            set(finfindr_server.FF35_EVAL_FIELDS),
            {"debug", "model", "models", "verify", "discovery", "unsure_promote", "not_in_region",
             "lookalike", "first_guess", "species_list", "nocache", "exclude_observation_id"},
        )
        self.assertEqual(set(finfindr_server.FF35_PUBLIC_FIELDS), {"region", "lat", "lng", "sync"})

    # --- 4. refused attempts logged, the token never logged ---
    def test_refused_bad_token_attempt_is_logged_by_reason_and_never_by_value(self):
        self._open_guard()
        with self.assertLogs(finfindr_server.app.logger, level="WARNING") as logs:
            self._post(headers=self._hdr(BAD_TOKEN), debug="1", lookalike="1", models="grok-3", nocache="1")
        text = "\n".join(logs.output)
        self.assertIn("reason=bad_token", text)
        # On top of FF-34 the request is refused outright with a 403 and the refusal line logs the reason;
        # on its own FF-35 serves it without the fields and logs which field names it dropped.
        if "field_guard ignored" in text:
            self.assertIn("fields=debug,lookalike,models,nocache", text)
        self.assertNotIn("grok-3", text)  # values are not logged
        self.assertNotIn(BAD_TOKEN, text)
        self.assertNotIn(TOKEN, text)

    def test_refusal_without_a_header_names_the_reason(self):
        with self.assertLogs(finfindr_server.app.logger, level="WARNING") as logs:
            self._post(debug="1", first_guess="1")
        text = "\n".join(logs.output)
        self.assertIn("fields=debug,first_guess", text)
        self.assertIn("reason=override_disabled", text)

    def test_the_token_is_never_logged_or_returned(self):
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setLevel(logging.DEBUG)
        root = logging.getLogger()
        old = root.level
        root.addHandler(handler)
        root.setLevel(logging.DEBUG)
        finfindr_server.app.logger.addHandler(handler)
        finfindr_server.app.logger.setLevel(logging.DEBUG)
        try:
            self._open_guard()
            self._arm_paid_paths()
            responses = [
                self._post(headers=self._hdr(), debug="1", verify="0", models="grok-4.7", lookalike="1"),
                self._post(headers=self._hdr(BAD_TOKEN), debug="1", lookalike="1"),
                self._post(debug="1", first_guess="1"),
                self._post(headers=self._hdr(), sync=False, debug="1", models="grok-4.7"),
            ]
        finally:
            root.removeHandler(handler)
            root.setLevel(old)
            finfindr_server.app.logger.removeHandler(handler)
        logged = stream.getvalue()
        self.assertTrue(logged)
        for secret in (TOKEN, BAD_TOKEN):
            self.assertNotIn(secret, logged)
            for response in responses:
                self.assertNotIn(secret, response.get_data(as_text=True))

    # --- 5. what debug=1 alone does ---
    def test_debug_alone_adds_no_calls_and_no_extra_output(self):
        self._arm_paid_paths()
        plain = self._post()
        plain_calls = self._call_shape(self.captured["calls"])
        self.captured.clear()
        self._arm_paid_paths()
        debug = self._post(debug="1")
        self.assertEqual(self._call_shape(self.captured["calls"]), plain_calls)
        self.assertEqual(strip_meta(debug.get_json()), strip_meta(plain.get_json()))
        self.assertEqual(sorted(debug.get_json()["meta"]), sorted(plain.get_json()["meta"]))

    # --- 6. answers unchanged for normal requests ---
    def test_normal_requests_are_unchanged_by_the_guard(self):
        """Public-page requests (region, lat, lng, species_list=short) give the same answer with the guard patched open."""
        self.captured["model_text"] = self.MORAY_COLD1_TEXT
        guarded = self._post(species_list="short").get_json()
        with patch("finfindr_server.ff35_fields_allowed", return_value=True):
            self.captured.clear()
            self.captured["model_text"] = self.MORAY_COLD1_TEXT
            open_guard = self._post(species_list="short").get_json()
        self.assertEqual(strip_meta(guarded), strip_meta(open_guard))
        self.assertEqual(sorted(guarded["meta"]), sorted(open_guard["meta"]))

    # --- helper used above ---
    def app_ctx(self, headers=None, json_body=None):
        kwargs = {"method": "POST", "headers": headers or {}}
        if json_body is not None:
            kwargs["json"] = json_body
        else:
            kwargs["data"] = {"region": "x"}
        return finfindr_server.app.test_request_context("/identify", **kwargs)


class OfflineGuardTests(unittest.TestCase):
    """The standing rule: the test run opens no sockets and the prefetch never starts."""

    def test_guard_is_installed_before_the_app_imports(self):
        self.assertTrue(offline_guard.installed())
        self.assertEqual(os.environ.get("FINFINDR_PREFETCH"), "0")

    def test_any_socket_connect_is_refused_and_recorded(self):
        import socket

        before = len(offline_guard.ATTEMPTS)
        try:
            with self.assertRaises(offline_guard.OfflineViolation):
                socket.create_connection(("api.inaturalist.org", 443), timeout=1)
            with self.assertRaises(offline_guard.OfflineViolation):
                socket.socket().connect(("127.0.0.1", 9))
            with self.assertRaises(offline_guard.OfflineViolation):
                socket.getaddrinfo("api.inaturalist.org", 443)
            with self.assertRaises(OSError):
                import requests

                requests.get("https://api.inaturalist.org/v1/taxa/1", timeout=1)
            self.assertGreaterEqual(len(offline_guard.ATTEMPTS) - before, 4)
        finally:
            del offline_guard.ATTEMPTS[before:]  # these attempts were deliberate

    def test_no_prefetch_thread_is_running(self):
        import threading

        names = [t.name for t in threading.enumerate()]
        self.assertFalse([n for n in names if "prefetch" in n.lower()], names)

    def test_zz_no_socket_was_opened_during_the_suite(self):
        # Runs last in this module (zz). Importing it with test_identify makes this a whole-suite check
        # for everything that ran before it in the same process; the atexit hook covers the rest.
        offline_guard.assert_clean()


if __name__ == "__main__":
    unittest.main()
