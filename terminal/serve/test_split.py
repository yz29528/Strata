"""Split serving (serve/split.py): the config, the decision, the hand-over with two fake engines, and every fallback.
The engine-side proof (the continuation after a hand-over equals a single engine's) is tests/split_serve_exact.py."""
import os
import tempfile
import threading
import unittest

from serve import split as sp
from serve.server import EngineDied, EngineSilent, SessionRefused
from serve.split import SplitConfigError, SplitEngine, check_cfg, common_prefix, role_cfg, split_spec


class Config(unittest.TestCase):
    def test_off_without_the_key(self):
        self.assertIsNone(split_spec({}))
        self.assertIsNone(split_spec({"split_serve": False}))
        self.assertIsNone(split_spec({"split_serve": None}))

    def test_cards_and_defaults(self):
        s = split_spec({"split_serve": {"prefill_gpu": 0, "decode_gpu": "1"}})
        self.assertEqual((s["prefill_gpu"], s["decode_gpu"]), (0, 1))
        self.assertEqual(s["min_prompt_tokens"], sp.MIN_TOKENS)
        self.assertIs(s["shared_arena"], True)
        self.assertEqual((s["prefill_args"], s["decode_args"]), ([], []))

    def test_mistakes_are_said(self):
        bad = [{"split_serve": 1}, {"split_serve": {"prefill_gpu": 0}}, {"split_serve": {"prefill_gpu": 1, "decode_gpu": 1}},
               {"split_serve": {"prefill_gpu": 0, "decode_gpu": -1}}, {"split_serve": {"prefill_gpu": True, "decode_gpu": 1}},
               {"split_serve": {"prefill_gpu": 0, "decode_gpu": 1, "x": 1}},
               {"split_serve": {"prefill_gpu": 0, "decode_gpu": 1, "min_prompt_tokens": "9"}},
               {"split_serve": {"prefill_gpu": 0, "decode_gpu": 1, "prefill_args": "--x"}},
               {"split_serve": {"prefill_gpu": 0, "decode_gpu": 1, "shared_arena": 3}}]
        for cfg in bad:
            with self.assertRaises(SplitConfigError, msg=cfg):
                split_spec(cfg)

    def test_check_cfg_refuses_what_cannot_run(self):
        spec = split_spec({"split_serve": {"prefill_gpu": 0, "decode_gpu": 1}})
        check_cfg({"args": ["--serve", "--prompt-cache", "3"]}, spec)
        for cfg in ({"args": ["--layer-split", "24"]}, {"args": ["--batch", "2"]}, {"args": ["--prompt-cache", "0"]},
                    {"args": [], "replicas": 2}, {"args": [], "parallel": 2}, {"args": ["--peer-device", "1"]}):
            with self.assertRaises(SplitConfigError, msg=cfg):
                check_cfg(cfg, spec)
        spec2 = split_spec({"split_serve": {"prefill_gpu": 0, "decode_gpu": 1, "decode_args": ["--batch", "2"]}})
        with self.assertRaises(SplitConfigError):
            check_cfg({"args": []}, spec2)

    def test_role_cfg(self):
        cfg = {"gpu": [0, 1], "args": ["--x"], "log": "/l/strata.log", "hip_ordinal": 1, "gpu_roles": {"0": "main"},
               "expert_profile_save": "/p/prof.bin",
               "split_serve": {"prefill_gpu": 2, "decode_gpu": 3, "decode_args": ["--expert-cache", "auto"]}}
        spec = split_spec(cfg)
        p, d = role_cfg(cfg, spec, "prefill"), role_cfg(cfg, spec, "decode")
        self.assertEqual((p["gpu"], d["gpu"]), (2, 3))
        self.assertEqual((p["log"], d["log"]), ("/l/strata.prefill.log", "/l/strata.decode.log"))
        self.assertEqual(p["args"], ["--x"])
        self.assertEqual(d["args"], ["--x", "--expert-cache", "auto"])
        self.assertEqual(d["expert_profile_save"], "/p/prof.decode.bin")
        for c in (p, d):
            self.assertNotIn("split_serve", c)
            self.assertNotIn("hip_ordinal", c)
            self.assertNotIn("gpu_roles", c)
        self.assertEqual(cfg["args"], ["--x"])                       # the original is untouched

    def test_arena_choice(self):
        spec = split_spec({"split_serve": {"prefill_gpu": 0, "decode_gpu": 1}})
        off = split_spec({"split_serve": {"prefill_gpu": 0, "decode_gpu": 1, "shared_arena": False}})
        named = split_spec({"split_serve": {"prefill_gpu": 0, "decode_gpu": 1, "shared_arena": "/data/a.bin"}})
        self.assertIsNone(sp.arena_path({"args": ["--shared-expert-arena", "/x"]}, spec)[0])
        self.assertIsNone(sp.arena_path({"args": []}, off)[0])
        if os.name != "nt":
            self.assertEqual(sp.arena_path({"args": []}, named)[0], os.path.abspath("/data/a.bin"))
            path, note = sp.arena_path({"args": ["--pack", "/no/such/pack"]}, spec)      # nothing to size it from
            self.assertIsNone(path)
            self.assertIn("experts.bin", note)

    def test_common_prefix(self):
        self.assertEqual(common_prefix([1, 2, 3], [1, 2, 9, 4]), 2)
        self.assertEqual(common_prefix([], [1]), 0)
        self.assertEqual(common_prefix([1, 2], [1, 2]), 2)


class FakeEngine:
    """The part of StrataEngine the SplitEngine uses.  `session` is the token list its session holds (a file is a json-free
    list in a dict keyed by path, shared between the two fakes)."""
    files = {}

    def __init__(self, name, tokens_per_answer=3):
        self.name, self.up, self.max_context, self.info, self.last = name, True, 4096, {}, {}
        self.session, self.log, self.progress, self.prefill_tok_s_mean = [], [], None, None
        self.answer = tokens_per_answer
        self.fail_save = self.fail_restore = self.fail_prefill = None
        self.unloaded = False

    def alive(self):
        return self.up

    def restart(self, tries=3):
        self.up = True

    def exit_code(self):
        return None

    def death_note(self):
        return ""

    def unload(self):
        self.up = False

    def close(self):
        self.up = False

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
        if not self.up:
            raise EngineDied("down")
        if prefill_only:
            if self.fail_prefill:
                raise self.fail_prefill
            have = common_prefix(self.session, ids[:-1])
            self.log.append(("prefill", len(ids)))
            self.session = list(ids[:-1])
            self.last = {"generated": 0, "prompt_tokens": len(ids), "prompt_ms": 1000.0, "decode_ms": 0.0,
                         "finish": "length", "reused": have, "prompt_read": len(ids) - have}
            yield None
            return
        have = common_prefix(self.session, ids[:-1])
        out = [100 + i for i in range(min(max_new, self.answer))]
        self.log.append(("generate", len(ids), have))
        self.session = list(ids) + out[:-1]
        self.last = {"generated": len(out), "prompt_tokens": len(ids), "prompt_ms": 50.0, "decode_ms": 200.0,
                     "finish": "length", "reused": have, "prompt_read": len(ids) - have}
        for t in out:
            yield t

    def session_file(self, action, path):
        if action == "save":
            if self.fail_save:
                raise self.fail_save
            FakeEngine.files[path] = list(self.session)
            with open(path, "wb") as f:
                f.write(b"x" * 1000)
            return {"tokens": len(self.session), "bytes": 1000, "ms": 12.0}
        if self.fail_restore:
            raise self.fail_restore
        self.session = list(FakeEngine.files[path])
        return {"tokens": len(self.session), "bytes": 1000, "ms": 7.0}


class Handover(unittest.TestCase):
    def setUp(self):
        FakeEngine.files = {}
        self.dir = tempfile.mkdtemp(prefix="split-test-")
        self.p, self.d = FakeEngine("p"), FakeEngine("d")
        self.said = []
        self.e = SplitEngine(self.p, self.d, min_tokens=100, work_dir=self.dir, say=self.said.append)
        self.cancel = threading.Event()

    def run_one(self, ids, max_new=5):
        return [t for t in self.e.generate(ids, max_new, {}, self.cancel) if t is not None]

    def test_a_long_prompt_is_handed_over(self):
        ids = list(range(500))
        out = self.run_one(ids)
        self.assertEqual(out, [100, 101, 102])
        self.assertEqual(self.p.log, [("prefill", 500)])
        self.assertEqual(self.d.log, [("generate", 500, 499)])         # the decode engine read one token itself
        self.assertEqual(self.e.stats["handed_over"], 1)
        self.assertEqual(os.listdir(self.dir), [])                      # the session file is gone
        last = self.e.last
        self.assertEqual(last["reused"], 0)
        self.assertEqual(last["prompt_read"], 500)                     # 499 read by the prefill engine, 1 by the decode one... 500
        self.assertGreaterEqual(last["prompt_ms"], 12.0 + 7.0 + 50.0)                  # the file steps and the decode engine's start
        self.assertLess(last["prompt_ms"], 12.0 + 7.0 + 50.0 + 1000.0)
        self.assertEqual(last["split_bytes"], 1000)

    def test_a_short_prompt_stays_on_the_decode_engine(self):
        self.run_one(list(range(50)))
        self.assertEqual(self.p.log, [])
        self.assertEqual(self.e.stats["short"], 1)

    def test_the_next_turn_is_not_handed_over_when_the_decode_engine_holds_it(self):
        ids = list(range(500))
        out = self.run_one(ids)
        turn2 = ids + out + list(range(7000, 7040))                      # the answer and a short question
        self.run_one(turn2)
        self.assertEqual(len(self.p.log), 1)                            # only the first turn went through the prefill engine
        self.assertEqual(self.d.log[-1][0], "generate")
        self.assertGreater(self.d.log[-1][2], 490)                      # and the decode engine continued its own session

    def test_a_big_new_part_is_handed_over_again(self):
        ids = list(range(500))
        out = self.run_one(ids)
        self.run_one(ids + out + list(range(9000, 9400)))
        self.assertEqual(len(self.p.log), 2)

    def test_pictures_go_to_the_decode_engine(self):
        list(self.e.generate(list(range(500)), 3, {}, self.cancel, embeddings="/tmp/x"))
        self.assertEqual(self.p.log, [])

    def test_a_dead_prefill_engine_is_not_an_error(self):
        self.p.up = False
        self.e.heal = lambda: None
        out = self.run_one(list(range(500)))
        self.assertEqual(out, [100, 101, 102])
        self.assertEqual(self.d.log, [("generate", 500, 0)])            # the decode engine read all of it

    def test_a_prefill_engine_that_dies_midway_falls_back(self):
        self.p.fail_prefill = EngineDied("gone")
        self.e.heal = lambda: None
        out = self.run_one(list(range(500)))
        self.assertEqual(out, [100, 101, 102])
        self.assertEqual(self.d.log, [("generate", 500, 0)])
        self.assertTrue(any("failed" in s for s in self.said))

    def test_a_refused_file_falls_back(self):
        for which in ("fail_save", "fail_restore"):
            FakeEngine.files = {}
            self.p.session, self.d.session = [], []
            setattr(self.p if which == "fail_save" else self.d, which, SessionRefused("invalid", "other model", False))
            self.d.log.clear()
            ids = list(range(500)) if which == "fail_save" else list(range(1000, 1500))
            out = self.run_one(ids)
            self.assertEqual(out, [100, 101, 102])
            self.assertEqual(self.d.log, [("generate", 500, 0)], which)
            setattr(self.p if which == "fail_save" else self.d, which, None)
        self.assertEqual(self.e.stats["fallbacks"], 2)
        self.assertEqual(os.listdir(self.dir), [])

    def test_a_decode_engine_that_dies_in_the_restore_is_an_error(self):
        def boom(*a):
            self.d.up = False
            raise EngineDied("transfer failed")
        self.d.fail_restore = None
        orig = self.d.session_file
        self.d.session_file = lambda action, path: boom() if action == "restore" else orig(action, path)
        with self.assertRaises(EngineDied):
            self.run_one(list(range(500)))
        self.assertEqual(os.listdir(self.dir), [])

    def test_cancel_during_the_prefill_ends_quietly(self):
        self.cancel.set()
        orig = self.p.generate

        def gen(*a, **k):
            for t in orig(*a, **k):
                yield t
        self.p.generate = gen
        out = self.run_one(list(range(500)))
        self.assertEqual(out, [])
        self.assertEqual(self.d.log, [])
        self.assertEqual(self.e.held, [])

    def test_attributes_come_from_the_decode_engine(self):
        self.assertEqual(self.e.max_context, 4096)
        self.assertEqual(self.e.batch, 0)
        self.assertFalse(hasattr(self.e, "session_file"))
        self.assertTrue(self.e.alive())
        self.d.up = False
        self.assertFalse(self.e.alive())
        self.assertTrue(self.e.info["split_serve"])
        self.e.silence_s = 5
        self.assertEqual((self.p.silence_s, self.d.silence_s), (5, 5))

    def test_close_removes_the_work_dir(self):
        self.e.close()
        self.assertFalse(os.path.exists(self.dir))
        self.assertFalse(self.p.up or self.d.up)

    def test_reused_comes_from_the_side_serving_the_request(self):
        self.p.reused, self.d.reused = 400, 7
        self.e.__dict__["cur"] = self.p
        self.assertEqual(self.e.reused, 400)                        # the prompt is read on the prefill card
        self.e.__dict__["cur"] = self.d
        self.assertEqual(self.e.reused, 7)                          # on the decode side: that engine's count

    def test_a_dead_prefill_engine_triggers_heal(self):
        self.p.up = False
        healed = []
        self.e.heal = lambda: healed.append(True)
        out = self.run_one(list(range(500)))
        self.assertEqual(out, [100, 101, 102])
        self.assertEqual(len(healed), 1)
        self.assertEqual(self.e.stats["fallbacks"], 1)
        self.assertEqual(self.e.stats["short"], 0)
        self.run_one(list(range(50)))
        self.assertEqual(len(healed), 2)
        self.assertEqual(self.e.stats["short"], 1)

    def test_closing_generate_closes_decode_generator_and_propagates_silent(self):
        class SilentOnStop(FakeEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
                try:
                    yield 100
                    yield 101
                finally:
                    raise EngineSilent("STOP not acknowledged")

        e = SplitEngine(self.p, SilentOnStop("d"), min_tokens=100, work_dir=self.dir, say=self.said.append)
        outer = e.generate(list(range(50)), 5, {}, self.cancel)
        self.assertEqual(next(outer), 100)
        with self.assertRaises(EngineSilent):
            outer.close()
        self.assertEqual(e.held, [])

        events = []

        class TrackingDecode(FakeEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
                events.append(("start", len(ids)))
                try:
                    yield 100
                    yield 101
                finally:
                    events.append(("close", len(ids)))

        e2 = SplitEngine(self.p, TrackingDecode("d"), min_tokens=100, work_dir=self.dir, say=self.said.append)
        outer2 = e2.generate(list(range(50)), 5, {}, self.cancel)
        self.assertEqual(next(outer2), 100)
        saved_exc = None
        try:
            outer2.throw(RuntimeError("upstream error"))
        except RuntimeError as ex:
            saved_exc = ex                                          # traceback retains outer2's frame
        self.assertEqual(events, [("start", 50), ("close", 50)])
        del saved_exc

    def test_closing_during_prefill_closes_prefill_generator(self):
        closed = []

        class SilentPrefill(FakeEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
                try:
                    yield None
                    yield None
                finally:
                    closed.append(True)
                    raise EngineSilent("prefill STOP not acknowledged")

        e = SplitEngine(SilentPrefill("p"), self.d, min_tokens=10, work_dir=self.dir, say=self.said.append)
        healed = []
        e.heal = lambda: healed.append(True)
        outer = e.generate(list(range(50)), 5, {}, self.cancel)
        self.assertIsNone(next(outer))
        outer.close()
        self.assertEqual(closed, [True])
        self.assertEqual(healed, [True])
        self.assertIs(e.cur, self.d)

    def test_disconnect_during_save_waits_before_unlinking_file(self):
        entered, allow_finish, finished = threading.Event(), threading.Event(), threading.Event()
        orig_sf = self.p.session_file

        def slow_save(action, path):
            if action == "save":
                entered.set()
                allow_finish.wait(timeout=5.0)
                res = orig_sf(action, path)
                finished.set()
                return res
            return orig_sf(action, path)

        self.p.session_file = slow_save
        orig_hb = sp.HEARTBEAT_S
        sp.HEARTBEAT_S = 0.02
        try:
            outer = self.e.generate(list(range(500)), 5, {}, self.cancel)
            self.assertIsNone(next(outer))                          # prefill heartbeat
            self.assertIsNone(next(outer))                          # _wait(save) heartbeat
            self.assertTrue(entered.is_set())
            close_done = threading.Event()
            closer = threading.Thread(target=lambda: (outer.close(), close_done.set()))
            closer.start()
            self.assertFalse(close_done.wait(timeout=0.1))          # close() waits for SAVE thread
            allow_finish.set()
            closer.join(timeout=5.0)
            self.assertTrue(finished.is_set())
            self.assertTrue(close_done.is_set())
            self.assertEqual(os.listdir(self.dir), [])              # session file unlinked after SAVE completed
        finally:
            allow_finish.set()
            sp.HEARTBEAT_S = orig_hb

    def test_disconnect_during_restore_waits_before_unlinking_file(self):
        entered, allow_finish, finished = threading.Event(), threading.Event(), threading.Event()
        saw_file = []
        orig_sf = self.d.session_file

        def slow_restore(action, path):
            if action == "restore":
                entered.set()
                allow_finish.wait(timeout=5.0)
                saw_file.append(os.path.exists(path))
                res = orig_sf(action, path)
                finished.set()
                return res
            return orig_sf(action, path)

        self.d.session_file = slow_restore
        self.e.__dict__["held"] = [1, 2, 3]
        orig_hb = sp.HEARTBEAT_S
        sp.HEARTBEAT_S = 0.02
        try:
            outer = self.e.generate(list(range(500)), 5, {}, self.cancel)
            self.assertIsNone(next(outer))                          # prefill heartbeat
            self.assertIsNone(next(outer))                          # _wait(restore) heartbeat
            self.assertTrue(entered.is_set())
            close_done = threading.Event()
            closer = threading.Thread(target=lambda: (outer.close(), close_done.set()))
            closer.start()
            self.assertFalse(close_done.wait(timeout=0.1))          # close() waits for RESTORE thread
            allow_finish.set()
            closer.join(timeout=5.0)
            self.assertTrue(finished.is_set())
            self.assertTrue(close_done.is_set())
            self.assertEqual(saw_file, [True])                      # file still existed while RESTORE ran
            self.assertEqual(os.listdir(self.dir), [])              # session file unlinked after RESTORE completed
            self.assertEqual(self.e.held, [])
        finally:
            allow_finish.set()
            sp.HEARTBEAT_S = orig_hb


if __name__ == "__main__":
    unittest.main()
