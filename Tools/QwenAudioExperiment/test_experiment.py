import base64
import copy
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
from websockets.sync.server import serve

import experiment as e


def response_events(text='{"events": []}'):
    session = {"model": e.MODEL, "modalities": ["text"], "turn_detection": None}
    part = {"response_id": "r1", "output_index": 0, "content_index": 0}
    return [
        {"type": "session.created", "session": session},
        {"type": "session.updated", "session": session},
        {"type": "input_audio_buffer.committed", "item_id": "i1"},
        {"type": "response.created", "response": {"id": "r1"}},
        {"type": "response.text.delta", **part, "delta": text},
        {"type": "response.text.done", **part, "text": text},
        {"type": "response.done", "response": {
            "id": "r1", "status": "completed", "modalities": ["text"],
            "output": [{"type": "message", "content": [{"type": "text", "text": text}]}]}}
    ]


class FakeSocket:
    def __init__(self, events):
        self.events = iter(events)
        self.sent = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def send(self, message):
        self.sent.append(json.loads(message))

    def recv(self, timeout):
        try:
            event = next(self.events)
        except StopIteration:
            raise TimeoutError("fixture stream ended")
        return json.dumps(event)


def plan(events):
    return e.parse_plan(json.dumps({"events": events}), e.RATE * 2)


def event(a=0.2, b=0.6, token="um", decision="weaken"):
    return {"start_s": a, "end_s": b, "token": token, "decision": decision}


class ExperimentTests(unittest.TestCase):
    def test_strict_invalid_plans(self):
        invalid = [event(-.1), event(b=2.1), event(a=True), event(a=float("nan")),
                   event(b=float("inf")), event(.2, .2), event(.2, .200001),
                   event(token="嗯"), event(token="umbrella"), event(decision="maybe"),
                   {**event(), "confidence": .99}]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                plan([value])
        for value in ('```json\n{"events":[]}\n```', '{"events":null}', '[]', '{"events":{},"text":"x"}'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                e.parse_plan(value, e.RATE)

    def test_keep_and_uncertain_veto_whole_overlapping_action(self):
        for decision in ("keep", "uncertain"):
            result = plan([event(), event(.5, .8, "ordinary", decision)])
            self.assertEqual(result["intervals"], [])
            self.assertEqual(result["blocked_ids"], ["0"])
        self.assertEqual(plan([event(token="嗯", decision="keep")])["intervals"], [])

    def test_merge_does_not_pad_or_cross_protected_gap(self):
        result = plan([event(), event(.5, .8), event(.8, 1, "word", "keep"), event(1, 1.2)])
        self.assertEqual([(s["start"], s["end"]) for s in result["intervals"]],
                         [(3200, 12800), (16000, 19200)])

    def test_native_gain_and_public_overlap_accounting(self):
        core = e.renderer.load_core(e.renderer.CORE)
        intervals = plan([event()])["intervals"]
        commands = e.renderer.commands(intervals, 10 ** (e.DB / 20))
        source = np.full(e.RATE * 2, 16000, dtype="<i2")
        gain = e.renderer.render_gain(len(source), commands, core)
        output, stats = e.renderer.native_pcm(source.astype(np.float32) / 32768, commands, core)
        values = e.renderer.quantize(output)
        self.assertEqual(stats["not_arrived"], 0)
        self.assertTrue(np.array_equal(values[gain == 1], source[gain == 1]))
        self.assertLess(float(gain[6400]), .2)
        reference = {"reference_not_gold": {"words": [
            {"id": "target", "text": "um", "start": .2, "end": .6,
             "truncated": False, "kind": "filler_word_candidate", "partial_word_at_clip_edge": False},
            {"id": "overlap", "text": "yes", "start": .4, "end": .5,
             "truncated": False, "kind": "other_word", "partial_word_at_clip_edge": False}]}}
        score = e.english_score(gain, reference)
        self.assertEqual(score["half_covered"], 1)
        self.assertEqual(score["provisional_clean"], 0)
        self.assertEqual(score["normal_attenuated_frames"], 1600)

    def test_wrong_model_rejected_before_audio_upload(self):
        events = copy.deepcopy(response_events())
        events[0]["session"]["model"] = "different-model"
        socket = FakeSocket(events)
        result = {}
        with patch.object(e, "connect", return_value=socket):
            e.infer("unused", "fake-secret", bytes(6400), result)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(socket.sent, [])

    def test_incomplete_error_and_inconsistent_responses_fail(self):
        cancelled = response_events()
        cancelled[-1]["response"]["status"] = "cancelled"
        inconsistent = response_events()
        inconsistent[-2]["text"] = "different"
        audio = response_events()[:4] + [{"type": "response.audio.delta", "delta": "payload"}]
        variants = [cancelled, inconsistent, audio, response_events()[:-1],
                    [{"type": "error", "error": {"message": "fixture error"}}]]
        for events in variants:
            with self.subTest(events=events):
                result = {}
                with patch.object(e, "connect", return_value=FakeSocket(events)):
                    e.infer("unused", "fake-secret", bytes(6400), result)
                self.assertEqual(result["status"], "failed")
                self.assertNotIn("payload", json.dumps(result))

    def test_null_omission_is_accepted_but_vad_and_early_response_are_not(self):
        events = copy.deepcopy(response_events())
        del events[1]["session"]["turn_detection"]
        result = {}
        with patch.object(e, "connect", return_value=FakeSocket(events)):
            e.infer("unused", "fake-secret", bytes(6400), result)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["turn_detection_echo"], "omitted")
        for event in ({"type": "input_audio_buffer.speech_started"},
                      {"type": "response.created", "response": {"id": "early"}}):
            events = response_events()
            events.insert(2, event)
            socket = FakeSocket(events)
            result = {}
            with patch.object(e, "connect", return_value=socket):
                e.infer("unused", "fake-secret", bytes(6400), result)
            self.assertEqual(result["status"], "failed")
            self.assertNotIn("response.create", [m["type"] for m in socket.sent])

    def test_real_websocket_framing_and_manual_sequence(self):
        pcm = np.arange(1700, dtype="<i2").tobytes()
        errors = []

        def handler(ws):
            try:
                messages = response_events()
                self.assertEqual(ws.request.headers["Authorization"], "Bearer fake-secret")
                ws.send(json.dumps(messages[0]))
                config = json.loads(ws.recv())
                self.assertEqual(config, {"type": "session.update", "session": e.settings(1700)})
                ws.send(json.dumps(messages[1]))
                received = b""
                while True:
                    message = json.loads(ws.recv())
                    if message["type"] == "input_audio_buffer.commit":
                        break
                    self.assertEqual(message["type"], "input_audio_buffer.append")
                    received += base64.b64decode(message["audio"], validate=True)
                self.assertEqual(received, pcm)
                ws.send(json.dumps(messages[2]))
                self.assertEqual(json.loads(ws.recv()),
                                 {"type": "response.create", "response": {"modalities": ["text"]}})
                for message in messages[3:]:
                    ws.send(json.dumps(message))
            except Exception as error:
                errors.append(error)

        with serve(handler, "127.0.0.1", 0) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                port = server.socket.getsockname()[1]
                result = {}
                e.infer(f"ws://127.0.0.1:{port}", "fake-secret", pcm, result)
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(result["status"], "completed", result)
        self.assertEqual(result["text"], '{"events": []}')
        self.assertNotIn("fake-secret", json.dumps(result))
        self.assertGreaterEqual(result["response_s"], result["first_text_s"])

    def test_missing_key_stops_before_network_or_artifacts(self):
        with patch.dict(e.os.environ, {"ALIYUN_API_KEY": ""}), patch.object(e, "connect") as connection:
            with self.assertRaisesRegex(ValueError, "ALIYUN_API_KEY"):
                e.run(Path("unused"), "beijing", "")
        connection.assert_not_called()

    def test_endpoint_restricts_region_and_workspace(self):
        self.assertIn("dashscope.aliyuncs.com", e.endpoint("beijing", ""))
        self.assertIn("abc.cn-beijing.maas.aliyuncs.com", e.endpoint("beijing", "abc"))
        for region, workspace in ((None, ""), ("beijing", "bad.example/x")):
            with self.assertRaises(ValueError):
                e.endpoint(region, workspace)

    def test_full_cohort_prepare_and_missing_results_are_not_success(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "experiment"
            prepared = e.prepare(output)
            self.assertEqual(prepared["jobs"], 39)
            protocol = e.verify(output)
            self.assertNotIn("reference_not_gold", json.dumps(protocol))
            summary = e.evaluate(output)
            self.assertEqual(summary["statuses"]["missing"], 39)
            self.assertFalse(summary["all_plans_valid"])
            self.assertIsNone(summary["quality_gate_passed"])
            self.assertIsNone(summary["silence_empty_events"])
            self.assertEqual(summary["english_provisional_including_failed_keep"]["complete_long_targets"], 17)
            self.assertEqual(list((output / "audio").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
