import base64
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import wave

from websockets.sync.server import serve

import asr_suite as a


def sentence(start=100, end=300, text="um", final=True, fixed=False):
    return {"sentence_id": 1, "sentence_end": final, "text": text,
            "words": [{"text": text, "begin_time": start, "end_time": end, "fixed": fixed}]}


def observed(value, at=.4, eof=False, frames=6400):
    return {"event": {"payload": {"output": {"sentence": value}}}, "received_s": at,
            "after_finish": eof, "sent_frames": frames}


class ASRTests(unittest.TestCase):
    def test_normal_words_and_invalid_timestamps_never_become_actions(self):
        for text in ("umbrella", "quota", "额度", "uh huh", "嗯", "啊"):
            valid, _ = a.candidates(sentence(text=text), 16000)
            self.assertEqual(valid, [])
        for start, end in ((True, 300), (-1, 100), (300, 300), (100, 1001), (100.5, 300)):
            valid, invalid = a.candidates(sentence(start, end), 16000)
            self.assertEqual(valid, [])
            self.assertEqual(len(invalid), 1)
        self.assertEqual(a.candidates(sentence(text=" Um,"), 16000)[0][0]["token"], "um")

    def test_unstable_eof_and_uncaptured_words_excluded_from_causal_plan(self):
        for item in (observed(sentence(final=False)), observed(sentence(), eof=True),
                     observed(sentence(), frames=3200)):
            plan = a.plans({"events": [item]}, 16000, False)
            self.assertEqual(plan["causal_commands"], [])
        item = observed(sentence(final=False, fixed=True))
        plan = a.plans({"events": [item, item]}, 16000, False)
        self.assertEqual(len(plan["causal_commands"]), 1)
        self.assertEqual(plan["causal_commands"][0]["available_at"], .4)
        self.assertEqual(a.plans({"events": [item]}, 16000, True)["causal_commands"], [])

    def test_sentence_updates_replace_instead_of_duplicate(self):
        result = {"events": [observed(sentence()), observed(sentence(text="hello"), eof=True)]}
        plan = a.plans(result, 16000, False)
        self.assertEqual(plan["text"], "hello")
        self.assertEqual(plan["intervals"], [])
        self.assertEqual(len(plan["causal_commands"]), 1)  # Earlier action cannot be erased retroactively.

    def test_http_sends_exact_pcm_without_reference_or_hotwords(self):
        pcm = bytes([1, 2]) * 1600
        body = {"output": {"sentence": sentence(), "text": "um"}, "usage": {"duration": 1}}
        with patch.object(a.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(body).encode())) as call:
            result = {"events": []}
            a.flash(pcm, a.PROFILES["flash"], "fake-key", result)
        sent = json.loads(call.call_args.args[0].data)
        self.assertEqual(sent["parameters"], {"format": "wav", "sample_rate": "16000"})
        self.assertEqual(len(sent["input"]["messages"]), 1)
        encoded = sent["input"]["messages"][0]["content"][0]["input_audio"]["data"].split(",")[1]
        with wave.open(io.BytesIO(base64.b64decode(encoded))) as wav:
            self.assertEqual((wav.getnchannels(), wav.getframerate(), wav.getsampwidth()), (1, 16000, 2))
            self.assertEqual(wav.readframes(wav.getnframes()), pcm)
        self.assertEqual(result["status"], "completed")

    def test_real_websocket_pacing_ack_and_eof(self):
        pcm = bytes([1, 2]) * 1600
        errors = []

        def handler(ws):
            try:
                request = json.loads(ws.recv())
                task = request["header"]["task_id"]
                def send(kind, payload):
                    ws.send(json.dumps({"header": {"task_id": task, "event": kind}, "payload": payload}))
                started = time.monotonic()
                send("task-started", {})
                audio = b""
                while True:
                    value = ws.recv()
                    if isinstance(value, str):
                        self.assertEqual(json.loads(value)["header"]["action"], "finish-task")
                        break
                    if not audio:
                        self.assertGreaterEqual(time.monotonic() - started, .018)
                    audio += value
                    if len(audio) == 1280:
                        send("result-generated", {"output": {"sentence": sentence(0, 20)}})
                self.assertEqual(audio, pcm)
                send("result-generated", {"output": {"sentence": sentence(20, 40)}})
                send("task-finished", {"usage": {"duration": 1}})
            except Exception as error:
                errors.append(error)

        with serve(handler, "127.0.0.1", 0) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            result = {"events": []}
            try:
                a.streamed(pcm, a.PROFILES["message"], "fake-key", result,
                           url=f"ws://127.0.0.1:{server.socket.getsockname()[1]}")
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(result["send_schedule"]), 5)
        self.assertTrue(all(row["sent_s"] >= row["due_s"] for row in result["send_schedule"]))
        plan = a.plans(result, 1600, False)
        self.assertEqual(len(plan["causal_commands"]), 1)
        self.assertEqual(plan["causal_commands"][0]["start"], 0)
        self.assertEqual(plan["intervals"][0]["start"], 320)

    def test_missing_results_remain_unscored(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "suite"
            a.prepare(folder)
            summary = a.evaluate(folder)
            for profile in summary.values():
                self.assertEqual(profile["statuses"]["missing"], 39)
                self.assertEqual(profile["scored_english_targets"], 0)
                self.assertEqual(profile["expected_english_targets"], 17)


if __name__ == "__main__":
    unittest.main()
