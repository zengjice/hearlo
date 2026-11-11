import base64
import io
import json
import time
import unittest
import wave

import numpy as np

import omni_flash as o


def chunk(delta=None, finish=None, model=o.MODEL):
    return {"model": model, "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}


def stream(items, done=True):
    text = ": heartbeat\n\n" + "".join("data: " + json.dumps(item) + "\r\n\r\n" for item in items)
    return io.BytesIO((text + ("data: [DONE]\n\n" if done else "")).encode())


class OmniTransportTests(unittest.TestCase):
    def test_audio_payload_preserves_samples(self):
        pcm = np.array([-32768, -1, 0, 1, 32767], dtype="<i2")
        body = o.request_body(pcm)
        data = body["messages"][0]["content"][1]["input_audio"]["data"].split(",")[1]
        with wave.open(io.BytesIO(base64.b64decode(data))) as wav:
            self.assertEqual((wav.getframerate(), wav.getnchannels(), wav.getsampwidth()), (16000, 1, 2))
            self.assertEqual(wav.readframes(5), pcm.tobytes())
        self.assertIn(o.e.PROMPT, body["messages"][0]["content"][0]["text"])

    def test_reasoning_not_used_as_plan_and_usage_preserved(self):
        row = {}
        items = [chunk({"reasoning_content": "not an edit plan"}), chunk({"content": '{"events":'}),
                 chunk({"content": ' []}'}), chunk(finish="stop"),
                 {"choices": [], "usage": {"completion_tokens": 12}}]
        o.consume(stream(items), row, time.monotonic())
        self.assertEqual(row["status"], "completed")
        self.assertEqual(json.loads(row["text"]), {"events": []})
        self.assertEqual(row["usage"]["completion_tokens"], 12)

    def test_truncated_stream_rejected(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            o.consume(stream([chunk({"content": '{"events": []}'}, "stop")], done=False), {}, time.monotonic())

    def test_length_or_missing_finish_rejected(self):
        for finish in ("length", None):
            with self.subTest(finish=finish), self.assertRaisesRegex(ValueError, "finish normally"):
                o.consume(stream([chunk({"content": '{"events": []}'}, finish)]), {}, time.monotonic())

    def test_wrong_model_or_service_error_rejected(self):
        for item in (chunk(model="another-model"), {"error": {"message": "failure"}}):
            with self.subTest(item=item), self.assertRaises(ValueError):
                o.consume(stream([item]), {}, time.monotonic())

    def test_complete_invalid_plan_not_repaired(self):
        row = {}
        o.consume(stream([chunk({"content": '```json\n{"events": []}\n```'}, "stop")]), row, time.monotonic())
        self.assertEqual(row["status"], "completed")
        with self.assertRaises(ValueError):
            o.e.parse_plan(row["text"], 32000)

    def test_redirect_does_not_forward_credential(self):
        with self.assertRaisesRegex(ValueError, "redirect"):
            o.NoRedirect().redirect_request(None, None, 302, "redirect", {}, "https://example.com")


if __name__ == "__main__":
    unittest.main()
