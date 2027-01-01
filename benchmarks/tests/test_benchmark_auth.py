"""Authenticated local endpoints work without publishing their credentials."""
import importlib.util
import io
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch


def module(name):
    path = Path(__file__).resolve().parents[1] / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class AuthenticationTests(unittest.TestCase):
    def test_model_discovery_sends_explicit_credential(self):
        for name in ("run_openai_suite", "run_decode_depth", "run_code_document_depth"):
            runner = module(name)
            response = io.BytesIO(b'{"data":[{"id":"local"}]}')
            with self.subTest(runner=name), patch.dict(os.environ, {"INFERENCE_BENCH_API_KEY": "local-test-secret"}), patch.object(runner.urllib.request, "urlopen", return_value=response) as opened:
                if name == "run_openai_suite":
                    result = runner.model_for("http://example.invalid", None, 1)
                elif name == "run_decode_depth":
                    result = runner.model_info("http://example.invalid", None, 1)
                else:
                    runner.MODEL = "local"
                    result = runner.identity()
                request = opened.call_args.args[0]
                self.assertEqual(request.get_header("Authorization"), "Bearer local-test-secret")
                self.assertNotIn("local-test-secret", json.dumps(result))

    def test_no_other_environment_key_is_sent(self):
        for name in ("run_openai_suite", "run_decode_depth", "run_code_document_depth"):
            with self.subTest(runner=name), patch.dict(os.environ, {"OPENAI_API_KEY": "unrelated"}, clear=True):
                self.assertNotIn("Authorization", module(name).request_headers())

    def test_public_code_tokenization_and_stream_use_the_explicit_key(self):
        runner = module("run_code_document_depth")
        stream = b'\n'.join([
            b'data: {"choices":[{"delta":{"content":"a"}}]}',
            b'data: {"choices":[{"delta":{"content":"b"},"finish_reason":"length"}],"usage":{"prompt_tokens":7,"completion_tokens":1024}}',
            b'data: [DONE]', b'',
        ])
        with patch.dict(os.environ, {"INFERENCE_BENCH_API_KEY": "local-test-secret"}), patch.object(runner.urllib.request, "urlopen", side_effect=[io.BytesIO(b'{"count":7}'), io.BytesIO(stream)]) as opened:
            self.assertEqual(runner.post("/tokenize", {"messages":[]})["count"], 7)
            result = runner.stream({"messages":[]}, 7)
        self.assertEqual(result["status"], "ok")
        for call in opened.call_args_list:
            self.assertEqual(call.args[0].get_header("Authorization"), "Bearer local-test-secret")
        self.assertNotIn("local-test-secret", json.dumps(result))


if __name__ == "__main__":
    unittest.main()
