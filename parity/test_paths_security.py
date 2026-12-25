"""Regression tests for HTTPS redirect validation in parity.paths."""
import os
import sys
import unittest
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths


class PathsRedirectSecurityTests(unittest.TestCase):
    def test_redirect_handler_rejects_cleartext_and_credentialed_hops_pre_connect(self):
        handler = paths._ValidatedHttpsRedirectHandler()
        req = urllib.request.Request("https://huggingface.co/model/resolve/main/a.bin")

        with self.assertRaises(SystemExit):
            handler.redirect_request(req, None, 302, "Found", {}, "http://cdn.example.invalid/a.bin")

        with self.assertRaises(SystemExit):
            handler.redirect_request(req, None, 302, "Found", {}, "https://user:pass@cdn.example.invalid/a.bin")

        with self.assertRaises(SystemExit):
            handler.redirect_request(req, None, 302, "Found", {}, "file:///etc/passwd")

        redirected = handler.redirect_request(
            req,
            None,
            302,
            "Found",
            {},
            "https://cdn-lfs.huggingface.co/repos/a.bin",
        )
        self.assertEqual(redirected.full_url, "https://cdn-lfs.huggingface.co/repos/a.bin")


if __name__ == "__main__":
    unittest.main()
