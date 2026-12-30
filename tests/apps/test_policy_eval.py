"""Verification tests for ``apps/policy_eval`` catalog integrity, deploy hygiene, and HTTP server."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import unittest
import urllib.request

from apps.policy_eval import APP_DIR, CATALOG_PATH, REPO_ROOT, SITE_DIR


def _video_archives_present() -> bool:
    return (
        (APP_DIR / "media").is_dir()
        and (REPO_ROOT / "data" / "roboapi" / "runtime").is_dir()
        and (REPO_ROOT / "data" / "recordings" / "ora-recordings").is_dir()
    )


class PolicyEvalTests(unittest.TestCase):
    def test_catalog_structure_and_all_35_tracked_posters_resolve_on_disk(self) -> None:
        self.assertTrue(CATALOG_PATH.is_file())
        catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        policies = catalog["policies"]
        runs = catalog["runs"]
        self.assertEqual(len(runs), 35)

        for policy in policies:
            art_path = SITE_DIR / policy["art"]
            self.assertTrue(art_path.is_file(), f"Missing policy art: {art_path}")

        total_views = 0
        missing_posters: list[str] = []
        for run in runs:
            poster_path = SITE_DIR / run["poster"]
            if not poster_path.is_file():
                missing_posters.append(str(poster_path))
            views = run.get("views") or {}
            total_views += len(views)

        self.assertEqual(total_views, 77)
        self.assertEqual(missing_posters, [])

    def test_catalog_all_77_video_views_resolve_on_disk(self) -> None:
        if not _video_archives_present():
            self.skipTest("Optional gitignored video archives not present")
        catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        missing_views: list[str] = []
        total_views = 0
        for run in catalog["runs"]:
            for view_name, rel_path in (run.get("views") or {}).items():
                total_views += 1
                video_path = (REPO_ROOT / rel_path).resolve()
                if not video_path.is_file():
                    missing_views.append(f"{run['id']}:{view_name} -> {rel_path}")
        self.assertEqual(total_views, 77)
        self.assertEqual(missing_views, [])

    def test_deploy_scripts_do_not_reference_legacy_integration_venv(self) -> None:
        deploy_dir = APP_DIR / "deploy"
        for script_name in ("pages.sh", "publish.sh", "launch.sh"):
            script_path = deploy_dir / script_name
            self.assertTrue(script_path.is_file())
            text = script_path.read_text(encoding="utf-8")
            self.assertNotIn("integration/x1_ora", text)
            res = subprocess.run(
                ["bash", "-n", str(script_path)], capture_output=True, text=True
            )
            self.assertEqual(res.returncode, 0, res.stderr)

    def test_node_server_and_export_syntax_and_live_http_api(self) -> None:
        node = shutil.which("node")
        self.assertIsNotNone(node, "Node.js is required for apps/policy_eval tests")
        for mjs_name in ("server.mjs", "export.mjs"):
            chk = subprocess.run(
                [node, "--check", str(APP_DIR / mjs_name)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(chk.returncode, 0, chk.stderr)

        js_harness = (
            f"import {{ createPolicyEvalServer }} from {json.dumps((APP_DIR / 'server.mjs').as_uri())};"
            "const srv = createPolicyEvalServer();"
            "srv.listen(0, '127.0.0.1', () => console.log(srv.address().port));"
        )
        proc = subprocess.Popen(
            [node, "--input-type=module", "-e", js_harness],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert proc.stdout is not None
            port_line = proc.stdout.readline().strip()
            self.assertTrue(
                port_line.isdigit(), f"Unexpected server startup output: {port_line!r}"
            )
            base_url = f"http://127.0.0.1:{int(port_line)}"
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

            with opener.open(f"{base_url}/catalog.json", timeout=5.0) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.load(resp)
            self.assertTrue(payload["editable"])
            self.assertEqual(len(payload["runs"]), 35)

            with opener.open(f"{base_url}/", timeout=5.0) as html_resp:
                self.assertEqual(html_resp.status, 200)
                self.assertIn("Policy Lab", html_resp.read().decode("utf-8"))

            if _video_archives_present():
                first_run = next(r for r in payload["runs"] if r["views"])
                range_req = urllib.request.Request(
                    f"{base_url}{first_run['views'][0]['src']}",
                    headers={"Range": "bytes=0-15"},
                )
                with opener.open(range_req, timeout=5.0) as media_resp:
                    self.assertEqual(media_resp.status, 206)
                    chunk = media_resp.read()
                    self.assertEqual(len(chunk), 16)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    unittest.main()
