"""Independent acceptance checks for automatic folder scopes."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
import unittest


ROOT = Path(__file__).resolve().parents[1]


class AutoCliTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="skillset-auto-cli-")
        self.addCleanup(temporary.cleanup)
        self.temp = Path(temporary.name)
        self.env = os.environ | {
            "HOME": str(self.temp), "XDG_CONFIG_HOME": str(self.temp / "config"),
            "XDG_STATE_HOME": str(self.temp / "state"), "CODEX_HOME": str(self.temp / "codex"),
            "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
            "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1",
        }
        self.area = self.temp / "clients"
        self.area.mkdir()
        self.source = self.temp / "source"
        self.source.mkdir()
        (self.source / "SKILL.md").write_text("# test skill\n")
        self.config = self.temp / "settings.json"
        self.config.write_text(json.dumps({"schema_version": 1, "sets": {
            "company": {"agents": ["codex", "claude"], "skills": {"company-tool": str(self.source)}},
            "personal": {"agents": ["codex"], "skills": {}},
        }}))

    def cli(self, *args, expected=0):
        result = subprocess.run(
            [sys.executable, "-m", "skillset", *map(str, args), "--config", str(self.config)],
            cwd=self.temp, env=self.env, capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result

    def git(self, *args, cwd=None):
        return subprocess.run(["git", *map(str, args)], cwd=cwd, env=self.env,
                              capture_output=True, text=True, check=True)

    def repo(self, name):
        path = self.area / name
        self.git("init", "-q", path)
        return path

    def register(self):
        self.cli("roots", "add", self.area, "--set", "company")

    def settings(self, *, at_root=False):
        data = json.loads(self.config.read_text())
        team = data["sets"]["company"]
        hooks = {"Stop": [{"hooks": [{"type": "command", "command": "echo \"ok\""}]}]}
        team["settings"] = {
            "codex": {
                "mcp_servers": {"test": {"command": "sample", "args": ["あ", "x\\y"]}},
                "hooks": hooks,
                "plugins": {"a@local": {"enabled": True}},
            },
            "claude": {
                "mcpServers": {"test": {"type": "stdio", "command": "sample"}},
                "hooks": hooks,
                "enabledPlugins": {"b@local": False},
            },
        }
        team["settings_at_root"] = at_root
        self.config.write_text(json.dumps(data))
        return team["settings"]

    def test_scoped_settings_sync_update_and_remove(self):
        project = self.repo("client")
        outside = self.temp / "unrelated"
        self.git("init", "-q", outside)
        self.register()
        settings = self.settings(at_root=True)
        preview = self.cli("sync", "--dry-run")
        self.assertNotIn("sample", preview.stdout)
        self.assertFalse((self.area / ".skillset").exists())
        self.assertFalse((project / ".mcp.json").exists())
        self.cli("sync")
        self.assertFalse((self.area / ".agents").exists())
        self.assertFalse((outside / ".mcp.json").exists())
        self.assertEqual(self.git("status", "--porcelain", cwd=project).stdout, "")
        for root in (self.area, project):
            self.assertEqual(tomllib.loads((root / ".codex/config.toml").read_text()), settings["codex"])
            local = json.loads((root / ".claude/settings.local.json").read_text())
            mcp = json.loads((root / ".mcp.json").read_text())
            self.assertEqual(local | mcp, settings["claude"])
            self.assertNotIn("sample", (root / ".skillset/state.json").read_text())
            self.assertIn("keep", self.cli("status", "--project-root", root).stdout)
        before = (project / ".mcp.json").stat().st_mtime_ns
        self.cli("sync")
        self.assertEqual((project / ".mcp.json").stat().st_mtime_ns, before)
        self.config.write_text(self.config.read_text().replace("sample", "replacement"))
        self.cli("sync")
        for root in (self.area, project):
            self.assertIn("replacement", (root / ".mcp.json").read_text())
            self.cli("remove", "--project-root", root)
            for path in (".mcp.json", ".codex/config.toml", ".claude/settings.local.json"):
                self.assertFalse((root / path).exists())

    def test_settings_root_can_be_disabled_without_removing_project_settings(self):
        project = self.repo("client")
        self.register()
        self.settings(at_root=True)
        self.cli("sync")
        self.settings(at_root=False)
        self.cli("sync")
        self.assertFalse((self.area / ".mcp.json").exists())
        self.assertFalse((self.area / ".codex/config.toml").exists())
        self.assertTrue((project / ".mcp.json").is_file())
        self.assertIsNone(json.loads((self.area / ".skillset/state.json").read_text())["active_set"])

    def test_settings_root_opt_out_reports_unreadable_state(self):
        self.register()
        self.settings(at_root=True)
        self.cli("sync")
        self.settings(at_root=False)
        mcp = self.area / ".mcp.json"
        original = mcp.read_bytes()
        state = self.area / ".skillset/state.json"
        state.write_text("{")
        self.assertIn("state.json", self.cli("sync", expected=1).stderr)
        self.assertEqual(mcp.read_bytes(), original)
        state.unlink()
        state.symlink_to(self.temp / "missing")
        self.assertIn("unsafe", self.cli("sync", expected=3).stderr)
        self.assertEqual(mcp.read_bytes(), original)

    def test_project_lock_conflict_leaves_excludes_untouched(self):
        project = self.repo("client")
        self.register()
        self.settings()
        exclude = project / ".git/info/exclude"
        original = exclude.read_bytes()
        (project / ".skillset").mkdir()
        with (project / ".skillset/lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for command in (["sync"], ["apply", "company", "--project-root", project]):
                self.assertIn("lock", self.cli(*command, expected=3).stderr)
                self.assertEqual(exclude.read_bytes(), original)
                self.assertFalse((project / ".skillset/pending.json").exists())
                self.assertFalse((project / ".mcp.json").exists())

    def test_manual_apply_and_switch_protect_local_edits(self):
        project = self.repo("client")
        self.settings()
        self.cli("apply", "company", "--project-root", project)
        self.assertEqual(self.git("status", "--porcelain", cwd=project).stdout, "")
        mcp = project / ".mcp.json"
        original = mcp.read_bytes()
        mcp.write_text("{}")
        for cmd in (["status"], ["apply", "personal"], ["remove"]):
            self.cli(*cmd, "--project-root", project, expected=3)
            self.assertEqual(mcp.read_text(), "{}")
        mcp.write_bytes(original)
        self.cli("apply", "personal", "--project-root", project)
        self.assertFalse(mcp.exists())

    def test_unmanaged_settings_or_symlink_block_sync(self):
        project = self.repo("client")
        self.register()
        self.settings()
        self.cli("sync", "--dry-run")
        self.assertFalse((self.area / ".mcp.json").exists())
        mcp = project / ".mcp.json"
        mcp.write_text("{}")
        self.cli("sync", expected=3)
        self.assertEqual(mcp.read_text(), "{}")
        self.assertFalse((project / ".codex/config.toml").exists())
        mcp.unlink()
        (project / ".codex").symlink_to(self.temp)
        self.cli("sync", expected=3)
        self.assertFalse((self.temp / "config.toml").exists())

    def test_settings_reject_unsupported_sections_or_shapes(self):
        self.settings()
        config = json.loads(self.config.read_text())
        for settings in ({"other": {}}, {"codex": {"mcp_servers": []}},
                         {"claude": {"permissions": {}}}, {"codex": {"plugins": {"bad": True}}},
                         {"claude": {"hooks": {"Stop": "cmd"}}}):
            config["sets"]["company"]["settings"] = settings
            self.config.write_text(json.dumps(config))
            self.cli("sync", expected=2)

    def test_registration_sync_exclusion_and_no_automatic_removal(self):
        project = self.repo("project")
        self.register()
        self.assertFalse((project / ".skillset").exists())
        self.cli("sync", "--dry-run")
        self.assertFalse((project / ".skillset").exists())
        self.cli("sync")
        for base in (".agents/skills", ".claude/skills"):
            self.assertEqual(os.readlink(project / base / "company-tool"), str(self.source))
        self.assertEqual(self.git("status", "--porcelain", cwd=project).stdout, "")
        self.assertFalse((project / ".gitignore").exists())
        excludes = project / ".git/info/exclude"
        before = excludes.read_bytes()
        self.cli("sync")
        self.assertEqual(excludes.read_bytes(), before)
        self.cli("roots", "remove", self.area)
        self.cli("sync")
        self.assertTrue((project / ".agents/skills/company-tool").is_symlink())

    def test_nested_disabled_scope_and_manual_set_are_respected(self):
        personal = self.repo("personal")
        excluded = self.repo("disabled")
        ordinary = self.repo("ordinary")
        self.register()
        self.cli("roots", "disable", excluded)
        self.cli("apply", "personal", "--project-root", personal)
        before = (personal / ".skillset/state.json").read_bytes()
        self.cli("sync", expected=3)
        self.assertEqual((personal / ".skillset/state.json").read_bytes(), before)
        self.assertFalse((excluded / ".skillset").exists())
        self.assertTrue((ordinary / ".agents/skills/company-tool").is_symlink())

    @unittest.skipUnless(sys.platform == "linux", "native event monitoring requires Linux")
    def test_watch_detects_new_worktree_and_config_opt_out(self):
        self.register()
        self.settings(at_root=True)
        self.area.rmdir()
        log = self.temp / "watch.log"
        with log.open("w") as output:
            process = subprocess.Popen(
                [sys.executable, "-m", "skillset", "watch", "--config", str(self.config)],
                cwd=self.temp, env=self.env, stdout=output, stderr=subprocess.STDOUT,
            )
            def stop():
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            self.addCleanup(stop)
            def until(predicate):
                deadline = time.monotonic() + 12
                while time.monotonic() < deadline:
                    if predicate():
                        return
                    if process.poll() is not None:
                        self.fail(log.read_text())
                    time.sleep(0.05)
                self.fail("watch timeout:\n" + log.read_text())
            until(lambda: "watch: ready" in log.read_text())
            self.area.mkdir()
            until(lambda: (self.area / ".skillset/state.json").is_file())
            for name in (".mcp.json", ".codex/config.toml", ".claude/settings.local.json"):
                self.assertTrue((self.area / name).is_file())
            main = self.repo("main")
            until(lambda: (main / ".agents/skills/company-tool").is_symlink())
            self.git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                     "commit", "--allow-empty", "-qm", "initial", cwd=main)
            worktree = self.area / "new-worktree"
            self.git("worktree", "add", "-qb", "work", worktree, cwd=main)
            until(lambda: (worktree / ".claude/skills/company-tool").is_symlink())
            until(lambda: (worktree / ".mcp.json").is_file())
            self.assertTrue((worktree / ".codex/config.toml").is_file())
            self.assertEqual(self.git("status", "--porcelain", cwd=worktree).stdout, "")
            disabled_parent = self.area / "private"
            disabled_parent.mkdir()
            self.cli("roots", "disable", disabled_parent)
            # A second CLI sync observes the same config immediately; the
            # watcher must also re-read before any queued candidate mutation.
            private_repo = self.repo("private/new")
            self.cli("sync", "--project-root", private_repo)
            time.sleep(0.6)
            self.assertFalse((private_repo / ".skillset").exists(), log.read_text())
            process.send_signal(signal.SIGTERM)
            self.assertEqual(process.wait(timeout=5), 0, log.read_text())
