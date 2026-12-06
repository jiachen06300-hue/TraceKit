"""Sandboxed command execution, Python PTC runner, transactional checkpoints, and Git worktree isolation."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


_SENSITIVE_ENV_EXACT = {
    "APIKEY",
    "MINI_CLAUDE_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "AWS_SECRET_ACCESS_KEY",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "HF_TOKEN",
}
_SENSITIVE_ENV_FRAGMENTS = ("API_KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL", "PRIVATE_KEY")


def scrub_sensitive_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return a copy of environment variables with API keys and secrets removed."""
    source = dict(os.environ if base_env is None else base_env)
    cleaned: dict[str, str] = {}
    for key, val in source.items():
        upper = key.upper()
        if upper in _SENSITIVE_ENV_EXACT or any(frag in upper for frag in _SENSITIVE_ENV_FRAGMENTS):
            continue
        cleaned[key] = val
    return cleaned


_DANGEROUS_COMMAND_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?:^|\s)sudo(?:\s|$)"), "privilege escalation via sudo"),
    (re.compile(r"(?:^|\s)rm\s+[^\n]*-[^\s]*[rf]|(?:^|\s)rm\s+"), "file deletion via rm"),
    (re.compile(r"(?:^|\s)git\s+(?:push|reset\s+--hard|clean\s+-[^\s]*f|checkout\s+\.)"), "destructive or remote git operation"),
    (re.compile(r"(?:^|\s)(?:mkfs|fdisk|parted|shutdown|reboot)(?:\s|$)"), "system/disk administration command"),
    (re.compile(r"(?:^|\s)dd\s+"), "raw disk write via dd"),
    (re.compile(r">\s*/dev/(?!null\b)"), "device node redirection"),
    (re.compile(r"(?:^|\s)(?:kill|pkill|killall)(?:\s|$)"), "process termination command"),
    (re.compile(r"(?:curl|wget)[^\n|]*\|\s*(?:sh|bash|zsh|python)"), "piped remote script execution"),
    (re.compile(r"(?:^|\s)chmod\s+(?:777|-R\s+777)"), "overly permissive chmod"),
    (re.compile(r"(?:/etc/|/usr/|~/.ssh|/\.ssh/)"), "access to sensitive system or SSH path"),
    (re.compile(r"python[23]?\s+-c\s+.*(?:os\.system|shutil\.rmtree|subprocess|unlink)"), "inline python destructive call"),
]

_SEGMENT_SPLIT_RE = re.compile(r"(?:\|\||&&|[;|])")


def inspect_command_safety(command: str) -> dict[str, Any]:
    """Structurally inspect shell segments, subshells, and dangerous patterns."""
    raw = str(command or "").strip()
    reasons: list[str] = []
    if not raw:
        return {"dangerous": False, "reasons": []}

    segments = [seg.strip() for seg in _SEGMENT_SPLIT_RE.split(raw) if seg.strip()]
    # Include the full string too so piped patterns like `curl ... | bash` match.
    targets = [raw] + segments
    seen: set[str] = set()
    for target in targets:
        for pattern, label in _DANGEROUS_COMMAND_RULES:
            if pattern.search(target) and label not in seen:
                seen.add(label)
                reasons.append(label)

    if "$(" in raw or "`" in raw:
        # Subshells can hide commands inside strings; flag if combined with shell-mutating verbs.
        if re.search(r"\b(?:rm|curl|wget|eval|exec|python|sh|bash)\b", raw):
            msg = "command substitution combined with execution/mutation verb"
            if msg not in seen:
                reasons.append(msg)

    return {"dangerous": bool(reasons), "reasons": reasons}


def resolve_sandbox_mode(requested: str | None = None) -> str:
    mode = (requested or os.environ.get("BEAR_SANDBOX") or "host").strip().lower()
    if mode in {"seatbelt", "macos"} and sys.platform == "darwin" and shutil.which("sandbox-exec"):
        return "seatbelt"
    if mode == "docker" and shutil.which("docker"):
        return "docker"
    return "host"


def _seatbelt_profile(workspace_dir: Path, *, allow_network: bool = False) -> str:
    ws = str(workspace_dir.resolve()).replace('"', '\\"')
    tmp = str(Path(tempfile.gettempdir()).resolve()).replace('"', '\\"')
    net_rule = "(allow network*)" if allow_network else "(deny network*)"
    return (
        "(version 1)\n"
        "(allow default)\n"
        f"{net_rule}\n"
        "(deny file-write*)\n"
        f'(allow file-write* (subpath "{ws}"))\n'
        f'(allow file-write* (subpath "{tmp}"))\n'
        '(allow file-write* (subpath "/private/tmp"))\n'
        '(allow file-write* (subpath "/private/var/folders"))\n'
        '(allow file-write* (literal "/dev/null"))\n'
    )


class SandboxRunner:
    """Executes shell commands and constrained Python PTC scripts with scrubbed env and optional OS isolation."""

    def __init__(self, *, workspace_dir: Path | None = None, mode: str | None = None, allow_network: bool = False):
        self.workspace_dir = (workspace_dir or Path.cwd()).resolve()
        self.mode = resolve_sandbox_mode(mode)
        self.allow_network = allow_network

    def run_shell(self, command: str, *, timeout_ms: float = 30_000, cwd: Path | None = None) -> dict[str, Any]:
        run_cwd = (cwd or self.workspace_dir).resolve()
        timeout_s = max(0.5, float(timeout_ms or 30_000) / 1000.0)
        env = scrub_sensitive_env()
        effective_mode = self.mode

        try:
            if effective_mode == "seatbelt":
                profile = _seatbelt_profile(run_cwd, allow_network=self.allow_network)
                with tempfile.NamedTemporaryFile("w", suffix=".sb", delete=False, encoding="utf-8") as pf:
                    pf.write(profile)
                    profile_path = pf.name
                try:
                    proc = subprocess.run(
                        ["sandbox-exec", "-f", profile_path, "/bin/sh", "-c", command],
                        cwd=str(run_cwd),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=timeout_s,
                    )
                finally:
                    try:
                        os.unlink(profile_path)
                    except OSError:
                        pass
            elif effective_mode == "docker":
                image = os.environ.get("BEAR_SANDBOX_IMAGE", "python:3.11-slim")
                net_args = [] if self.allow_network else ["--network", "none"]
                proc = subprocess.run(
                    [
                        "docker",
                        "run",
                        "--rm",
                        *net_args,
                        "-v",
                        f"{run_cwd}:/workspace",
                        "-w",
                        "/workspace",
                        image,
                        "/bin/sh",
                        "-c",
                        command,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
            else:
                proc = subprocess.run(
                    command,
                    shell=True,
                    cwd=str(run_cwd),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
            return {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "stdout": proc.stdout or "",
                "stderr": proc.stderr or "",
                "mode": effective_mode,
                "timed_out": False,
            }
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "returncode": -1,
                "stdout": "",
                "stderr": f"Command timed out after {int(timeout_ms)}ms",
                "mode": effective_mode,
                "timed_out": True,
            }
        except Exception as exc:
            return {
                "ok": False,
                "returncode": -1,
                "stdout": "",
                "stderr": str(exc),
                "mode": effective_mode,
                "timed_out": False,
            }

    def run_python(self, code: str, *, timeout_s: float = 15.0, cwd: Path | None = None) -> dict[str, Any]:
        """Run a constrained Python script inside the workspace with scrubbed environment."""
        run_cwd = (cwd or self.workspace_dir).resolve()
        env = scrub_sensitive_env()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["BEAR_WORKSPACE"] = str(run_cwd)

        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(code)
            script_path = tf.name

        try:
            if self.mode == "seatbelt":
                profile = _seatbelt_profile(run_cwd, allow_network=False)
                with tempfile.NamedTemporaryFile("w", suffix=".sb", delete=False, encoding="utf-8") as pf:
                    pf.write(profile)
                    profile_path = pf.name
                try:
                    proc = subprocess.run(
                        ["sandbox-exec", "-f", profile_path, sys.executable, "-I", script_path],
                        cwd=str(run_cwd),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=max(1.0, float(timeout_s)),
                    )
                finally:
                    try:
                        os.unlink(profile_path)
                    except OSError:
                        pass
            else:
                proc = subprocess.run(
                    [sys.executable, script_path],
                    cwd=str(run_cwd),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=max(1.0, float(timeout_s)),
                )
            return {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "stdout": proc.stdout or "",
                "stderr": proc.stderr or "",
                "mode": self.mode,
            }
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "returncode": -1,
                "stdout": "",
                "stderr": f"Python sandbox timed out after {timeout_s}s",
                "mode": self.mode,
            }
        except Exception as exc:
            return {
                "ok": False,
                "returncode": -1,
                "stdout": "",
                "stderr": str(exc),
                "mode": self.mode,
            }
        finally:
            try:
                os.unlink(script_path)
            except OSError:
                pass


@dataclass
class CheckpointRecord:
    checkpoint_id: str
    label: str
    created_at: str
    kind: str  # "file" | "git"
    files: dict[str, dict[str, Any]] = field(default_factory=dict)
    git_tree: str = ""
    git_untracked_before: list[str] = field(default_factory=list)


class WorkspaceCheckpointManager:
    """Transactional file & workspace checkpoint/rollback manager per session."""

    def __init__(self, *, session_id: str, workspace_dir: Path | None = None):
        self.session_id = session_id
        self.workspace_dir = (workspace_dir or Path.cwd()).resolve()
        self.checkpoint_root = self.workspace_dir / ".bear" / "checkpoints" / session_id
        self._records: list[CheckpointRecord] = []

    def _is_git_repo(self) -> bool:
        try:
            res = subprocess.run(
                ["git", "rev-parse", "--is-inside-work-tree"],
                cwd=str(self.workspace_dir),
                capture_output=True,
                text=True,
                timeout=3,
            )
            return res.returncode == 0 and res.stdout.strip() == "true"
        except Exception:
            return False

    def _git_capture_tree(self) -> tuple[str, list[str]]:
        """Capture current working tree snapshot via an isolated temporary GIT_INDEX_FILE."""
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tmp_index = tf.name
        try:
            os.unlink(tmp_index)
        except OSError:
            pass
        env = dict(os.environ, GIT_INDEX_FILE=tmp_index)
        try:
            subprocess.run(
                ["git", "add", "-A"],
                cwd=str(self.workspace_dir),
                env=env,
                capture_output=True,
                timeout=10,
                check=False,
            )
            tree_res = subprocess.run(
                ["git", "write-tree"],
                cwd=str(self.workspace_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=5,
            )
            untracked_res = subprocess.run(
                ["git", "ls-files", "--others", "--exclude-standard"],
                cwd=str(self.workspace_dir),
                capture_output=True,
                text=True,
                timeout=5,
            )
            tree_hash = tree_res.stdout.strip() if tree_res.returncode == 0 else ""
            untracked = [p for p in untracked_res.stdout.splitlines() if p.strip()]
            return tree_hash, untracked
        finally:
            try:
                os.unlink(tmp_index)
            except OSError:
                pass

    def create_file_checkpoint(self, label: str, target_paths: list[Path]) -> CheckpointRecord:
        cp_id = f"cp-{len(self._records) + 1:03d}-{uuid.uuid4().hex[:6]}"
        cp_dir = self.checkpoint_root / cp_id
        cp_dir.mkdir(parents=True, exist_ok=True)
        files_meta: dict[str, dict[str, Any]] = {}

        for idx, raw_path in enumerate(target_paths):
            path = raw_path.resolve()
            if path.is_file():
                backup_file = cp_dir / f"blob-{idx}.bak"
                shutil.copy2(path, backup_file)
                files_meta[str(path)] = {"existed": True, "backup_path": str(backup_file)}
            else:
                files_meta[str(path)] = {"existed": False, "backup_path": ""}

        rec = CheckpointRecord(
            checkpoint_id=cp_id,
            label=label,
            created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            kind="file",
            files=files_meta,
        )
        self._records.append(rec)
        self._persist_manifest()
        return rec

    def create_workspace_checkpoint(self, label: str) -> CheckpointRecord | None:
        if not self._is_git_repo():
            return None
        tree_hash, untracked = self._git_capture_tree()
        if not tree_hash:
            return None
        cp_id = f"cp-{len(self._records) + 1:03d}-{uuid.uuid4().hex[:6]}"
        rec = CheckpointRecord(
            checkpoint_id=cp_id,
            label=label,
            created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            kind="git",
            git_tree=tree_hash,
            git_untracked_before=untracked,
        )
        self._records.append(rec)
        self._persist_manifest()
        return rec

    def list_checkpoints(self) -> list[dict[str, Any]]:
        return [
            {
                "checkpoint_id": r.checkpoint_id,
                "label": r.label,
                "created_at": r.created_at,
                "kind": r.kind,
                "file_count": len(r.files),
                "git_tree": r.git_tree[:12] if r.git_tree else "",
            }
            for r in self._records
        ]

    def rollback_to(self, checkpoint_id: str | None = None) -> dict[str, Any]:
        if not self._records:
            return {"ok": False, "error": "No checkpoints available in this session."}
        if checkpoint_id:
            idx = next((i for i, r in enumerate(self._records) if r.checkpoint_id == checkpoint_id), -1)
            if idx < 0:
                return {"ok": False, "error": f"Checkpoint not found: {checkpoint_id}"}
        else:
            idx = len(self._records) - 1

        # Roll back in reverse chronological order down to idx (inclusive).
        restored: list[str] = []
        removed: list[str] = []
        errors: list[str] = []

        to_undo = list(reversed(self._records[idx:]))
        for rec in to_undo:
            if rec.kind == "file":
                for orig_str, info in rec.files.items():
                    orig = Path(orig_str)
                    try:
                        if info.get("existed") and info.get("backup_path"):
                            orig.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(info["backup_path"], orig)
                            restored.append(orig_str)
                        else:
                            if orig.exists():
                                orig.unlink()
                                removed.append(orig_str)
                    except Exception as exc:
                        errors.append(f"{orig_str}: {exc}")
            elif rec.kind == "git" and rec.git_tree:
                try:
                    cur_untracked = subprocess.run(
                        ["git", "ls-files", "--others", "--exclude-standard"],
                        cwd=str(self.workspace_dir),
                        capture_output=True,
                        text=True,
                        timeout=5,
                    ).stdout.splitlines()
                    before_set = set(rec.git_untracked_before)
                    for rel in cur_untracked:
                        if rel and rel not in before_set and not rel.startswith(".bear/"):
                            p = self.workspace_dir / rel
                            if p.is_file():
                                p.unlink()
                                removed.append(rel)
                    subprocess.run(
                        ["git", "checkout", rec.git_tree, "--", "."],
                        cwd=str(self.workspace_dir),
                        capture_output=True,
                        text=True,
                        timeout=10,
                        check=True,
                    )
                    restored.append(f"git-tree:{rec.git_tree[:10]}")
                except Exception as exc:
                    errors.append(f"git rollback {rec.checkpoint_id}: {exc}")

        del self._records[idx:]
        self._persist_manifest()
        return {
            "ok": not errors,
            "rolled_back_to": to_undo[-1].checkpoint_id,
            "restored": restored,
            "removed": removed,
            "errors": errors,
        }

    def _persist_manifest(self) -> None:
        try:
            self.checkpoint_root.mkdir(parents=True, exist_ok=True)
            manifest = [
                {
                    "checkpoint_id": r.checkpoint_id,
                    "label": r.label,
                    "created_at": r.created_at,
                    "kind": r.kind,
                    "files": list(r.files.keys()),
                    "git_tree": r.git_tree,
                }
                for r in self._records
            ]
            (self.checkpoint_root / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass


class WorktreeSandbox:
    """Manages isolated git worktrees for parallel mutating sub-agents."""

    def __init__(self, *, repo_dir: Path | None = None):
        self.repo_dir = (repo_dir or Path.cwd()).resolve()
        self.worktree_root = self.repo_dir / ".bear" / "worktrees"

    def is_available(self) -> bool:
        try:
            res = subprocess.run(
                ["git", "rev-parse", "--is-inside-work-tree"],
                cwd=str(self.repo_dir),
                capture_output=True,
                text=True,
                timeout=3,
            )
            return res.returncode == 0 and res.stdout.strip() == "true"
        except Exception:
            return False

    def create(self, name: str) -> dict[str, Any]:
        if not self.is_available():
            return {"ok": False, "error": "Not inside a git repository; worktree isolation unavailable."}
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(name or "worker")).strip("-") or "worker"
        wt_id = f"{slug}-{uuid.uuid4().hex[:6]}"
        wt_path = self.worktree_root / wt_id
        self.worktree_root.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run(
                ["git", "worktree", "add", "--detach", str(wt_path), "HEAD"],
                cwd=str(self.repo_dir),
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            )
            return {"ok": True, "worktree_id": wt_id, "path": str(wt_path)}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def diff_summary(self, wt_path: Path) -> dict[str, Any]:
        try:
            stat = subprocess.run(
                ["git", "diff", "--stat", "HEAD"],
                cwd=str(wt_path),
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()
            status = subprocess.run(
                ["git", "status", "--short"],
                cwd=str(wt_path),
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()
            patch = subprocess.run(
                ["git", "diff", "HEAD"],
                cwd=str(wt_path),
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout
            return {"stat": stat, "status": status, "patch": patch[:12000]}
        except Exception as exc:
            return {"stat": "", "status": "", "patch": "", "error": str(exc)}

    def apply_patch_to_main(self, wt_path: Path) -> dict[str, Any]:
        """Apply tracked diff and copy newly added files from worktree back into main repo."""
        try:
            patch = subprocess.run(
                ["git", "diff", "HEAD"],
                cwd=str(wt_path),
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout
            if patch.strip():
                check = subprocess.run(
                    ["git", "apply", "--check", "-"],
                    cwd=str(self.repo_dir),
                    input=patch,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if check.returncode != 0:
                    return {"ok": False, "error": f"Patch conflict: {check.stderr.strip()}"}
                subprocess.run(
                    ["git", "apply", "-"],
                    cwd=str(self.repo_dir),
                    input=patch,
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=True,
                )

            # Copy untracked non-.bear files created in the worktree.
            untracked = subprocess.run(
                ["git", "ls-files", "--others", "--exclude-standard"],
                cwd=str(wt_path),
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.splitlines()
            copied: list[str] = []
            for rel in untracked:
                if not rel or rel.startswith(".bear/"):
                    continue
                src = wt_path / rel
                dst = self.repo_dir / rel
                if src.is_file():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                    copied.append(rel)
            return {"ok": True, "applied_patch": bool(patch.strip()), "copied_untracked": copied}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def remove(self, wt_path: Path) -> None:
        try:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(wt_path)],
                cwd=str(self.repo_dir),
                capture_output=True,
                text=True,
                timeout=10,
            )
        except Exception:
            shutil.rmtree(wt_path, ignore_errors=True)
