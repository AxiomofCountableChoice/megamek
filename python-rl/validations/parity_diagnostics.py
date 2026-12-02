"""
Layer 2 & Layer 3 Parity Diagnostics Engine for MegaMek <-> rust-sim verification.

Provides:
  - OracleClient: persistent JSON-Lines subprocess client for RLParityOracle.java
  - record_golden_trace / replay_golden_trace: wrappers for GoldenTraceRecorder.java
  - diff_game_states / diff_to_hit: structured field-level and GATOR modifier diffing
  - DiagnosticCard: compact human-readable First-Divergence Diagnostic Card formatter
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
MEGAMEK_DIST_DIR = REPO_ROOT / "megamek" / "build" / "install" / "MegaMek"
MEGAMEK_RUN_CWD = REPO_ROOT / "megamek"
MM_DATA_DIR = REPO_ROOT.parent / "mm-data" / "data"
GOLDEN_TRACES_DIR = REPO_ROOT / "golden_traces"


class OracleError(RuntimeError):
    """Raised when RLParityOracle returns an error or terminates unexpectedly."""


def find_java_bin() -> str:
    """Resolve the patched JDK 21 java executable."""
    candidates = []
    env_home = os.environ.get("JAVA_HOME")
    if env_home:
        candidates.append(Path(env_home) / "bin" / "java")
    candidates.append(Path.home() / "jdk-21" / "bin" / "java")
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return "java"


def megamek_classpath() -> str:
    lib_dir = MEGAMEK_DIST_DIR / "lib"
    if not lib_dir.is_dir():
        raise FileNotFoundError(
            f"MegaMek dist lib directory not found: {lib_dir}. "
            "Run './gradlew :megamek:installDist' first."
        )
    return str(lib_dir / "*")


def _base_java_cmd(main_class: str, extra_args: Sequence[str] = ()) -> List[str]:
    return [
        find_java_bin(),
        "-Djava.awt.headless=true",
        "-Xmx2048m",
        "--add-opens",
        "java.base/java.util=ALL-UNNAMED",
        "--add-opens",
        "java.base/java.util.concurrent=ALL-UNNAMED",
        "-cp",
        megamek_classpath(),
        main_class,
        *extra_args,
    ]


class OracleClient:
    """Persistent stdin/stdout JSON-Lines client to RLParityOracle.java."""

    def __init__(self, cwd: Optional[Path] = None, timeout_s: float = 60.0):
        self.cwd = cwd or MEGAMEK_RUN_CWD
        self.timeout_s = timeout_s
        self._proc: Optional[subprocess.Popen[str]] = None

    def start(self) -> "OracleClient":
        if self._proc is not None and self._proc.poll() is None:
            return self
        cmd = _base_java_cmd("megamek.client.bot.rl.RLParityOracle")
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(self.cwd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        pong = self.request({"cmd": "ping"})
        if not pong.get("ok"):
            raise OracleError(f"RLParityOracle failed ping: {pong}")
        return self

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=5.0)
        except Exception:
            self._proc.kill()
        finally:
            self._proc = None

    def __enter__(self) -> "OracleClient":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self._proc is None or self._proc.poll() is not None:
            raise OracleError("RLParityOracle process is not running")
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            stderr_txt = self._proc.stderr.read() if self._proc.stderr else ""
            raise OracleError(
                f"RLParityOracle closed stdout unexpectedly (rc={self._proc.poll()}). "
                f"Stderr:\n{stderr_txt[-2000:]}"
            )
        resp = json.loads(line)
        if not resp.get("ok"):
            raise OracleError(f"RLParityOracle error for cmd={payload.get('cmd')}: {resp.get('error')}")
        return resp

    def ping(self) -> Dict[str, Any]:
        return self.request({"cmd": "ping"})

    def parse_mtf(self, path: str | Path) -> Dict[str, Any]:
        return self.request({"cmd": "parse_mtf", "path": str(Path(path).resolve())})

    def parse_board(self, path: str | Path) -> Dict[str, Any]:
        return self.request({"cmd": "parse_board", "path": str(Path(path).resolve())})

    def calc_los(
        self,
        board_path: Optional[str | Path],
        units: List[Dict[str, Any]],
        attacker_id: int,
        target_id: int,
    ) -> Dict[str, Any]:
        req: Dict[str, Any] = {
            "cmd": "calc_los",
            "units": units,
            "attacker_id": attacker_id,
            "target_id": target_id,
        }
        if board_path is not None:
            req["board_path"] = str(Path(board_path).resolve())
        return self.request(req)

    def calc_paths(
        self,
        board_path: Optional[str | Path],
        units: List[Dict[str, Any]],
        mover_id: int,
        include_backwards: bool = False,
    ) -> Dict[str, Any]:
        req: Dict[str, Any] = {
            "cmd": "calc_paths",
            "units": units,
            "mover_id": mover_id,
            "include_backwards": include_backwards,
        }
        if board_path is not None:
            req["board_path"] = str(Path(board_path).resolve())
        return self.request(req)

    def calc_weapon_to_hit(
        self,
        board_path: Optional[str | Path],
        units: List[Dict[str, Any]],
        attacker_id: int,
        target_id: int,
        weapon_eq_num: int,
        torso_twist: int = 0,
    ) -> Dict[str, Any]:
        req: Dict[str, Any] = {
            "cmd": "calc_weapon_to_hit",
            "units": units,
            "attacker_id": attacker_id,
            "target_id": target_id,
            "weapon_eq_num": weapon_eq_num,
            "torso_twist": torso_twist,
        }
        if board_path is not None:
            req["board_path"] = str(Path(board_path).resolve())
        return self.request(req)

    def calc_physical_to_hit(
        self,
        board_path: Optional[str | Path],
        units: List[Dict[str, Any]],
        attacker_id: int,
        target_id: int,
        attack_type: str,
    ) -> Dict[str, Any]:
        req: Dict[str, Any] = {
            "cmd": "calc_physical_to_hit",
            "units": units,
            "attacker_id": attacker_id,
            "target_id": target_id,
            "attack_type": attack_type,
        }
        if board_path is not None:
            req["board_path"] = str(Path(board_path).resolve())
        return self.request(req)

    def resolve_atomic_phase(
        self,
        board_path: Optional[str | Path],
        units: List[Dict[str, Any]],
        phase: str,
        actions: Optional[List[Dict[str, Any]]] = None,
        seed: Optional[int] = None,
        rng_tape: Optional[List[List[int]]] = None,
    ) -> Dict[str, Any]:
        req: Dict[str, Any] = {
            "cmd": "resolve_atomic_phase",
            "units": units,
            "phase": phase,
            "actions": actions or [],
        }
        if board_path is not None:
            req["board_path"] = str(Path(board_path).resolve())
        if rng_tape is not None:
            req["rng_tape"] = rng_tape
        elif seed is not None:
            req["seed"] = seed
        return self.request(req)


def record_golden_trace(
    board_path: str | Path,
    p1_mtfs: Sequence[str | Path],
    p2_mtfs: Sequence[str | Path],
    out_path: str | Path,
    seed: int = 42,
    max_rounds: int = 10,
    timeout_s: float = 240.0,
) -> Dict[str, Any]:
    """Run GoldenTraceRecorder --record and return the parsed JSON trace."""
    out_file = Path(out_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    args = [
        "--record",
        "--seed",
        str(seed),
        "--board",
        str(Path(board_path).resolve()),
        "--p1",
        ",".join(str(Path(p).resolve()) for p in p1_mtfs),
        "--p2",
        ",".join(str(Path(p).resolve()) for p in p2_mtfs),
        "--max-rounds",
        str(max_rounds),
        "--out",
        str(out_file),
    ]
    proc = subprocess.run(
        _base_java_cmd("megamek.client.bot.rl.GoldenTraceRecorder", args),
        cwd=str(MEGAMEK_RUN_CWD),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0 or not out_file.exists():
        raise OracleError(
            f"GoldenTraceRecorder --record failed (rc={proc.returncode}).\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    return json.loads(out_file.read_text(encoding="utf-8"))


def replay_golden_trace(
    trace_path: str | Path,
    verify_out_path: Optional[str | Path] = None,
    timeout_s: float = 240.0,
) -> Dict[str, Any]:
    """Run GoldenTraceRecorder --replay and return the verification report."""
    trace_file = Path(trace_path).resolve()
    report_file = (
        Path(verify_out_path).resolve()
        if verify_out_path is not None
        else trace_file.with_suffix(".replay_report.json")
    )
    args = [
        "--replay",
        str(trace_file),
        "--verify-out",
        str(report_file),
    ]
    proc = subprocess.run(
        _base_java_cmd("megamek.client.bot.rl.GoldenTraceRecorder", args),
        cwd=str(MEGAMEK_RUN_CWD),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if report_file.exists():
        report = json.loads(report_file.read_text(encoding="utf-8"))
        report["_returncode"] = proc.returncode
        return report
    raise OracleError(
        f"GoldenTraceRecorder --replay produced no report (rc={proc.returncode}).\n"
        f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
    )


@dataclass
class FieldDiff:
    path: str
    expected: Any
    actual: Any


@dataclass
class DiagnosticCard:
    title: str
    step_index: int
    round_num: int
    phase: str
    kind: str
    entity_id: Optional[int] = None
    action_summary: str = ""
    rng_slice: List[List[int]] = field(default_factory=list)
    to_hit_expected: Optional[Dict[str, Any]] = None
    to_hit_actual: Optional[Dict[str, Any]] = None
    field_diffs: List[FieldDiff] = field(default_factory=list)
    notes: str = ""

    def render(self, max_diffs: int = 20) -> str:
        lines = [
            "=" * 76,
            f"FIRST-DIVERGENCE DIAGNOSTIC CARD | {self.title}",
            "-" * 76,
            f"  Step: {self.step_index} | Round: {self.round_num} | Phase: {self.phase} | Kind: {self.kind}",
        ]
        if self.entity_id is not None:
            lines.append(f"  Active Entity ID: {self.entity_id}")
        if self.action_summary:
            lines.append(f"  Action: {self.action_summary}")
        if self.rng_slice:
            dice_fmt = ", ".join(
                f"d6={v + 1}" if m == 6 else f"rand({m})={v}"
                for m, v in self.rng_slice[:24]
            )
            suffix = f" ... (+{len(self.rng_slice) - 24} more)" if len(self.rng_slice) > 24 else ""
            lines.append(f"  RNG Consumed ({len(self.rng_slice)}): [{dice_fmt}{suffix}]")
        if self.to_hit_expected is not None or self.to_hit_actual is not None:
            lines.append("  GATOR / To-Hit Comparison:")
            lines.append(f"    MegaMek: {_fmt_to_hit(self.to_hit_expected)}")
            lines.append(f"    Actual : {_fmt_to_hit(self.to_hit_actual)}")
        if self.field_diffs:
            lines.append(f"  State Field Diffs ({len(self.field_diffs)} total):")
            for fd in self.field_diffs[:max_diffs]:
                lines.append(f"    - {fd.path}: MegaMek={fd.expected!r}  vs  Actual={fd.actual!r}")
            if len(self.field_diffs) > max_diffs:
                lines.append(f"    ... (+{len(self.field_diffs) - max_diffs} more diffs)")
        if self.notes:
            lines.append(f"  Notes: {self.notes}")
        lines.append("=" * 76)
        return "\n".join(lines)


def _fmt_to_hit(thd: Optional[Dict[str, Any]]) -> str:
    if thd is None:
        return "<none>"
    val = thd.get("value_str", thd.get("value"))
    mods = thd.get("modifiers", [])
    mod_str = ", ".join(f"{m.get('desc')} ({m.get('value'):+d})" for m in mods)
    return f"TN={val} [{mod_str}]"


def diff_game_states(
    expected: Dict[str, Any],
    actual: Dict[str, Any],
    ignore_fields: Sequence[str] = (),
) -> List[FieldDiff]:
    """Compare two serialized MegaMek/Rust game states and return structured field diffs."""
    ignored = set(ignore_fields)
    diffs: List[FieldDiff] = []

    for top_key in ("round", "phase"):
        if top_key not in ignored and expected.get(top_key) != actual.get(top_key):
            diffs.append(FieldDiff(top_key, expected.get(top_key), actual.get(top_key)))

    exp_ents = {e["id"]: e for e in expected.get("entities", [])}
    act_ents = {e["id"]: e for e in actual.get("entities", [])}
    all_ids = sorted(set(exp_ents) | set(act_ents))

    for eid in all_ids:
        if eid not in exp_ents:
            diffs.append(FieldDiff(f"entity[{eid}]", None, "PRESENT"))
            continue
        if eid not in act_ents:
            diffs.append(FieldDiff(f"entity[{eid}]", "PRESENT", None))
            continue
        e_exp = exp_ents[eid]
        e_act = act_ents[eid]
        all_keys = sorted(set(e_exp.keys()) | set(e_act.keys()))
        for k in all_keys:
            if k in ignored:
                continue
            v_exp = e_exp.get(k)
            v_act = e_act.get(k)
            if v_exp != v_act:
                diffs.append(FieldDiff(f"entity[{eid}].{k}", v_exp, v_act))
    return diffs


def diff_to_hit(expected: Dict[str, Any], actual: Dict[str, Any]) -> Tuple[bool, List[FieldDiff]]:
    """Compare two serialized ToHitData dicts (total + per-modifier breakdown)."""
    diffs: List[FieldDiff] = []
    for k in ("value", "is_impossible", "is_auto_fail"):
        if expected.get(k) != actual.get(k):
            diffs.append(FieldDiff(f"to_hit.{k}", expected.get(k), actual.get(k)))
    if expected.get("modifiers") != actual.get("modifiers"):
        diffs.append(
            FieldDiff("to_hit.modifiers", expected.get("modifiers"), actual.get("modifiers"))
        )
    return (len(diffs) == 0), diffs


def build_card_from_replay_report(report: Dict[str, Any]) -> Optional[DiagnosticCard]:
    """Build a DiagnosticCard from a failed GoldenTraceRecorder --replay report."""
    if report.get("passed"):
        return None
    div = report.get("first_divergence") or {}
    rec_ev = div.get("recorded_event") or {}
    rep_ev = div.get("replayed_event") or {}
    field_diffs: List[FieldDiff] = []
    if rec_ev.get("pre_state") and rep_ev.get("pre_state"):
        for d in diff_game_states(rec_ev["pre_state"], rep_ev["pre_state"]):
            field_diffs.append(FieldDiff(f"pre.{d.path}", d.expected, d.actual))
    if rec_ev.get("post_state") and rep_ev.get("post_state"):
        for d in diff_game_states(rec_ev["post_state"], rep_ev["post_state"]):
            field_diffs.append(FieldDiff(f"post.{d.path}", d.expected, d.actual))
    return DiagnosticCard(
        title="MegaMek Golden Trace Self-Replay Divergence",
        step_index=int(div.get("step_index", -1)),
        round_num=int(rec_ev.get("round", rec_ev.get("from_round", -1))),
        phase=str(rec_ev.get("phase", rec_ev.get("from_phase", "UNKNOWN"))),
        kind=str(rec_ev.get("kind", "UNKNOWN")),
        entity_id=rec_ev.get("entity_id"),
        action_summary=json.dumps(rec_ev.get("action"))[:200] if rec_ev.get("action") else "",
        rng_slice=rec_ev.get("rng_slice") or [],
        field_diffs=field_diffs,
        notes=f"counts_equal={report.get('counts_equal')}, rng_exhausted_exactly={report.get('rng_exhausted_exactly')}",
    )


def sample_introtech_assets() -> Dict[str, Path]:
    """Return canonical IntroTech 3025 MTF and clean 16x17 board paths from ../mm-data."""
    assets = {
        "grassland_3": MM_DATA_DIR / "boards" / "AGoAC Maps" / "16x17 Grassland 3.board",
        "grassland_2_bridge": MM_DATA_DIR / "boards" / "AGoAC Maps" / "16x17 Grassland 2.board",
        "desert_2": MM_DATA_DIR / "boards" / "AGoAC Maps" / "16x17 Desert 2.board",
        "hbk_4g": MM_DATA_DIR / "mekfiles" / "meks" / "3039u" / "Hunchback HBK-4G.mtf",
        "cn9_a": MM_DATA_DIR / "mekfiles" / "meks" / "3039u" / "Centurion CN9-A.mtf",
        "wvr_6r": MM_DATA_DIR / "mekfiles" / "meks" / "3039u" / "Wolverine WVR-6R.mtf",
        "shd_2h": MM_DATA_DIR / "mekfiles" / "meks" / "3039u" / "Shadow Hawk SHD-2H.mtf",
    }
    for name, p in assets.items():
        if not p.is_file():
            raise FileNotFoundError(f"Expected IntroTech asset '{name}' missing at: {p}")
    return assets
