#!/usr/bin/env python3
"""
Headful Live MegaMek Spectator Launcher: Watch the RL Agent vs. Princess Live in MegaMek GUI.

Spawns:
  1. Local MegaMek authoritative game server hosting a classic 1v1..5v5 match (`RL_Agent` vs.
     configurable Princess profile & pilot skill, defaulting to 5v5 Veteran `3/4` `DEFAULT_HARD`).
  2. Real headful MegaMek Swing Desktop GUI connected automatically as an Observer (`Spectator`),
     so you can watch every hex move, torso twist, laser/missile volley, PSR, and explosion live
     on the official isometric hex map without clicking through turn/report prompts.
  3. Live PyTorch inference driver streaming real-time neural telemetry (`V(s)` win probability,
     chosen action, torso twist, heat, and latency) in the terminal at a human-watchable tempo.

Example:
  python-rl/venv/bin/python3 python-rl/watch_live_match.py \\
    --team-size 5 --princess-profile DEFAULT_HARD --princess-skill 3/4 --turn-delay-ms 650
"""

from __future__ import annotations

import argparse
import datetime
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from env import MegaMekEnvironment
from eval_princess_gauntlet import (
    _build_replay_frame,
    _format_live_action_summary,
    export_live_megamek_replay_html,
    run_agent_step,
)
from training.backends import (
    MEGAMEK_BIN,
    MEGAMEK_DIR,
    allocate_port_pair,
    build_match_schedule,
    terminate_proc_group,
)
from training.common import load_checkpoint


def _wait_tcp_open(port: int, timeout_s: float, proc: subprocess.Popen) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            return False
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.settimeout(0.5)
            s.connect(("127.0.0.1", port))
            s.close()
            return True
        except OSError:
            s.close()
            time.sleep(0.25)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Watch the trained RL Agent battle Princess LIVE in the headful MegaMek GUI"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=SCRIPT_DIR / "model_objects" / "rl_d256_nash.pt",
        help="Path to trained MegaMekAgent checkpoint (.pt)",
    )
    parser.add_argument("--preset", choices=["fast", "standard", "extended", "combined_arms"], default="extended")
    parser.add_argument("--map-size", choices=["1sheet", "2sheet", "1sheet_heldout", "2sheet_heldout", "mixed", "mixed_heldout"], default="1sheet", help="Board pool size (1sheet=16x17, 2sheet=32x17, *_heldout=unseen)")
    parser.add_argument("--map-pool", choices=["core10", "full_corpus", "full_plus_random"], default="full_corpus", help="Official map corpus pool")
    parser.add_argument("--unit-pool", choices=["core32", "full_3025", "full_3025_heldout", "full_3025_all"], default="core32", help="Unit roster pool (core32, full_3025, or strictly unseen full_3025_heldout)")
    parser.add_argument("--mirror-rosters", action="store_true", help="Use identical forces on both sides")
    parser.add_argument("--team-size", type=int, choices=[1, 2, 3, 4, 5, 6], default=5)
    parser.add_argument("--use-deployment", action="store_true", help="Enable alternating edge-zone GamePhase.DEPLOYMENT")
    parser.add_argument("--match-idx", type=int, default=2, help="Match index from mirrored schedule (controls board & lances)")
    parser.add_argument(
        "--bot-engine",
        choices=["princess", "caspar"],
        default="princess",
        help="Opponent MegaMek bot engine: 'princess' (default) or upstream 'caspar' (MutualSupport)",
    )
    parser.add_argument(
        "--princess-profile",
        type=str,
        default="DEFAULT_HARD",
        help="Princess AI profile (DEFAULT, DEFAULT_HARD, HARD_UTILITY, AGGRESSIVE_SWARM, RUTHLESS, ...)",
    )
    parser.add_argument(
        "--princess-skill",
        type=str,
        default="3/4",
        help="Princess MechWarrior Gunnery/Piloting skill (e.g. '3/4' Veteran, '4/5' Regular)",
    )
    parser.add_argument("--max-rounds", type=int, default=None, help="Round cap (default: 45 on 2sheet/mixed, 30 on 1sheet)")
    parser.add_argument("--beam-width", type=int, default=1)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--turn-delay-ms",
        type=int,
        default=650,
        help="Delay (ms) per RL turn so you can follow live animations in MegaMek GUI (0 = full speed)",
    )
    parser.add_argument(
        "--lobby-pause",
        action="store_true",
        help="Pause in the MegaMek Lobby until you manually click 'I'm Ready' instead of auto-starting",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Run without launching the Swing GUI window (diagnostic smoke test mode)",
    )
    parser.add_argument(
        "--export-replay",
        type=Path,
        default=None,
        help="HTML replay output path (defaults to auto-saved timestamped file in python-rl/replays/)",
    )
    parser.add_argument(
        "--no-replay",
        action="store_true",
        help="Disable automatic HTML replay capture",
    )
    args = parser.parse_args()

    if not args.no_replay and args.export_replay is None:
        ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        skill_tag = (args.princess_skill or "4_5").replace("/", "_")
        replay_dir = SCRIPT_DIR / "replays"
        replay_dir.mkdir(parents=True, exist_ok=True)
        args.export_replay = (
            replay_dir
            / f"live_{ts_str}_{args.team_size}v{args.team_size}_{args.bot_engine}_{args.princess_profile}_{skill_tag}.html"
        )

    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not MEGAMEK_BIN.is_file():
        raise FileNotFoundError(
            f"MegaMek executable not found at {MEGAMEK_BIN}. Run './gradlew :megamek:installDist' first."
        )

    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    agent, _ = load_checkpoint(args.checkpoint, device=device)
    agent.eval()

    if args.max_rounds is None:
        args.max_rounds = 45 if ("2sheet" in args.map_size or args.map_size == "mixed") else 30

    sched = build_match_schedule(
        num_matches=max(args.match_idx + 1, 2),
        team_size=args.team_size,
        preset=args.preset,
        random_map=False,
        princess_profile=args.princess_profile,
        princess_skill=args.princess_skill,
        start_match=args.match_idx,
        use_deployment=args.use_deployment,
        map_size=args.map_size,
        map_pool=args.map_pool,
        mirror_rosters=args.mirror_rosters,
        unit_pool=args.unit_pool,
        bot_engine=args.bot_engine,
    )
    spec = sched[0]
    p1_names = [Path(p).stem for p in spec.p1_mechs]
    p2_names = [Path(p).stem for p in spec.p2_mechs]
    board_name = Path(spec.board_path).name if spec.board_path else "Random 16x16"

    mm_port, rl_port = allocate_port_pair(25500)
    print("=" * 88, flush=True)
    print(
        f"LIVE MEGAMEK EXHIBITION ({args.team_size}v{args.team_size}) | "
        f"RL_Agent (4/5) vs. {args.bot_engine.upper()} {args.princess_profile} (Skill {args.princess_skill})",
        flush=True,
    )
    print(f"  Checkpoint : {args.checkpoint} (device={device}, beam={args.beam_width})", flush=True)
    print(f"  Board      : {board_name}", flush=True)
    print(f"  Team 1 (RL): {', '.join(p1_names)} [Skill 4/5]", flush=True)
    print(f"  Team 2 (PR): {', '.join(p2_names)} [Skill {args.princess_skill}]", flush=True)
    if args.export_replay is not None:
        print(f"  Replay Out : {args.export_replay}", flush=True)
    print(f"  Ports      : MegaMek Server=127.0.0.1:{mm_port} | RL Bridge=127.0.0.1:{rl_port}", flush=True)
    print("=" * 88, flush=True)

    server_cmd: List[str] = [
        str(MEGAMEK_BIN),
        "-rlexport",
        "-autogen",
        "-maxRounds",
        str(args.max_rounds),
        "-p1meks",
        ",".join(spec.p1_mechs),
        "-p2meks",
        ",".join(spec.p2_mechs),
        "-princessProfile",
        args.princess_profile,
        "-botEngine",
        args.bot_engine,
    ]
    if args.princess_skill:
        server_cmd.extend(["-p2Skill", args.princess_skill])
    if spec.use_deployment:
        server_cmd.append("-useDeployment")
    if spec.board_path:
        server_cmd.extend(["-board", spec.board_path])
    else:
        server_cmd.append("-randomMap")
    if not args.no_gui:
        server_cmd.append("-waitForSpectator")
        if not args.lobby_pause:
            server_cmd.append("-autoStart")

    srv_env = os.environ.copy()
    srv_env["RL_SERVER_PORT"] = str(mm_port)
    srv_env["JAVA_OPTS"] = "-Xmx2g"

    gui_proc: Optional[subprocess.Popen] = None
    srv_proc: Optional[subprocess.Popen] = None
    mm_env: Optional[MegaMekEnvironment] = None

    def _cleanup() -> None:
        if mm_env is not None:
            try:
                mm_env.close()
            except Exception:
                pass
        if gui_proc is not None:
            terminate_proc_group(gui_proc)
        if srv_proc is not None:
            terminate_proc_group(srv_proc)

    def _sig_handler(signum, _frame):
        print(f"\nReceived signal {signum}; shutting down MegaMek cleanly...", flush=True)
        _cleanup()
        sys.exit(0)

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    try:
        print("[1/3] Starting authoritative MegaMek match server...", flush=True)
        srv_proc = subprocess.Popen(
            server_cmd,
            cwd=str(MEGAMEK_DIR),
            env=srv_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        # Drain server stdout in background so pipe never stalls
        def _drain_server():
            assert srv_proc is not None and srv_proc.stdout is not None
            for raw in srv_proc.stdout:
                line = raw.decode(errors="replace").rstrip()
                if any(
                    k in line
                    for k in (
                        "WAITING FOR GUI",
                        "GUI Spectator",
                        "Configured Princess",
                        "Reached INITIATIVE",
                        "Match finished",
                        "FATAL",
                    )
                ):
                    print(f"  [MM-Server] {line}", flush=True)

        threading.Thread(target=_drain_server, daemon=True).start()

        if not _wait_tcp_open(mm_port, timeout_s=45.0, proc=srv_proc):
            raise RuntimeError(f"MegaMek server failed to open port {mm_port} (rc={srv_proc.poll()})")

        if not args.no_gui:
            print(
                f"[2/3] Launching headful MegaMek GUI Spectator -> 127.0.0.1:{mm_port} "
                f"(DISPLAY={os.environ.get('DISPLAY', 'unset')})...",
                flush=True,
            )
            gui_cmd = [
                str(MEGAMEK_BIN),
                "-client",
                "-player_name",
                "Spectator",
                "-server",
                "127.0.0.1",
                "-port",
                str(mm_port),
            ]
            gui_env = os.environ.copy()
            gui_env["JAVA_OPTS"] = "-Xmx2g"
            gui_proc = subprocess.Popen(
                gui_cmd,
                cwd=str(MEGAMEK_DIR),
                env=gui_env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            if args.lobby_pause:
                print(
                    "  >>> Lobby Pause active: inspect the 5v5 rosters in MegaMek and click 'I'm Ready' to start!",
                    flush=True,
                )
            else:
                print(
                    "  >>> MegaMek window opening — match will auto-start straight onto the tactical hex map!",
                    flush=True,
                )
        else:
            print("[2/3] --no-gui mode: skipping Swing GUI window.", flush=True)

        print(f"[3/3] Connecting PyTorch RL Agent bridge to 127.0.0.1:{rl_port}...", flush=True)
        connected_sock: Optional[socket.socket] = None
        deadline = time.perf_counter() + 120.0
        while time.perf_counter() < deadline:
            if srv_proc.poll() is not None:
                raise RuntimeError(f"MegaMek server exited early (rc={srv_proc.returncode})")
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                s.settimeout(1.0)
                s.connect(("127.0.0.1", rl_port))
                s.settimeout(600.0)
                connected_sock = s
                break
            except OSError:
                s.close()
                time.sleep(0.35)
        if connected_sock is None:
            raise TimeoutError(f"Timed out connecting to RL bridge on port {rl_port}")

        mm_env = MegaMekEnvironment(host="127.0.0.1", port=rl_port, connect_on_init=False)
        mm_env.network.sock = connected_sock
        mm_env.network.connected = True

        state_graph, mask, payload = mm_env.reset()
        topo_payload = getattr(mm_env, "topology_payload", {}) or {}
        board_w = int(topo_payload.get("width", 16))
        board_h = int(topo_payload.get("height", 17))

        infer_lock = threading.Lock()
        replay_frames: List[Dict[str, Any]] = []
        all_reports: List[str] = []
        last_rewards: Dict[str, Any] = {}
        rounds_played = 0
        rl_turns = 0
        firing_turns = 0
        hold_fire_turns = 0
        done = False
        raw_win = False

        print("\n--- LIVE MATCH TELEMETRY (Team 1: RL_Agent vs Team 2: Princess) ---", flush=True)
        while not done:
            if payload is None or state_graph is None:
                break
            if isinstance(payload.get("rewards"), dict):
                last_rewards = payload["rewards"]

            action_dict, v_mean, v_std, _lp, ms = run_agent_step(
                agent,
                state_graph,
                deterministic=True,
                beam_width=args.beam_width,
                device=device,
                infer_lock=infer_lock,
            )
            rl_turns += 1

            ctx = str(payload.get("context", ""))
            if ctx.startswith("WEAPON"):
                firing_turns += 1
                if not (action_dict.get("attacks") or []):
                    hold_fire_turns += 1

            frame = _build_replay_frame(
                len(replay_frames), payload, action_dict, v_mean, v_std, ms, board_w, board_h
            )
            rnd = int(frame.get("round", rounds_played))
            rounds_played = max(rounds_played, rnd)
            if args.export_replay is not None:
                all_reports.extend(list(payload.get("reports") or []))
                replay_frames.append(frame)

            win_prob_pct = 50.0 * (1.0 + max(-1.0, min(1.0, v_mean)))
            phase_lbl = (
                "DEPLOY  " if ctx.startswith("DEPLOYMENT") else (
                    "MOVE    " if ctx.startswith("MOVEMENT") else (
                        "FIRING  " if ctx.startswith("WEAPON") else "PHYSICAL"
                    )
                )
            )
            print(
                f"  [Rnd {rnd:02d} | {phase_lbl}] V={v_mean:+.2f} (~{win_prob_pct:4.0f}% win) | "
                f"{frame['action_summary']} ({ms:.1f} ms)",
                flush=True,
            )

            if args.turn_delay_ms > 0 and not args.no_gui:
                time.sleep(args.turn_delay_ms / 1000.0)

            state_graph, mask, done, payload = mm_env.step(action_dict)
            if done and isinstance(payload, dict):
                raw_win = bool(payload.get("win", False))
                if isinstance(payload.get("rewards"), dict):
                    last_rewards = payload["rewards"]
                if args.export_replay is not None and payload.get("reports"):
                    all_reports.extend(list(payload["reports"]))

        bv1 = float(last_rewards.get("bv1", 0.0))
        bv2 = float(last_rewards.get("bv2", 0.0))
        init_bv1 = max(1.0, float(last_rewards.get("initial_bv1", 1.0)))
        init_bv2 = max(1.0, float(last_rewards.get("initial_bv2", 1.0)))
        r1, r2 = bv1 / init_bv1, bv2 / init_bv2
        outcome = "WIN" if (raw_win or (bv2 <= 0 and bv1 > 0)) else ("LOSS" if (bv1 <= 0 and bv2 > 0) else ("ADJ_WIN" if r1 > r2 else "ADJ_LOSS"))

        print("\n" + "=" * 88, flush=True)
        print(
            f"MATCH COMPLETE: {outcome} in {rounds_played} rounds ({rl_turns} RL turns) | "
            f"Surviving BV: RL {r1:.1%} vs Princess {r2:.1%} | "
            f"Hold-Fire: {hold_fire_turns}/{max(firing_turns,1)} ({hold_fire_turns/max(firing_turns,1):.1%})",
            flush=True,
        )
        print("=" * 88, flush=True)

        if args.export_replay is not None and replay_frames:
            bundle = {
                "board_name": board_name,
                "princess_profile": args.princess_profile,
                "width": board_w,
                "height": board_h,
                "hex_nodes": topo_payload.get("hex_nodes") or [],
                "outcome": outcome,
                "beam_width": args.beam_width,
                "device": str(device),
                "p1_names": p1_names,
                "p2_names": p2_names,
                "frames": replay_frames,
                "all_reports": all_reports,
            }
            export_live_megamek_replay_html(bundle, args.export_replay)
            print(f"Saved HTML replay to {args.export_replay}", flush=True)

        if gui_proc is not None and gui_proc.poll() is None:
            print("MegaMek GUI is still open for Victory inspection — close the window (or Ctrl+C) to exit.", flush=True)
            gui_proc.wait()
    finally:
        _cleanup()


if __name__ == "__main__":
    main()
