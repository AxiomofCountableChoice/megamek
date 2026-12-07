#!/usr/bin/env python3
"""
Live Headless MegaMek Gauntlet: Native Rust Tactical Bot (`rust-sim/src/bot.rs`) vs. MegaMek Princess.

Uses the existing `RLBotClient` MessagePack socket connector (`PrincessOfflineTrainer -autogen`)
with `RL_INCLUDE_PARITY_STATE=true` so every Movement, Firing, and Physical decision is computed
by the exact compiled `rust_sim::bot::choose_bot_action_path_with_profile` implementation and
executed inside a real MegaMek JVM server against real headless Princess.

Usage:
  ./python-rl/venv/bin/python3 python-rl/validations/eval_rust_bot_vs_princess.py --matches 4 --profile princess
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import msgpack

SCRIPT_DIR = Path(__file__).resolve().parent
PYTHON_RL_DIR = SCRIPT_DIR.parent
REPO_ROOT = PYTHON_RL_DIR.parent
MM_DATA_DIR = REPO_ROOT.parent / "mm-data" / "data"
MEGAMEK_DIR = REPO_ROOT / "megamek"
MEGAMEK_BIN = MEGAMEK_DIR / "build" / "install" / "MegaMek" / "bin" / "megamek"

if str(PYTHON_RL_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_RL_DIR))

import rust_sim  # type: ignore

# Exact mapping from MegaMek chassis/model short name -> MTF file path
MTF_CATALOG: Dict[str, str] = {}
_MEK_DIR = MM_DATA_DIR / "mekfiles" / "meks" / "3039u"
if _MEK_DIR.is_dir():
    for p in _MEK_DIR.glob("*.mtf"):
        MTF_CATALOG[p.stem.lower()] = str(p)


def resolve_mtf_path(entity: Dict[str, Any]) -> str:
    short = str(entity.get("short_name", "")).strip().lower()
    if short in MTF_CATALOG:
        return MTF_CATALOG[short]
    combo = f"{entity.get('chassis', '')} {entity.get('model', '')}".strip().lower()
    if combo in MTF_CATALOG:
        return MTF_CATALOG[combo]
    model = str(entity.get("model", "")).strip().lower()
    for k, v in MTF_CATALOG.items():
        if model and model in k:
            return v
    raise FileNotFoundError(f"Could not resolve MTF path for entity '{short}' / '{combo}'")


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("Socket closed by MegaMek server")
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(sock: socket.socket) -> Dict[str, Any]:
    hdr = recv_exact(sock, 4)
    (length,) = struct.unpack(">I", hdr)
    raw = recv_exact(sock, length)
    return msgpack.unpackb(raw, raw=False, strict_map_key=False)


def send_msg(sock: socket.socket, obj: Dict[str, Any]) -> None:
    raw = msgpack.packb(obj, use_bin_type=True)
    sock.sendall(struct.pack(">I", len(raw)) + raw)


def terminate_pg(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=5)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait(timeout=3)
        except Exception:
            pass


def map_rust_action_to_megamek(
    context: str,
    rust_act: Dict[str, Any],
    mask: Dict[str, Any],
    width: int,
    entity_id_to_index: Dict[int, int],
    weapon_global_ids: Dict[int, List[int]],
) -> Dict[str, Any]:
    """Translate decoded `rust_sim` MacroAction JSON into `RLActionResponse` dict."""
    uid = int(rust_act.get("unit_id", -1))
    ent_idx = entity_id_to_index.get(uid, -1)
    kind = rust_act.get("kind", "pass")

    if context == "MOVEMENT_INFERENCE":
        valid_paths = mask.get("valid_paths") or []
        if not valid_paths:
            return {"selected_entity_id": ent_idx, "selected_path_index": -1}
        if kind != "move":
            # Choose stay-put (mp_used == 0) path for this unit if available
            for pm in valid_paths:
                if int(pm.get("source_entity_index", -1)) == ent_idx and int(pm.get("mp_used", 99)) == 0:
                    return {"selected_entity_id": ent_idx, "selected_path_index": int(pm["path_index"])}
            return {"selected_entity_id": int(valid_paths[0].get("source_entity_index", 0)), "selected_path_index": 0}

        want_dest = int(rust_act["dest_y"]) * width + int(rust_act["dest_x"])
        want_facing = int(rust_act["final_facing"]) % 6
        want_mode = str(rust_act.get("mode", "MOVE_NONE")).upper()
        want_jump = "JUMP" in want_mode
        want_run = "RUN" in want_mode

        best_pm = None
        best_cost = 1e9
        for pm in valid_paths:
            src_i = int(pm.get("source_entity_index", -1))
            d_idx = int(pm.get("dest_index", -1))
            df = int(pm.get("dest_facing", 0)) % 6
            is_j = bool(pm.get("is_jump", False))
            is_r = bool(pm.get("is_run", False))
            dx = (d_idx % width) - int(rust_act["dest_x"])
            dy = (d_idx // width) - int(rust_act["dest_y"])
            dist = abs(dx) + abs(dy)
            fdiff = min((df - want_facing) % 6, (want_facing - df) % 6)
            cost = (
                (0.0 if src_i == ent_idx else 1000.0)
                + (0.0 if d_idx == want_dest else 20.0 + 5.0 * dist)
                + 2.0 * fdiff
                + (0.0 if is_j == want_jump else 1.5)
                + (0.0 if is_r == want_run else 0.5)
            )
            if cost < best_cost:
                best_cost = cost
                best_pm = pm
        if best_pm is None:
            return {"selected_entity_id": ent_idx, "selected_path_index": 0}
        return {
            "selected_entity_id": int(best_pm.get("source_entity_index", ent_idx)),
            "selected_path_index": int(best_pm["path_index"]),
        }

    if context == "WEAPON_INFERENCE":
        if kind != "fire":
            sel = (mask.get("selectable_entities") or [ent_idx])[0]
            return {"selected_entity_id": int(ent_idx if ent_idx >= 0 else sel), "twist": 0, "attacks": []}
        twist = int(rust_act.get("twist", 0))
        g_wids = weapon_global_ids.get(uid) or weapon_global_ids.get(str(uid)) or []
        attacks_out: List[Dict[str, int]] = []

        # Validate every weapon assignment against live MegaMek mask for safety
        valid_pairs = set()
        for tm in mask.get("valid_twists") or []:
            if int(tm.get("source_entity_index", -1)) == ent_idx and int(tm.get("twist", 0)) == twist:
                for tgm in tm.get("valid_targets") or []:
                    t_idx = int(tgm.get("target_entity_index", -1))
                    for wm in tgm.get("valid_weapons") or []:
                        valid_pairs.add((t_idx, int(wm["weapon_id"])))

        for a in rust_act.get("attacks") or []:
            wi = int(a["weapon_idx"])
            tid = int(a["target_id"])
            t_idx = entity_id_to_index.get(tid, -1)
            if 0 <= wi < len(g_wids) and t_idx >= 0:
                gw = int(g_wids[wi])
                if not valid_pairs or (t_idx, gw) in valid_pairs:
                    attacks_out.append({"target_id": t_idx, "weapon_id": gw})
        return {"selected_entity_id": ent_idx, "twist": twist, "attacks": attacks_out}

    if context == "PHYSICAL_INFERENCE":
        if kind != "physical" or not rust_act.get("attack_type"):
            return {"selected_entity_id": ent_idx, "attack": None}
        tid = int(rust_act.get("target_id", -1))
        t_idx = entity_id_to_index.get(tid, -1)
        want = str(rust_act["attack_type"]).lower()
        for tgm in mask.get("valid_targets") or []:
            if int(tgm.get("source_entity_index", -1)) == ent_idx and int(tgm.get("target_entity_index", -1)) == t_idx:
                for pa in tgm.get("valid_attacks") or []:
                    nm = str(pa.get("name", "")).lower()
                    if (
                        ("kick" in want and "kick" in nm and (("left" in want) == ("left" in nm)))
                        or ("punch" in want and "punch" in nm and (("left" in want) == ("left" in nm)))
                        or ("push" in want and "push" in nm)
                    ):
                        return {
                            "selected_entity_id": ent_idx,
                            "attack": {"target_id": t_idx, "action_type": int(pa["action_type"])},
                        }
        return {"selected_entity_id": ent_idx, "attack": None}

    return {"selected_entity_id": ent_idx}


def run_single_match(
    p1_meks: str,
    p2_meks: str,
    server_port: int,
    profile: str,
    match_idx: int,
    timeout_sec: float = 180.0,
) -> Dict[str, Any]:
    listen_port = server_port + 1000
    mm_log_dir = Path(f"/tmp/mm_logs_princess_{match_idx}")
    mm_log_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["RL_SERVER_PORT"] = str(server_port)
    env["RL_INCLUDE_PARITY_STATE"] = "true"
    env["RL_DEBUG_TIMEOUT"] = "60000"
    env["MEGAMEK_OPTS"] = f"-DlogPath={mm_log_dir}"

    cmd = [
        str(MEGAMEK_BIN),
        "-rlexport",
        "-autogen",
        "-randomMap",
        "-p1meks",
        p1_meks,
        "-p2meks",
        p2_meks,
    ]
    log_path = Path(f"/tmp/mm_rust_bot_vs_princess_{match_idx}.log")
    log_f = log_path.open("w")
    proc = subprocess.Popen(
        cmd,
        cwd=str(MEGAMEK_DIR),
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    t0 = time.perf_counter()
    sock: Optional[socket.socket] = None
    turns = 0
    move_exact_matches = 0
    move_total = 0
    final_round = 0
    did_win: Optional[bool] = None
    last_rewards: Dict[str, Any] = {}
    errors: List[str] = []

    try:
        # Connect to RLBotClient socket
        while time.perf_counter() - t0 < 40.0:
            if proc.poll() is not None:
                raise RuntimeError(f"MegaMek exited early with code {proc.returncode}")
            try:
                s = socket.create_connection(("127.0.0.1", listen_port), timeout=2.0)
                s.settimeout(90.0)
                sock = s
                break
            except OSError:
                time.sleep(0.35)
        if sock is None:
            raise TimeoutError(f"Timed out waiting for RLBotClient on port {listen_port}")

        # Immediately nudge p2Bot's RLDataCollectionPrincess listener (listen_port + 1) so it doesn't stall 30s
        def _drain_p2():
            deadline = time.perf_counter() + 15.0
            while time.perf_counter() < deadline:
                try:
                    ps = socket.create_connection(("127.0.0.1", listen_port + 1), timeout=1.0)
                    ps.close()
                    return
                except OSError:
                    time.sleep(0.25)

        import threading
        threading.Thread(target=_drain_p2, daemon=True).start()

        width = 16
        height = 17
        hexes_json = "[]"

        while time.perf_counter() - t0 < timeout_sec:
            msg = recv_msg(sock)
            if msg.get("game_over"):
                did_win = bool(msg.get("win", False))
                last_rewards = msg.get("rewards") or {}
                break

            ctx = str(msg.get("context", ""))
            if ctx == "TOPOLOGY":
                width = int(msg["width"])
                height = int(msg["height"])
                hexes_json = json.dumps(msg.get("hex_nodes") or msg.get("hexes") or [])
                continue

            if ctx in ("START_GAME", "END_GAME", ""):
                continue

            if msg.get("rewards"):
                last_rewards = msg["rewards"]

            if ctx == "DEPLOYMENT":
                send_msg(sock, {"selected_entity_id": -1})
                continue

            parity = msg.get("parity_state") or {}
            final_round = max(final_round, int(parity.get("round", 0)))
            my_pid = int(msg.get("my_player_id", 0))
            entity_ids = [int(x) for x in (msg.get("entity_ids") or [])]
            entity_id_to_index = {eid: idx for idx, eid in enumerate(entity_ids) if eid >= 0}
            w_gids_raw = msg.get("weapon_global_ids") or {}
            weapon_global_ids = {int(k): [int(w) for w in v] for k, v in w_gids_raw.items()}
            mask = msg.get("mask") or {}
            sel_indices = [int(x) for x in (mask.get("selectable_entities") or [])]
            sel_ids = [entity_ids[i] for i in sel_indices if 0 <= i < len(entity_ids) and entity_ids[i] >= 0]

            # Build normalized units JSON compatible with `rust_sim::hydrate_unit`
            units_for_rust: List[Dict[str, Any]] = []
            for e in parity.get("entities") or []:
                if e.get("x") is None or e.get("y") is None:
                    continue
                if bool(e.get("destroyed", False)):
                    continue
                try:
                    mtf_p = resolve_mtf_path(e)
                except FileNotFoundError:
                    # Skip non-Mek entities such as auto-ejected pilots (`EjectedCrew`)
                    continue
                is_mine = int(e.get("owner_id", -1)) == my_pid
                is_done = bool(e.get("done", False))
                u_rec = dict(e)
                u_rec["mtf"] = mtf_p
                u_rec["player"] = 0 if is_mine else 1
                u_rec["team"] = 1 if is_mine else 2
                u_rec["has_moved_phase"] = is_done if ctx == "MOVEMENT_INFERENCE" else True
                u_rec["has_fired_phase"] = is_done if ctx == "WEAPON_INFERENCE" else False
                u_rec["has_physical_phase"] = is_done if ctx == "PHYSICAL_INFERENCE" else False
                units_for_rust.append(u_rec)

            if not any(u["player"] == 1 for u in units_for_rust):
                did_win = True
                break
            if not any(u["player"] == 0 for u in units_for_rust):
                did_win = False
                break

            pending_json = json.dumps(msg.get("pending_weapon_attacks") or [])
            try:
                rust_json = rust_sim.choose_bot_action_from_parity_json(
                    width,
                    height,
                    hexes_json,
                    json.dumps(units_for_rust),
                    ctx,
                    0,  # policy mapped to player 0
                    sel_ids,
                    pending_json,
                    0.0,
                    profile,
                    1000 + match_idx * 100 + turns,
                )
                rust_act = json.loads(rust_json)
            except Exception as ex:
                errors.append(f"turn {turns} ({ctx}): {ex}")
                rust_act = {"kind": "pass", "unit_id": sel_ids[0] if sel_ids else -1}

            resp = map_rust_action_to_megamek(
                ctx, rust_act, mask, width, entity_id_to_index, weapon_global_ids
            )
            if ctx == "MOVEMENT_INFERENCE" and rust_act.get("kind") == "move":
                move_total += 1
                pidx = resp.get("selected_path_index", -1)
                for pm in mask.get("valid_paths") or []:
                    if int(pm["path_index"]) == pidx:
                        want_dest = int(rust_act["dest_y"]) * width + int(rust_act["dest_x"])
                        if int(pm["dest_index"]) == want_dest and int(pm["dest_facing"]) % 6 == int(rust_act["final_facing"]) % 6:
                            move_exact_matches += 1
                        break

            send_msg(sock, resp)
            turns += 1
    except (EOFError, TimeoutError, socket.timeout) as ex:
        if not isinstance(ex, EOFError):
            errors.append(f"socket timeout at R{final_round} turn {turns}: {ex}")
    finally:
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass
        terminate_pg(proc)
        log_f.close()

    # Fallback: check surviving Mech BV if all Meks on one side were destroyed (only ejected crew left)
    if did_win is None and isinstance(last_rewards, dict):
        b1 = last_rewards.get("bv1")
        b2 = last_rewards.get("bv2")
        if b1 is not None and b2 is not None:
            if float(b1) > 0 and float(b2) <= 0:
                did_win = True
            elif float(b2) > 0 and float(b1) <= 0:
                did_win = False

    # Check fallback victory string in log if socket closed before END_GAME
    if did_win is None and log_path.exists():
        txt = log_path.read_text(errors="ignore")
        if "Victory! Winner: RL_Agent" in txt or "sendGameOver(true)" in txt:
            did_win = True
        elif "Victory! Winner: Princess_Beta" in txt or "sendGameOver(false)" in txt:
            did_win = False

    return {
        "match": match_idx,
        "p1_meks": p1_meks,
        "p2_meks": p2_meks,
        "win": did_win,
        "rounds": final_round,
        "turns": turns,
        "move_exact_rate": move_exact_matches / max(move_total, 1),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "rewards": last_rewards,
        "errors": errors[:3],
        "log": str(log_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate native Rust bot.rs against live MegaMek Princess")
    ap.add_argument("--matches", type=int, default=6)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--profile", choices=["princess", "legacy"], default="princess")
    ap.add_argument("--base-port", type=int, default=4600)
    ap.add_argument("--timeout", type=float, default=200.0)
    args = ap.parse_args()

    if not MEGAMEK_BIN.is_file():
        print(f"ERROR: {MEGAMEK_BIN} not found. Run `./gradlew :megamek:installDist` first.")
        sys.exit(1)

    def _mtfs(*names: str) -> str:
        return ",".join(str(_MEK_DIR / f"{n}.mtf") for n in names)

    matchups: List[Tuple[str, str, str]] = [
        ("HBK-4G + CN9-A mirror", _mtfs("Hunchback HBK-4G", "Centurion CN9-A"), _mtfs("Hunchback HBK-4G", "Centurion CN9-A")),
        ("WVR-6R + SHD-2H mirror", _mtfs("Wolverine WVR-6R", "Shadow Hawk SHD-2H"), _mtfs("Wolverine WVR-6R", "Shadow Hawk SHD-2H")),
        ("HBK-4G + WVR-6R vs CN9-A + SHD-2H", _mtfs("Hunchback HBK-4G", "Wolverine WVR-6R"), _mtfs("Centurion CN9-A", "Shadow Hawk SHD-2H")),
        ("CN9-A + SHD-2H vs HBK-4G + WVR-6R", _mtfs("Centurion CN9-A", "Shadow Hawk SHD-2H"), _mtfs("Hunchback HBK-4G", "Wolverine WVR-6R")),
        ("AWS-8Q + JR7-D mirror", _mtfs("Awesome AWS-8Q", "Jenner JR7-D"), _mtfs("Awesome AWS-8Q", "Jenner JR7-D")),
        ("WHM-6R + CPLT-C1 mirror", _mtfs("Warhammer WHM-6R", "Catapult CPLT-C1"), _mtfs("Warhammer WHM-6R", "Catapult CPLT-C1")),
    ]

    wins = losses = unfinished = 0
    print(
        f"=== Live MegaMek Gauntlet: rust-sim bot ({args.profile}) [P1] vs. MegaMek Princess [P2] "
        f"({args.matches} 2v2 matches, {args.workers} parallel JVM(s)) ===",
        flush=True,
    )
    labels: Dict[int, str] = {}
    results: List[Dict[str, Any]] = []
    try:
        for i in range(args.matches):
            lbl, p1m, p2m = matchups[i % len(matchups)]
            labels[i + 1] = lbl
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [
                pool.submit(
                    run_single_match,
                    matchups[i % len(matchups)][1],
                    matchups[i % len(matchups)][2],
                    args.base_port + i * 4,
                    args.profile,
                    i + 1,
                    args.timeout,
                )
                for i in range(args.matches)
            ]
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                tag = "WIN" if res["win"] is True else ("LOSS" if res["win"] is False else "UNFINISHED")
                if res["win"] is True:
                    wins += 1
                elif res["win"] is False:
                    losses += 1
                else:
                    unfinished += 1
                rw = res.get("rewards") or {}
                bv_str = ""
                if "bv1" in rw and "bv2" in rw:
                    bv_str = f" | BV {int(rw['bv1'])} vs {int(rw['bv2'])}"
                elif "team1_bv" in rw and "team2_bv" in rw:
                    bv_str = f" | BV {int(rw['team1_bv'])} vs {int(rw['team2_bv'])}"
                elif isinstance(rw, dict) and ("current_bv1" in rw or "p1_bv" in rw):
                    b1 = rw.get("current_bv1", rw.get("p1_bv", 0))
                    b2 = rw.get("current_bv2", rw.get("p2_bv", 0))
                    bv_str = f" | BV {int(b1)} vs {int(b2)}"
                elif isinstance(rw, dict) and rw:
                    bv_str = f" | rw_keys={list(rw.keys())[:4]}"
                print(
                    f"  Match {res['match']}/{args.matches}: {tag:10s} | R{res['rounds']:2d} ({res['turns']:3d} turns, {res['elapsed_sec']:5.1f}s) | "
                    f"MoveExact={res['move_exact_rate']:.0%}{bv_str} | {labels[res['match']]}"
                    + (f" | errs={len(res['errors'])}" if res["errors"] else ""),
                    flush=True,
                )
                if res["errors"]:
                    for e in res["errors"]:
                        print(f"    err: {e}", flush=True)
    finally:
        pass

    decided = wins + losses
    wr = wins / max(decided, 1)
    print(f"=== Summary: W={wins} L={losses} Unfinished={unfinished} | Decided WinRate={wr:.1%} ===", flush=True)


if __name__ == "__main__":
    main()
