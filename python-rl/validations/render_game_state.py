import os
import sys
import torch
import json
import math
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from state_parser import StateParser

def generate_interactive_html(traj_paths, output_path="render.html"):
    if isinstance(traj_paths, str):
        traj_paths = [traj_paths]
        
    traj_paths.sort(key=os.path.getctime)
    
    topology = {}
    steps = []
    
    for tp in traj_paths:
        if not os.path.exists(tp):
            print(f"File not found: {tp}")
            continue
            
        print(f"Loading trajectory chunk: {tp}")
        traj_data = torch.load(tp, map_location='cpu', weights_only=False)
        
        if not topology:
            topology = traj_data.get("topology_payload") or traj_data.get("topology") or {}
            
        steps.extend(traj_data.get("steps") or traj_data.get("trajectory") or [])
    
    if not steps:
        print("No steps found in any trajectory chunk.")
        return
        
    json_data = {
        "topology": topology,
        "steps": []
    }
    
    parser = StateParser()
    parser.handle_topology(topology)
    
    all_reports = []
    total_reward = 0.0
    for s in steps:
        if isinstance(s, dict) and "raw_payload" in s:
            raw = s.get("raw_payload", {})
            reward = float(s.get("reward", 0.0))
            action_dict = s.get("action_dict", {})
        else:
            raw = s if isinstance(s, dict) else {}
            rew_field = raw.get("rewards", 0.0)
            reward = float(sum(rew_field.values())) if isinstance(rew_field, dict) else float(raw.get("reward", 0.0))
            action_dict = raw.get("target_action") or raw.get("mask", {}).get("target_action") or {}
            if "selected_entity_index" in action_dict and "selected_entity_id" not in action_dict:
                action_dict = dict(action_dict)
                action_dict["selected_entity_id"] = action_dict["selected_entity_index"]
            if "torso_twist" in action_dict and "twist" not in action_dict:
                action_dict = dict(action_dict)
                action_dict["twist"] = action_dict["torso_twist"]
            if isinstance(action_dict.get("attacks"), list):
                norm_attacks = []
                for att in action_dict["attacks"]:
                    if isinstance(att, dict):
                        att_copy = dict(att)
                        if "target_entity_index" in att_copy and "target_id" not in att_copy:
                            att_copy["target_id"] = att_copy["target_entity_index"]
                        norm_attacks.append(att_copy)
                action_dict = dict(action_dict)
                action_dict["attacks"] = norm_attacks

        state = raw.get("state", {})
        total_reward += reward
        
        reports = raw.get("reports", [])
        all_reports.extend(reports)
        clean_action = {}
        for k, v in action_dict.items():
            if torch.is_tensor(v):
                clean_action[k] = v.item() if v.numel() == 1 else v.tolist()
            else:
                clean_action[k] = v
                
        hetero_info = {}
        try:
            state_graph, _ = parser.parse_to_heterodata(raw)
            node_types = {}
            for ntype in state_graph.node_types:
                if state_graph[ntype].x is not None:
                    node_types[ntype] = list(state_graph[ntype].x.shape)
            edge_types = {}
            for etype in state_graph.edge_types:
                if state_graph[etype].edge_index is not None:
                    edge_types[str(etype)] = list(state_graph[etype].edge_index.shape)
            hetero_info = {"node_types": node_types, "edge_types": edge_types}
        except Exception as e:
            hetero_info = {"error": str(e)}
                
        step_dict = {
            "context": raw.get("context", "UNKNOWN"),
            "action": clean_action,
            "reward": reward,
            "total_reward": total_reward,
            "reports": raw.get("reports", []),
            "entities": state.get("entities", []),
            "unit_positions": state.get("unit_positions", []),
            "weapons": state.get("weapons", []),
            "los_threats": state.get("los_threat_edges", []),
            "los_targets": state.get("los_target_edges", []),
            "movement_threats": state.get("movement_threat_edges", []),
            "move_tmm_0": state.get("move_type_tmm_0_edges", []),
            "move_tmm_1": state.get("move_type_tmm_1_edges", []),
            "move_tmm_2": state.get("move_type_tmm_2_edges", []),
            "move_tmm_3": state.get("move_type_tmm_3_edges", []),
            "move_tmm_4": state.get("move_type_tmm_4_edges", []),
            "partial_covers": state.get("partial_cover_edges", []),
            "entities_meta": state.get("entities_meta", []),
            "mask": raw.get("mask", {}),
            "state_info": {
                "phase": state.get("phase_main", "UNKNOWN"),
                "round": state.get("round_number", 0),
                "turn": state.get("turn_number", 0)
            },
            "hetero_info": hetero_info
        }
        print(f"Step {len(json_data['steps'])} context: {step_dict['context']} TMM0 edges: {len(step_dict['move_tmm_0'])} TMM1 edges: {len(step_dict['move_tmm_1'])} los_threats: {len(step_dict['los_threats'])} movement_threats: {len(step_dict['movement_threats'])}")
        json_data["steps"].append(step_dict)
        
    json_data["all_reports"] = all_reports
    json_string = json.dumps(json_data)
    
    html_content = f"""<!DOCTYPE html>
<html>
<head>
    <title>MegaMek Trajectory Viewer</title>
    <style>
        body {{ font-family: sans-serif; display: flex; flex-direction: column; height: 100vh; margin: 0; background: #1e1e1e; color: #ddd; }}
        #header {{ background: #333; padding: 10px; display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #444; }}
        #main {{ display: flex; flex: 1; overflow: hidden; }}
        #map-container {{ flex: 1; overflow: auto; position: relative; background: #2a2a2a; padding: 20px; }}
        #sidebar {{ width: 350px; background: #333; display: flex; flex-direction: column; border-left: 1px solid #444; }}
        .panel {{ padding: 10px; border-bottom: 1px solid #444; }}
        .panel-title {{ font-weight: bold; margin-bottom: 5px; color: #fff; border-bottom: 1px solid #555; padding-bottom: 3px; }}
        #reports-panel {{ flex: 1; overflow-y: auto; font-size: 0.85em; padding: 10px; }}
        .report-line {{ padding: 2px 0; border-bottom: 1px solid #3a3a3a; white-space: pre-wrap; font-family: monospace; font-size: 0.95em; }}
        button {{ background: #555; color: white; border: none; padding: 5px 15px; cursor: pointer; }}
        button:hover {{ background: #666; }}
        button:disabled {{ background: #444; color: #777; cursor: not-allowed; }}
        
        svg {{ background: #222; }}
        .hex {{ stroke: #444; stroke-width: 1; transition: fill 0.2s; }}
        .hex-woods {{ fill: #2d5a27; }}
        .hex-water {{ fill: #1c5277; }}
        .hex-swamp {{ fill: #4a345a; }}
        .hex-clear {{ fill: #3a3a3a; }}
        .hex-impassable {{ fill: #111; }}
        .unit {{ stroke: #fff; stroke-width: 1.5; cursor: pointer; }}
        .unit-friendly {{ fill: #2b70c9; }}
        .unit-enemy {{ fill: #c92b2b; }}
        .unit-text {{ fill: white; font-size: 10px; font-weight: bold; text-anchor: middle; dominant-baseline: central; pointer-events: none; }}
        .facing-line {{ stroke: yellow; stroke-width: 2; pointer-events: none; }}
        .los-threat {{ stroke: orange; stroke-width: 2; stroke-dasharray: 4; }}
        .los-target {{ stroke: red; stroke-width: 3; }}
        .move-threat {{ stroke: #c92b2b; stroke-width: 2; stroke-dasharray: 3; opacity: 0.7; }}
        .move-tmm-0 {{ stroke: #555; stroke-width: 2; stroke-dasharray: 2; opacity: 0.8; }}
        .move-tmm-1 {{ stroke: #2b70c9; stroke-width: 2; stroke-dasharray: 2; opacity: 0.8; }}
        .move-tmm-2 {{ stroke: #2bc970; stroke-width: 2; stroke-dasharray: 2; opacity: 0.8; }}
        .move-tmm-3 {{ stroke: #c9a72b; stroke-width: 2; stroke-dasharray: 2; opacity: 0.8; }}
        .move-tmm-4 {{ stroke: #c9522b; stroke-width: 2; stroke-dasharray: 2; opacity: 0.8; }}
        .legend-item {{ cursor: pointer; user-select: none; }}
        .legend-item:hover {{ background: #444; }}
        .legend-item.disabled {{ opacity: 0.3; }}
        
        table {{ width: 100%; border-collapse: collapse; font-size: 0.9em; }}
        th, td {{ text-align: left; padding: 2px 5px; border-bottom: 1px solid #444; }}
        th {{ color: #aaa; font-weight: normal; }}
    </style>
</head>
<body>
    <div id="header">
        <div>
            <h2 style="margin: 0; font-size: 1.2em;">MegaMek Trajectory Viewer</h2>
        </div>
        <div>
            <button id="btn-prev">Prev</button>
            <span id="step-label" style="margin: 0 15px; font-weight: bold;">Step 0 / 0</span>
            <button id="btn-next">Next</button>
        </div>
    </div>
    <div id="main">
        <div id="map-container">
            <svg id="map" width="100%" height="100%"></svg>
        </div>
        <div id="sidebar">
            <div class="panel">
                <div class="panel-title">Context</div>
                <div style="margin-bottom: 5px;">Context: <strong id="meta-context"></strong></div>
                <div style="color: #bbccff; margin-bottom: 5px; font-size: 0.9em;">Action: <span id="meta-action"></span></div>
                <div style="color: #88ff88;">Step Reward: <span id="meta-reward"></span></div>
                <div style="color: #88ff88;">Total Reward: <span id="meta-total-reward"></span></div>
            </div>
            <div class="panel" id="entity-panel" style="display: none;">
                <div class="panel-title">Selected Unit</div>
                <div id="entity-details"></div>
            </div>
            <div class="panel">
                <div class="panel-title">Data Inspector</div>
                <button onclick="document.getElementById('hetero-modal').style.display='block'" style="width: 100%; margin-bottom: 5px; padding: 5px; background: #333; color: white; border: 1px solid #555; cursor: pointer;">View HeteroData Structure</button>
                <button onclick="document.getElementById('mask-modal').style.display='block'" style="width: 100%; padding: 5px; background: #333; color: white; border: 1px solid #555; cursor: pointer;">View Action Mask</button>
            </div>
            <div class="panel" style="padding-bottom: 5px;">
                <div class="panel-title">Legend</div>
                <div style="font-size: 0.85em;">
                    <div class="legend-item" onclick="toggleEdge('los-target')"><span style="color:#ff4f4f; font-weight:bold;">&#x2501;&#x2501;&#x2501;</span> LOS Target</div>
                    <div class="legend-item"><span style="color:#ff3333; font-weight:bold; letter-spacing: -2px;">- - -</span> Weapon Attack</div>
                    <div class="legend-item" onclick="toggleEdge('los-threat')"><span style="color:orange; font-weight:bold;">- - -</span> LOS Threat</div>
                    <div class="legend-item" onclick="toggleEdge('move-threat')"><span style="color:#c92b2b; font-weight:bold;">- &nbsp;- &nbsp;-</span> Movement Threat</div>
                    <div class="legend-item" onclick="toggleEdge('move-tmm-0')"><span style="color:#555; font-weight:bold;">- - -</span> Move TMM 0</div>
                    <div class="legend-item" onclick="toggleEdge('move-tmm-1')"><span style="color:#2b70c9; font-weight:bold;">- - -</span> Move TMM 1</div>
                    <div class="legend-item" onclick="toggleEdge('move-tmm-2')"><span style="color:#2bc970; font-weight:bold;">- - -</span> Move TMM 2</div>
                    <div class="legend-item" onclick="toggleEdge('move-tmm-3')"><span style="color:#c9a72b; font-weight:bold;">- - -</span> Move TMM 3</div>
                    <div class="legend-item" onclick="toggleEdge('move-tmm-4')"><span style="color:#c9522b; font-weight:bold;">- - -</span> Move TMM 4</div>
                    <div class="legend-item" onclick="toggleEdge('partial-cover')"><span style="color:#a04fff; font-weight:bold;">. . .</span> Partial Cover</div>
                </div>
                <div class="panel-title" style="margin-top: 10px; border: none;">Hexes</div>
                <div style="font-size: 0.85em;">
                    <span style="display:inline-block; width:12px; height:12px; background:#3a3a3a; margin-right:5px;"></span> Clear<br>
                    <span style="display:inline-block; width:12px; height:12px; background:#2d5a27; margin-right:5px;"></span> Woods<br>
                    <span style="display:inline-block; width:12px; height:12px; background:#1c5277; margin-right:5px;"></span> Water<br>
                    <span style="display:inline-block; width:12px; height:12px; background:#4a345a; margin-right:5px;"></span> Swamp<br>
                    <span style="display:inline-block; width:12px; height:12px; background:#111; margin-right:5px;"></span> Impassable
                </div>
            </div>
            <div class="panel-title" style="padding: 10px 10px 0 10px; border: none; display: flex; justify-content: space-between; align-items: center;">
                <span>Game Reports</span>
                <label style="font-size: 0.75em; font-weight: normal; color: #aaa; cursor: pointer;">
                    <input type="checkbox" id="toggle-full-reports" onchange="renderReportsPanel()"> Full Match Log
                </label>
            </div>
            <div id="reports-panel"></div>
        </div>
    </div>
    
    <div id="hetero-modal" style="display:none; position:fixed; top:10%; left:10%; width:80%; height:80%; background:#1e1e1e; border:1px solid #666; z-index:100; overflow:auto; padding:20px; box-shadow: 0 0 20px rgba(0,0,0,0.8);">
        <h3 style="margin-top:0;">HeteroData Structure</h3>
        <button onclick="document.getElementById('hetero-modal').style.display='none'" style="position:absolute; top:20px; right:20px; padding: 5px 10px; background: #333; color: white; border: 1px solid #555; cursor: pointer;">Close</button>
        <pre id="hetero-content" style="white-space: pre-wrap; font-size: 0.9em; background: #111; padding: 15px; border: 1px solid #333;"></pre>
    </div>
    
    <div id="mask-modal" style="display:none; position:fixed; top:10%; left:10%; width:80%; height:80%; background:#1e1e1e; border:1px solid #666; z-index:100; overflow:auto; padding:20px; box-shadow: 0 0 20px rgba(0,0,0,0.8);">
        <h3 style="margin-top:0;">Action Mask</h3>
        <button onclick="document.getElementById('mask-modal').style.display='none'" style="position:absolute; top:20px; right:20px; padding: 5px 10px; background: #333; color: white; border: 1px solid #555; cursor: pointer;">Close</button>
        <pre id="mask-content" style="white-space: pre-wrap; font-size: 0.9em; background: #111; padding: 15px; border: 1px solid #333;"></pre>
    </div>
    
    <script>
        const traj = {json_string};
        const width = traj.topology.width || 16;
        const height = traj.topology.height || 16;
        const hexes = traj.topology.hex_nodes || [];
        const steps = traj.steps || [];
        
        const repPanel = document.getElementById("reports-panel");
        function renderReportsPanel() {{
            if (!repPanel) return;
            const showFull = document.getElementById("toggle-full-reports") && document.getElementById("toggle-full-reports").checked;
            const stepData = steps[currentStep] || {{}};
            const list = showFull ? (traj.all_reports || []) : (stepData.reports || []);
            repPanel.innerHTML = (list && list.length > 0) ?
                list.map(r => `<div class="report-line">${{r}}</div>`).join('') :
                '<div style="color: #666; font-style: italic;">No reports on this step (check Full Match Log to view all)</div>';
            repPanel.scrollTop = repPanel.scrollHeight;
        }}
        
        const HEX_SIZE = 30;
        const HEX_WIDTH = HEX_SIZE * 2;
        const HEX_HEIGHT = HEX_SIZE * 1.732;
        const SVG_PAD = 50;
        
        let currentStep = 0;
        let selectedUnitIdx = -1;
        
        let edgeVisibility = {{
            'los-target': true,
            'los-threat': true,
            'move-threat': true,
            'move-tmm-0': true,
            'move-tmm-1': true,
            'move-tmm-2': true,
            'move-tmm-3': true,
            'move-tmm-4': true,
            'partial-cover': true
        }};
        
        function toggleEdge(className) {{
            edgeVisibility[className] = !edgeVisibility[className];
            renderStep();
            document.querySelectorAll('.legend-item').forEach(el => {{
                if (el.getAttribute('onclick').includes(className)) {{
                    if (edgeVisibility[className]) el.classList.remove('disabled');
                    else el.classList.add('disabled');
                }}
            }});
        }}
        
        const svg = document.getElementById("map");
        
        function initSvg() {{
            const totalW = width * HEX_WIDTH * 0.75 + HEX_WIDTH * 0.25 + SVG_PAD*2;
            const totalH = height * HEX_HEIGHT + HEX_HEIGHT * 0.5 + SVG_PAD*2;
            svg.setAttribute("viewBox", `0 0 ${{totalW}} ${{totalH}}`);
        }}
        
        function drawHexGrid() {{
            svg.innerHTML = '';
            
            for(let y=0; y<height; y++) {{
                for(let x=0; x<width; x++) {{
                    let idx = y * width + x;
                    let hexFeat = hexes[idx] || Array(16).fill(0);
                    // v2.1: 0:elev/10, 1:rel_elev, 2:woods/2, 3:water/4, 4:rough, 5:pavement, 6:road, 7:rubble, 8:building, 9:swamp
                    let className = "hex hex-clear";
                    if (hexFeat[2] > 0) className = "hex hex-woods";
                    else if (hexFeat[3] > 0) className = "hex hex-water";
                    else if (hexFeat[9] > 0) className = "hex hex-swamp";
                    
                    let px = SVG_PAD + x * HEX_WIDTH * 0.75;
                    let py = SVG_PAD + y * HEX_HEIGHT + (x % 2 !== 0 ? HEX_HEIGHT/2 : 0);
                    
                    let points = [];
                    for(let i=0; i<6; i++) {{
                        let angle_rad = i * Math.PI / 3;
                        points.push(`${{px + HEX_SIZE * Math.cos(angle_rad)}},${{py + HEX_SIZE * Math.sin(angle_rad)}}`);
                    }}
                    
                    let poly = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
                    poly.setAttribute("points", points.join(" "));
                    poly.setAttribute("class", className);
                    svg.appendChild(poly);
                    
                    let elevInt = Math.round((hexFeat[0] || 0) * 10);
                    if (elevInt !== 0) {{
                        let txt = document.createElementNS("http://www.w3.org/2000/svg", "text");
                        txt.setAttribute("x", px);
                        txt.setAttribute("y", py - HEX_SIZE/2 + 5);
                        txt.setAttribute("fill", "#888");
                        txt.setAttribute("font-size", "10");
                        txt.setAttribute("text-anchor", "middle");
                        txt.textContent = elevInt;
                        svg.appendChild(txt);
                    }}
                }}
            }}
        }}
        
        function getUnitXY(stepData, idx) {{
            if (stepData.unit_positions && stepData.unit_positions[idx]) {{
                return stepData.unit_positions[idx];
            }}
            const u = stepData.entities && stepData.entities[idx];
            if (!u) return [-1, -1];
            return [
                Math.round(((u[1] + 1.0) * 0.5) * Math.max(width - 1, 1)),
                Math.round(((u[2] + 1.0) * 0.5) * Math.max(height - 1, 1))
            ];
        }}
        
        function getPxPy(x, y) {{
            let px = SVG_PAD + x * HEX_WIDTH * 0.75;
            let py = SVG_PAD + y * HEX_HEIGHT + (x % 2 !== 0 ? HEX_HEIGHT/2 : 0);
            return [px, py];
        }}
        
        function renderStep() {{
            document.getElementById("step-label").innerText = `Step ${{currentStep}} / ${{steps.length - 1}}`;
            document.getElementById("btn-prev").disabled = currentStep === 0;
            document.getElementById("btn-next").disabled = currentStep === steps.length - 1;
            
            const stepData = steps[currentStep];
            if (!stepData) return;
            
            document.getElementById("hetero-content").innerText = JSON.stringify(stepData.hetero_info, null, 2);
            document.getElementById("mask-content").innerText = JSON.stringify(stepData.mask, null, 2);
            
            let phaseInfo = stepData.state_info ? `${{stepData.state_info.phase}} (Round ${{stepData.state_info.round}}, Turn ${{stepData.state_info.turn}})` : "UNKNOWN";
            document.getElementById("meta-context").innerText = `${{stepData.context}} | Phase: ${{phaseInfo}}`;
            
            let actionHtml = '';
            
            // Helper function to resolve entity names from ID or index
            let getEntityName = (idOrIdx) => {{
                if (stepData.entities_meta) {{
                    // 1. Try treating it as an index
                    if (idOrIdx >= 0 && idOrIdx < stepData.entities_meta.length) {{
                        if (stepData.entities_meta[idOrIdx]) {{
                            return stepData.entities_meta[idOrIdx].name;
                        }}
                    }}
                    // 2. Try treating it as a megamek entity ID
                    let meta = stepData.entities_meta.find(m => m && m.id === idOrIdx);
                    if (meta) {{
                        return meta.name;
                    }}
                }}
                return `Unit ${{idOrIdx}}`;
            }};
            
            // Helper function to get weapon name (fixed to search in valid_twists too)
            let getWeaponName = (tgtId, wpnId) => {{
                if (stepData.mask) {{
                    if (stepData.mask.valid_targets) {{
                        for (let t of stepData.mask.valid_targets) {{
                            if (t.target_entity_index === tgtId || t.target_entity_id === tgtId || t.target_id === tgtId) {{
                                for (let w of t.valid_weapons) {{
                                    if (w.weapon_id === wpnId) return w.weapon_name;
                                }}
                            }}
                        }}
                    }}
                    if (stepData.mask.valid_twists) {{
                        for (let twist of stepData.mask.valid_twists) {{
                            if (twist.valid_targets) {{
                                for (let t of twist.valid_targets) {{
                                    if (t.target_entity_index === tgtId || t.target_entity_id === tgtId || t.target_id === tgtId) {{
                                        for (let w of t.valid_weapons) {{
                                            if (w.weapon_id === wpnId) return w.weapon_name;
                                        }}
                                    }}
                                }}
                            }}
                        }}
                    }}
                }}
                return `Weapon ${{wpnId}}`;
            }};

            // Helper to get physical action name
            let getPhysicalActionName = (tgtId, actionType) => {{
                if (stepData.mask && stepData.mask.valid_targets) {{
                    for (let t of stepData.mask.valid_targets) {{
                        if (t.target_entity_index === tgtId || t.target_entity_id === tgtId || t.target_id === tgtId) {{
                            if (t.valid_attacks) {{
                                for (let a of t.valid_attacks) {{
                                    if (a.action_type === actionType) return a.name;
                                }}
                            }}
                        }}
                    }}
                }}
                if (actionType === 0) return "Punch (Left)";
                if (actionType === 1) return "Punch (Right)";
                if (actionType === 2) return "Kick";
                if (actionType === 3) return "Weapon Club";
                return `Physical Action ${{actionType}}`;
            }};

            // Determine if there is any action declared
            let actionData = stepData.action || {{}};
            let isActionEmpty = Object.keys(actionData).length === 0 || 
                (actionData.selected_path_index === undefined && 
                 actionData.attacks === undefined && 
                 actionData.twist === undefined && 
                 actionData.attack === undefined);
            
            if (isActionEmpty) {{
                actionHtml = `<div style="color: #888; font-style: italic;">No action declared (or skipped)</div>`;
            }} else {{
                let actionParts = [];
                
                // 1. MOVEMENT ACTION
                if (actionData.selected_path_index !== undefined && stepData.mask && stepData.mask.valid_paths) {{
                    let p = stepData.mask.valid_paths[actionData.selected_path_index];
                    if (p) {{
                        let unitName = getEntityName(p.source_entity_index);
                        let hx = p.dest_index % width;
                        let hy = Math.floor(p.dest_index / width);
                        let moveType = "moved";
                        let badgeColor = "#555";
                        if (p.is_jump) {{ moveType = "jumped"; badgeColor = "#a04fff"; }}
                        else if (p.is_run) {{ moveType = "ran"; badgeColor = "#c9522b"; }}
                        else if (p.is_walk) {{ moveType = "walked"; badgeColor = "#2b70c9"; }}
                        
                        let optStr = "";
                        if (p.has_masc) optStr += " +MASC";
                        if (p.has_supercharger) optStr += " +Supercharger";
                        
                        actionParts.push(`
                            <div style="margin-bottom: 5px;">
                                <strong>${{unitName}}</strong> <span style="background: ${{badgeColor}}; padding: 1px 5px; border-radius: 3px; font-size: 0.8em; color: #fff; font-weight: bold;">${{moveType.toUpperCase()}}</span>
                                to Hex <strong>(${{hx}}, ${{hy}})</strong> using <strong>${{p.mp_used}} MP</strong> (Facing: ${{p.dest_facing}}${{optStr}})
                            </div>
                        `);
                    }} else {{
                        actionParts.push(`<div style="margin-bottom: 5px;">Movement Path Index: ${{actionData.selected_path_index}}</div>`);
                    }}
                }}
                
                // 2. WEAPON ATTACKS / TWISTS
                if (stepData.context && stepData.context.startsWith("WEAPON")) {{
                    let activeId = actionData.selected_entity_id;
                    if (activeId === undefined && stepData.mask) activeId = stepData.mask.active_entity;
                    let activeName = activeId !== undefined ? getEntityName(activeId) : "Active Unit";
                    
                    // Twist
                    if (actionData.twist !== undefined && actionData.twist !== 0) {{
                        let twistDir = actionData.twist > 0 ? "Right" : "Left";
                        actionParts.push(`
                            <div style="color: #ffff88; margin-bottom: 5px;">
                                <strong>${{activeName}}</strong> torso-twisted <strong>${{twistDir}}</strong>
                            </div>
                        `);
                    }}
                    
                    // Attacks
                    if (actionData.attacks && actionData.attacks.length > 0) {{
                        let attackList = [];
                        actionData.attacks.forEach(att => {{
                            let tgtName = getEntityName(att.target_id);
                            let wpnName = getWeaponName(att.target_id, att.weapon_id);
                            attackList.push(`<li><strong>${{wpnName}}</strong> &rarr; <span style="color: #ffaa88;">${{tgtName}}</span></li>`);
                        }});
                        actionParts.push(`
                            <div style="margin-top: 5px;">
                                <strong>${{activeName}}</strong> declared attacks:
                                <ul style="margin: 2px 0; padding-left: 20px; color: #ffccbb;">
                                    ${{attackList.join('')}}
                                </ul>
                            </div>
                        `);
                    }} else if (actionData.attacks !== undefined) {{
                        actionParts.push(`
                            <div style="color: #aaa; margin-top: 2px;">
                                <strong>${{activeName}}</strong> declared no weapon attacks.
                            </div>
                        `);
                    }}
                }}
                
                // 3. PHYSICAL ATTACKS
                if (stepData.context && stepData.context.startsWith("PHYSICAL")) {{
                    let activeId = actionData.selected_entity_id;
                    if (activeId === undefined && stepData.mask) activeId = stepData.mask.active_entity;
                    let activeName = activeId !== undefined ? getEntityName(activeId) : "Active Unit";
                    
                    if (actionData.attack && actionData.attack.target_id !== undefined && actionData.attack.target_id !== -1) {{
                        let att = actionData.attack;
                        let tgtName = getEntityName(att.target_id);
                        let physName = getPhysicalActionName(att.target_id, att.action_type);
                        
                        actionParts.push(`
                            <div style="margin-top: 5px;">
                                <strong>${{activeName}}</strong> executed <span style="color: #ffaa88; font-weight: bold;">${{physName}}</span> &rarr; <strong>${{tgtName}}</strong>
                            </div>
                        `);
                    }} else if (actionData.attack !== undefined) {{
                        actionParts.push(`
                            <div style="color: #aaa; margin-top: 2px;">
                                <strong>${{activeName}}</strong> declared no physical attacks.
                            </div>
                        `);
                    }}
                }}
                
                // Fallback / debug JSON if nothing rendered
                if (actionParts.length === 0) {{
                    actionParts.push(`<div style="word-wrap: break-word; font-family: monospace; font-size: 0.85em;">${{JSON.stringify(actionData)}}</div>`);
                }}
                
                actionHtml = actionParts.join('');
            }}
            
            document.getElementById("meta-action").innerHTML = actionHtml;
            document.getElementById("meta-reward").innerText = stepData.reward.toFixed(4);
            document.getElementById("meta-total-reward").innerText = stepData.total_reward.toFixed(4);
            
            renderReportsPanel();
            
            drawHexGrid();
            
            if (stepData.context && stepData.context.startsWith("MOVEMENT")) {{
                const drawEdgeToHex = (edges, className) => {{
                    if (!edgeVisibility[className]) return;
                    if (!edges) return;
                    edges.forEach(t => {{
                        if (selectedUnitIdx !== -1 && t[0] !== selectedUnitIdx) return;
                        let u = stepData.entities[t[0]];
                        if (!u) return;
                        let uXY = getUnitXY(stepData, t[0]);
                        let uPos = getPxPy(uXY[0], uXY[1]);
                        let hx = t[1] % width;
                        let hy = Math.floor(t[1] / width);
                        let hPos = getPxPy(hx, hy);
                        let line = document.createElementNS("http://www.w3.org/2000/svg", "line");
                        line.setAttribute("x1", uPos[0]); line.setAttribute("y1", uPos[1]);
                        line.setAttribute("x2", hPos[0]); line.setAttribute("y2", hPos[1]);
                        line.setAttribute("class", className);
                        svg.appendChild(line);
                    }});
                }};
                drawEdgeToHex(stepData.los_threats, "los-threat");
                drawEdgeToHex(stepData.movement_threats, "move-threat");
                drawEdgeToHex(stepData.move_tmm_0, "move-tmm-0");
                drawEdgeToHex(stepData.move_tmm_1, "move-tmm-1");
                drawEdgeToHex(stepData.move_tmm_2, "move-tmm-2");
                drawEdgeToHex(stepData.move_tmm_3, "move-tmm-3");
                drawEdgeToHex(stepData.move_tmm_4, "move-tmm-4");
            }}
            
            if (stepData.los_targets && edgeVisibility['los-target']) {{
                stepData.los_targets.forEach(t => {{
                    if (selectedUnitIdx !== -1 && t[0] !== selectedUnitIdx && t[1] !== selectedUnitIdx) return;
                    let u1 = stepData.entities[t[0]];
                    let u2 = stepData.entities[t[1]];
                    if(!u1 || !u2) return;
                    let uXY1 = getUnitXY(stepData, t[0]);
                    let uXY2 = getUnitXY(stepData, t[1]);
                    let uPos1 = getPxPy(uXY1[0], uXY1[1]);
                    let uPos2 = getPxPy(uXY2[0], uXY2[1]);
                    
                    let line = document.createElementNS("http://www.w3.org/2000/svg", "line");
                    line.setAttribute("x1", uPos1[0]); line.setAttribute("y1", uPos1[1]);
                    line.setAttribute("x2", uPos2[0]); line.setAttribute("y2", uPos2[1]);
                    line.setAttribute("class", "los-target");
                    svg.appendChild(line);
                }});
            }}
            
            if (stepData.entities) {{
                stepData.entities.forEach((u, i) => {{
                    let uXY = getUnitXY(stepData, i);
                    if (uXY[0] < 0 || uXY[1] < 0 || u[19] > 0.5) return; // Not on board or destroyed
                    let isFriendly = u[0] > 0.5;
                    let pos = getPxPy(uXY[0], uXY[1]);
                    
                    let g = document.createElementNS("http://www.w3.org/2000/svg", "g");
                    
                    let circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
                    circle.setAttribute("cx", pos[0]);
                    circle.setAttribute("cy", pos[1]);
                    circle.setAttribute("r", 14);
                    circle.setAttribute("class", isFriendly ? "unit unit-friendly" : "unit unit-enemy");
                    
                    if (selectedUnitIdx === i) {{
                        circle.setAttribute("stroke", "yellow");
                        circle.setAttribute("stroke-width", "3");
                    }}
                    
                    circle.onclick = () => {{
                        selectedUnitIdx = selectedUnitIdx === i ? -1 : i;
                        updateEntityPanel();
                        renderStep();
                    }};
                    g.appendChild(circle);
                    
                    let sinF = u[3];
                    let cosF = u[4];
                    let fLen = 22;
                    let line = document.createElementNS("http://www.w3.org/2000/svg", "line");
                    line.setAttribute("x1", pos[0]); line.setAttribute("y1", pos[1]);
                    line.setAttribute("x2", pos[0] + sinF * fLen); line.setAttribute("y2", pos[1] - cosF * fLen); 
                    line.setAttribute("class", "facing-line");
                    g.appendChild(line);
                    
                    let txt = document.createElementNS("http://www.w3.org/2000/svg", "text");
                    txt.setAttribute("x", pos[0]);
                    txt.setAttribute("y", pos[1]);
                    txt.setAttribute("class", "unit-text");
                    txt.textContent = i;
                    g.appendChild(txt);
                    
                    svg.appendChild(g);
                }});
            }}
            
            // Draw Weapon Attack Lasers and Torso Twists
            if ((stepData.context === "WEAPON_INFERENCE" || stepData.context === "WEAPON_BC") && stepData.action) {{
                let activeId = stepData.action.selected_entity_id;
                if (activeId === undefined && stepData.mask) activeId = stepData.mask.active_entity;
                
                let activeIdx = -1;
                if (activeId !== undefined && activeId >= 0 && stepData.entities && activeId < stepData.entities.length) {{
                    activeIdx = activeId;
                }} else if (stepData.entities_meta && activeId !== undefined) {{
                    stepData.entities_meta.forEach((meta, idx) => {{
                        if (meta && meta.id === activeId) activeIdx = idx;
                    }});
                }}
                
                if (activeIdx !== -1 && stepData.entities[activeIdx]) {{
                    let shooter = stepData.entities[activeIdx];
                    let sXY = getUnitXY(stepData, activeIdx);
                    let shooterPos = getPxPy(sXY[0], sXY[1]);
                    
                    // Twist
                    if (stepData.action.twist !== undefined && stepData.action.twist !== 0) {{
                        let currentAngleRad = Math.atan2(shooter[3], -shooter[4]); 
                        let twistRad = currentAngleRad + (stepData.action.twist * Math.PI / 3);
                        let sinT = Math.sin(twistRad);
                        let cosT = Math.cos(twistRad);
                        
                        let fLen = 22;
                        let tx = shooterPos[0] + sinT * fLen;
                        let ty = shooterPos[1] - cosT * fLen;
                        
                        let line = document.createElementNS("http://www.w3.org/2000/svg", "line");
                        line.setAttribute("x1", shooterPos[0]); line.setAttribute("y1", shooterPos[1]);
                        line.setAttribute("x2", tx); line.setAttribute("y2", ty);
                        line.setAttribute("stroke", "yellow");
                        line.setAttribute("stroke-width", "2");
                        line.setAttribute("stroke-dasharray", "2,2");
                        line.setAttribute("style", "pointer-events: none;");
                        svg.appendChild(line);
                    }}
                    
                    // Attacks
                    if (stepData.action.attacks && Array.isArray(stepData.action.attacks)) {{
                        let targetSet = new Set();
                        stepData.action.attacks.forEach(att => {{
                            if (att.target_id !== undefined && att.target_id !== -1) {{
                                targetSet.add(att.target_id);
                            }}
                        }});
                        
                        targetSet.forEach(tgtNodeIdx => {{
                            let targetIdx = tgtNodeIdx;
                            if (stepData.entities[targetIdx]) {{
                                let tXY = getUnitXY(stepData, targetIdx);
                                let targetPos = getPxPy(tXY[0], tXY[1]);
                                
                                let line = document.createElementNS("http://www.w3.org/2000/svg", "line");
                                line.setAttribute("x1", shooterPos[0]); line.setAttribute("y1", shooterPos[1]);
                                line.setAttribute("x2", targetPos[0]); line.setAttribute("y2", targetPos[1]);
                                line.setAttribute("stroke", "#ff3333");
                                line.setAttribute("stroke-width", "5");
                                line.setAttribute("stroke-dasharray", "8,4");
                                line.setAttribute("style", "filter: drop-shadow(0 0 5px #ff0000); pointer-events: none;");
                                svg.appendChild(line);
                            }}
                        }});
                    }}
                }}
            }}
            
            updateEntityPanel();
        }}
        
        function updateEntityPanel() {{
            const p = document.getElementById("entity-panel");
            if (selectedUnitIdx < 0 || !steps[currentStep].entities || !steps[currentStep].entities[selectedUnitIdx]) {{
                p.style.display = "none";
                return;
            }}
            p.style.display = "block";
            const u = steps[currentStep].entities[selectedUnitIdx];
            
            let locs = ["HD", "CT", "RT", "LT", "RA", "LA", "RL", "LL"];
            
            let statusHtml = [];
            if(u[18] > 0.5) statusHtml.push('PRONE');
            if(u[19] > 0.5) statusHtml.push('DESTROYED');
            if(u[20] > 0.5) statusHtml.push('IMMOBILE');
            if(u[21] > 0.5) statusHtml.push('SHUTDOWN');
            
            let html = `
                <div style="font-weight:bold; font-size: 1.1em; margin-bottom: 5px; color:${{u[0]>0.5 ? '#2b70c9' : '#c92b2b'}}">Unit ${{selectedUnitIdx}} (${{u[0]>0.5 ? 'Friendly' : 'Enemy'}})</div>
                <div style="color:orange; font-weight:bold;">${{statusHtml.join(' | ')}}</div>
                <table style="margin-top: 5px;">
                    <tr><th>Heat</th><td>${{Math.round(u[7]*30)}} / ${{Math.round(u[8]*30)}}</td></tr>
                    <tr><th>MP</th><td>W:${{Math.round(u[14]*10)}} R:${{Math.round(u[15]*15)}} J:${{Math.round(u[16]*10)}}</td></tr>
                    <tr><th>TMM</th><td>${{Math.round(u[11]*5)}}</td></tr>
                    <tr><th>Crew</th><td>G:${{Math.round(u[12]*8)}} P:${{Math.round(u[13]*8)}} Hits:${{Math.round((u[56]||0)*6)}}</td></tr>
                    <tr><th>Stats</th><td>${{Math.round(u[17]*100)}}t | BV:${{Math.round((u[55]||0)*3000)}}</td></tr>
                </table>
                
                <h4 style="margin:10px 0 5px 0">Armor / Structure</h4>
                <table>
                    <tr><th>Loc</th><th>Armor</th><th>Rear</th><th>Struct</th></tr>
            `;
            const rearMap = {{1: 44, 2: 45, 3: 46}};
            for(let i=0; i<8; i++) {{
                let a = (u[36+i] * 100).toFixed(0) + "%";
                let ra = rearMap[i] !== undefined ? ((u[rearMap[i]] * 100).toFixed(0) + "%") : "-";
                let s = (u[47+i] * 100).toFixed(0) + "%";
                html += `<tr><td>${{locs[i]}}</td><td>${{a}}</td><td>${{ra}}</td><td>${{s}}</td></tr>`;
            }}
            html += `</table>`;
            
            if (steps[currentStep].entities_meta && steps[currentStep].entities_meta[selectedUnitIdx]) {{
                let meta = steps[currentStep].entities_meta[selectedUnitIdx];
                if (meta.weapons && meta.weapons.length > 0) {{
                    html += `<h4 style="margin:10px 0 5px 0">Weapons</h4><ul style="margin:0; padding-left:20px; font-size:0.9em;">`;
                    meta.weapons.forEach(w => {{ html += `<li>${{w}}</li>`; }});
                    html += `</ul>`;
                }}
            }}
            
            let stepData = steps[currentStep];
            if (stepData.context === "WEAPON_INFERENCE" && stepData.mask && stepData.mask.valid_targets) {{
                let isShooter = stepData.entities_meta && stepData.entities_meta[selectedUnitIdx] && stepData.entities_meta[selectedUnitIdx].id === stepData.mask.active_entity;
                if (isShooter) {{
                    html += `<h4 style="margin:10px 0 5px 0; color: orange;">Targeting Probabilities</h4>`;
                    stepData.mask.valid_targets.forEach(t => {{
                        let tgtName = `Target ${{t.target_entity_index}}`;
                        if (stepData.entities_meta && stepData.entities_meta[t.target_entity_index]) {{
                            tgtName = stepData.entities_meta[t.target_entity_index].name;
                        }}
                        html += `<div style="font-size:0.85em; margin-bottom:5px;"><strong>${{tgtName}}</strong><br>`;
                        t.valid_weapons.forEach(w => {{
                            let th = w.to_hit;
                            let htmlTh = th <= 12 ? `<span style="color:#88ff88">${{th}}+</span>` : `<span style="color:#ff8888">N/A</span>`;
                            html += `&bull; ${{w.weapon_name}}: ${{htmlTh}}<br>`;
                        }});
                        html += `</div>`;
                    }});
                }}
            }}
            
            document.getElementById("entity-details").innerHTML = html;
        }}
        
        document.getElementById("btn-prev").onclick = () => {{ if(currentStep > 0) {{ currentStep--; renderStep(); }} }};
        document.getElementById("btn-next").onclick = () => {{ if(currentStep < steps.length-1) {{ currentStep++; renderStep(); }} }};
        
        initSvg();
        renderStep();
    </script>
</body>
</html>
"""
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)
        
    print(f"Interactive HTML saved to {output_path}")


def generate_rust_replay_html(replay_source, output_path="rust_replay.html"):
    """Render a `rust_sim.BattleTechEnv.export_replay_json()` episode into a standalone
    interactive SVG hex-grid HTML battle viewer (terrain, elevation, woods, water, facing +
    torso-twist arrows, hit/miss weapon arcs, per-location armor/internal bars, heat, and
    full combat log with keyboard scrubbing)."""
    if isinstance(replay_source, dict):
        data = replay_source
    elif isinstance(replay_source, str) and replay_source.lstrip().startswith("{"):
        data = json.loads(replay_source)
    else:
        with open(replay_source, "r", encoding="utf-8") as f:
            data = json.load(f)

    # Escape </script> defensively in embedded JSON
    safe_json = json.dumps(data).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>rust-sim BattleTech Interactive Replay Viewer</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ font-family: system-ui, -apple-system, sans-serif; display: flex; flex-direction: column; height: 100vh; margin: 0; background: #14161a; color: #e2e6ee; }}
    #header {{ background: #1e222a; padding: 10px 16px; display: flex; align-items: center; justify-content: space-between; border-bottom: 1px solid #303644; gap: 12px; }}
    #controls {{ display: flex; align-items: center; gap: 8px; }}
    #scrubber {{ width: 220px; accent-color: #4f8ff7; }}
    button {{ background: #2c3342; color: #e2e6ee; border: 1px solid #3f485c; border-radius: 4px; padding: 5px 12px; cursor: pointer; font-size: 13px; }}
    button:hover:not(:disabled) {{ background: #3b4459; }}
    button:disabled {{ opacity: 0.4; cursor: not-allowed; }}
    #main {{ display: flex; flex: 1; overflow: hidden; }}
    #map-container {{ flex: 1; overflow: auto; background: #181b20; padding: 16px; display: flex; justify-content: center; align-items: flex-start; }}
    #sidebar {{ width: 410px; background: #1c2028; border-left: 1px solid #303644; display: flex; flex-direction: column; overflow: hidden; }}
    .panel {{ padding: 10px 14px; border-bottom: 1px solid #2c3240; }}
    .panel-title {{ font-weight: 700; font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; color: #93a3bd; margin-bottom: 6px; }}
    #units-panel {{ max-height: 44%; overflow-y: auto; }}
    #reports-panel {{ flex: 1; overflow-y: auto; font-family: ui-monospace, SFMono-Regular, monospace; font-size: 12px; }}
    .unit-card {{ background: #232833; border: 1px solid #323949; border-radius: 6px; padding: 8px 10px; margin-bottom: 8px; cursor: pointer; }}
    .unit-card.selected {{ border-color: #ffd452; }}
    .unit-card.dead {{ opacity: 0.48; }}
    .unit-hdr {{ display: flex; justify-content: space-between; align-items: center; font-weight: 600; font-size: 13px; margin-bottom: 4px; }}
    .badge {{ display: inline-block; padding: 1px 6px; border-radius: 3px; font-size: 11px; font-weight: 600; margin-left: 4px; }}
    .badge-p0 {{ background: #2563eb; color: #fff; }}
    .badge-p1 {{ background: #dc2626; color: #fff; }}
    .badge-warn {{ background: #d97706; color: #fff; }}
    .badge-dead {{ background: #4b5563; color: #fff; }}
    .bar-row {{ display: flex; align-items: center; gap: 6px; font-size: 11px; margin: 2px 0; }}
    .bar-bg {{ flex: 1; height: 7px; background: #14171d; border-radius: 3px; overflow: hidden; }}
    .bar-armor {{ height: 100%; background: #38bdf8; }}
    .bar-int {{ height: 100%; background: #f59e0b; }}
    .bar-heat {{ height: 100%; background: #ef4444; }}
    .loc-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 3px; margin-top: 5px; font-size: 10px; font-family: monospace; }}
    .loc-cell {{ background: #191d25; padding: 2px 4px; border-radius: 3px; text-align: center; }}
    .report-line {{ padding: 3px 0; border-bottom: 1px solid #262b36; white-space: pre-wrap; }}
    .report-hit {{ color: #fbbf24; }}
    .report-kill {{ color: #f87171; font-weight: 700; }}
    svg {{ background: #12151a; border: 1px solid #2d3340; border-radius: 6px; }}
    .hex {{ stroke: #2c3340; stroke-width: 1; }}
    .hex-coord {{ fill: #6b7689; font-size: 8px; text-anchor: middle; pointer-events: none; }}
    .hex-elev {{ fill: #d0d7e2; font-size: 9px; font-weight: 700; text-anchor: middle; pointer-events: none; }}
    .hex-tag {{ fill: #9ad18b; font-size: 8px; text-anchor: middle; pointer-events: none; }}
    .facing-line {{ stroke: #fde047; stroke-width: 2.5; stroke-linecap: round; pointer-events: none; }}
    .torso-line {{ stroke: #38bdf8; stroke-width: 2; stroke-dasharray: 3,2; stroke-linecap: round; pointer-events: none; }}
    .atk-hit {{ stroke: #fb923c; stroke-width: 2.5; opacity: 0.9; }}
    .atk-miss {{ stroke: #94a3b8; stroke-width: 1.5; stroke-dasharray: 4,4; opacity: 0.65; }}
  </style>
</head>
<body>
  <div id="header">
    <div>
      <strong>rust-sim BattleTech Replay</strong>
      <span id="meta-banner" style="margin-left: 12px; color: #93a3bd; font-size: 13px;"></span>
    </div>
    <div id="controls">
      <button id="btn-first">&#171;</button>
      <button id="btn-prev">&#9664; Prev</button>
      <button id="btn-play">&#9654; Play</button>
      <button id="btn-next">Next &#9654;</button>
      <button id="btn-last">&#187;</button>
      <input id="scrubber" type="range" min="0" max="0" value="0" />
      <span id="step-label" style="min-width: 90px; text-align: right; font-family: monospace; font-size: 13px;"></span>
    </div>
  </div>
  <div id="main">
    <div id="map-container"><svg id="board-svg"></svg></div>
    <div id="sidebar">
      <div class="panel">
        <div class="panel-title">Action</div>
        <div id="action-summary" style="font-size: 13px; color: #f8fafc;"></div>
      </div>
      <div id="units-panel" class="panel">
        <div class="panel-title">Units (Click to highlight)</div>
        <div id="units-list"></div>
      </div>
      <div id="reports-panel">
        <div class="panel-title">Combat Log</div>
        <div id="reports-list"></div>
      </div>
    </div>
  </div>
  <script>
    const DATA = {safe_json};
    const W = DATA.width, H = DATA.height;
    const HEXES = DATA.hexes || [];
    const FRAMES = DATA.frames || [];
    const HEX_R = 24;
    const HEX_W = HEX_R * 2;
    const HEX_H = Math.sqrt(3) * HEX_R;
    const PAD = 34;
    const LOC_ABBR = ["HD", "CT", "RT", "LT", "RA", "LA", "RL", "LL"];

    let cur = 0;
    let selectedId = null;
    let playTimer = null;

    const svg = document.getElementById("board-svg");
    const scrubber = document.getElementById("scrubber");
    scrubber.max = Math.max(0, FRAMES.length - 1);

    function pxpy(x, y) {{
      const px = PAD + x * HEX_W * 0.75;
      const py = PAD + y * HEX_H + ((x & 1) ? HEX_H / 2 : 0);
      return [px, py];
    }}

    function hexFill(hx) {{
      if (hx.water >= 2) return "#103a5c";
      if (hx.water === 1) return "#1b5682";
      if (hx.woods >= 2) return "#1e4620";
      if (hx.woods === 1) return "#2f6331";
      if (hx.road || hx.pavement) return "#555963";
      if (hx.rough) return "#5b4c3a";
      const base = 46 + Math.max(-2, Math.min(4, hx.elev)) * 11;
      return `rgb(${{base}},${{base + 3}},${{base - 2}})`;
    }}

    function hexPoints(cx, cy) {{
      const pts = [];
      for (let i = 0; i < 6; i++) {{
        const a = Math.PI / 3 * i;
        pts.push(`${{(cx + HEX_R * Math.cos(a)).toFixed(1)}},${{(cy + HEX_R * Math.sin(a)).toFixed(1)}}`);
      }}
      return pts.join(" ");
    }}

    function facingVec(f, len) {{
      const rad = f * Math.PI / 3;
      return [Math.sin(rad) * len, -Math.cos(rad) * len];
    }}

    function initSvg() {{
      const sw = PAD * 2 + (W - 1) * HEX_W * 0.75 + HEX_W;
      const sh = PAD * 2 + H * HEX_H + HEX_H * 0.5;
      svg.setAttribute("width", sw);
      svg.setAttribute("height", sh);
    }}

    function renderFrame() {{
      if (!FRAMES.length) return;
      const fr = FRAMES[cur];
      scrubber.value = cur;
      document.getElementById("step-label").textContent = `${{cur}} / ${{FRAMES.length - 1}}`;
      document.getElementById("meta-banner").textContent =
        `Round ${{fr.round}} | ${{fr.phase}} | Active: P${{fr.active_player}} | Board: ${{W}}x${{H}}` +
        (DATA.winner !== null && DATA.winner !== undefined ? ` | Winner: ${{DATA.winner === 2 ? "Draw" : "P" + DATA.winner}}` : "");
      document.getElementById("action-summary").textContent = fr.action_summary || "(none)";
      document.getElementById("btn-prev").disabled = cur === 0;
      document.getElementById("btn-first").disabled = cur === 0;
      document.getElementById("btn-next").disabled = cur === FRAMES.length - 1;
      document.getElementById("btn-last").disabled = cur === FRAMES.length - 1;

      while (svg.firstChild) svg.removeChild(svg.firstChild);
      const ns = "http://www.w3.org/2000/svg";

      // 1. Hex terrain layer
      for (let y = 0; y < H; y++) {{
        for (let x = 0; x < W; x++) {{
          const hx = HEXES[y * W + x];
          if (!hx) continue;
          const [cx, cy] = pxpy(x, y);
          const poly = document.createElementNS(ns, "polygon");
          poly.setAttribute("points", hexPoints(cx, cy));
          poly.setAttribute("fill", hexFill(hx));
          poly.setAttribute("class", "hex");
          svg.appendChild(poly);

          const coord = document.createElementNS(ns, "text");
          coord.setAttribute("x", cx);
          coord.setAttribute("y", cy - 11);
          coord.setAttribute("class", "hex-coord");
          coord.textContent = `${{String(x + 1).padStart(2, "0")}}${{String(y + 1).padStart(2, "0")}}`;
          svg.appendChild(coord);

          if (hx.elev !== 0) {{
            const el = document.createElementNS(ns, "text");
            el.setAttribute("x", cx);
            el.setAttribute("y", cy + 16);
            el.setAttribute("class", "hex-elev");
            el.textContent = `L${{hx.elev}}`;
            svg.appendChild(el);
          }}
          let tag = "";
          if (hx.woods === 1) tag = "LW";
          else if (hx.woods >= 2) tag = "HW";
          else if (hx.water > 0) tag = `W${{hx.water}}`;
          else if (hx.rough) tag = "RGH";
          if (tag) {{
            const t = document.createElementNS(ns, "text");
            t.setAttribute("x", cx);
            t.setAttribute("y", cy + 4);
            t.setAttribute("class", "hex-tag");
            t.textContent = tag;
            svg.appendChild(t);
          }}
        }}
      }}

      // Map unit id -> snapshot
      const byId = {{}};
      (fr.units || []).forEach(u => {{ byId[u.id] = u; }});

      // 2. Attack arcs
      (fr.attacks || []).forEach(atk => {{
        const a = byId[atk.attacker_id], t = byId[atk.target_id];
        if (!a || !t) return;
        const [x1, y1] = pxpy(a.x, a.y);
        const [x2, y2] = pxpy(t.x, t.y);
        const line = document.createElementNS(ns, "line");
        line.setAttribute("x1", x1); line.setAttribute("y1", y1);
        line.setAttribute("x2", x2); line.setAttribute("y2", y2);
        line.setAttribute("class", atk.hit ? "atk-hit" : "atk-miss");
        svg.appendChild(line);
      }});

      // 3. Units
      (fr.units || []).forEach(u => {{
        if (u.destroyed) return;
        const [cx, cy] = pxpy(u.x, u.y);
        const g = document.createElementNS(ns, "g");
        g.style.cursor = "pointer";
        g.onclick = () => {{ selectedId = (selectedId === u.id ? null : u.id); renderFrame(); }};

        const [fx, fy] = facingVec(u.facing, 21);
        const fline = document.createElementNS(ns, "line");
        fline.setAttribute("x1", cx); fline.setAttribute("y1", cy);
        fline.setAttribute("x2", cx + fx); fline.setAttribute("y2", cy + fy);
        fline.setAttribute("class", "facing-line");
        g.appendChild(fline);

        if (u.secondary_facing !== u.facing) {{
          const [sx, sy] = facingVec(u.secondary_facing, 20);
          const sline = document.createElementNS(ns, "line");
          sline.setAttribute("x1", cx); sline.setAttribute("y1", cy);
          sline.setAttribute("x2", cx + sx); sline.setAttribute("y2", cy + sy);
          sline.setAttribute("class", "torso-line");
          g.appendChild(sline);
        }}

        const c = document.createElementNS(ns, "circle");
        c.setAttribute("cx", cx); c.setAttribute("cy", cy); c.setAttribute("r", 13);
        c.setAttribute("fill", u.player === 0 ? "#2563eb" : "#dc2626");
        c.setAttribute("stroke", selectedId === u.id ? "#ffd452" : (u.shutdown ? "#94a3b8" : "#ffffff"));
        c.setAttribute("stroke-width", selectedId === u.id ? 3 : 1.5);
        g.appendChild(c);

        const lbl = document.createElementNS(ns, "text");
        lbl.setAttribute("x", cx); lbl.setAttribute("y", cy + 4);
        lbl.setAttribute("text-anchor", "middle");
        lbl.setAttribute("fill", "#fff");
        lbl.setAttribute("font-size", "10");
        lbl.setAttribute("font-weight", "700");
        lbl.textContent = u.prone ? `${{u.id}}P` : `${{u.id}}`;
        g.appendChild(lbl);

        svg.appendChild(g);
      }});

      // 4. Units sidebar
      const uList = document.getElementById("units-list");
      uList.innerHTML = "";
      (fr.units || []).forEach(u => {{
        const totA = u.armor_front.reduce((a,b)=>a+b,0) + u.armor_rear.reduce((a,b)=>a+b,0);
        const maxA = Math.max(1, u.max_armor_front.reduce((a,b)=>a+b,0) + u.max_armor_rear.reduce((a,b)=>a+b,0));
        const totI = u.internal.reduce((a,b)=>a+b,0);
        const maxI = Math.max(1, u.max_internal.reduce((a,b)=>a+b,0));
        const card = document.createElement("div");
        card.className = "unit-card" + (selectedId === u.id ? " selected" : "") + (u.destroyed ? " dead" : "");
        card.onclick = () => {{ selectedId = (selectedId === u.id ? null : u.id); renderFrame(); }};
        const locHtml = LOC_ABBR.map((ab, idx) =>
          `<div class="loc-cell">${{ab}} ${{u.armor_front[idx]}}/${{u.internal[idx]}}</div>`
        ).join("");
        card.innerHTML = `
          <div class="unit-hdr">
            <span>#${{u.id}} ${{u.name}}</span>
            <span>
              <span class="badge ${{u.player === 0 ? "badge-p0" : "badge-p1"}}">P${{u.player}}</span>
              ${{u.prone ? '<span class="badge badge-warn">PRONE</span>' : ''}}
              ${{u.shutdown ? '<span class="badge badge-warn">SHUTDOWN</span>' : ''}}
              ${{u.destroyed ? '<span class="badge badge-dead">DEAD</span>' : ''}}
            </span>
          </div>
          <div style="font-size: 11px; color: #94a3b8; margin-bottom: 4px;">
            Pos (${{u.x}},${{u.y}}) F=${{u.facing}} SF=${{u.secondary_facing}} | ${{u.moved}} (${{u.hexes_moved}}) | BV ${{u.bv.toFixed(0)}}
          </div>
          <div class="bar-row"><span style="width:42px;">Armor</span><div class="bar-bg"><div class="bar-armor" style="width:${{(100*totA/maxA).toFixed(1)}}%"></div></div><span>${{totA}}/${{maxA}}</span></div>
          <div class="bar-row"><span style="width:42px;">Struct</span><div class="bar-bg"><div class="bar-int" style="width:${{(100*totI/maxI).toFixed(1)}}%"></div></div><span>${{totI}}/${{maxI}}</span></div>
          <div class="bar-row"><span style="width:42px;">Heat</span><div class="bar-bg"><div class="bar-heat" style="width:${{Math.min(100, 100*u.heat/30).toFixed(1)}}%"></div></div><span>${{u.heat}} (cap ${{u.heat_capacity}})</span></div>
          <div class="loc-grid">${{locHtml}}</div>
        `;
        uList.appendChild(card);
      }});

      // 5. Combat log
      const rList = document.getElementById("reports-list");
      rList.innerHTML = "";
      (fr.reports || []).forEach(line => {{
        const div = document.createElement("div");
        div.className = "report-line" +
          (line.includes("DESTROYED") || line.includes("BOOM") || line.includes("VICTORY") ? " report-kill"
            : (line.includes("HIT!") || line.includes("critical") ? " report-hit" : ""));
        div.textContent = line;
        rList.appendChild(div);
      }});
    }}

    function stopPlay() {{
      if (playTimer) {{ clearInterval(playTimer); playTimer = null; }}
      document.getElementById("btn-play").textContent = "\u25b6 Play";
    }}

    document.getElementById("btn-first").onclick = () => {{ stopPlay(); cur = 0; renderFrame(); }};
    document.getElementById("btn-prev").onclick = () => {{ stopPlay(); if (cur > 0) {{ cur--; renderFrame(); }} }};
    document.getElementById("btn-next").onclick = () => {{ stopPlay(); if (cur < FRAMES.length - 1) {{ cur++; renderFrame(); }} }};
    document.getElementById("btn-last").onclick = () => {{ stopPlay(); cur = FRAMES.length - 1; renderFrame(); }};
    document.getElementById("btn-play").onclick = () => {{
      if (playTimer) {{ stopPlay(); return; }}
      document.getElementById("btn-play").textContent = "\u23f8 Pause";
      playTimer = setInterval(() => {{
        if (cur < FRAMES.length - 1) {{ cur++; renderFrame(); }} else {{ stopPlay(); }}
      }}, 350);
    }};
    scrubber.oninput = (e) => {{ stopPlay(); cur = parseInt(e.target.value, 10); renderFrame(); }};
    window.addEventListener("keydown", (e) => {{
      if (e.key === "ArrowRight" && cur < FRAMES.length - 1) {{ stopPlay(); cur++; renderFrame(); }}
      if (e.key === "ArrowLeft" && cur > 0) {{ stopPlay(); cur--; renderFrame(); }}
      if (e.key === " ") {{ e.preventDefault(); document.getElementById("btn-play").click(); }}
    }});

    initSvg();
    renderFrame();
  </script>
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Rust interactive HTML replay saved to {output_path} ({len(data.get('frames', []))} frames)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python render_game_state.py <traj1.pt> [traj2.pt ...] [output.html]")
        print("  python render_game_state.py --rust <replay.json> [output.html]")
        sys.exit(1)

    if sys.argv[1] == "--rust":
        if len(sys.argv) < 3:
            print("Usage: python render_game_state.py --rust <replay.json> [output.html]")
            sys.exit(1)
        out = sys.argv[3] if len(sys.argv) >= 4 else "rust_replay.html"
        generate_rust_replay_html(sys.argv[2], out)
        sys.exit(0)
        
    # If the last argument ends in .html, it's the output path. Otherwise, default to render.html
    if sys.argv[-1].endswith(".html"):
        out = sys.argv[-1]
        trajs = sys.argv[1:-1]
    else:
        out = "render.html"
        trajs = sys.argv[1:]
        
    if not trajs:
        print("No trajectory files provided.")
        sys.exit(1)
        
    generate_interactive_html(trajs, out)
