"""
Warehouse AI Streamlit dashboard.
Reads simulation_state.json every second, renders a live 2D map,
shows robot status table, and includes a Claude-powered chat panel.
"""

import json
import time
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import anthropic
import csv as _csv
import io
import plotly.graph_objects as go
import streamlit as st

STATE_FILE      = Path(__file__).parent / "simulation_state.json"
COMMANDS_FILE   = Path(__file__).parent / "commands.json"
HEATMAP_FILE    = Path(__file__).parent / "heatmap_data.json"
ANALYTICS_FILE  = Path(__file__).parent / "analytics_data.json"
LIVE_MAP_PORT   = 8765

# ── Claude tool definition ────────────────────────────────────────────────────
COMMAND_TOOL = {
    "name": "issue_warehouse_command",
    "description": (
        "Issue a control command to warehouse robots or the task queue. "
        "Use type='status_only' when just answering a question."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "type": {
                "type": "string",
                "enum": ["send_to", "pause", "resume", "add_task", "cancel_task", "recall", "status_only"],
            },
            "robot":    {"type": "string", "description": "robot_1…robot_4 or 'all'"},
            "waypoint": {"type": "string", "description": "Target waypoint for send_to"},
            "source":   {"type": "string", "description": "Source rack for add_task"},
            "dropoff":  {"type": "string", "description": "Drop-off zone for add_task"},
            "priority": {"type": "string", "enum": ["high", "medium", "low"],
                         "description": "Task priority for add_task (default: medium)"},
            "task_id":  {"type": "string", "description": "Task ID for cancel_task"},
        },
        "required": ["type"],
    },
}

COMMAND_SYSTEM_PROMPT = """You are a warehouse AI controller.

You can answer questions about the warehouse state AND issue commands.

Available commands (call issue_warehouse_command tool):
  send_to   — override a robot's destination  (needs: robot, waypoint)
  pause     — freeze one robot or all         (needs: robot = ID or "all")
  resume    — unfreeze                         (needs: robot = ID or "all")
  add_task  — add a pick job                  (needs: source, dropoff)
  cancel_task — cancel a pending task         (needs: task_id)
  recall      — send ALL robots home immediately, return their tasks to queue
  status_only — no command, just answering a question

Valid robots:  robot_1, robot_2, robot_3, robot_4
Valid waypoints: Home_1, Home_2, Home_3, Home_4,
                 Rack_A1, Shelf_A, Rack_A2,
                 Rack_B1, Shelf_B, Rack_B2,
                 DropOff_A, DropOff_B

Rules:
- Always call the tool (even for status_only questions).
- Be concise. One or two sentences max in your text reply.
- Use ONLY data from the provided JSON state when answering questions."""

# Fixed robot render order — keeps trace count stable across redraws
ROBOT_ORDER = ["robot_1", "robot_2", "robot_3", "robot_4"]

# Robot colours (hex)
ROBOT_COLORS = {
    "robot_1": "#2196F3",   # blue
    "robot_2": "#F44336",   # red
    "robot_3": "#4CAF50",   # green
    "robot_4": "#FF9800",   # orange
}

# Scene-object prefix → fill colour (rgba)
OBJECT_COLORS = {
    "Rack":    "rgba(230, 115,  13, 0.75)",
    "Pillar":  "rgba( 60,  60,  60, 0.85)",
    "Barrier": "rgba(243, 210,  13, 0.85)",
    "Crate":   "rgba( 50,  90, 200, 0.65)",
    "DockBox": "rgba(184, 133,  72, 0.70)",
    "Pad":     "rgba( 50, 200,  80, 0.55)",   # green drop-off pads
}

ROBOT_STATE_OPACITY = {
    "idle":        0.45,
    "picking":     1.0,
    "delivering":  1.0,
    "returning":   0.75,
    "charging":    0.55,
    "maintenance": 0.60,
}

STATUS_COLORS = {
    "idle":        "⬜",
    "picking":     "🟦",
    "delivering":  "🟧",
    "returning":   "🟩",
    "charging":    "🔋",
    "paused":      "⏸️",
    "maintenance": "🔧",
}


st.set_page_config(
    page_title="WarehouseAI — Control Center",
    page_icon="⚡",
    layout="wide",
)


def load_state() -> dict | None:
    if not STATE_FILE.exists():
        return None
    try:
        return json.loads(STATE_FILE.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def _write_command(cmd: dict):
    """Append a command to commands.json for the sim to pick up."""
    try:
        if COMMANDS_FILE.exists():
            data = json.loads(COMMANDS_FILE.read_text())
        else:
            data = {"commands": []}
        data["commands"].append(cmd)
        COMMANDS_FILE.write_text(json.dumps(data, indent=2))
    except Exception as e:
        st.warning(f"Could not write command: {e}")


def ask_claude(question: str, state: dict) -> tuple[str, dict | None]:
    """Returns (text_reply, command_dict_or_None)."""
    client   = anthropic.Anthropic()
    messages = [{
        "role": "user",
        "content": f"{question}\n\nWarehouse state:\n{json.dumps(state, indent=2)}",
    }]

    # First call — Claude decides whether to issue a command
    r1 = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=512,
        system=COMMAND_SYSTEM_PROMPT,
        tools=[COMMAND_TOOL],
        tool_choice={"type": "auto"},
        messages=messages,
    )

    issued_cmd = None

    if r1.stop_reason == "tool_use":
        tool_block = next(b for b in r1.content if b.type == "tool_use")
        cmd        = tool_block.input

        if cmd.get("type") != "status_only":
            issued_cmd = cmd
            _write_command(cmd)

        # Follow-up call with tool result to get the human-facing reply
        messages.append({"role": "assistant", "content": r1.content})
        messages.append({
            "role": "user",
            "content": [{
                "type":        "tool_result",
                "tool_use_id": tool_block.id,
                "content":     json.dumps({"status": "ok", "command": cmd}),
            }],
        })
        r2 = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=256,
            system=COMMAND_SYSTEM_PROMPT,
            tools=[COMMAND_TOOL],
            tool_choice={"type": "auto"},
            messages=messages,
        )
        text = next((b.text for b in r2.content if b.type == "text"), "(no reply)")
    else:
        text = next((b.text for b in r1.content if b.type == "text"), "(no reply)")

    return text.strip(), issued_cmd


SHIFT_REPORT_PROMPT = """You are a warehouse operations analyst writing a concise end-of-shift handover report.

Use ONLY the data provided. Write in plain markdown with clear sections.
Be specific — cite robot names, numbers, and times. Keep it under 400 words.

Required sections:
## Session Summary
## Robot Performance
## Anomalies & Incidents
## Recommendations for Next Shift"""


def generate_shift_report(state: dict) -> str:
    """Call Claude to generate a structured shift handover report."""
    client = anthropic.Anthropic()

    robots     = state.get("robots", [])
    tasks_data = state.get("tasks", {})
    anomalies  = state.get("anomaly_history", state.get("anomalies", []))
    uptime     = max((r.get("uptime_s", 0) for r in robots), default=0)

    context = {
        "session_duration_min": round(uptime / 60, 1),
        "fleet": [
            {
                "id":         r["id"],
                "tasks_done": r.get("tasks_done", 0),
                "battery":    r.get("battery", 100),
                "dist_m":     r.get("dist_m", 0),
                "idle_s":     r.get("idle_s", 0),
                "uptime_s":   r.get("uptime_s", 1),
                "status":     r.get("status", "idle"),
            }
            for r in robots
        ],
        "tasks": {
            "total_done":    tasks_data.get("done", 0),
            "pending":       tasks_data.get("pending", 0),
            "assigned":      tasks_data.get("assigned", 0),
        },
        "anomalies": anomalies,
        "task_history_count": len(st.session_state.task_history),
    }

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=700,
        system=SHIFT_REPORT_PROMPT,
        messages=[{
            "role": "user",
            "content": f"Generate a shift report from this data:\n\n{json.dumps(context, indent=2)}",
        }],
    )
    return next((b.text for b in response.content if b.type == "text"), "(no report)")


def _obj_color(obj_id: str) -> str:
    for prefix, color in OBJECT_COLORS.items():
        if prefix in obj_id:
            return color
    return "rgba(150, 150, 150, 0.50)"


# ── Self-updating map iframe (no Streamlit re-render blink) ───────────────────
def _live_map_page_html() -> str:
    """Standalone HTML page: fetches state.json every second, redraws via Plotly.react()."""
    return r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  *{margin:0;padding:0;box-sizing:border-box}
  body{background:#fff;overflow:hidden}
  #chart{width:100vw;height:100vh}
  #status{position:absolute;top:4px;right:8px;font:10px monospace;color:#bbb;pointer-events:none}
</style>
</head>
<body>
<div id="chart"></div>
<div id="status">connecting…</div>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
<script>
const ROBOT_COLORS={robot_1:'#2196F3',robot_2:'#F44336',robot_3:'#4CAF50',robot_4:'#FF9800'};
const ROBOT_ORDER=['robot_1','robot_2','robot_3','robot_4'];
const OBJ_COLORS={Rack:'rgba(230,115,13,0.75)',Pillar:'rgba(60,60,60,0.85)',
  Barrier:'rgba(243,210,13,0.85)',Crate:'rgba(50,90,200,0.65)',
  DockBox:'rgba(184,133,72,0.70)',Pad:'rgba(50,200,80,0.55)'};
const STATE_OPACITY={idle:0.45,picking:1.0,delivering:1.0,returning:0.75,charging:0.55,maintenance:0.60};

function objColor(id){
  for(const[p,c]of Object.entries(OBJ_COLORS))if(id.includes(p))return c;
  return'rgba(150,150,150,0.50)';
}
function hexRgb(h){h=h.replace('#','');return[parseInt(h.slice(0,2),16),parseInt(h.slice(2,4),16),parseInt(h.slice(4,6),16)];}

const trail={};
let initialized=false;
const div=document.getElementById('chart');
const statusEl=document.getElementById('status');

function shapes(state){
  const s=[{type:'rect',x0:-0.5,y0:-7.5,x1:10.5,y1:7.5,
    line:{color:'#888',width:2},fillcolor:'rgba(245,245,240,1)',layer:'below'}];
  const z=state.zones||{};
  if(z.enabled){
    s.push({type:'rect',x0:-0.5,y0:0,x1:10.5,y1:7.5,fillcolor:'rgba(100,160,255,0.07)',line:{width:0},layer:'below'});
    s.push({type:'rect',x0:-0.5,y0:-7.5,x1:10.5,y1:0,fillcolor:'rgba(255,160,80,0.07)',line:{width:0},layer:'below'});
  }
  for(const o of(state.scene_objects||[])){
    const px=o.position[0],py=o.position[1],sx=o.scale[0],sy=o.scale[1];
    if(sx<0.15&&sy<0.15)continue;
    s.push({type:'rect',x0:px-sx/2,y0:py-sy/2,x1:px+sx/2,y1:py+sy/2,
      fillcolor:objColor(o.id),line:{width:0},layer:'below'});
  }
  return s;
}

function annotations(state){
  const a=[];
  const z=state.zones||{};
  if(z.enabled){
    a.push({x:10.2,y:6.8,text:'Zone A',showarrow:false,font:{size:11,color:'rgba(60,120,220,0.6)'},xanchor:'right'});
    a.push({x:10.2,y:-6.8,text:'Zone B',showarrow:false,font:{size:11,color:'rgba(200,100,20,0.6)'},xanchor:'right'});
  }
  return a;
}

function traces(state){
  const t=[];
  // trace 0: waypoints
  const wps=state.waypoints||{};
  const wpNames=Object.keys(wps);
  if(wpNames.length){
    t.push({type:'scatter',x:wpNames.map(n=>wps[n][0]),y:wpNames.map(n=>wps[n][1]),
      mode:'markers+text',name:'Waypoints',
      marker:{symbol:'star',size:14,color:'gold',line:{color:'#333',width:1}},
      text:wpNames,textposition:'top center',textfont:{size:8,color:'#444'},
      hoverinfo:'text',hovertext:wpNames.map(n=>`${n} (${wps[n][0].toFixed(1)}, ${wps[n][1].toFixed(1)})`)});
  }else{
    t.push({type:'scatter',x:[],y:[],name:'Waypoints',showlegend:false,hoverinfo:'skip'});
  }
  // traces 1-16: trails (4 robots × 4 segments)
  for(const rid of ROBOT_ORDER){
    const pos=trail[rid]||[];
    const c=ROBOT_COLORS[rid]||'#9C27B0';
    const[r,g,b]=hexRgb(c);
    const n=pos.length,chunk=Math.max(1,Math.floor(n/4));
    for(let seg=0;seg<4;seg++){
      const alpha=[0.08,0.16,0.28,0.45][seg];
      let xs=[],ys=[];
      if(n>=2){const s=pos.slice(seg*chunk,seg<3?(seg+1)*chunk+1:n);if(s.length>=2){xs=s.map(p=>p[0]);ys=s.map(p=>p[1]);}}
      t.push({type:'scatter',x:xs,y:ys,mode:'lines',line:{color:`rgba(${r},${g},${b},${alpha})`,width:3},showlegend:false,hoverinfo:'skip'});
    }
  }
  // traces 17-20: robot dots
  const anomalous=new Set((state.anomalies||[]).filter(a=>!a.resolved).map(a=>a.robot));
  const rd={};for(const r of(state.robots||[]))rd[r.id]=r;
  for(const rid of ROBOT_ORDER){
    const robot=rd[rid];
    if(!robot){t.push({type:'scatter',x:[],y:[],mode:'markers+text',name:rid,showlegend:false,hoverinfo:'skip'});continue;}
    const c=ROBOT_COLORS[rid]||'#9C27B0',lbl=rid.replace('robot_','R'),st2=robot.status||'?';
    const blocked=robot.blocked||false,bat=robot.battery||100,hasA=anomalous.has(rid);
    const isMaint=(st2==='maintenance');
    const bc=(blocked||hasA)?'#FF3300':(bat<20?'#FF9900':(isMaint?'#9C27B0':'white'));
    const bw=(blocked||hasA)?4.5:(bat<20?3.5:(isMaint?3.5:2.5));
    const p=robot.position;
    t.push({type:'scatter',x:[p[0]],y:[p[1]],mode:'markers+text',name:`${rid}  [${st2}]`,
      marker:{size:22,color:c,symbol:hasA?'circle-x':'circle',opacity:STATE_OPACITY[st2]||0.7,line:{color:bc,width:bw}},
      text:[lbl],textposition:'middle center',textfont:{size:9,color:'white',family:'Arial Black'},
      hoverinfo:'text',
      hovertext:`<b>${rid}</b><br>pos (${p[0].toFixed(2)}, ${p[1].toFixed(2)})<br>state: ${st2}${blocked?' 🔴':''}<br>target: ${robot.target||'?'}<br>done: ${robot.tasks_done||0} | bat: ${bat.toFixed(0)}%`});
  }
  return t;
}

function layout(state){
  return{
    xaxis:{range:[-1.5,11.5],title:'X (m)',showgrid:true,gridcolor:'#e0e0e0',scaleanchor:'y'},
    yaxis:{range:[-8.5,8.5],title:'Y (m)',showgrid:true,gridcolor:'#e0e0e0'},
    height:window.innerHeight,
    margin:{l:40,r:20,t:45,b:40},
    showlegend:true,
    legend:{orientation:'h',y:-0.18,font:{size:11}},
    plot_bgcolor:'rgba(245,245,240,1)',
    paper_bgcolor:'white',
    uirevision:'warehouse-map',
    title:{text:'Warehouse Live Map',font:{size:15}},
    shapes:shapes(state),
    annotations:annotations(state)
  };
}

function update(){
  fetch('/state.json?t='+Date.now())
    .then(r=>{if(!r.ok)throw r.status;return r.json();})
    .then(state=>{
      for(const robot of(state.robots||[])){
        const rid=robot.id;
        if(!trail[rid])trail[rid]=[];
        const p=robot.position,last=trail[rid][trail[rid].length-1];
        if(!last||Math.abs(last[0]-p[0])>0.01||Math.abs(last[1]-p[1])>0.01){
          trail[rid].push([p[0],p[1]]);
          if(trail[rid].length>200)trail[rid].shift();
        }
      }
      const lay=layout(state),tr=traces(state);
      if(!initialized){Plotly.newPlot(div,tr,lay,{displayModeBar:false,responsive:true});initialized=true;}
      else{Plotly.react(div,tr,lay,{displayModeBar:false,responsive:true});}
      statusEl.textContent='live ✓';
    })
    .catch(()=>{statusEl.textContent='sim offline';});
}

update();
setInterval(update,1000);
window.addEventListener('resize',()=>{if(initialized)Plotly.relayout(div,{height:window.innerHeight});});
</script>
</body>
</html>"""


def _live_analytics_page_html() -> str:
    """Standalone HTML with 4 analytics charts — self-updates via Plotly.react()."""
    return r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  *{margin:0;padding:0;box-sizing:border-box}
  body{background:#fff;overflow:hidden}
  #grid{display:grid;grid-template-columns:1fr 1fr;grid-template-rows:1fr 1fr;width:100vw;height:100vh;gap:2px}
  .cell{width:100%;height:100%}
</style>
</head>
<body>
<div id="grid">
  <div id="c0" class="cell"></div>
  <div id="c1" class="cell"></div>
  <div id="c2" class="cell"></div>
  <div id="c3" class="cell"></div>
</div>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
<script>
const ROBOT_COLORS={robot_1:'#2196F3',robot_2:'#F44336',robot_3:'#4CAF50',robot_4:'#FF9800'};
const ROBOT_ORDER=['robot_1','robot_2','robot_3','robot_4'];
const DIVS=[document.getElementById('c0'),document.getElementById('c1'),
            document.getElementById('c2'),document.getElementById('c3')];
let initialized=false;

function cellH(){return(window.innerHeight-4)/2;}

function baseLay(title,ytitle,extra){
  return Object.assign({
    title:{text:title,font:{size:13}},
    xaxis:{title:'Elapsed (s)'},
    yaxis:{title:ytitle},
    height:cellH(),
    margin:{l:40,r:20,t:40,b:50},
    legend:{orientation:'h',y:-0.28,font:{size:10}},
    plot_bgcolor:'rgba(245,245,240,1)',paper_bgcolor:'white'
  },extra||{});
}

function robotTraces(series,times,key){
  return ROBOT_ORDER.map(rid=>{
    const vals=series[rid]||[];
    const n=Math.min(vals.length,times.length);
    return{type:'scatter',x:times.slice(0,n),y:vals.slice(0,n),
      name:rid,line:{color:ROBOT_COLORS[rid],width:2},mode:'lines'};
  });
}

function update(){
  fetch('/analytics_data.json?t='+Date.now())
    .then(r=>r.ok?r.json():null)
    .then(d=>{
      if(!d||!d.times||!d.times.length)return;
      const times=d.times;

      const t0=robotTraces(d.tasks_done,times);
      const l0=baseLay('Tasks Completed Over Time','Tasks done',{uirevision:'a0'});

      const t1=robotTraces(d.battery,times);
      const l1=baseLay('Battery Level Over Time','Battery (%)',{
        yaxis:{title:'Battery (%)',range:[0,105]},
        uirevision:'a1',
        shapes:[
          {type:'line',x0:0,x1:1,xref:'paper',y0:20,y1:20,line:{color:'orange',width:1.5,dash:'dash'}},
          {type:'line',x0:0,x1:1,xref:'paper',y0:10,y1:10,line:{color:'red',width:1.5,dash:'dash'}}
        ],
        annotations:[
          {x:1,y:20,xref:'paper',text:'Low battery',showarrow:false,xanchor:'right',font:{size:10,color:'orange'}},
          {x:1,y:10,xref:'paper',text:'Critical',showarrow:false,xanchor:'right',font:{size:10,color:'red'}}
        ]
      });

      const t2=robotTraces(d.dist,times);
      const t2fill=t2.map((tr,i)=>Object.assign({},tr,{fill:'tozeroy',
        fillcolor:(ROBOT_COLORS[ROBOT_ORDER[i]]||'#888').replace(/^#/,'').replace(/(..)(..)(..)/,
          (_,r,g,b)=>`rgba(${parseInt(r,16)},${parseInt(g,16)},${parseInt(b,16)},0.08)`)}));
      const l2=baseLay('Distance Travelled (cumulative)','Metres',{uirevision:'a2'});

      const t3=ROBOT_ORDER.map(rid=>{
        const vals=(d.blocked||{})[rid]||[];
        const n=Math.min(vals.length,times.length);
        return{type:'scatter',x:times.slice(0,n),y:vals.slice(0,n),
          name:rid,stackgroup:'one',line:{color:ROBOT_COLORS[rid],width:1},mode:'lines'};
      });
      const l3=baseLay('Blocked Events Over Time (stacked)','Robots blocked',
        {yaxis:{title:'Robots blocked',range:[0,5]},uirevision:'a3'});

      const configs=[
        [t0,l0],[t1,l1],[t2fill,l2],[t3,l3]
      ];
      if(!initialized){
        configs.forEach(([tr,lay],i)=>Plotly.newPlot(DIVS[i],tr,lay,{displayModeBar:false,responsive:true}));
        initialized=true;
      }else{
        configs.forEach(([tr,lay],i)=>Plotly.react(DIVS[i],tr,lay,{displayModeBar:false,responsive:true}));
      }
    }).catch(()=>{});
}

update();
setInterval(update,1000);
window.addEventListener('resize',()=>{
  if(initialized)DIVS.forEach(d=>Plotly.relayout(d,{height:cellH()}));
});
</script>
</body>
</html>"""


def _live_heatmap_page_html() -> str:
    """Standalone HTML heatmap page — self-updates via Plotly.react(), no Streamlit involvement."""
    return r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  *{margin:0;padding:0;box-sizing:border-box}
  body{background:#fff;overflow:hidden}
  #chart{width:100vw;height:100vh}
  #status{position:absolute;top:4px;right:8px;font:10px monospace;color:#bbb;pointer-events:none}
</style>
</head>
<body>
<div id="chart"></div>
<div id="status">connecting…</div>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
<script>
const ROBOT_COLORS={robot_1:'#2196F3',robot_2:'#F44336',robot_3:'#4CAF50',robot_4:'#FF9800'};
const ROBOT_ORDER=['robot_1','robot_2','robot_3','robot_4'];
const OBJ_COLORS={Rack:'rgba(230,115,13,0.75)',Pillar:'rgba(60,60,60,0.85)',
  Barrier:'rgba(243,210,13,0.85)',Crate:'rgba(50,90,200,0.65)',
  DockBox:'rgba(184,133,72,0.70)',Pad:'rgba(50,200,80,0.55)'};

function objColor(id){for(const[p,c]of Object.entries(OBJ_COLORS))if(id.includes(p))return c;return'rgba(150,150,150,0.50)';}

let initialized=false;
let sampleCount=0;
const div=document.getElementById('chart');
const statusEl=document.getElementById('status');

function shapes(state){
  const s=[{type:'rect',x0:-0.5,y0:-7.5,x1:10.5,y1:7.5,
    line:{color:'#aaa',width:1.5},fillcolor:'rgba(245,245,240,1)',layer:'below'}];
  const z=state.zones||{};
  if(z.enabled){
    s.push({type:'rect',x0:-0.5,y0:0,x1:10.5,y1:7.5,fillcolor:'rgba(100,160,255,0.05)',line:{width:0},layer:'below'});
    s.push({type:'rect',x0:-0.5,y0:-7.5,x1:10.5,y1:0,fillcolor:'rgba(255,160,80,0.05)',line:{width:0},layer:'below'});
  }
  for(const o of(state.scene_objects||[])){
    const px=o.position[0],py=o.position[1],sx=o.scale[0],sy=o.scale[1];
    if(sx<0.15&&sy<0.15)continue;
    s.push({type:'rect',x0:px-sx/2,y0:py-sy/2,x1:px+sx/2,y1:py+sy/2,
      fillcolor:objColor(o.id),line:{color:'rgba(120,100,80,0.5)',width:1},layer:'below'});
  }
  return s;
}

function annotations(state){
  const a=[];
  const z=state.zones||{};
  if(z.enabled){
    a.push({x:10.2,y:6.8,text:'Zone A',showarrow:false,font:{size:11,color:'rgba(60,120,220,0.5)'},xanchor:'right'});
    a.push({x:10.2,y:-6.8,text:'Zone B',showarrow:false,font:{size:11,color:'rgba(200,100,20,0.5)'},xanchor:'right'});
  }
  return a;
}

function buildTraces(pts, state){
  const t=[];
  // trace 0: heatmap density (always 1 trace — empty arrays when no data)
  if(pts.length>1){
    t.push({type:'histogram2dcontour',
      x:pts.map(p=>p[0]),y:pts.map(p=>p[1]),
      colorscale:'YlOrRd',reversescale:false,
      nbinsx:50,nbinsy:50,
      contours:{showlabels:false,coloring:'fill'},
      line:{width:0},
      colorbar:{title:{text:'Dwell density'},thickness:14},
      opacity:0.82,name:'Dwell density',hoverinfo:'skip'});
  }else{
    t.push({type:'histogram2dcontour',x:[],y:[],name:'Dwell density',hoverinfo:'skip',showscale:false});
  }
  // traces 1-4: robot dots (always 4, empty if robot absent)
  const rd={};for(const r of(state.robots||[]))rd[r.id]=r;
  for(const rid of ROBOT_ORDER){
    const robot=rd[rid];
    if(!robot){t.push({type:'scatter',x:[],y:[],mode:'markers+text',name:rid,showlegend:false,hoverinfo:'skip'});continue;}
    const c=ROBOT_COLORS[rid]||'#9C27B0',lbl=rid.replace('robot_','R'),p=robot.position;
    t.push({type:'scatter',x:[p[0]],y:[p[1]],mode:'markers+text',name:rid,
      marker:{size:16,color:c,line:{color:'white',width:2}},
      text:[lbl],textposition:'middle center',
      textfont:{size:8,color:'white',family:'Arial Black'},
      showlegend:false,hoverinfo:'skip'});
  }
  return t;
}

function buildLayout(pts, state){
  return{
    title:{text:`Robot Dwell Heatmap  (${pts.length.toLocaleString()} position samples)`,font:{size:15}},
    xaxis:{range:[-1.5,11.5],title:'X (m)',showgrid:true,gridcolor:'#e0e0e0',scaleanchor:'y'},
    yaxis:{range:[-8.5,8.5],title:'Y (m)',showgrid:true,gridcolor:'#e0e0e0'},
    height:window.innerHeight,
    margin:{l:40,r:20,t:50,b:40},
    plot_bgcolor:'rgba(245,245,240,1)',paper_bgcolor:'white',
    uirevision:'heatmap',
    shapes:shapes(state),
    annotations:annotations(state)
  };
}

function update(){
  Promise.all([
    fetch('/state.json?t='+Date.now()).then(r=>r.ok?r.json():{}),
    fetch('/heatmap_data.json?t='+Date.now()).then(r=>r.ok?r.json():[])
  ]).then(([state,pts])=>{
    const tr=buildTraces(pts,state);
    const lay=buildLayout(pts,state);
    if(!initialized){Plotly.newPlot(div,tr,lay,{displayModeBar:false,responsive:true});initialized=true;}
    else{Plotly.react(div,tr,lay,{displayModeBar:false,responsive:true});}
    statusEl.textContent=`${pts.length.toLocaleString()} samples`;
  }).catch(()=>{statusEl.textContent='offline';});
}

update();
setInterval(update,2000);
window.addEventListener('resize',()=>{if(initialized)Plotly.relayout(div,{height:window.innerHeight});});
</script>
</body>
</html>"""


class _MapHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/state.json":
            if STATE_FILE.exists():
                data = STATE_FILE.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_response(404); self.end_headers()
        elif path == "/analytics_data.json":
            data = ANALYTICS_FILE.read_bytes() if ANALYTICS_FILE.exists() else b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif path == "/analytics":
            html = _live_analytics_page_html().encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        elif path == "/heatmap_data.json":
            data = HEATMAP_FILE.read_bytes() if HEATMAP_FILE.exists() else b"[]"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif path == "/heatmap":
            html = _live_heatmap_page_html().encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        else:
            html = _live_map_page_html().encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)

    def log_message(self, *_):
        pass


def _start_map_server():
    if st.session_state.get("_map_server_ok"):
        return
    try:
        srv = HTTPServer(("127.0.0.1", LIVE_MAP_PORT), _MapHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    except OSError:
        pass  # port already held by a previous Streamlit worker — that's fine
    st.session_state._map_server_ok = True


def build_map(state: dict) -> go.Figure:
    fig = go.Figure()

    # ── Warehouse floor boundary ──────────────────────────────────────────────
    fig.add_shape(
        type="rect", x0=-0.5, y0=-7.5, x1=10.5, y1=7.5,
        line=dict(color="#888", width=2),
        fillcolor="rgba(245, 245, 240, 1)",
        layer="below",
    )

    # ── Zone bands (when zones enabled) ──────────────────────────────────────
    zones = state.get("zones", {}) if state else {}
    if zones.get("enabled"):
        fig.add_shape(type="rect", x0=-0.5, y0=0, x1=10.5, y1=7.5,
                      fillcolor="rgba(100,160,255,0.07)", line=dict(width=0), layer="below")
        fig.add_shape(type="rect", x0=-0.5, y0=-7.5, x1=10.5, y1=0,
                      fillcolor="rgba(255,160,80,0.07)", line=dict(width=0), layer="below")
        fig.add_annotation(x=10.2, y=6.8, text="Zone A", showarrow=False,
                           font=dict(size=11, color="rgba(60,120,220,0.6)"), xanchor="right")
        fig.add_annotation(x=10.2, y=-6.8, text="Zone B", showarrow=False,
                           font=dict(size=11, color="rgba(200,100,20,0.6)"), xanchor="right")

    # ── Static scene objects ──────────────────────────────────────────────────
    for obj in state.get("scene_objects", []):
        px, py = obj["position"][0], obj["position"][1]
        sx, sy = obj["scale"][0], obj["scale"][1]

        # Skip very thin uprights — they read as tiny dots and clutter the map
        if sx < 0.15 and sy < 0.15:
            continue

        fig.add_shape(
            type="rect",
            x0=px - sx / 2, y0=py - sy / 2,
            x1=px + sx / 2, y1=py + sy / 2,
            fillcolor=_obj_color(obj["id"]),
            line=dict(width=0),
            layer="below",
        )

    # ── Trace 0: Waypoints (always 1 trace, empty if no data) ────────────────
    wps = state.get("waypoints", {})
    if wps:
        fig.add_trace(go.Scatter(
            x=[v[0] for v in wps.values()],
            y=[v[1] for v in wps.values()],
            mode="markers+text",
            marker=dict(symbol="star", size=14, color="gold",
                        line=dict(color="#333", width=1)),
            text=list(wps.keys()),
            textposition="top center",
            textfont=dict(size=8, color="#444"),
            name="Waypoints",
            hoverinfo="text",
            hovertext=[f"{n} ({v[0]:.1f}, {v[1]:.1f})" for n, v in wps.items()],
        ))
    else:
        fig.add_trace(go.Scatter(x=[], y=[], name="Waypoints",
                                 showlegend=False, hoverinfo="skip"))

    # ── Traces 1-16: path trails — always 4 robots × 4 segments (empty=[] when
    #    no data yet). Fixed trace count lets Plotly.react() do a data-only
    #    update without structural changes, eliminating the blink. ─────────────
    trail_data = st.session_state.get("trail_positions", {})
    for rid in ROBOT_ORDER:
        positions = trail_data.get(rid, [])
        color = ROBOT_COLORS.get(rid, "#9C27B0")
        h = color.lstrip("#")
        rv, gv, bv = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        n = len(positions)
        chunk = max(1, n // 4)
        for seg_i, alpha in enumerate([0.08, 0.16, 0.28, 0.45]):
            if n < 2:
                xs, ys = [], []
            else:
                start = seg_i * chunk
                end   = (seg_i + 1) * chunk + 1 if seg_i < 3 else n
                seg   = positions[start:end]
                xs = [p[0] for p in seg] if len(seg) >= 2 else []
                ys = [p[1] for p in seg] if len(seg) >= 2 else []
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines",
                line=dict(color=f"rgba({rv},{gv},{bv},{alpha})", width=3),
                showlegend=False, hoverinfo="skip",
            ))

    # ── Traces 17-20: Robots — always 4 traces, empty if robot not in state ──
    robot_dict = {r["id"]: r for r in state.get("robots", [])}
    anomalous_robots = {
        a["robot"] for a in state.get("anomalies", []) if not a.get("resolved")
    }
    for rid in ROBOT_ORDER:
        robot = robot_dict.get(rid)
        if robot is None:
            fig.add_trace(go.Scatter(x=[], y=[], mode="markers+text",
                                     name=rid, showlegend=False, hoverinfo="skip"))
            continue

        pos    = robot["position"]
        color  = ROBOT_COLORS.get(rid, "#9C27B0")
        label  = rid.replace("robot_", "R")
        status = robot.get("status", "?")
        target = robot.get("target", "?")

        opacity     = ROBOT_STATE_OPACITY.get(status, 0.7)
        task_id     = robot.get("task") or "—"
        done        = robot.get("tasks_done", 0)
        blocked     = robot.get("blocked", False)
        bat         = robot.get("battery", 100.0)
        dist_m      = robot.get("dist_m", 0.0)
        has_anomaly = rid in anomalous_robots
        is_maint    = status == "maintenance"
        border_c = ("#FF3300" if (blocked or has_anomaly)
                    else "#FF9900" if bat < 20
                    else "#9C27B0" if is_maint
                    else "white")
        border_w = 4.5 if (blocked or has_anomaly) else 3.5 if (bat < 20 or is_maint) else 2.5
        symbol   = "circle-x" if has_anomaly else "circle"

        fig.add_trace(go.Scatter(
            x=[pos[0]],
            y=[pos[1]],
            mode="markers+text",
            marker=dict(
                size=22,
                color=color,
                symbol=symbol,
                opacity=opacity,
                line=dict(color=border_c, width=border_w),
            ),
            text=[label],
            textposition="middle center",
            textfont=dict(size=9, color="white", family="Arial Black"),
            name=f"{rid}  [{status}]",
            hovertext=(
                f"<b>{rid}</b><br>"
                f"pos ({pos[0]:.2f}, {pos[1]:.2f})<br>"
                f"state: {status}{'  🔴 BLOCKED' if blocked else ''}<br>"
                f"target: {target}  |  task: {task_id}<br>"
                f"done: {done}  |  dist: {dist_m:.1f} m<br>"
                f"battery: {bat:.0f}%"
            ),
            hoverinfo="text",
        ))

    fig.update_layout(
        title=dict(text="Warehouse Live Map", font=dict(size=15)),
        xaxis=dict(range=[-1.5, 11.5], title="X (m)",
                   showgrid=True, gridcolor="#e0e0e0", scaleanchor="y"),
        yaxis=dict(range=[-8.5, 8.5], title="Y (m)",
                   showgrid=True, gridcolor="#e0e0e0"),
        height=520,
        margin=dict(l=40, r=20, t=45, b=40),
        showlegend=True,
        legend=dict(orientation="h", y=-0.18, font=dict(size=11)),
        plot_bgcolor="rgba(245,245,240,1)",
        paper_bgcolor="white",
        # Constant uirevision tells Plotly to update traces in-place rather than
        # clearing and redrawing the canvas — eliminates the per-second blink.
        uirevision="warehouse-map",
    )
    return fig


# ── Session state ─────────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Rolling time-series history (capped at 300 samples ≈ 5 minutes at 1 s/sample)
HISTORY_LEN = 300
TRAIL_LEN   = 60   # positions kept per robot for the path trail
if "ts_time"       not in st.session_state:
    st.session_state.ts_time       = []   # list of float (epoch seconds)
if "ts_tasks_done" not in st.session_state:
    st.session_state.ts_tasks_done = {}   # robot_id → list[int]
if "ts_battery"    not in st.session_state:
    st.session_state.ts_battery    = {}   # robot_id → list[float]
if "ts_blocked"    not in st.session_state:
    st.session_state.ts_blocked    = {}   # robot_id → list[int]  (0/1)
if "ts_dist"       not in st.session_state:
    st.session_state.ts_dist       = {}   # robot_id → list[float]
if "trail_positions" not in st.session_state:
    st.session_state.trail_positions = {}  # robot_id → list[(x, y)]
if "heatmap_xy" not in st.session_state:
    st.session_state.heatmap_xy = []      # all robot (x, y) positions this session
if "task_history" not in st.session_state:
    st.session_state.task_history = []    # accumulated completed tasks this session
if "seen_task_ids" not in st.session_state:
    st.session_state.seen_task_ids = set()
if "shift_report" not in st.session_state:
    st.session_state.shift_report = None


def _append_history(state: dict):
    """Append one data point from the latest state snapshot."""
    now = time.time()
    robots = state.get("robots", [])

    st.session_state.ts_time.append(now)

    for r in robots:
        rid = r["id"]
        for key, src in [
            ("ts_tasks_done", r.get("tasks_done", 0)),
            ("ts_battery",    r.get("battery",    100.0)),
            ("ts_blocked",    1 if r.get("blocked") else 0),
            ("ts_dist",       r.get("dist_m",     0.0)),
        ]:
            series = getattr(st.session_state, key)
            if rid not in series:
                series[rid] = []
            series[rid].append(src)

        # Trail: record (x, y) position
        pos = r.get("position", [0, 0])
        trail = st.session_state.trail_positions
        if rid not in trail:
            trail[rid] = []
        trail[rid].append((pos[0], pos[1]))
        if len(trail[rid]) > TRAIL_LEN:
            trail[rid] = trail[rid][-TRAIL_LEN:]

        # Heatmap: accumulate all positions (larger cap, never trimmed by robot)
        st.session_state.heatmap_xy.append((pos[0], pos[1]))

    # Cap heatmap points to avoid unbounded growth (~25 min at 4 robots × 1 Hz)
    if len(st.session_state.heatmap_xy) > 12_000:
        st.session_state.heatmap_xy = st.session_state.heatmap_xy[-12_000:]

    # Persist heatmap points so the iframe can fetch them without session state
    try:
        HEATMAP_FILE.write_text(json.dumps(list(st.session_state.heatmap_xy)))
    except OSError:
        pass

    # Trim all series to HISTORY_LEN
    if len(st.session_state.ts_time) > HISTORY_LEN:
        trim = len(st.session_state.ts_time) - HISTORY_LEN
        st.session_state.ts_time = st.session_state.ts_time[trim:]
        for key in ("ts_tasks_done", "ts_battery", "ts_blocked", "ts_dist"):
            series = getattr(st.session_state, key)
            for rid in series:
                series[rid] = series[rid][trim:]

    # Persist time-series for the analytics iframe
    try:
        t0 = st.session_state.ts_time[0] if st.session_state.ts_time else 0
        ANALYTICS_FILE.write_text(json.dumps({
            "times":      [round(t - t0, 1) for t in st.session_state.ts_time],
            "tasks_done": {k: list(v) for k, v in st.session_state.ts_tasks_done.items()},
            "battery":    {k: list(v) for k, v in st.session_state.ts_battery.items()},
            "blocked":    {k: list(v) for k, v in st.session_state.ts_blocked.items()},
            "dist":       {k: list(v) for k, v in st.session_state.ts_dist.items()},
        }))
    except OSError:
        pass

    # Accumulate completed tasks into session history
    for t in state.get("tasks", {}).get("recent", []):
        tid = t.get("id")
        if tid and t.get("status") == "done" and tid not in st.session_state.seen_task_ids:
            st.session_state.seen_task_ids.add(tid)
            completed_ts = t.get("completed_at")
            completed_str = (
                time.strftime("%H:%M:%S", time.localtime(completed_ts))
                if completed_ts else "—"
            )
            pri = t.get("priority", "medium")
            st.session_state.task_history.append({
                "Task ID":  tid,
                "Priority": {"high": "🔴 high", "medium": "🟡 medium", "low": "🟢 low"}.get(pri, pri),
                "Robot":    t.get("assigned_to") or "—",
                "Source":   t.get("source", "—"),
                "Drop-off": t.get("dropoff", "—"),
                "Completed": completed_str,
            })


def _relative_times() -> list:
    """Convert epoch timestamps to 'seconds ago' labels."""
    if not st.session_state.ts_time:
        return []
    return [round(t - st.session_state.ts_time[0], 1)
            for t in st.session_state.ts_time]


def build_analytics() -> list:
    """Return a list of Plotly figures for the Analytics tab."""
    times  = _relative_times()
    colors = {"robot_1": "#2196F3", "robot_2": "#F44336",
              "robot_3": "#4CAF50", "robot_4": "#FF9800"}

    if not times:
        return []

    # ── Chart 1: Tasks completed over time ───────────────────────────────────
    fig1 = go.Figure()
    for rid, vals in st.session_state.ts_tasks_done.items():
        if len(vals) == len(times):
            fig1.add_trace(go.Scatter(
                x=times, y=vals, name=rid,
                line=dict(color=colors.get(rid), width=2),
                mode="lines",
            ))
    fig1.update_layout(
        title="Tasks Completed Over Time",
        xaxis_title="Elapsed (s)", yaxis_title="Tasks done",
        height=280, margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(orientation="h", y=-0.3),
        plot_bgcolor="rgba(245,245,240,1)", paper_bgcolor="white",
        uirevision="analytics-tasks",
    )

    # ── Chart 2: Battery level over time ────────────────────────────────────
    fig2 = go.Figure()
    for rid, vals in st.session_state.ts_battery.items():
        if len(vals) == len(times):
            fig2.add_trace(go.Scatter(
                x=times, y=vals, name=rid,
                line=dict(color=colors.get(rid), width=2),
                mode="lines",
            ))
    fig2.add_hline(y=20, line_dash="dash", line_color="orange",
                   annotation_text="Low battery")
    fig2.add_hline(y=10, line_dash="dash", line_color="red",
                   annotation_text="Critical")
    fig2.update_layout(
        title="Battery Level Over Time",
        xaxis_title="Elapsed (s)", yaxis_title="Battery (%)",
        yaxis=dict(range=[0, 105]),
        height=280, margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(orientation="h", y=-0.3),
        plot_bgcolor="rgba(245,245,240,1)", paper_bgcolor="white",
        uirevision="analytics-battery",
    )

    # ── Chart 3: Distance travelled (cumulative) ─────────────────────────────
    fig3 = go.Figure()
    for rid, vals in st.session_state.ts_dist.items():
        if len(vals) == len(times):
            fig3.add_trace(go.Scatter(
                x=times, y=vals, name=rid,
                line=dict(color=colors.get(rid), width=2),
                fill="tozeroy", fillcolor=colors.get(rid, "#888").replace(")", ",0.08)").replace("rgb", "rgba"),
                mode="lines",
            ))
    fig3.update_layout(
        title="Distance Travelled (cumulative)",
        xaxis_title="Elapsed (s)", yaxis_title="Metres",
        height=280, margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(orientation="h", y=-0.3),
        plot_bgcolor="rgba(245,245,240,1)", paper_bgcolor="white",
        uirevision="analytics-dist",
    )

    # ── Chart 4: Blocked events (stacked area) ───────────────────────────────
    fig4 = go.Figure()
    for rid, vals in st.session_state.ts_blocked.items():
        if len(vals) == len(times):
            fig4.add_trace(go.Scatter(
                x=times, y=vals, name=rid,
                stackgroup="one",
                line=dict(color=colors.get(rid), width=1),
                mode="lines",
            ))
    fig4.update_layout(
        title="Blocked Events Over Time (stacked)",
        xaxis_title="Elapsed (s)", yaxis_title="Robots blocked",
        yaxis=dict(range=[0, 5]),
        height=280, margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(orientation="h", y=-0.3),
        plot_bgcolor="rgba(245,245,240,1)", paper_bgcolor="white",
        uirevision="analytics-blocked",
    )

    return [fig1, fig2, fig3, fig4]


def build_heatmap(state: dict) -> go.Figure:
    """2D density heatmap of all robot positions recorded this session."""
    pts = st.session_state.heatmap_xy
    fig = go.Figure()

    # Warehouse floor
    fig.add_shape(type="rect", x0=-0.5, y0=-7.5, x1=10.5, y1=7.5,
                  line=dict(color="#aaa", width=1.5),
                  fillcolor="rgba(245,245,240,1)", layer="below")

    # Rack outlines from scene objects
    for obj in (state or {}).get("scene_objects", []):
        px, py = obj["position"][0], obj["position"][1]
        sx, sy = obj["scale"][0], obj["scale"][1]
        if sx < 0.15 and sy < 0.15:
            continue
        fig.add_shape(type="rect",
                      x0=px - sx/2, y0=py - sy/2,
                      x1=px + sx/2, y1=py + sy/2,
                      fillcolor="rgba(180,160,130,0.35)",
                      line=dict(color="rgba(120,100,80,0.5)", width=1),
                      layer="below")

    if pts:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        fig.add_trace(go.Histogram2dContour(
            x=xs, y=ys,
            colorscale="YlOrRd",
            reversescale=False,
            nbinsx=50, nbinsy=50,
            contours=dict(showlabels=False, coloring="fill"),
            line=dict(width=0),
            colorbar=dict(title="Dwell density", thickness=14),
            opacity=0.82,
            name="Dwell density",
            hoverinfo="skip",
        ))

    # Zone bands if enabled
    zones = (state or {}).get("zones", {})
    if zones.get("enabled"):
        fig.add_shape(type="rect", x0=-0.5, y0=0, x1=10.5, y1=7.5,
                      fillcolor="rgba(100,160,255,0.05)", line=dict(width=0), layer="below")
        fig.add_shape(type="rect", x0=-0.5, y0=-7.5, x1=10.5, y1=0,
                      fillcolor="rgba(255,160,80,0.05)", line=dict(width=0), layer="below")
        fig.add_annotation(x=10.2, y=6.8, text="Zone A", showarrow=False,
                           font=dict(size=11, color="rgba(60,120,220,0.5)"), xanchor="right")
        fig.add_annotation(x=10.2, y=-6.8, text="Zone B", showarrow=False,
                           font=dict(size=11, color="rgba(200,100,20,0.5)"), xanchor="right")

    # Current robot positions
    for robot in (state or {}).get("robots", []):
        pos   = robot["position"]
        color = ROBOT_COLORS.get(robot["id"], "#9C27B0")
        label = robot["id"].replace("robot_", "R")
        fig.add_trace(go.Scatter(
            x=[pos[0]], y=[pos[1]],
            mode="markers+text",
            marker=dict(size=16, color=color, line=dict(color="white", width=2)),
            text=[label], textposition="middle center",
            textfont=dict(size=8, color="white", family="Arial Black"),
            name=robot["id"], showlegend=False, hoverinfo="skip",
        ))

    fig.update_layout(
        title=dict(text=f"Robot Dwell Heatmap  ({len(pts):,} position samples)", font=dict(size=15)),
        xaxis=dict(range=[-1.5, 11.5], title="X (m)",
                   showgrid=True, gridcolor="#e0e0e0", scaleanchor="y"),
        yaxis=dict(range=[-8.5, 8.5], title="Y (m)", showgrid=True, gridcolor="#e0e0e0"),
        height=500,
        margin=dict(l=40, r=20, t=50, b=40),
        plot_bgcolor="rgba(245,245,240,1)",
        paper_bgcolor="white",
        uirevision="heatmap",
    )
    return fig


# ── Sidebar controls ──────────────────────────────────────────────────────────
ALL_WAYPOINTS  = ["Home_1","Home_2","Home_3","Home_4",
                  "Rack_A1","Shelf_A","Rack_A2",
                  "Rack_B1","Shelf_B","Rack_B2",
                  "DropOff_A","DropOff_B"]
PICK_SOURCES   = ["Rack_A1","Shelf_A","Rack_A2","Rack_B1","Shelf_B","Rack_B2"]
DROP_OFFS      = ["DropOff_A","DropOff_B"]
ROBOT_IDS      = ["robot_1","robot_2","robot_3","robot_4"]

with st.sidebar:
    st.markdown("### 🤖 Robot Controls")

    # ── Recall All (emergency) ────────────────────────────────────────────────
    if st.button("🏠 Recall All — Send Home", use_container_width=True, type="primary"):
        _write_command({"type": "recall"})
        st.toast("Recalling all robots to home positions")

    # ── Fleet-wide buttons ────────────────────────────────────────────────────
    c1, c2 = st.columns(2)
    if c1.button("⏸ Pause All", use_container_width=True):
        _write_command({"type": "pause", "robot": "all"})
        st.toast("Paused all robots")
    if c2.button("▶ Resume All", use_container_width=True):
        _write_command({"type": "resume", "robot": "all"})
        st.toast("Resumed all robots")

    st.divider()

    # ── Per-robot controls ────────────────────────────────────────────────────
    for rid in ROBOT_IDS:
        label = rid.replace("robot_", "Robot ")
        color = ROBOT_COLORS.get(rid, "#9C27B0")
        st.markdown(
            f'<span style="display:inline-block;width:12px;height:12px;'
            f'border-radius:50%;background:{color};margin-right:6px"></span>'
            f'**{label}**',
            unsafe_allow_html=True,
        )
        ra, rb, rc = st.columns(3)
        if ra.button("⏸", key=f"pause_{rid}", help=f"Pause {rid}"):
            _write_command({"type": "pause", "robot": rid})
            st.toast(f"Paused {rid}")
        if rb.button("▶", key=f"resume_{rid}", help=f"Resume {rid}"):
            _write_command({"type": "resume", "robot": rid})
            st.toast(f"Resumed {rid}")

        dest = rc.selectbox(
            "→", ALL_WAYPOINTS, index=None,
            placeholder="Send to…",
            key=f"dest_{rid}",
            label_visibility="collapsed",
        )
        if dest:
            _write_command({"type": "send_to", "robot": rid, "waypoint": dest})
            st.toast(f"Sending {rid} → {dest}")

    st.divider()

    # ── Add task form ─────────────────────────────────────────────────────────
    st.markdown("### 📦 Add Task")
    with st.form("add_task_form", clear_on_submit=True):
        src      = st.selectbox("Source rack",   PICK_SOURCES)
        drop     = st.selectbox("Drop-off zone", DROP_OFFS)
        priority = st.radio("Priority", ["high", "medium", "low"],
                            index=1, horizontal=True)
        if st.form_submit_button("➕ Add Task", use_container_width=True):
            _write_command({"type": "add_task", "source": src,
                            "dropoff": drop, "priority": priority})
            st.toast(f"Task added: [{priority}] {src} → {drop}")

    st.divider()

    # ── Zone assignment ───────────────────────────────────────────────────────
    st.markdown("### 🗺️ Zone Assignment")
    ZONE_FILE = Path(__file__).parent / "zone_config.json"
    try:
        zc = json.loads(ZONE_FILE.read_text()) if ZONE_FILE.exists() else {"enabled": False, "assignments": {}}
    except Exception:
        zc = {"enabled": False, "assignments": {}}

    zones_on = st.toggle("Enable zones", value=zc.get("enabled", False))
    assignments = zc.get("assignments", {})
    if zones_on:
        zone_opts = ["A", "B"]
        for rid in ROBOT_IDS:
            label = rid.replace("robot_", "R")
            cur   = assignments.get(rid, "A" if rid in ("robot_1", "robot_2") else "B")
            assignments[rid] = st.radio(
                label, zone_opts, index=zone_opts.index(cur),
                horizontal=True, key=f"zone_{rid}",
            )
    new_zc = {"enabled": zones_on, "assignments": assignments}
    if new_zc != zc:
        ZONE_FILE.write_text(json.dumps(new_zc))

    st.divider()

    # ── Simulation speed ──────────────────────────────────────────────────────
    st.markdown("### ⚡ Sim Speed")
    SPEED_FILE = Path(__file__).parent / "sim_speed.json"
    speed = st.select_slider(
        "Speed multiplier",
        options=[0.25, 0.5, 1.0, 2.0, 4.0],
        value=1.0,
        format_func=lambda v: f"{v}×",
        label_visibility="collapsed",
    )
    labels = {0.25: "🐢 slow-mo", 0.5: "🐢 half", 1.0: "▶ normal", 2.0: "⚡ 2×", 4.0: "🚀 4×"}
    st.caption(labels.get(speed, f"{speed}×"))
    try:
        current = json.loads(SPEED_FILE.read_text()).get("speed", 1.0) if SPEED_FILE.exists() else 1.0
    except Exception:
        current = 1.0
    if speed != current:
        SPEED_FILE.write_text(json.dumps({"speed": speed}))
        st.toast(f"Sim speed → {speed}×")

# ── Page ──────────────────────────────────────────────────────────────────────
st.markdown("## ⚡🤖 WarehouseAI — Control Center")
st.caption("4-robot autonomous fleet · Isaac Sim 5.1 · Powered by Claude")

# Start the lightweight map server once — the iframe fetches state.json from it
# independently of Streamlit's render cycle, so the chart never blinks.
_start_map_server()

# Tabs are OUTSIDE any fragment — the tab widget itself never flickers.
# Each tab gets its own @st.fragment(run_every=1) so only that tab's content
# region refreshes every second; the tab bar and sidebar stay completely stable.
tab_live, tab_analytics = st.tabs(["🗺️  Live View", "📈  Analytics"])

# The map iframe is OUTSIDE the fragment — it lives at a stable position in the
# page tree and Streamlit never touches it during fragment re-runs.
with tab_live:
    st.components.v1.iframe(
        f"http://localhost:{LIVE_MAP_PORT}/",
        height=545, scrolling=False,
    )

# ── Live View tab ─────────────────────────────────────────────────────────────
with tab_live:
    @st.fragment(run_every=1)
    def _live_tab():
        state = load_state()
        if state is not None:
            _append_history(state)

        # Anomaly banners
        if state is not None:
            for a in [x for x in state.get("anomalies", []) if not x.get("resolved")]:
                msg = a.get("message", "Unknown anomaly")
                if a.get("level") == "error":
                    st.error(f"🚨 {msg}", icon="🚨")
                else:
                    st.warning(f"⚠️ {msg}", icon="⚠️")

        if state is None:
            st.info("No simulation data. Start `isaac_sim_warehouse.py` first.")

        col1, col2 = st.columns([3, 1])

        with col1:
            st.subheader("Robot Status")
            if state is not None:
                robots = state.get("robots", [])
                rows = []
                zone_cfg = state.get("zones", {})
                zone_map = zone_cfg.get("assignments", {}) if zone_cfg.get("enabled") else {}
                AUTO_CHARGE_PCT = 15.0
                for r in robots:
                    pos      = r.get("position", [0, 0, 0])
                    status   = r.get("status", "—")
                    blocked  = r.get("blocked", False)
                    bat      = r.get("battery", 100.0)
                    bat_icon = "🔋" if bat > 50 else ("🪫" if bat > 20 else "⚠️")
                    rid      = r.get("id", "—")
                    zone_badge = f" [Z{zone_map[rid]}]" if rid in zone_map else ""

                    eta_str = "—"
                    bat_series = st.session_state.ts_battery.get(rid, [])
                    if status in ("charging", "idle"):
                        eta_str = "charging" if status == "charging" else "—"
                    elif len(bat_series) >= 5 and bat > AUTO_CHARGE_PCT:
                        window = bat_series[-20:]
                        drain  = (window[0] - window[-1])
                        n      = len(window) - 1
                        drain_per_s = drain / max(n, 1)
                        if drain_per_s > 0.001:
                            secs = (bat - AUTO_CHARGE_PCT) / drain_per_s
                            mins = secs / 60
                            if mins > 99:
                                eta_str = "> 99 min"
                            elif mins < 2:
                                eta_str = f"🚨 {mins:.0f} min"
                            elif mins < 10:
                                eta_str = f"⚠️ {mins:.0f} min"
                            else:
                                eta_str = f"{mins:.0f} min"

                    maint_due  = r.get("maintenance_due", False)
                    cooldown_s = r.get("maint_cooldown_s", 0.0)
                    tasks_sm   = r.get("tasks_since_maint", 0)
                    dist_sm    = r.get("dist_since_maint", 0.0)
                    if status == "maintenance":
                        service_str = f"🔧 {cooldown_s:.0f}s"
                    elif maint_due:
                        service_str = "🔧 due"
                    else:
                        service_str = f"{tasks_sm}t / {dist_sm:.0f}m"

                    rows.append({
                        "ID":         rid + zone_badge,
                        "Pos (x, y)": f"({pos[0]:.2f}, {pos[1]:.2f})",
                        "State":      f"{STATUS_COLORS.get(status, '⬜')} {status}",
                        "Blocked":    "🔴" if blocked else "—",
                        "Target":     r.get("target", "—"),
                        "Task":       r.get("task") or "—",
                        "Done":       r.get("tasks_done", 0),
                        "Battery":    f"{bat_icon} {bat:.0f}%",
                        "Charge ETA": eta_str,
                        "Service":    service_str,
                        "Dist (m)":   r.get("dist_m", 0.0),
                        "Idle (s)":   r.get("idle_s", 0.0),
                    })
                st.dataframe(rows, use_container_width=True, key="robot_table")
            else:
                st.info("Waiting for data...")

            if state is not None:
                tasks_data = state.get("tasks", {})
                recent = tasks_data.get("recent", [])
                if recent:
                    st.subheader("Recent Tasks")
                    PRIORITY_BADGE = {"high": "🔴", "medium": "🟡", "low": "🟢"}
                    task_rows = []
                    for t in reversed(recent):
                        tstatus  = t.get("status", "?")
                        priority = t.get("priority", "medium")
                        sbadge   = {"pending": "🕐", "assigned": "🔄", "done": "✅"}.get(tstatus, "❓")
                        pbadge   = PRIORITY_BADGE.get(priority, "🟡")
                        deadline  = t.get("deadline")
                        now_ts    = time.time()
                        is_overdue = (
                            t.get("overdue", False) or
                            (deadline is not None and
                             tstatus in ("pending", "assigned") and
                             now_ts > deadline)
                        )
                        if tstatus == "done" or deadline is None:
                            dl_str = "✅" if tstatus == "done" else "—"
                        elif is_overdue:
                            dl_str = "⏰ overdue"
                        else:
                            secs = deadline - now_ts
                            dl_str = (f"{int(secs // 60)}m {int(secs % 60)}s"
                                      if secs >= 60 else f"{secs:.0f}s")
                        overdue_pfx = "⏰ " if is_overdue else ""
                        task_rows.append({
                            "ID":       t["id"],
                            "Pri":      f"{pbadge} {priority}",
                            "Status":   f"{overdue_pfx}{sbadge} {tstatus}",
                            "Source":   t.get("source", "—"),
                            "Drop-off": t.get("dropoff", "—"),
                            "Robot":    t.get("assigned_to") or "—",
                            "Deadline": dl_str,
                        })
                    st.dataframe(task_rows, use_container_width=True, key="recent_tasks")

        with col2:
            st.subheader("Overview")

            ts_done = st.session_state.ts_tasks_done
            ts_time = st.session_state.ts_time
            tasks_per_hour = 0.0
            if ts_done and len(ts_time) >= 10:
                n = len(ts_time)
                fleet = [sum(ts_done[rid][i] for rid in ts_done
                             if i < len(ts_done[rid])) for i in range(n)]
                window  = min(60, n)
                elapsed = ts_time[-1] - ts_time[-window]
                gained  = fleet[-1] - fleet[-window]
                if elapsed > 0:
                    tasks_per_hour = max(0.0, gained / elapsed * 3600)

            gauge_fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(tasks_per_hour, 1),
                number={"suffix": " /hr", "font": {"size": 26}},
                title={"text": "Fleet Throughput", "font": {"size": 13}},
                gauge={
                    "axis":  {"range": [0, 40], "tickwidth": 1, "tickcolor": "#666"},
                    "bar":   {"color": "#2196F3", "thickness": 0.25},
                    "bgcolor": "white",
                    "borderwidth": 1,
                    "bordercolor": "#ccc",
                    "steps": [
                        {"range": [0,  12], "color": "#ffebee"},
                        {"range": [12, 26], "color": "#fff9c4"},
                        {"range": [26, 40], "color": "#e8f5e9"},
                    ],
                    "threshold": {
                        "line":      {"color": "#4CAF50", "width": 3},
                        "thickness": 0.75,
                        "value":     30,
                    },
                },
            ))
            gauge_fig.update_layout(
                height=200, margin=dict(l=10, r=10, t=30, b=10),
                paper_bgcolor="white",
                uirevision="throughput-gauge",
            )
            st.plotly_chart(gauge_fig, use_container_width=True, key="throughput_gauge",
                            config={"displayModeBar": False})

            if state is not None:
                robots     = state.get("robots", [])
                tasks_data = state.get("tasks", {})

                picking    = sum(1 for r in robots if r.get("status") == "picking")
                delivering = sum(1 for r in robots if r.get("status") == "delivering")
                returning  = sum(1 for r in robots if r.get("status") == "returning")
                idle_count = sum(1 for r in robots if r.get("status") == "idle")
                maint_count = sum(1 for r in robots if r.get("status") == "maintenance")
                st.metric("🟦 Picking",    picking)
                st.metric("🟧 Delivering", delivering)
                st.metric("🟩 Returning",  returning)
                st.metric("⬜ Idle",       idle_count)
                st.metric("🔧 Maintenance", maint_count)
                st.divider()
                overdue_n = tasks_data.get("overdue", 0)
                st.metric("Tasks pending",  tasks_data.get("pending", 0))
                st.metric("Tasks assigned", tasks_data.get("assigned", 0))
                st.metric("Tasks done",     tasks_data.get("done", 0))
                st.metric("⏰ Overdue",     overdue_n)
                st.divider()
                st.markdown("**Battery**")
                for r in robots:
                    bat = r.get("battery", 100.0)
                    rid = r.get("id", "?")
                    st.progress(int(bat), text=f"{rid}: {bat:.0f}%")
                st.divider()
                total_dist = sum(r.get("dist_m", 0) for r in robots)
                total_done = sum(r.get("tasks_done", 0) for r in robots)
                st.metric("Fleet dist (m)", f"{total_dist:.1f}")
                st.metric("Fleet tasks",    total_done)
                st.divider()
                st.markdown("**🔔 Anomaly Log**")
                anom_history = state.get("anomaly_history", [])
                if anom_history:
                    for a in reversed(anom_history[-8:]):
                        icon   = "🚨" if a.get("level") == "error" else "⚠️"
                        strike = " ~~" if a.get("resolved") else ""
                        st.caption(f"{icon}{strike} {a.get('message','')}{strike}")
                else:
                    st.caption("No anomalies.")
            else:
                st.info("Waiting for data...")

        # ── Chat + command log ────────────────────────────────────────────────
        st.divider()
        chat_col, log_col = st.columns([3, 1])

        with chat_col:
            st.subheader("💬 AI Chat  *(ask questions or give commands)*")
            st.caption("Try: *'send robot_2 to Shelf_B'*, *'pause all robots'*, *'add a task from Rack_A1 to DropOff_B'*")

            for entry in st.session_state.chat_history:
                with st.chat_message(entry["role"]):
                    st.write(entry["content"])
                    if entry.get("command"):
                        cmd   = entry["command"]
                        ctype = cmd.get("type", "")
                        badge = {
                            "send_to":     "📍 send_to",
                            "pause":       "⏸️ pause",
                            "resume":      "▶️ resume",
                            "add_task":    "➕ add_task",
                            "cancel_task": "❌ cancel_task",
                        }.get(ctype, ctype)
                        st.caption(f"Command issued: **{badge}** — {json.dumps({k:v for k,v in cmd.items() if k != 'type'})}")

            prompt = st.chat_input("Ask or command the warehouse...")

            if prompt:
                st.session_state.chat_history.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.write(prompt)

                current_state = load_state()
                if current_state is None:
                    reply, cmd = "No simulation data available. Please start the simulator.", None
                else:
                    with st.spinner("Claude is thinking..."):
                        reply, cmd = ask_claude(prompt, current_state)

                chat_entry = {"role": "assistant", "content": reply, "command": cmd}
                st.session_state.chat_history.append(chat_entry)
                with st.chat_message("assistant"):
                    st.write(reply)
                    if cmd and cmd.get("type") != "status_only":
                        ctype = cmd.get("type", "")
                        st.caption(f"⚡ Command sent to sim: **{ctype}**")

        with log_col:
            st.markdown("**📋 Command Log**")
            if state is not None:
                log       = state.get("command_log", [])
                relay_log = state.get("relay_log", [])
                if log:
                    for log_entry in reversed(log[-8:]):
                        icon   = "✅" if log_entry.get("result") == "ok" else "❌"
                        robot  = log_entry.get("robot", log_entry.get("source", ""))
                        target = log_entry.get("waypoint", log_entry.get("dropoff", ""))
                        msg    = f"{log_entry.get('type','')}  {robot}"
                        if target:
                            msg += f" → {target}"
                        st.caption(f"{icon} {msg}")
                if relay_log:
                    for log_entry in reversed(relay_log[-5:]):
                        reason = log_entry.get("reason", "")
                        icon   = "🪫" if reason == "low_battery" else "📍"
                        st.caption(
                            f"🔄 {icon} relay  "
                            f"{log_entry.get('from','')} → {log_entry.get('to','')} "
                            f"task {log_entry.get('task','')}"
                        )
                if not log and not relay_log:
                    st.caption("No commands yet.")
            else:
                st.caption("Waiting for sim...")

    _live_tab()


# ── Analytics tab ─────────────────────────────────────────────────────────────
with tab_analytics:
    # Both chart sections are iframes — Streamlit never remounts them.
    st.components.v1.iframe(
        f"http://localhost:{LIVE_MAP_PORT}/heatmap",
        height=520, scrolling=False,
    )
    st.components.v1.iframe(
        f"http://localhost:{LIVE_MAP_PORT}/analytics",
        height=620, scrolling=False,
    )

    @st.fragment(run_every=1)
    def _analytics_tab():
        state = load_state()

        if not st.session_state.ts_time:
            st.info("Collecting data… charts appear after a few seconds of simulation.")
            return

        # Clear heatmap control
        btn_col, cap_col = st.columns([1, 5])
        if btn_col.button("🗑 Clear heatmap", use_container_width=True):
            st.session_state.heatmap_xy = []
            try:
                HEATMAP_FILE.write_text("[]")
            except OSError:
                pass
            st.rerun()
        cap_col.caption(f"{len(st.session_state.heatmap_xy):,} samples")

        # Fleet summary
        st.divider()
        if state is not None:
            robots     = state.get("robots", [])
            tasks_data = state.get("tasks", {})
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total tasks done", tasks_data.get("done", 0))
            m2.metric("Fleet dist (m)",   f"{sum(r.get('dist_m',0) for r in robots):.1f}")
            m3.metric("Avg battery",      f"{sum(r.get('battery',100) for r in robots)/max(len(robots),1):.0f}%")
            m4.metric("Data points",      len(st.session_state.ts_time))

        # ── Efficiency leaderboard ────────────────────────────────────────────
        st.divider()
        st.markdown("#### 🏆 Efficiency Leaderboard")
        if state is not None:
            robots  = state.get("robots", [])
            lb_rows = []
            for r in robots:
                rid      = r.get("id", "—")
                done     = r.get("tasks_done", 0)
                dist_m   = r.get("dist_m", 0.0)
                idle_s   = r.get("idle_s", 0.0)
                uptime_s = r.get("uptime_s", 1.0)
                bat      = r.get("battery", 100.0)

                tasks_hr      = done / max(uptime_s / 3600, 1 / 3600)
                dist_per_task = dist_m / done if done else 0.0
                utilization   = max(0.0, (1.0 - idle_s / max(uptime_s, 1)) * 100)
                dist_penalty  = min(dist_per_task / 50.0, 1.0)
                score = (0.5 * min(tasks_hr / 10.0, 1.0) * 100
                         + 0.3 * utilization
                         + 0.2 * (1.0 - dist_penalty) * 100)

                lb_rows.append({
                    "_score":          score,
                    "Robot":           rid,
                    "Tasks done":      done,
                    "Tasks / hr":      f"{tasks_hr:.1f}",
                    "Utilization":     f"{utilization:.0f}%",
                    "Dist / task (m)": f"{dist_per_task:.1f}",
                    "Battery":         f"{bat:.0f}%",
                    "Relays given":    r.get("relays_given", 0),
                    "Relays recv":     r.get("relays_received", 0),
                    "Score":           f"{score:.0f}",
                })

            lb_rows.sort(key=lambda x: x["_score"], reverse=True)
            medals = ["🥇", "🥈", "🥉", "  4."]
            for i, row in enumerate(lb_rows):
                row["Rank"] = medals[i] if i < len(medals) else f"  {i+1}."
                del row["_score"]

            cols_order = ["Rank", "Robot", "Tasks done", "Tasks / hr",
                          "Utilization", "Dist / task (m)", "Battery",
                          "Relays given", "Relays recv", "Score"]
            lb_rows = [{c: row[c] for c in cols_order} for row in lb_rows]
            st.dataframe(lb_rows, use_container_width=True, hide_index=True, key="leaderboard")
        else:
            st.caption("Waiting for simulation data.")

        # ── Export CSV ────────────────────────────────────────────────────────
        st.divider()
        st.markdown("#### 💾 Export Telemetry")
        times = _relative_times()
        if times:
            buf    = io.StringIO()
            writer = _csv.writer(buf)

            robot_ids  = sorted(st.session_state.ts_battery.keys())
            metrics    = ["battery", "tasks_done", "dist_m", "blocked"]
            series_map = {
                "battery":    st.session_state.ts_battery,
                "tasks_done": st.session_state.ts_tasks_done,
                "dist_m":     st.session_state.ts_dist,
                "blocked":    st.session_state.ts_blocked,
            }
            header = ["elapsed_s"] + [f"{rid}_{m}" for rid in robot_ids for m in metrics]
            writer.writerow(header)
            for i, t in enumerate(times):
                row = [t]
                for rid in robot_ids:
                    for m in metrics:
                        vals = series_map[m].get(rid, [])
                        row.append(vals[i] if i < len(vals) else "")
                writer.writerow(row)

            st.download_button(
                label="⬇ Download CSV",
                data=buf.getvalue().encode(),
                file_name="warehouse_telemetry.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            st.caption("No data yet — start the simulation first.")

        # ── Shift report ──────────────────────────────────────────────────────
        st.divider()
        st.markdown("#### 📝 Shift Report")
        rpt_btn, rpt_clear = st.columns([2, 1])
        if rpt_btn.button("🤖 Generate Shift Report", use_container_width=True,
                          disabled=state is None):
            with st.spinner("Claude is writing the report…"):
                try:
                    st.session_state.shift_report = generate_shift_report(state)
                except Exception as e:
                    st.session_state.shift_report = f"_Error generating report: {e}_"
        if rpt_clear.button("🗑 Clear", use_container_width=True,
                            disabled=st.session_state.shift_report is None):
            st.session_state.shift_report = None

        if st.session_state.shift_report:
            st.markdown(st.session_state.shift_report)
            st.download_button(
                label="⬇ Download report (.md)",
                data=st.session_state.shift_report.encode(),
                file_name="shift_report.md",
                mime="text/markdown",
            )
        else:
            st.caption("Click the button to generate a Claude-written handover report.")

        # ── Task history ──────────────────────────────────────────────────────
        st.divider()
        st.markdown("#### 📋 Task History")
        task_hist = st.session_state.task_history
        if task_hist:
            col_a, col_b = st.columns([3, 1])
            col_a.caption(f"{len(task_hist)} tasks completed this session")
            if col_b.button("🗑 Clear history", use_container_width=True):
                st.session_state.task_history  = []
                st.session_state.seen_task_ids = set()
                st.rerun()
            st.dataframe(list(reversed(task_hist)), use_container_width=True,
                         height=320, key="task_history_table")
        else:
            st.caption("No completed tasks yet.")

    _analytics_tab()
