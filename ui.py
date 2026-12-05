"""Visual system and self-contained HTML surfaces for the replay demo.

Everything here renders from exported JSON. No network calls, no API keys.
"""

from __future__ import annotations

import json
from typing import Any

PALETTE = {
    "void": "#080B14",
    "ink": "#0D1220",
    "panel": "#131A2B",
    "raise": "#1A2338",
    "line": "#243049",
    "text": "#E8EDF7",
    "muted": "#8FA0BF",
    "dim": "#5C6B8A",
    "supported": "#00E08A",
    "unsupported": "#FF3B5C",
    "contradicted": "#FFB020",
    "unchecked": "#64748B",
    "signal": "#3D8BFF",
    "judge": "#FF4FD8",
    "violet": "#9B6BFF",
}

CONFIG_COLORS = {
    "A": "#FF3B5C",
    "B": "#FF8A3D",
    "C": "#00E08A",
    "D": "#3D8BFF",
    "E": "#9B6BFF",
    "F": "#FF4FD8",
}

CONFIG_LABELS = {
    "A": "single prompt",
    "B": "writer + editor",
    "C": "research + fact-check",
    "D": "full · 1 round",
    "E": "full · 2 rounds",
    "F": "full · 3 rounds",
}


def shell_css() -> str:
    """Global Streamlit chrome styling."""
    p = PALETTE
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;700&display=swap');

:root {{
  --void:{p['void']}; --ink:{p['ink']}; --panel:{p['panel']}; --raise:{p['raise']};
  --line:{p['line']}; --text:{p['text']}; --muted:{p['muted']}; --dim:{p['dim']};
  --ok:{p['supported']}; --bad:{p['unsupported']}; --warn:{p['contradicted']};
  --signal:{p['signal']}; --judge:{p['judge']}; --violet:{p['violet']};
}}

html, body, [class*="css"] {{
  font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;
}}

#MainMenu, footer, header[data-testid="stHeader"] {{ visibility:hidden; height:0; }}

.stApp {{
  background:
    radial-gradient(1100px 620px at 8% -8%, rgba(61,139,255,.16), transparent 62%),
    radial-gradient(900px 520px at 96% 4%, rgba(155,107,255,.14), transparent 60%),
    radial-gradient(760px 480px at 50% 108%, rgba(0,224,138,.10), transparent 64%),
    var(--void);
  background-attachment:fixed;
}}

.stApp::before {{
  content:''; position:fixed; inset:0; pointer-events:none; z-index:0; opacity:.32;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='140' height='140'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.85' numOctaves='3'/%3E%3C/filter%3E%3Crect width='140' height='140' filter='url(%23n)' opacity='.5'/%3E%3C/svg%3E");
}}

.block-container {{ padding-top:1.4rem; padding-bottom:3rem; max-width:1560px; position:relative; z-index:1; }}

*::-webkit-scrollbar {{ width:11px; height:11px; }}
*::-webkit-scrollbar-track {{ background:var(--ink); border-radius:99px; }}
*::-webkit-scrollbar-thumb {{
  background:linear-gradient(180deg,var(--ok),var(--signal));
  border-radius:99px; border:3px solid var(--ink);
}}
*::-webkit-scrollbar-thumb:hover {{ background:linear-gradient(180deg,#5BFFC0,#7FB4FF); }}
* {{ scrollbar-color:var(--signal) var(--ink); scrollbar-width:thin; }}

section[data-testid="stSidebar"] {{
  background:linear-gradient(180deg,rgba(19,26,43,.96),rgba(13,18,32,.98));
  border-right:1px solid var(--line);
}}
section[data-testid="stSidebar"] > div {{ padding-top:1.1rem; }}
section[data-testid="stSidebar"] label {{ color:var(--muted) !important; font-size:.74rem !important;
  letter-spacing:.13em; text-transform:uppercase; font-weight:600; }}

div[data-baseweb="select"] > div {{
  background:var(--raise) !important; border:1px solid var(--line) !important;
  border-radius:11px !important; color:var(--text) !important;
}}
div[data-baseweb="select"] > div:hover {{ border-color:var(--signal) !important; }}

.stTabs [data-baseweb="tab-list"] {{
  gap:8px; background:rgba(19,26,43,.7); padding:7px; border-radius:14px;
  border:1px solid var(--line);
}}
.stTabs [data-baseweb="tab"] {{
  height:44px; border-radius:10px; color:var(--muted);
  font-family:'Space Grotesk',sans-serif; font-weight:600; letter-spacing:.02em;
  background:transparent; padding:0 22px;
}}
.stTabs [aria-selected="true"] {{
  background:linear-gradient(135deg,rgba(0,224,138,.18),rgba(61,139,255,.18));
  color:var(--text) !important; border:1px solid rgba(0,224,138,.34);
}}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display:none; }}

.masthead {{
  position:relative; overflow:hidden; border-radius:20px; padding:26px 30px;
  border:1px solid var(--line); margin-bottom:20px;
  background:
    linear-gradient(115deg,rgba(0,224,138,.13),rgba(61,139,255,.11) 42%,rgba(155,107,255,.13) 78%),
    var(--panel);
}}
.masthead::after {{
  content:''; position:absolute; right:-90px; top:-120px; width:340px; height:340px;
  background:radial-gradient(circle,rgba(0,224,138,.24),transparent 66%); filter:blur(14px);
}}
.masthead h1 {{
  font-family:'Space Grotesk',sans-serif; font-size:2.05rem; font-weight:700;
  margin:0 0 6px; letter-spacing:-.022em; position:relative;
  background:linear-gradient(96deg,#FFFFFF,#9FE9CC 46%,#9DC3FF);
  -webkit-background-clip:text; -webkit-text-fill-color:transparent;
}}
.masthead p {{ margin:0; color:var(--muted); font-size:.94rem; max-width:74ch; position:relative; }}
.eyebrow {{
  font-family:'JetBrains Mono',monospace; font-size:.68rem; letter-spacing:.24em;
  color:var(--ok); text-transform:uppercase; margin-bottom:10px; position:relative;
}}

.warnstrip {{
  display:flex; gap:12px; align-items:flex-start; margin-top:16px; padding:12px 15px;
  border-radius:12px; position:relative;
  background:rgba(255,176,32,.09); border:1px solid rgba(255,176,32,.32);
}}
.warnstrip b {{ color:var(--warn); font-family:'Space Grotesk',sans-serif; }}
.warnstrip span {{ color:var(--muted); font-size:.85rem; line-height:1.55; }}

.sidecard {{
  border:1px solid var(--line); border-radius:14px; padding:15px;
  background:linear-gradient(180deg,var(--panel),var(--ink)); margin-bottom:14px;
}}
.sidecard h4 {{
  font-family:'Space Grotesk',sans-serif; font-size:.78rem; letter-spacing:.15em;
  text-transform:uppercase; color:var(--muted); margin:0 0 12px;
}}
.legrow {{ display:flex; align-items:center; gap:10px; margin-bottom:9px; font-size:.83rem; }}
.legdot {{ width:11px; height:11px; border-radius:3px; flex:none; box-shadow:0 0 10px currentColor; }}
.legrow span {{ color:var(--muted); }}
.legrow b {{ color:var(--text); font-weight:600; }}

.statline {{ display:flex; justify-content:space-between; padding:7px 0;
  border-bottom:1px dashed rgba(36,48,73,.85); font-size:.83rem; }}
.statline:last-child {{ border-bottom:none; }}
.statline span {{ color:var(--dim); }}
.statline b {{ font-family:'JetBrains Mono',monospace; color:var(--text); }}

.empty {{
  border:1px dashed var(--line); border-radius:18px; padding:44px; text-align:center;
  background:var(--panel);
}}
.empty h3 {{ font-family:'Space Grotesk',sans-serif; color:var(--text); margin:0 0 10px; }}
.empty p {{ color:var(--muted); margin:0 0 18px; }}
.empty code {{
  display:inline-block; background:var(--void); border:1px solid var(--line);
  padding:12px 16px; border-radius:10px; color:var(--ok);
  font-family:'JetBrains Mono',monospace; font-size:.82rem; text-align:left;
}}

div[data-testid="stExpander"] {{
  border:1px solid var(--line); border-radius:12px; background:var(--panel);
}}
</style>
"""


def _esc(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")


def _fmt_pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.0f}%"


def evidence_lens(payload: dict[str, Any], config: str) -> str:
    """Interactive side-by-side verdict lens. Fully client-side."""
    p = PALETTE
    data = _esc(payload)
    return f"""
<!DOCTYPE html><html><head><meta charset="utf-8">
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
*{{box-sizing:border-box}}
html,body{{height:100%;margin:0}}
body{{
  font-family:'Inter',system-ui,sans-serif; color:{p['text']};
  background:
    radial-gradient(800px 400px at 12% -10%,rgba(61,139,255,.13),transparent 60%),
    radial-gradient(700px 380px at 92% 0%,rgba(155,107,255,.12),transparent 60%),
    {p['void']};
  overflow:hidden;
}}
*::-webkit-scrollbar{{width:10px;height:10px}}
*::-webkit-scrollbar-track{{background:{p['ink']};border-radius:99px}}
*::-webkit-scrollbar-thumb{{background:linear-gradient(180deg,{p['supported']},{p['signal']});border-radius:99px;border:3px solid {p['ink']}}}
*::-webkit-scrollbar-thumb:hover{{background:linear-gradient(180deg,#5BFFC0,#7FB4FF)}}
*{{scrollbar-color:{p['signal']} {p['ink']};scrollbar-width:thin}}

.shell{{display:flex;flex-direction:column;height:100vh}}

.bar{{
  display:flex;gap:10px;align-items:center;flex-wrap:wrap;
  padding:11px 16px;border-bottom:1px solid {p['line']};
  background:linear-gradient(180deg,rgba(19,26,43,.95),rgba(13,18,32,.9));
  backdrop-filter:blur(8px);flex:none;
}}
.grp{{display:flex;gap:5px;align-items:center;padding:4px;border-radius:11px;
  background:{p['ink']};border:1px solid {p['line']}}}
.chip{{
  border:none;cursor:pointer;padding:7px 13px;border-radius:8px;font-size:.76rem;
  font-family:'Space Grotesk',sans-serif;font-weight:600;letter-spacing:.03em;
  background:transparent;color:{p['muted']};transition:all .16s ease;white-space:nowrap;
}}
.chip:hover{{color:{p['text']};background:{p['raise']}}}
.chip.on{{background:linear-gradient(135deg,rgba(0,224,138,.22),rgba(61,139,255,.2));
  color:{p['text']};box-shadow:inset 0 0 0 1px rgba(0,224,138,.36)}}
.chip .dot{{display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:6px;
  vertical-align:middle;box-shadow:0 0 8px currentColor}}
select.ctl,input.ctl{{
  background:{p['raise']};border:1px solid {p['line']};color:{p['text']};
  border-radius:9px;padding:8px 11px;font-size:.78rem;font-family:'Inter',sans-serif;outline:none;
}}
select.ctl:focus,input.ctl:focus{{border-color:{p['signal']};box-shadow:0 0 0 3px rgba(61,139,255,.16)}}
input.ctl{{width:190px}}
input.ctl::placeholder{{color:{p['dim']}}}
.spacer{{flex:1}}
.hitcount{{font-family:'JetBrains Mono',monospace;font-size:.72rem;color:{p['dim']};white-space:nowrap}}

.stage{{flex:1;display:flex;min-height:0}}
.cols{{flex:1;display:grid;grid-template-columns:1fr 1fr;gap:14px;padding:14px;min-width:0}}
.col{{
  display:flex;flex-direction:column;min-height:0;border-radius:16px;overflow:hidden;
  border:1px solid {p['line']};background:linear-gradient(180deg,{p['panel']},{p['ink']});
}}
.colhead{{padding:15px 17px;border-bottom:1px solid {p['line']};flex:none;position:relative;overflow:hidden}}
.colhead::after{{content:'';position:absolute;left:0;right:0;top:0;height:2px}}
.col.base .colhead::after{{background:linear-gradient(90deg,{p['unsupported']},{p['contradicted']})}}
.col.ground .colhead::after{{background:linear-gradient(90deg,{p['supported']},{p['signal']})}}
.tagrow{{display:flex;align-items:baseline;gap:10px;margin-bottom:3px}}
.cfgtag{{font-family:'Space Grotesk',sans-serif;font-size:1.32rem;font-weight:700;letter-spacing:-.02em}}
.col.base .cfgtag{{color:{p['unsupported']}}}
.col.ground .cfgtag{{color:{p['supported']}}}
.cfgsub{{font-size:.75rem;color:{p['dim']};font-family:'JetBrains Mono',monospace}}
.bigrow{{display:flex;align-items:flex-end;gap:12px;margin-top:9px}}
.bignum{{font-family:'Space Grotesk',sans-serif;font-size:2.15rem;font-weight:700;line-height:.94;letter-spacing:-.03em}}
.biglab{{font-size:.7rem;color:{p['muted']};text-transform:uppercase;letter-spacing:.13em;padding-bottom:5px;line-height:1.35}}
.track{{height:7px;border-radius:99px;background:{p['void']};overflow:hidden;display:flex;margin-top:11px;
  border:1px solid {p['line']}}}
.track i{{display:block;height:100%;transition:width .8s cubic-bezier(.2,.8,.2,1)}}
.metarow{{display:flex;gap:14px;margin-top:9px;font-family:'JetBrains Mono',monospace;font-size:.7rem;color:{p['dim']};flex-wrap:wrap}}
.metarow b{{color:{p['muted']};font-weight:500}}

.timeline{{display:flex;gap:6px;padding:10px 17px;border-bottom:1px solid {p['line']};flex:none;
  overflow-x:auto;background:rgba(8,11,20,.5)}}
.rnd{{
  cursor:pointer;border:1px solid {p['line']};background:{p['raise']};border-radius:9px;
  padding:6px 11px;font-family:'JetBrains Mono',monospace;font-size:.7rem;color:{p['muted']};
  transition:all .16s ease;white-space:nowrap;display:flex;gap:7px;align-items:center;
}}
.rnd:hover{{border-color:{p['signal']};color:{p['text']};transform:translateY(-1px)}}
.rnd.ship{{border-color:rgba(0,224,138,.5);background:rgba(0,224,138,.12);color:{p['text']}}}
.rnd .badge{{font-size:.58rem;letter-spacing:.1em;color:{p['supported']};font-weight:700}}
.rnd .u{{color:{p['unsupported']}}}

.body{{flex:1;overflow-y:auto;padding:16px 18px 40px;line-height:1.78;font-size:.905rem}}
body.dense .body{{font-size:.815rem;line-height:1.6}}
.sent{{
  display:inline;cursor:pointer;padding:2px 3px;border-radius:5px;
  border-left:2px solid transparent;transition:background .15s ease,color .15s ease;
  animation:fade .45s ease both;
}}
@keyframes fade{{from{{opacity:0;transform:translateY(4px)}}to{{opacity:1;transform:none}}}}
.sent.v-SUPPORTED{{background:rgba(0,224,138,.10);border-left-color:{p['supported']}}}
.sent.v-UNSUPPORTED{{background:rgba(255,59,92,.13);border-left-color:{p['unsupported']}}}
.sent.v-CONTRADICTED{{background:rgba(255,176,32,.15);border-left-color:{p['contradicted']}}}
.sent.v-none{{background:rgba(100,116,139,.07);border-left-color:rgba(100,116,139,.45);color:{p['muted']}}}
.sent:hover{{background:rgba(61,139,255,.22);border-left-color:{p['signal']}}}
.sent.active{{
  background:rgba(61,139,255,.3);border-left-color:{p['signal']};
  box-shadow:0 0 0 1px rgba(61,139,255,.6),0 0 22px rgba(61,139,255,.28);
}}
.sent.dim{{opacity:.2}}
.sent mark{{background:rgba(255,176,32,.42);color:#fff;border-radius:3px;padding:0 2px}}
.para{{margin:0 0 13px}}
.note{{padding:26px;color:{p['dim']};font-size:.85rem;text-align:center}}

.drawer{{
  width:0;flex:none;overflow:hidden;border-left:1px solid {p['line']};
  background:linear-gradient(180deg,{p['panel']},{p['void']});
  transition:width .28s cubic-bezier(.2,.8,.2,1);display:flex;flex-direction:column;
}}
.drawer.open{{width:392px}}
.dhead{{padding:15px 17px;border-bottom:1px solid {p['line']};display:flex;
  align-items:center;justify-content:space-between;gap:10px;flex:none}}
.dtitle{{font-family:'Space Grotesk',sans-serif;font-size:.76rem;letter-spacing:.16em;
  text-transform:uppercase;color:{p['muted']}}}
.x{{cursor:pointer;background:{p['raise']};border:1px solid {p['line']};color:{p['muted']};
  border-radius:8px;width:28px;height:28px;font-size:1rem;line-height:1;transition:all .15s}}
.x:hover{{color:{p['unsupported']};border-color:{p['unsupported']}}}
.dbody{{flex:1;overflow-y:auto;padding:16px 17px 34px}}
.vchip{{
  display:inline-flex;align-items:center;gap:7px;padding:6px 12px;border-radius:99px;
  font-family:'Space Grotesk',sans-serif;font-size:.72rem;font-weight:700;letter-spacing:.1em;
  margin-bottom:14px;
}}
.vchip.SUPPORTED{{background:rgba(0,224,138,.16);color:{p['supported']};box-shadow:inset 0 0 0 1px rgba(0,224,138,.4)}}
.vchip.UNSUPPORTED{{background:rgba(255,59,92,.16);color:{p['unsupported']};box-shadow:inset 0 0 0 1px rgba(255,59,92,.4)}}
.vchip.CONTRADICTED{{background:rgba(255,176,32,.16);color:{p['contradicted']};box-shadow:inset 0 0 0 1px rgba(255,176,32,.4)}}
.vchip.none{{background:rgba(100,116,139,.16);color:{p['muted']};box-shadow:inset 0 0 0 1px rgba(100,116,139,.4)}}
.lab{{font-size:.64rem;letter-spacing:.18em;text-transform:uppercase;color:{p['dim']};
  margin:16px 0 7px;font-weight:600}}
.claimtext{{font-size:.87rem;line-height:1.62;color:{p['text']};
  background:{p['ink']};border:1px solid {p['line']};border-radius:10px;padding:12px}}
.reason{{font-size:.82rem;line-height:1.6;color:{p['muted']}}}
.quote{{
  font-family:'JetBrains Mono',monospace;font-size:.755rem;line-height:1.62;color:#CFE9DC;
  background:rgba(0,224,138,.06);border-left:2px solid {p['supported']};
  border-radius:0 9px 9px 0;padding:11px 13px;white-space:pre-wrap;word-break:break-word;
}}
.quote.bad{{background:rgba(255,59,92,.06);border-left-color:{p['unsupported']};color:#F5D3D9}}
.evidence{{
  font-family:'JetBrains Mono',monospace;font-size:.715rem;line-height:1.66;color:{p['muted']};
  background:{p['void']};border:1px solid {p['line']};border-radius:10px;padding:12px;
  white-space:pre-wrap;word-break:break-word;max-height:290px;overflow-y:auto;
}}
.src{{display:block;padding:9px 11px;border-radius:9px;background:{p['raise']};
  border:1px solid {p['line']};margin-bottom:7px;text-decoration:none;transition:all .15s}}
.src:hover{{border-color:{p['signal']};transform:translateX(2px)}}
.src b{{display:block;color:{p['text']};font-size:.79rem;font-weight:600;margin-bottom:3px}}
.src span{{display:block;color:{p['dim']};font-size:.66rem;font-family:'JetBrains Mono',monospace;
  word-break:break-all}}
.srcid{{display:inline-block;background:{p['signal']};color:#04101F;font-weight:700;
  border-radius:4px;padding:1px 6px;font-size:.62rem;margin-right:7px;font-family:'JetBrains Mono',monospace}}
.actions{{display:flex;gap:7px;margin-top:16px}}
.act{{flex:1;cursor:pointer;background:{p['raise']};border:1px solid {p['line']};
  color:{p['muted']};border-radius:9px;padding:9px;font-size:.73rem;font-weight:600;
  font-family:'Space Grotesk',sans-serif;transition:all .15s}}
.act:hover{{border-color:{p['supported']};color:{p['supported']}}}
.rounddraft{{font-size:.8rem;line-height:1.7;color:{p['muted']};white-space:pre-wrap;
  background:{p['void']};border:1px solid {p['line']};border-radius:10px;padding:13px;
  max-height:400px;overflow-y:auto}}
.kv{{display:flex;justify-content:space-between;padding:7px 0;border-bottom:1px dashed {p['line']};
  font-size:.78rem}}
.kv span{{color:{p['dim']}}}
.kv b{{font-family:'JetBrains Mono',monospace;color:{p['text']}}}
.toast{{
  position:fixed;bottom:18px;left:50%;transform:translateX(-50%) translateY(20px);
  background:{p['supported']};color:#04101F;padding:9px 18px;border-radius:99px;
  font-size:.76rem;font-weight:700;opacity:0;pointer-events:none;transition:all .25s;z-index:50;
  font-family:'Space Grotesk',sans-serif;
}}
.toast.show{{opacity:1;transform:translateX(-50%) translateY(0)}}
@media(max-width:1080px){{
  .cols{{grid-template-columns:1fr;overflow-y:auto}}
  .drawer.open{{position:absolute;right:0;top:0;bottom:0;width:min(392px,92vw);z-index:20;
    box-shadow:-20px 0 50px rgba(0,0,0,.6)}}
  .stage{{position:relative}}
}}
</style></head><body>
<div class="shell">
  <div class="bar">
    <div class="grp" id="filters"></div>
    <div class="grp">
      <select class="ctl" id="cfgsel" title="Grounded configuration"></select>
    </div>
    <div class="grp"><input class="ctl" id="q" placeholder="Search sentences…" autocomplete="off"></div>
    <div class="grp">
      <button class="chip on" id="sync">Sync scroll</button>
      <button class="chip" id="dense">Compact</button>
      <button class="chip" id="reset">Reset</button>
    </div>
    <div class="spacer"></div>
    <div class="hitcount" id="hits"></div>
  </div>
  <div class="stage">
    <div class="cols">
      <div class="col base">
        <div class="colhead" id="headA"></div>
        <div class="body" id="bodyA"></div>
      </div>
      <div class="col ground">
        <div class="colhead" id="headG"></div>
        <div class="timeline" id="timeline"></div>
        <div class="body" id="bodyG"></div>
      </div>
    </div>
    <aside class="drawer" id="drawer">
      <div class="dhead">
        <div class="dtitle" id="dtitle">Evidence</div>
        <button class="x" id="close">×</button>
      </div>
      <div class="dbody" id="dbody"></div>
    </aside>
  </div>
</div>
<div class="toast" id="toast">Copied</div>
<script>
const DATA = {data};
const CFG_LABELS = {_esc(CONFIG_LABELS)};
const COLORS = {{SUPPORTED:'{p['supported']}',UNSUPPORTED:'{p['unsupported']}',
  CONTRADICTED:'{p['contradicted']}',none:'{p['unchecked']}'}};
const state = {{config:{_esc(config)}, filter:'all', q:'', sync:true, dense:false, active:null}};

const $ = id => document.getElementById(id);
const esc = s => String(s==null?'':s).replace(/[&<>"]/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c]));
const pct = v => v==null ? '—' : Math.round(v*100)+'%';

function configs(){{ return Object.keys(DATA.configs||{{}}).sort(); }}
function grounded(){{ return configs().filter(c=>c!=='A'); }}

function buildFilters(){{
  const opts = [['all','All'],['UNSUPPORTED','Unsupported'],['CONTRADICTED','Contradicted'],
                ['SUPPORTED','Supported'],['none','Unchecked']];
  $('filters').innerHTML = opts.map(([k,l])=>{{
    const dot = k==='all' ? '' : `<span class="dot" style="background:${{COLORS[k]}};color:${{COLORS[k]}}"></span>`;
    return `<button class="chip ${{state.filter===k?'on':''}}" data-f="${{k}}">${{dot}}${{l}}</button>`;
  }}).join('');
  $('filters').querySelectorAll('[data-f]').forEach(b=>b.onclick=()=>{{
    state.filter=b.dataset.f; buildFilters(); applyFilter();
  }});
}}

function buildCfgSelect(){{
  const g = grounded();
  if(!g.includes(state.config)) state.config = g[0] || 'A';
  $('cfgsel').innerHTML = g.map(c=>
    `<option value="${{c}}" ${{c===state.config?'selected':''}}>${{c}} · ${{CFG_LABELS[c]||''}}</option>`).join('');
  $('cfgsel').onchange = e => {{ state.config=e.target.value; closeDrawer(); renderGround(); }};
}}

function stats(cfg){{
  const c = DATA.configs[cfg];
  const s = (c && c.sentences) || [];
  const tally = {{SUPPORTED:0,UNSUPPORTED:0,CONTRADICTED:0,none:0}};
  s.forEach(x=>{{ tally[x.checked && x.verdict ? x.verdict : 'none']++; }});
  return {{tally, total:s.length||1}};
}}

function head(el, cfg, side){{
  const c = DATA.configs[cfg];
  if(!c){{ el.innerHTML = `<div class="note">Configuration ${{cfg}} was not exported for this topic.</div>`; return; }}
  const st = stats(cfg), t = st.tally, n = st.total;
  const w = k => (t[k]/n*100).toFixed(1)+'%';
  const rate = c.corpus_unsupported_rate;
  const col = side==='base' ? COLORS.UNSUPPORTED : COLORS.SUPPORTED;
  const m = c.metrics||{{}};
  el.innerHTML = `
    <div class="tagrow"><div class="cfgtag">${{cfg}}</div>
      <div class="cfgsub">${{esc(CFG_LABELS[cfg]||c.config_name||'')}}</div></div>
    <div class="bigrow">
      <div class="bignum" style="color:${{col}}">${{pct(rate)}}</div>
      <div class="biglab">not verifiable<br>from corpus</div>
    </div>
    <div class="track">
      <i style="width:${{w('SUPPORTED')}};background:${{COLORS.SUPPORTED}}"></i>
      <i style="width:${{w('UNSUPPORTED')}};background:${{COLORS.UNSUPPORTED}}"></i>
      <i style="width:${{w('CONTRADICTED')}};background:${{COLORS.CONTRADICTED}}"></i>
      <i style="width:${{w('none')}};background:${{COLORS.none}}"></i>
    </div>
    <div class="metarow">
      <div><b>${{t.SUPPORTED}}</b> supported</div>
      <div><b>${{t.UNSUPPORTED}}</b> unsupported</div>
      <div><b>${{t.CONTRADICTED}}</b> contradicted</div>
      <div><b>${{t.none}}</b> unchecked</div>
      ${{m.total_tokens!=null?`<div><b>${{m.total_tokens.toLocaleString()}}</b> tokens</div>`:''}}
    </div>`;
}}

function renderSentences(el, cfg){{
  const c = DATA.configs[cfg];
  if(!c || !(c.sentences||[]).length){{
    el.innerHTML = `<div class="note">No draft exported for this configuration.</div>`; return;
  }}
  let html = '<p class="para">';
  c.sentences.forEach((s,i)=>{{
    const v = s.checked && s.verdict ? s.verdict : 'none';
    html += `<span class="sent v-${{v}}" data-cfg="${{cfg}}" data-i="${{i}}" data-v="${{v}}"
      style="animation-delay:${{Math.min(i*11,520)}}ms">${{esc(s.text)}}</span> `;
    if((i+1)%5===0) html += '</p><p class="para">';
  }});
  el.innerHTML = html + '</p>';
  el.querySelectorAll('.sent').forEach(node=>{{
    node.onclick = ()=> selectSentence(node.dataset.cfg, +node.dataset.i, node);
  }});
}}

function renderTimeline(){{
  const c = DATA.configs[state.config];
  const rounds = (c && c.rounds) || [];
  if(!rounds.length){{ $('timeline').style.display='none'; return; }}
  $('timeline').style.display='flex';
  $('timeline').innerHTML = rounds.map(r=>`
    <div class="rnd ${{r.selected?'ship':''}}" data-r="${{r.round}}">
      <span>R${{r.round}}</span>
      <span class="u">${{r.unsupported==null?'—':r.unsupported}}u</span>
      <span>${{r.editor_score==null?'—':r.editor_score}}★</span>
      ${{r.selected?'<span class="badge">SHIPPED</span>':''}}
    </div>`).join('');
  $('timeline').querySelectorAll('[data-r]').forEach(n=>{{
    n.onclick = ()=> openRound(+n.dataset.r);
  }});
}}

function applyFilter(){{
  const q = state.q.trim().toLowerCase();
  let shown = 0, matched = 0;
  document.querySelectorAll('.sent').forEach(n=>{{
    const v = n.dataset.v;
    const pass = state.filter==='all' || v===state.filter;
    n.classList.toggle('dim', !pass);
    const raw = DATA.configs[n.dataset.cfg].sentences[+n.dataset.i].text;
    if(q){{
      const low = raw.toLowerCase();
      if(low.includes(q)){{
        matched++;
        const idx = low.indexOf(q);
        n.innerHTML = esc(raw.slice(0,idx))+'<mark>'+esc(raw.slice(idx,idx+q.length))+'</mark>'+esc(raw.slice(idx+q.length));
      }} else {{ n.textContent = raw; }}
    }} else {{ n.textContent = raw; }}
    if(pass) shown++;
  }});
  $('hits').textContent = `${{shown}} in view` + (q?` · ${{matched}} match${{matched===1?'':'es'}}`:'');
}}

function selectSentence(cfg, i, node){{
  document.querySelectorAll('.sent.active').forEach(n=>n.classList.remove('active'));
  if(node) node.classList.add('active');
  const s = DATA.configs[cfg].sentences[i];
  state.active = {{cfg,i}};
  const v = s.checked && s.verdict ? s.verdict : 'none';
  const label = v==='none' ? 'NOT CHECKED' : v;
  const titles = DATA.source_titles||{{}}, urls = DATA.source_urls||{{}};
  const srcs = (s.source_ids||[]).map(id=>`
    <a class="src" href="${{esc(urls[id]||'#')}}" target="_blank" rel="noopener noreferrer">
      <b><span class="srcid">${{esc(id)}}</span>${{esc(titles[id]||'Source')}}</b>
      <span>${{esc(urls[id]||'')}}</span></a>`).join('');
  const quoteCls = v==='SUPPORTED' ? 'quote' : 'quote bad';
  $('dtitle').textContent = `${{cfg}} · claim detail`;
  $('dbody').innerHTML = `
    <div class="vchip ${{v}}">${{label}}</div>
    <div class="lab">Claim</div>
    <div class="claimtext">${{esc(s.text)}}</div>
    ${{s.reason?`<div class="lab">Verifier reasoning</div><div class="reason">${{esc(s.reason)}}</div>`:''}}
    ${{s.quote? `<div class="lab">Supporting quote</div><div class="${{quoteCls}}">${{esc(s.quote)}}</div>` : ''}}
    ${{srcs?`<div class="lab">Cited sources</div>${{srcs}}`:''}}
    ${{s.evidence?`<div class="lab">Evidence shown to the verifier</div><div class="evidence">${{esc(s.evidence)}}</div>`
      :`<div class="lab">Evidence</div><div class="reason">This sentence carries no citation, so no source evidence was retrieved for it.</div>`}}
    <div class="actions">
      <button class="act" id="copy">Copy claim JSON</button>
    </div>`;
  $('drawer').classList.add('open');
  $('copy').onclick = ()=> copyText(JSON.stringify(s,null,2));
}}

function openRound(r){{
  const c = DATA.configs[state.config];
  const round = (c.rounds||[]).find(x=>x.round===r);
  if(!round) return;
  document.querySelectorAll('.sent.active').forEach(n=>n.classList.remove('active'));
  $('dtitle').textContent = `${{state.config}} · round ${{r}}`;
  $('dbody').innerHTML = `
    <div class="vchip ${{round.selected?'SUPPORTED':'none'}}">${{round.selected?'SHIPPED ROUND':'NOT SHIPPED'}}</div>
    <div class="kv"><span>Unsupported claims</span><b>${{round.unsupported==null?'—':round.unsupported}}</b></div>
    <div class="kv"><span>Uncited sentences</span><b>${{round.uncited==null?'—':round.uncited}}</b></div>
    <div class="kv"><span>Editor score</span><b>${{round.editor_score==null?'—':round.editor_score}}</b></div>
    <div class="lab">Round draft</div>
    <div class="rounddraft">${{esc(round.draft)}}</div>
    <div class="lab">Note</div>
    <div class="reason">Per-sentence verdicts are computed for the shipped round only. Earlier rounds are
    shown as raw text so you can see what best-round selection rejected.</div>`;
  $('drawer').classList.add('open');
}}

function closeDrawer(){{
  $('drawer').classList.remove('open');
  document.querySelectorAll('.sent.active').forEach(n=>n.classList.remove('active'));
  state.active=null;
}}

function copyText(t){{
  const done = ()=>{{ const el=$('toast'); el.classList.add('show'); setTimeout(()=>el.classList.remove('show'),1300); }};
  if(navigator.clipboard && navigator.clipboard.writeText){{
    navigator.clipboard.writeText(t).then(done).catch(()=>fallback(t,done));
  }} else fallback(t,done);
}}
function fallback(t,done){{
  const ta=document.createElement('textarea'); ta.value=t; ta.style.position='fixed'; ta.style.opacity='0';
  document.body.appendChild(ta); ta.select();
  try{{ document.execCommand('copy'); done(); }}catch(e){{}}
  document.body.removeChild(ta);
}}

function renderGround(){{
  head($('headG'), state.config, 'ground');
  renderSentences($('bodyG'), state.config);
  renderTimeline();
  applyFilter();
}}

function renderAll(){{
  buildCfgSelect(); buildFilters();
  if(DATA.configs.A) head($('headA'),'A','base'), renderSentences($('bodyA'),'A');
  else $('headA').innerHTML='<div class="cfgtag" style="color:{p['dim']}">A</div><div class="cfgsub">baseline not exported</div>',
       $('bodyA').innerHTML='<div class="note">Run the baseline exporter for this topic to enable the comparison.</div>';
  renderGround();
}}

let lock=false;
function linkScroll(a,b){{
  a.addEventListener('scroll',()=>{{
    if(!state.sync||lock) return; lock=true;
    const ra=a.scrollTop/Math.max(1,a.scrollHeight-a.clientHeight);
    b.scrollTop=ra*(b.scrollHeight-b.clientHeight);
    requestAnimationFrame(()=>{{lock=false}});
  }});
}}
linkScroll($('bodyA'),$('bodyG')); linkScroll($('bodyG'),$('bodyA'));

$('q').oninput = e => {{ state.q=e.target.value; applyFilter(); }};
$('sync').onclick = e => {{ state.sync=!state.sync; e.target.classList.toggle('on',state.sync); }};
$('dense').onclick = e => {{ state.dense=!state.dense; document.body.classList.toggle('dense',state.dense);
  e.target.classList.toggle('on',state.dense); }};
$('reset').onclick = ()=>{{
  state.filter='all'; state.q=''; $('q').value=''; state.sync=true; state.dense=false;
  $('sync').classList.add('on'); $('dense').classList.remove('on'); document.body.classList.remove('dense');
  $('bodyA').scrollTop=0; $('bodyG').scrollTop=0; closeDrawer(); buildFilters(); applyFilter();
}};
$('close').onclick = closeDrawer;
document.addEventListener('keydown',e=>{{ if(e.key==='Escape') closeDrawer(); }});

renderAll();
</script></body></html>
"""


def _bar_chart(study: dict[str, Any]) -> str:
    """SVG bar chart of corpus unsupported rate by configuration."""
    p = PALETTE
    rows = [(c, d) for c, d in sorted(study["configs"].items()) if d.get("corpus_mean") is not None]
    if not rows:
        return ""
    w, h = 720, 300
    pad_l, pad_b, pad_t = 46, 52, 22
    plot_h = h - pad_b - pad_t
    bw = (w - pad_l - 20) / len(rows)
    bars, labels, grid = [], [], []
    for i in range(6):
        y = pad_t + plot_h * (1 - i / 5)
        grid.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w-16}" y2="{y:.1f}" stroke="{p["line"]}" stroke-width="1"/>'
            f'<text x="{pad_l-9}" y="{y+4:.1f}" fill="{p["dim"]}" font-size="10" text-anchor="end" font-family="JetBrains Mono">{i/5:.1f}</text>'
        )
    for i, (cfg, d) in enumerate(rows):
        val = d["corpus_mean"]
        bh = plot_h * val
        x = pad_l + i * bw + bw * 0.19
        y = pad_t + plot_h - bh
        color = CONFIG_COLORS.get(cfg, p["signal"])
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw*0.62:.1f}" height="{bh:.1f}" rx="5" '
            f'fill="{color}" opacity="0.82"><animate attributeName="height" from="0" to="{bh:.1f}" dur="0.7s" fill="freeze"/>'
            f'<animate attributeName="y" from="{pad_t+plot_h:.1f}" to="{y:.1f}" dur="0.7s" fill="freeze"/></rect>'
            f'<text x="{x+bw*0.31:.1f}" y="{y-8:.1f}" fill="{p["text"]}" font-size="12" font-weight="600" '
            f'text-anchor="middle" font-family="JetBrains Mono">{val:.2f}</text>'
        )
        labels.append(
            f'<text x="{x+bw*0.31:.1f}" y="{h-30}" fill="{color}" font-size="14" font-weight="700" '
            f'text-anchor="middle" font-family="Space Grotesk">{cfg}</text>'
            f'<text x="{x+bw*0.31:.1f}" y="{h-15}" fill="{p["dim"]}" font-size="9.5" '
            f'text-anchor="middle" font-family="JetBrains Mono">n={d.get("n","?")}</text>'
        )
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px">'
        + "".join(grid) + "".join(bars) + "".join(labels)
        + f'<text x="{pad_l}" y="14" fill="{p["dim"]}" font-size="10" font-family="JetBrains Mono">corpus unsupported rate ↓ better</text>'
        + "</svg>"
    )


def _scatter(study: dict[str, Any]) -> str:
    """SVG cost-vs-grounding scatter with direct labels."""
    p = PALETTE
    pts = [
        (c, d) for c, d in sorted(study["configs"].items())
        if d.get("corpus_mean") is not None and d.get("tokens_mean")
    ]
    if not pts:
        return ""
    w, h = 720, 320
    pad_l, pad_b, pad_t, pad_r = 52, 46, 20, 90
    xs = [d["tokens_mean"] for _, d in pts]
    xmax = max(xs) * 1.12
    plot_w, plot_h = w - pad_l - pad_r, h - pad_b - pad_t
    grid, dots = [], []
    for i in range(6):
        y = pad_t + plot_h * (1 - i / 5)
        grid.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w-pad_r}" y2="{y:.1f}" stroke="{p["line"]}"/>'
            f'<text x="{pad_l-9}" y="{y+4:.1f}" fill="{p["dim"]}" font-size="10" text-anchor="end" font-family="JetBrains Mono">{i/5:.1f}</text>'
        )
    for i in range(5):
        x = pad_l + plot_w * i / 4
        grid.append(
            f'<text x="{x:.1f}" y="{h-24}" fill="{p["dim"]}" font-size="9.5" text-anchor="middle" font-family="JetBrains Mono">'
            f'{int(xmax*i/4/1000)}k</text>'
        )
    for cfg, d in pts:
        x = pad_l + plot_w * (d["tokens_mean"] / xmax)
        y = pad_t + plot_h * (1 - d["corpus_mean"])
        color = CONFIG_COLORS.get(cfg, p["signal"])
        dots.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="{color}" opacity="0.24"/>'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}"/>'
            f'<text x="{x+13:.1f}" y="{y+4:.1f}" fill="{color}" font-size="12.5" font-weight="700" font-family="Space Grotesk">{cfg}</text>'
        )
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px">'
        + "".join(grid) + "".join(dots)
        + f'<text x="{pad_l}" y="13" fill="{p["dim"]}" font-size="10" font-family="JetBrains Mono">unsupported ↓</text>'
        + f'<text x="{w-pad_r}" y="{h-6}" fill="{p["dim"]}" font-size="10" text-anchor="end" font-family="JetBrains Mono">total tokens →</text>'
        + "</svg>"
    )


def _judge_chart(judges: dict[str, Any]) -> str:
    """Grouped win-rate bars, one hue per judge."""
    p = PALETTE
    if not judges:
        return ""
    pairs = sorted(judges.keys())
    names = sorted({j for pair in judges.values() for j in pair})
    hues = [p["signal"], p["supported"], p["violet"], p["contradicted"]]
    w, h = 720, 260
    pad_l, pad_b, pad_t = 46, 56, 24
    plot_h = h - pad_b - pad_t
    gw = (w - pad_l - 24) / len(pairs)
    bw = gw * 0.62 / max(1, len(names))
    out = []
    for i in range(5):
        y = pad_t + plot_h * (1 - i / 4)
        out.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w-20}" y2="{y:.1f}" stroke="{p["line"]}"/>'
            f'<text x="{pad_l-9}" y="{y+4:.1f}" fill="{p["dim"]}" font-size="10" text-anchor="end" font-family="JetBrains Mono">{i/4:.2f}</text>'
        )
    ymid = pad_t + plot_h * 0.5
    out.append(f'<line x1="{pad_l}" y1="{ymid:.1f}" x2="{w-20}" y2="{ymid:.1f}" stroke="{p["muted"]}" stroke-dasharray="5 5" opacity="0.6"/>')
    for gi, pair in enumerate(pairs):
        for ji, name in enumerate(names):
            rec = judges[pair].get(name)
            if not rec or not rec["n"]:
                continue
            rate = rec["wins"] / rec["n"]
            bh = plot_h * rate
            x = pad_l + gi * gw + gw * 0.19 + ji * bw
            y = pad_t + plot_h - bh
            color = hues[ji % len(hues)]
            out.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw*0.86:.1f}" height="{bh:.1f}" rx="4" fill="{color}" opacity="0.85"/>'
                f'<text x="{x+bw*0.43:.1f}" y="{y-7:.1f}" fill="{p["text"]}" font-size="10.5" text-anchor="middle" font-family="JetBrains Mono">{rec["wins"]}/{rec["n"]}</text>'
            )
        out.append(
            f'<text x="{pad_l+gi*gw+gw*0.5:.1f}" y="{h-30}" fill="{p["muted"]}" font-size="11.5" text-anchor="middle" font-family="Space Grotesk">{pair}</text>'
        )
    legend = " ".join(
        f'<rect x="{pad_l + i*128}" y="{h-14}" width="9" height="9" rx="2" fill="{hues[i%len(hues)]}"/>'
        f'<text x="{pad_l + i*128 + 14}" y="{h-6}" fill="{p["dim"]}" font-size="10" font-family="JetBrains Mono">{n}</text>'
        for i, n in enumerate(names)
    )
    return f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px">' + "".join(out) + legend + "</svg>"


def results_view(study: dict[str, Any]) -> str:
    """Study results surface: cards, charts, findings."""
    p = PALETTE
    cfgs = study["configs"]

    def rate(c: str) -> float | None:
        return cfgs.get(c, {}).get("corpus_mean")

    a, c_, f = rate("A"), rate("C"), rate("F")
    tok_c = cfgs.get("C", {}).get("tokens_mean")
    tok_f = cfgs.get("F", {}).get("tokens_mean")
    premium = f"{(tok_f / tok_c - 1) * 100:.0f}%" if tok_c and tok_f else "—"

    cards = [
        ("Verifiable claims", f"{_fmt_pct(1-a if a is not None else None)} → {_fmt_pct(1-c_ if c_ is not None else None)}",
         "single prompt → research + fact-check", p["supported"]),
        ("Editor token premium", f"+{premium}", "F versus C, comparable round budget", p["contradicted"]),
        ("Revision improved grounding", "4/10 · 5/10", "two rounds · three rounds — a coin flip", p["signal"]),
        ("Baseline prose wins", "19/20 · 17/20", "blind, order-swapped, two model families", p["judge"]),
    ]
    card_html = "".join(
        f'<div class="card" style="--accent:{col}"><div class="clab">{esc_(lab)}</div>'
        f'<div class="cval">{esc_(val)}</div><div class="csub">{esc_(sub)}</div></div>'
        for lab, val, sub, col in cards
    )

    findings = [
        ("Evidence beats critique", p["supported"],
         "Adding a research corpus moves corpus-verifiable claims from roughly 31% to 88%. "
         "Adding an editor loop without research changes nothing measurable."),
        ("The editor costs more and grounds worse", p["contradicted"],
         "Config C (no editor) uses fewer tokens than F and achieves better mean grounding. "
         "Blind judging finds no prose-quality difference between them."),
        ("Revision expands rather than repairs", p["unsupported"],
         "18 of 20 multi-round runs grew. The editor's suggestions asked for new sections; "
         "the writer added them uncited. Forbidding expansion cut unsupported rate 0.295 → 0.188 on paired replay."),
        ("Most internal failures are citation discipline", p["signal"],
         "In the worst run, 37 of 40 unsupported claims carried no citation at all. "
         "The internal metric conflates missing tags with unverifiable facts."),
        ("The guardrail was wrong 4 out of 4 times", p["judge"],
         "A code check that downgraded verdicts when a quote was not verbatim disagreed with every "
         "human label. It was demoted to an annotation."),
        ("The annotator drifted, not the instrument", p["violet"],
         "The same verifier scored κ = 0.444 and κ = −0.190 in two sessions because the human rubric changed. "
         "The grader now prints a fixed rubric before every claim."),
    ]
    find_html = "".join(
        f'<div class="find" style="--accent:{col}"><div class="fdot"></div>'
        f'<div><b>{esc_(t)}</b><p>{esc_(b)}</p></div></div>'
        for t, col, b in findings
    )

    rows = "".join(
        f'<tr><td><span class="pill" style="background:{CONFIG_COLORS.get(c,p["signal"])}">{c}</span>'
        f'<span class="rl">{esc_(CONFIG_LABELS.get(c,""))}</span></td>'
        f'<td>{d.get("n","—")}</td>'
        f'<td class="num">{_fmt(d.get("corpus_mean"))}</td>'
        f'<td class="num">{_fmt(d.get("corpus_median"))}</td>'
        f'<td class="num">{_fmt(d.get("internal_mean"))}</td>'
        f'<td class="num">{_fmt_int(d.get("tokens_mean"))}</td>'
        f'<td class="num">{_fmt(d.get("rounds_mean"))}</td></tr>'
        for c, d in sorted(cfgs.items())
    )

    return f"""
<!DOCTYPE html><html><head><meta charset="utf-8">
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
*{{box-sizing:border-box}}
html,body{{margin:0;height:100%}}
body{{font-family:'Inter',system-ui,sans-serif;color:{p['text']};background:{p['void']};
  overflow-y:auto;padding:20px 22px 44px}}
*::-webkit-scrollbar{{width:10px}}
*::-webkit-scrollbar-track{{background:{p['ink']};border-radius:99px}}
*::-webkit-scrollbar-thumb{{background:linear-gradient(180deg,{p['supported']},{p['signal']});border-radius:99px;border:3px solid {p['ink']}}}
*{{scrollbar-color:{p['signal']} {p['ink']};scrollbar-width:thin}}
.src-note{{font-family:'JetBrains Mono',monospace;font-size:.68rem;color:{p['dim']};
  letter-spacing:.1em;text-transform:uppercase;margin-bottom:14px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:13px;margin-bottom:22px}}
.card{{position:relative;overflow:hidden;border:1px solid {p['line']};border-radius:15px;padding:17px;
  background:linear-gradient(160deg,{p['panel']},{p['ink']});animation:rise .5s ease both}}
.card::before{{content:'';position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--accent)}}
.card::after{{content:'';position:absolute;right:-40px;top:-40px;width:120px;height:120px;border-radius:50%;
  background:var(--accent);opacity:.09;filter:blur(18px)}}
@keyframes rise{{from{{opacity:0;transform:translateY(10px)}}to{{opacity:1;transform:none}}}}
.clab{{font-size:.66rem;letter-spacing:.16em;text-transform:uppercase;color:{p['dim']};margin-bottom:9px;font-weight:600}}
.cval{{font-family:'Space Grotesk',sans-serif;font-size:1.72rem;font-weight:700;color:var(--accent);
  letter-spacing:-.025em;line-height:1.05;margin-bottom:7px}}
.csub{{font-size:.755rem;color:{p['muted']};line-height:1.45}}
.panel{{border:1px solid {p['line']};border-radius:16px;padding:19px;margin-bottom:18px;
  background:linear-gradient(180deg,{p['panel']},{p['ink']})}}
.ptitle{{font-family:'Space Grotesk',sans-serif;font-size:.95rem;font-weight:600;margin:0 0 4px}}
.psub{{font-size:.775rem;color:{p['muted']};margin:0 0 16px;line-height:1.5}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}
@media(max-width:900px){{.grid2{{grid-template-columns:1fr}}}}
table{{width:100%;border-collapse:collapse;font-size:.8rem}}
th{{text-align:left;font-size:.63rem;letter-spacing:.15em;text-transform:uppercase;color:{p['dim']};
  padding:0 10px 10px;font-weight:600;border-bottom:1px solid {p['line']}}}
td{{padding:11px 10px;border-bottom:1px solid rgba(36,48,73,.6);color:{p['muted']}}}
td.num{{font-family:'JetBrains Mono',monospace;color:{p['text']}}}
.pill{{display:inline-block;width:22px;height:22px;line-height:22px;text-align:center;border-radius:6px;
  color:#04101F;font-weight:700;font-family:'Space Grotesk',sans-serif;font-size:.78rem;margin-right:10px}}
.rl{{font-size:.76rem}}
.find{{display:flex;gap:13px;padding:14px 0;border-bottom:1px dashed {p['line']}}}
.find:last-child{{border-bottom:none}}
.fdot{{width:9px;height:9px;border-radius:3px;background:var(--accent);flex:none;margin-top:6px;
  box-shadow:0 0 12px var(--accent)}}
.find b{{font-family:'Space Grotesk',sans-serif;font-size:.9rem;color:{p['text']};display:block;margin-bottom:5px}}
.find p{{margin:0;font-size:.815rem;color:{p['muted']};line-height:1.6}}
.caveat{{border:1px solid rgba(255,176,32,.32);background:rgba(255,176,32,.08);border-radius:13px;
  padding:15px 17px;margin-bottom:18px}}
.caveat b{{color:{p['contradicted']};font-family:'Space Grotesk',sans-serif;font-size:.85rem}}
.caveat p{{margin:7px 0 0;font-size:.8rem;color:{p['muted']};line-height:1.6}}
</style></head><body>
<div class="src-note">source · {esc_(study['source'])}</div>
<div class="cards">{card_html}</div>
<div class="caveat">
  <b>What these numbers do not measure</b>
  <p>"Unsupported" means not verifiable from the ten retrieved sources — not false. The single-prompt
  baseline never saw the corpus, so its parametric claims are penalised by construction. This is a
  verifiability metric, which is the right product requirement for a cited article, and not a truth metric.
  No live-web truth check has been performed.</p>
</div>
<div class="grid2">
  <div class="panel"><div class="ptitle">Grounding by configuration</div>
    <div class="psub">Mean fraction of claims not verifiable from the frozen corpus.</div>{_bar_chart(study)}</div>
  <div class="panel"><div class="ptitle">Cost versus grounding</div>
    <div class="psub">Totals include each fixture's original research cost.</div>{_scatter(study)}</div>
</div>
<div class="panel"><div class="ptitle">Blind prose-quality judging</div>
  <div class="psub">Right-hand config's win rate. Citation tags stripped, identity hidden, order swapped.
  Dashed line is parity.</div>{_judge_chart(study['judges'])}</div>
<div class="panel"><div class="ptitle">Full results table</div>
  <div class="psub">Internal rate is cited-source scoped; corpus rate is the cross-config comparison.</div>
  <table><thead><tr><th>Configuration</th><th>n</th><th>Corpus mean</th><th>Median</th>
  <th>Internal</th><th>Tokens</th><th>Rounds</th></tr></thead><tbody>{rows}</tbody></table></div>
<div class="panel"><div class="ptitle">Findings, including the negative ones</div>
  <div class="psub">Three of these argue against the pipeline's own design.</div>{find_html}</div>
</body></html>
"""


def esc_(s: Any) -> str:
    return (
        str(s if s is not None else "")
        .replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


def _fmt(v: Any) -> str:
    return "—" if v is None else f"{v:.3f}"


def _fmt_int(v: Any) -> str:
    return "—" if v is None else f"{int(round(v)):,}"