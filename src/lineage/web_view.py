"""발표 모드 화면(LINEAGE_SIMPLE_VIEW=on). 검색·답변·검증은 그대로이고 보이는 모양만 다르다.

Streamlit 사용자 부품 하나가 화면 전체를 그린다. 배경은 수집한 논문의 실제 인용 그래프다.
논문과 모델에서 온 글은 data 로만 넘기고 화면에서는 textContent 로 넣는다(HTML 로 해석하지 않는다).
"""
import re
from base64 import b64encode
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

import streamlit as st

from . import config
from .evidence import claim_entries, shown_sentences, where
from .search import ALIASES
from .result_view import STATUS, labels_ko, plain, source_url

# 수집 데이터 크기(발표 자료와 같은 값). 데이터를 다시 모으면 여기도 고친다.
FACTS = (("744", "논문"), ("18,506", "인용 관계"), ("33", "본문까지 읽은 논문"))
PROJECT = "paper_lineage"                                  # 다른 조회와 같은 프로젝트 태그
GRAPH_NODES = ("MATCH (p:Paper {project:$project}) WHERE p.year IS NOT NULL "
               "RETURN p.pid AS id, p.year AS year, p.title AS title ORDER BY p.pid")
GRAPH_EDGES = "MATCH (a:Paper {project:$project})-[:CITES]->(b:Paper {project:$project}) RETURN a.pid AS a, b.pid AS b"

# Streamlit 기본 여백을 없애 부품이 화면 전체를 쓰게 한다. 글꼴은 문서에 선언해야 부품 안에서도 쓸 수 있다
FONT_FILE = Path(__file__).with_name("assets") / "PretendardVariable.woff2"     # OFL, 옆에 라이선스 파일
MAP_FILE = Path(__file__).with_name("assets") / "earth-mask.png"               # Natural Earth, 공공 자료
PAGE_CSS = """<style>
header[data-testid="stHeader"] {display:none}
.stApp {background:#EAF3FF}
::selection {background:#CFE0FF}
.stMainBlockContainer {max-width:100%; padding:0}
.stMainBlockContainer [data-testid="stVerticalBlock"] {gap:0}
[data-testid="stSpinner"] {padding:1rem 2rem}
</style>"""


@lru_cache(maxsize=1)
def page_style() -> str:
    """여백 CSS 에 글꼴을 붙인다. 글꼴 파일이 없으면 기기 글꼴을 쓴다."""
    if not FONT_FILE.is_file():
        return PAGE_CSS
    face = ("<style>@font-face {font-family:'Lineage Pretendard'; font-weight:45 920; font-display:swap; "
            f"src:url(data:font/woff2;base64,{b64encode(FONT_FILE.read_bytes()).decode()}) format('woff2')}}</style>")
    return PAGE_CSS + face


CSS = """
:host {--ink:#0B1B34; --mist:#5C7394; --blue:#1F5FE0; --pale:#F3F8FF; --line:rgba(31,95,224,.14); --ok:#14704A; --hold:#8A5A12; --stop:#A12D2D;
  --font:"Lineage Pretendard",-apple-system,"Apple SD Gothic Neo",sans-serif;
  --sheet:#FFFFFF; --text:#1A2A48; --sub:#48608A; --rule:#E3ECFA; --edge:#D6E3F9; --tint:#F4F8FF; --wire:#8FB2F0;
  --ok-bg:#EAF6F0; --hold-bg:#FCF3E3; --stop-bg:#FBECEC; --r-sheet:20px; --r-node:12px; --r-ctl:8px; --ease:cubic-bezier(.23,1,.32,1)}
* {margin:0; padding:0; box-sizing:border-box}
.page {color:var(--ink); font-family:var(--font); word-break:keep-all; line-height:1.5; letter-spacing:-.011em;
  -webkit-font-smoothing:antialiased; background:#fff}
.stage {position:relative; min-height:100vh; min-height:max(100vh,720px); overflow:hidden; display:flex; flex-direction:column;
  background:linear-gradient(180deg,#FFFFFF 0%,#F5F9FF 46%,#E4EFFF 100%)}
/* 배경은 도형 없이 빛으로만: 위의 옅은 하늘빛은 천천히 흐르고, 아래에는 지구 뒤에서 올라오는 새벽빛 */
.sky {position:absolute; inset:0; overflow:hidden; pointer-events:none}
.sky i {position:absolute; display:block; border-radius:50%}
.sky i:nth-child(1) {left:-18%; top:-22%; width:68%; height:86%; animation:drift 26s ease-in-out infinite alternate;
  background:radial-gradient(closest-side,rgba(150,195,255,.30),rgba(150,195,255,.12) 55%,rgba(150,195,255,0))}
.sky i:nth-child(2) {right:-20%; top:-14%; width:66%; height:92%; animation:drift 34s ease-in-out -9s infinite alternate-reverse;
  background:radial-gradient(closest-side,rgba(150,222,255,.26),rgba(150,222,255,.10) 55%,rgba(150,222,255,0))}
.sky i:nth-child(3) {left:-5%; right:-5%; bottom:-46%; height:100%; animation:dawn 11s ease-in-out infinite alternate;
  background:radial-gradient(closest-side,rgba(105,165,255,.40),rgba(130,185,255,.18) 52%,rgba(130,185,255,0))}
@keyframes drift {from {transform:translate3d(-3%,-2%,0) scale(1)} to {transform:translate3d(6%,5%,0) scale(1.12)}}
@keyframes dawn {from {opacity:.72} to {opacity:1}}
@media (prefers-reduced-motion:reduce) {.sky i {animation:none}}
canvas {position:absolute; inset:0; width:100%; height:100%; pointer-events:none; display:block}
nav {position:relative; display:flex; justify-content:space-between; align-items:center; padding:30px 48px}
.brand {display:flex; align-items:center; gap:10px; font:600 15px var(--font); cursor:pointer; background:none; border:0; color:var(--ink)}
.brand i {width:16px; height:16px; border-radius:50%; background:conic-gradient(from 210deg,#1F5FE0,#A9CFFF,#1F5FE0); display:block}
.src-note {font-size:13px; color:#52688C}
.in {position:relative; display:flex; flex-direction:column; align-items:center; text-align:center;
  width:min(720px,calc(100% - 40px)); margin:max(24px,8vh) auto 0}
h1 {font-size:clamp(34px,4.2vw,54px); font-weight:300; line-height:1.3; letter-spacing:-.04em; color:#0B1B34}
h1 em {font-style:normal; font-weight:600; color:var(--blue)}
.lead {font-size:16px; font-weight:400; color:#465C80; margin-top:14px; letter-spacing:-.005em}
.dock {width:100%; margin-top:40px}
form {display:flex; gap:10px; align-items:center; background:rgba(255,255,255,.9); backdrop-filter:blur(24px) saturate(1.6);
  border:1px solid rgba(31,95,224,.12); border-radius:999px; padding:9px 9px 9px 30px;
  box-shadow:0 2px 6px rgba(11,27,52,.04),0 30px 70px -28px rgba(31,95,224,.42); transition:box-shadow .3s,border-color .3s}
form:focus-within {border-color:rgba(31,95,224,.4); box-shadow:0 2px 6px rgba(11,27,52,.05),0 34px 80px -26px rgba(31,95,224,.55)}
input {caret-color:var(--blue); flex:1; min-width:0; border:0; background:transparent; font:400 17px var(--font); letter-spacing:-.015em; color:var(--ink); outline:0}
input::placeholder {color:#647A9E}
form button {flex:none; width:48px; height:48px; border:0; border-radius:50%; background:var(--blue); color:#fff; cursor:pointer;
  font:300 22px/1 var(--font); transition:transform .25s cubic-bezier(.16,1,.3,1),background .2s}
form button:hover {background:#184FC4; transform:scale(1.05)} form button:disabled {opacity:.5; cursor:default}
button:focus-visible, a:focus-visible, summary:focus-visible {outline:2px solid var(--blue); outline-offset:3px}
.facts {display:flex; justify-content:center; flex-wrap:wrap; gap:6px 26px; margin-top:22px; font-size:13px; color:#52688C}
.facts b {font-weight:600; color:#30476B; margin-right:5px; font-variant-numeric:tabular-nums}
.seek {display:none}
.busy .seek {display:block; position:relative; width:min(860px,calc(100% - 48px)); margin:13vh auto 0; text-align:center; animation:rise .8s cubic-bezier(.16,1,.3,1) both}
.seek .q {font-size:clamp(24px,2.6vw,34px); font-weight:300; line-height:1.55; letter-spacing:-.03em; color:#0B1B34}
.seek .now {display:inline-flex; align-items:baseline; gap:10px; margin-top:28px; padding:10px 20px; border-radius:999px;
  background:rgba(255,255,255,.85); box-shadow:0 14px 34px -18px rgba(31,95,224,.55); font-size:14px; font-weight:500; color:var(--blue)}
.seek .now span {display:inline-flex; gap:3px; margin-left:-6px}
.seek .now i {width:4px; height:4px; border-radius:50%; background:var(--blue); animation:dot 1.3s ease-in-out infinite}
.seek .now i:nth-child(2) {animation-delay:.2s} .seek .now i:nth-child(3) {animation-delay:.4s}
@keyframes dot {0%,100% {opacity:.2} 45% {opacity:1}}
.busy .in {display:none}
.page.busy .stage {min-height:max(100vh,720px); padding-bottom:0}

.answered h1, .answered .lead, .answered .facts {display:none}
.answered canvas {top:auto; bottom:0; height:360px}
.answered nav {padding-top:24px; padding-bottom:24px}
.answered .in {margin:24px auto 0; width:min(760px,calc(100% - 32px)); padding:0 0 184px}
.answered .dock {margin-top:0}
.answered form {padding:6px 6px 6px 24px; border-color:var(--edge); background:var(--sheet)}
.answered form button {width:44px; height:44px}
/* 읽는 화면: 가운데 놓인 문서 한 장을 가는 선으로 답, 인용 흐름, 근거로 나눈다 */
.answered.short .stage {padding-bottom:176px}
.answered.short .ans {margin-top:auto}
.answered.short .in {margin-bottom:auto; padding-bottom:0}
.ans {position:relative; width:min(760px,calc(100% - 32px)); margin:8px auto 0; animation:rise .5s var(--ease) both}
.asked {max-width:640px; margin:0 auto; text-align:center; font-size:28px; font-weight:600; line-height:1.45; letter-spacing:-.026em; color:var(--ink); text-wrap:balance; overflow-wrap:anywhere}
.sheet {margin-top:24px; border-radius:var(--r-sheet); background:var(--sheet); overflow:hidden;
  box-shadow:0 0 0 1px var(--line), 0 1px 3px rgba(20,60,140,.05), 0 24px 56px -32px rgba(20,60,140,.3)}
.part {padding:32px 40px}
.part + .part {border-top:1px solid var(--rule)}
.head {display:flex; align-items:center; gap:12px; height:32px}
.head h2 {font-size:15px; font-weight:700; line-height:24px; letter-spacing:-.014em; color:var(--ink)}
.state {display:inline-flex; align-items:center; gap:8px; height:28px; padding:0 12px 0 8px; line-height:1; border-radius:999px; font-size:13px; font-weight:600}
.state:before, .copy:before {content:""; width:14px; height:14px; background:currentColor; -webkit-mask:var(--icon) center/contain no-repeat; mask:var(--icon) center/contain no-repeat}
.state {--icon:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round'%3E%3Ccircle cx='12' cy='12' r='9'/%3E%3Cpath d='M12 8v5M12 16.5v.1'/%3E%3C/svg%3E")}
.state.green {--icon:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='9'/%3E%3Cpath d='m8 12.5 2.8 2.8L16 9.5'/%3E%3C/svg%3E")}
.green {color:var(--ok); background:var(--ok-bg)} .orange {color:var(--hold); background:var(--hold-bg)} .red {color:var(--stop); background:var(--stop-bg)} .gray {color:var(--sub); background:var(--tint)}
.note-r {margin-left:auto; line-height:24px; font-size:13px; color:var(--sub); font-variant-numeric:tabular-nums}
.copy {margin-left:auto; display:inline-flex; align-items:center; gap:8px; height:32px; font:500 13px/1 var(--font); color:var(--sub); background:var(--sheet); border:1px solid var(--edge); border-radius:var(--r-ctl); padding:0 12px; cursor:pointer;
  transition:color .15s ease,border-color .15s ease,transform .12s var(--ease);
  --icon:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linejoin='round'%3E%3Crect x='9' y='9' width='12' height='12' rx='2'/%3E%3Cpath d='M5 15H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v1'/%3E%3C/svg%3E")}
.copy:active {transform:scale(.97); background:var(--tint)} .copy:focus-visible {outline:2px solid var(--blue); outline-offset:2px}
.answer {max-width:42em; margin-top:16px; font-size:15.5px; font-weight:400; line-height:1.8; letter-spacing:-.01em; color:var(--text)}
.answer p {text-wrap:pretty; overflow-wrap:break-word} .answer p + p {margin-top:8px} .answer .c {display:inline-block; max-width:100%}
.answer em {font-style:normal; font-weight:600; white-space:nowrap; color:var(--ink)}
.answer .w {animation:say .3s ease-out both}
@keyframes say {from {opacity:0} to {opacity:1}}
.held .answer {font-size:19px; font-weight:600; line-height:1.65}
.gap {margin-top:20px; padding:16px 20px; border-radius:var(--r-node); background:var(--tint); font-size:14px; color:var(--text); line-height:1.75; overflow-wrap:break-word; text-wrap:pretty}
.gap b {display:block; margin-bottom:4px; font-size:13px; font-weight:700; color:var(--sub)}
/* 인용 흐름: 논문은 마디, 인용 방향은 곧은 화살표 */
.chain {--axis:44px; display:flex; align-items:stretch; margin-top:16px}
.chain + .chain {margin-top:16px}
.paper {flex:1 1 0; min-width:0; padding:12px 16px 16px; border-radius:var(--r-node); background:var(--tint); border:1px solid var(--edge)}
.paper .y {display:block; min-height:20px; font-size:12px; line-height:20px; color:var(--sub); font-variant-numeric:tabular-nums}
.paper h3 {font-size:16px; font-weight:700; line-height:24px; letter-spacing:-.016em; color:var(--ink); overflow-wrap:anywhere; text-wrap:balance}
.paper p {margin-top:8px; font-size:12px; line-height:16px; letter-spacing:0; color:var(--sub); word-break:normal; overflow-wrap:break-word; text-wrap:pretty;
  display:-webkit-box; -webkit-line-clamp:4; -webkit-box-orient:vertical; overflow:hidden}
.go {position:relative; flex:0 0 88px}
.go i {position:absolute; left:4px; right:10px; top:var(--axis); height:2px; margin-top:-1px; background:var(--wire)}
.go i:after {content:""; position:absolute; left:100%; top:-3px; width:8px; height:8px; border-radius:50%; background:var(--wire)}
.how {position:absolute; left:0; right:0; top:calc(var(--axis) + 12px); display:flex; flex-direction:column; align-items:center; gap:4px}
.how span {padding:0 8px; border-radius:6px; background:var(--tint); border:1px solid var(--edge); font-size:12px; font-weight:600; line-height:18px; white-space:nowrap; color:var(--blue)}
/* 인용 방향을 따라 점이 선 위를 흘러간다 */
.go i:before {content:""; position:absolute; left:0; top:-2.5px; width:7px; height:7px; border-radius:50%; background:var(--blue); box-shadow:0 0 0 3px rgba(31,95,224,.14); animation:flow-x 2.2s cubic-bezier(.45,0,.55,1) infinite}
.tall .go i:before {left:-2.5px; animation-name:flow-y}
@keyframes flow-x {0% {left:0; opacity:0} 15% {opacity:1} 85% {opacity:1} 100% {left:100%; opacity:0}}
@keyframes flow-y {0% {top:0; opacity:0} 15% {opacity:1} 85% {opacity:1} 100% {top:100%; opacity:0}}
@media (max-width:860px) {.go i:before {left:-2.5px; animation-name:flow-y}}
@media (prefers-reduced-motion:reduce) {.go i:before {display:none}}
.chain.tall {flex-direction:column}
.tall .paper {flex:none}
.tall .y:empty {display:none}
.tall .go {flex:none; min-height:48px; display:flex; align-items:center; padding:8px 0 8px 40px}
.tall .go i {left:23px; right:auto; top:4px; bottom:10px; width:2px; height:auto; margin:0}
.tall .go i:after {left:-3px; top:100%; width:8px; height:8px}
.tall .how {position:static; flex-direction:row; flex-wrap:wrap; gap:8px}
.sources {margin-top:8px}
.src {display:grid; grid-template-columns:minmax(0,1fr) auto; column-gap:16px; padding:16px 0}
.src + .src {border-top:1px solid var(--rule)} .src:last-child {padding-bottom:0}
.src .from {grid-column:1; font-size:15px; font-weight:700; line-height:24px; letter-spacing:-.012em; color:var(--ink); overflow-wrap:anywhere}
.src .where {grid-column:1; font-size:12px; line-height:16px; color:var(--sub); font-variant-numeric:tabular-nums}
.src .open {grid-column:2; grid-row:1; align-self:start; font-size:13px; font-weight:600; line-height:24px; color:var(--blue); text-decoration:underline; text-decoration-color:var(--edge); text-underline-offset:4px}
.src q {grid-column:1 / -1; display:block; margin-top:8px; font-size:15px; font-weight:400; line-height:1.75; color:var(--text); text-wrap:pretty; overflow-wrap:break-word}
a {color:inherit; text-decoration:none; border-radius:4px}
a:active {opacity:.7} .brand:active {opacity:.7}
form button:active:not(:disabled) {transform:scale(.96)}
@media (hover:hover) {a:hover {color:var(--blue)} .brand:hover {color:var(--blue)} .paper a:hover {text-decoration:underline; text-underline-offset:4px}
  .copy:hover {color:var(--blue); border-color:var(--wire)} .src .open:hover {text-decoration-color:currentColor}}
.credit {margin-top:16px; font-size:12px; line-height:1.6; color:var(--sub); text-wrap:balance}
@keyframes rise {from {opacity:0; transform:translateY(12px)} to {opacity:1; transform:none}}
.busy .ans {display:none}
.page.busy canvas {top:0; height:100%}
@media (max-width:860px) {.src-note {display:none} nav {padding:20px}}
@media (max-width:680px) {.part {padding:24px 20px} .asked {font-size:22px} .flow .note-r {display:none}
  .chain {flex-direction:column} .paper {flex:none} .paper .y:empty {display:none}
  .go {flex:none; min-height:48px; display:flex; align-items:center; padding:8px 0 8px 40px}
  .go i {left:23px; right:auto; top:4px; bottom:10px; width:2px; height:auto; margin:0}
  .go i:after {left:-3px; top:100%; width:8px; height:8px}
  .how {position:static; flex-direction:row; flex-wrap:wrap; gap:8px}}
@media (prefers-reduced-motion:reduce) {.answer .w, .ans,.seek,.seek .now i {animation:none} .copy {transition:none}}
"""

JS = """
const VERT = "attribute vec2 a; void main() { gl_Position = vec4(a, 0.0, 1.0); }";
const FRAG = `precision highp float;
uniform vec2 uC; uniform float uRad, uDpr, uH, uTurn, uTime, uAlpha; uniform sampler2D uMap; uniform vec4 uHit[4];
const float TC = 0.97590, TS = -0.21823;
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec3 x) { vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
  float n = dot(i, vec3(1.0, 57.0, 113.0));
  vec4 a = fract(sin(vec4(n, n + 1.0, n + 57.0, n + 58.0)) * 43758.5453), b = fract(sin(vec4(n + 113.0, n + 114.0, n + 170.0, n + 171.0)) * 43758.5453);
  vec4 c = mix(a, b, f.z); vec2 d = mix(c.xz, c.yw, f.x); return mix(d.x, d.y, f.y); }
// 반환: (점이 덮은 정도, 빛을 받은 정도)
vec2 dots(vec3 o, float Z, float time, bool rich) {
  float lat = asin(clamp(-o.y, -1.0, 1.0)), lon = atan(o.x, o.z);
  float gap = radians(0.86), rise = gap * 0.866;            // 한 줄 걸러 반 칸씩 엇갈린 벌집 배열
  float index = floor(lat / rise + 0.5), row = index * rise;
  float count = max(floor(6.2831853 * cos(row) / gap), 1.0), span = 6.2831853 / count, shift = mod(index, 2.0) * 0.5;
  float col = floor(lon / span - shift + 0.5), mid = (col + shift) * span;
  vec2 m = texture2D(uMap, vec2(mid / 6.2831853 + 0.5, 0.5 - row / 3.14159265)).rg;
  if (m.r < 0.5) return vec2(0.0);
  vec3 at = vec3(cos(row) * sin(mid), -sin(row), cos(row) * cos(mid));
  float inner = smoothstep(0.45, 0.95, m.g);                // 해안은 작고 옅게
  float dist = length(vec2((lon - mid) * cos(lat), lat - row)) * uRad;
  if (dist > gap * uRad * 0.56) return vec2(0.0);           // 점 바깥 화소는 더 계산하지 않는다
  if (!rich) return vec2(step(dist, gap * uRad * 0.26), 0.0);
  float relief = noise(at * 14.0);
  float seed = hash(vec2(col, index));
  // 천천히 지나가는 빛 물결
  float wave = pow(max(sin(dot(at, vec3(0.62, 0.35, 0.70)) * 6.5 - time * 0.0013), 0.0), 10.0);
  // 선이 닿은 곳에서 퍼지는 물결
  float hit = 0.0;
  for (int i = 0; i < 4; i++) {
    float age = uHit[i].w;
    if (age < 0.0 || age > 1.0) continue;
    float far = acos(clamp(dot(at, uHit[i].xyz), -1.0, 1.0));
    float ring = (far - age * 0.20) / 0.018;
    hit = max(hit, exp(-ring * ring) * (1.0 - age));
  }
  float glint = step(0.975, seed) * pow(max(sin(time * 0.0014 + seed * 90.0), 0.0), 6.0);
  float energy = clamp(wave * 0.75 + hit * 1.2 + glint, 0.0, 1.0);
  float size = gap * uRad * (0.150 + 0.075 * inner + 0.130 * relief + 0.090 * energy), soft = 0.85 / (uDpr * max(Z, 0.35));
  return vec2(smoothstep(size + soft, size - soft, dist) * (0.46 + 0.20 * inner + 0.34 * relief), energy);
}
void main() {
  vec2 q = (vec2(gl_FragCoord.x / uDpr, uH - gl_FragCoord.y / uDpr) - uC) / uRad;
  float r = length(q);
  vec3 blue = vec3(0.122, 0.373, 0.878), deep = vec3(0.075, 0.190, 0.560);
  // 테두리: 왼쪽 위 하늘색에서 오른쪽 파랑으로 흐르는 부드러운 번짐. 선은 긋지 않는다
  float side = smoothstep(-0.85, 0.85, q.x / max(r, 0.001));
  vec3 rim = mix(vec3(0.360, 0.800, 1.000), vec3(0.230, 0.460, 0.980), side);
  float far = max(r - 1.0, 0.0);
  float air = exp(-far * 34.0) * 0.30 + exp(-far * 9.0) * 0.13;
  vec4 sky = vec4(rim * air, air);
  if (r > 1.0) { gl_FragColor = sky * uAlpha; return; }
  float Z = sqrt(max(1.0 - r * r, 0.0)), c = cos(uTurn), s = sin(uTurn);
  float py = q.y * TC + Z * TS, Z0 = -q.y * TS + Z * TC;
  vec3 o = vec3(q.x * c - Z0 * s, py, q.x * s + Z0 * c);
  float bpy = q.y * TC - Z * TS, bZ0 = -q.y * TS - Z * TC;
  vec3 back = vec3(q.x * c - bZ0 * s, bpy, q.x * s + bZ0 * c);
  vec3 n = vec3(q.x, q.y, Z), L = normalize(vec3(-0.45, -0.75, 0.50));
  float lit = clamp(dot(n, L), 0.0, 1.0);
  vec3 col = mix(vec3(0.820, 0.878, 0.980), vec3(0.988, 0.992, 1.0), smoothstep(0.02, 0.88, lit));
  col = mix(col, vec3(0.720, 0.808, 0.972), pow(1.0 - Z, 2.6) * 0.80);
  vec2 uv = vec2(atan(o.x, o.z) / 6.2831853 + 0.5, 0.5 - asin(clamp(-o.y, -1.0, 1.0)) / 3.14159265);
  vec2 here = texture2D(uMap, uv).rg;
  col = mix(col, blue, (smoothstep(0.35, 0.65, here.r) * 0.045 + here.g * (1.0 - here.r) * 0.035) * smoothstep(0.05, 0.4, Z));
  col = mix(col, blue, dots(back, Z, uTime, false).x * 0.05 * smoothstep(0.15, 0.55, Z));
  vec2 d = dots(o, Z, uTime, true);
  float fade = smoothstep(0.14, 0.52, Z);
  vec3 ink = mix(vec3(0.330, 0.520, 0.890), vec3(0.475, 0.680, 0.975), smoothstep(0.20, 1.0, lit));
  ink = mix(ink, vec3(0.200, 0.530, 1.0), d.y);
  col = mix(col, ink, min(d.x * fade * (0.66 + 0.34 * d.y), 0.95));
  float inside = max(1.0 - r, 0.0);
  col = mix(col, rim, exp(-inside * 30.0) * 0.34 + exp(-inside * 9.0) * 0.14);
  float edge = smoothstep(1.0, 1.0 - 1.6 / uRad, r);
  gl_FragColor = mix(sky, vec4(col, 1.0), edge) * uAlpha;
}`;
function makeEarth(canvas, src) {
  const gl = canvas.getContext("webgl", {premultipliedAlpha: true, antialias: false});
  if (!gl) return null;
  const prog = gl.createProgram();
  for (const [type, text] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, FRAG]]) {
    const sh = gl.createShader(type); gl.shaderSource(sh, text); gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) { console.warn(gl.getShaderInfoLog(sh)); return null; }
    gl.attachShader(prog, sh);
  }
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return null;
  gl.useProgram(prog);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const a = gl.getAttribLocation(prog, "a"); gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, 2, gl.FLOAT, false, 0, 0);
  const u = {}; ["uC", "uRad", "uDpr", "uH", "uTurn", "uTime", "uAlpha", "uHit[0]"].forEach(n => u[n] = gl.getUniformLocation(prog, n));
  let ready = false;
  const img = new Image();
  img.onload = () => { gl.bindTexture(gl.TEXTURE_2D, gl.createTexture()); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, img);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); ready = true; };
  img.src = src;
  return {
    draw(cx, cy, rad, turn, time, alpha, hits) {
      const W = canvas.clientWidth, H = canvas.clientHeight, dpr = 1.75;
      if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) { canvas.width = W * dpr; canvas.height = H * dpr; }
      gl.viewport(0, 0, canvas.width, canvas.height);
      if (!ready) return;
      gl.uniform2f(u.uC, cx, cy); gl.uniform1f(u.uRad, rad); gl.uniform1f(u.uDpr, dpr); gl.uniform1f(u.uH, H);
      gl.uniform1f(u.uTurn, turn); gl.uniform1f(u.uTime, time); gl.uniform1f(u.uAlpha, alpha);
      gl.uniform4fv(u["uHit[0]"], hits);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },
    close() { const lose = gl.getExtension("WEBGL_lose_context"); if (lose) lose.loseContext(); },
  };
}
export default function ({data, parentElement, setTriggerValue}) {
  const root = parentElement.querySelector("#app");
  const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; };
  const add = (to, child) => { to.appendChild(child); return child; };
  const link = (text, url) => { if (!url) return el("span", "", text); const a = el("a", "", text); a.href = url; a.target = "_blank"; a.rel = "noopener"; return a; };
  const R = data.result;
  root.replaceChildren();
  const page = add(root, el("div", "page" + (R ? " answered" + (R.color === "green" ? "" : " short") : "")));

  const stage = add(page, el("section", "stage"));
  const sky = add(stage, el("div", "sky")); sky.setAttribute("aria-hidden", "true");
  add(sky, el("i")); add(sky, el("i")); add(sky, el("i"));
  const land = add(stage, el("canvas"));
  const canvas = add(stage, el("canvas"));
  const nav = add(stage, el("nav"));
  const brand = add(nav, el("button", "brand"));
  add(brand, el("i")); brand.append("논문 계보");
  brand.onclick = () => setTriggerValue("home", Date.now());
  add(nav, el("span", "src-note", "RAG와 LLM 논문"));
  const seek = add(stage, el("div", "seek"));
  seek.setAttribute("role", "status");
  const asked = add(seek, el("p", "q"));
  const state = add(seek, el("div", "now"));
  state.append("근거를 찾아 답하는 중"); const dots = add(state, el("span")); add(dots, el("i")); add(dots, el("i")); add(dots, el("i"));
  const ans = R ? add(stage, el("div", "ans")) : null;
  const box = add(stage, el("div", "in"));
  const h1 = add(box, el("h1"));
  h1.append("궁금한 "); add(h1, el("em", "", "논문 관계")); h1.append(", 쉽게 확인하세요");
  add(box, el("p", "lead", "인용 근거를 따라가 답합니다. 근거가 없으면 답하지 않습니다."));

  const dock = add(box, el("div", "dock"));
  const form = add(dock, el("form"));
  const input = add(form, el("input"));
  input.value = data.question || ""; input.placeholder = R ? "다른 질문 해 보기" : "궁금한 인용 관계를 물어보세요"; if (R) input.value = ""; input.setAttribute("aria-label", "질문"); input.maxLength = 400;
  const send = add(form, el("button", "", "→"));
  send.type = "submit"; send.setAttribute("aria-label", "질문하기");
  form.onsubmit = e => { e.preventDefault(); const q = input.value.trim(); if (!q || send.disabled) return;
    send.disabled = true; asked.textContent = q; page.classList.add("busy"); root.scrollIntoView(); setTriggerValue("ask", q); };
  const facts = add(dock, el("div", "facts"));
  data.facts.forEach(([n, label]) => { const f = add(facts, el("span")); add(f, el("b", "", n)); f.append(label); });

  if (R) {
    add(ans, el("h2", "asked", data.question));
    const done = R.color === "green";
    const sheet = add(ans, el("article", "sheet" + (done ? "" : " held")));
    const part = (title, cls) => { const p = add(sheet, el("section", "part" + (cls ? " " + cls : ""))); const head = add(p, el("div", "head")); add(head, el("h2", "", title)); return [p, head]; };
    const [top, head] = part("답변");
    add(head, el("span", "state " + R.color, R.label));
    if (done) {
      const copy = add(head, el("button", "copy", "복사")); copy.type = "button";
      copy.onclick = () => navigator.clipboard.writeText(R.answer).then(() => { copy.textContent = "복사됨"; }, () => { copy.textContent = "복사 실패"; });
    }
    const answer = add(top, el("div", "answer"));
    const names = [...new Set(R.chains.flat().map(n => n.name))].filter(n => n.length > 2).sort((a, b) => b.length - a.length);
    // 문장이 끝날 때마다 줄을 바꾼다
    R.answer.split(/\\n+/).map(v => v.trim()).filter(Boolean).forEach(block => {
      const said = block.split(/(?<=[다요][.])\\s+|(?<=[?!])\\s+/).filter(Boolean);
      for (const one of said) {
        const para = add(answer, el("p"));
        // 긴 문장은 쉼표에서 먼저 줄이 바뀌게 마디로 묶는다
        one.split(/(?<=,)\\s+/).forEach((clause, n) => { if (n) para.append(" ");
        const line = add(para, el("span", "c")); let rest = clause;
        while (rest) { let at = -1, hit = ""; names.forEach(n => { const i = rest.indexOf(n); if (i >= 0 && (at < 0 || i < at)) { at = i; hit = n; } });
          if (at < 0) { line.append(rest); break; }
          line.append(rest.slice(0, at)); add(line, el("em", "", hit)); rest = rest.slice(at + hit.length); }
        });
      } });
    let order = 0;
    const speak = node => [...node.childNodes].forEach(child => {
      if (child.nodeType !== 3) { speak(child); return; }
      const bits = child.textContent.split(/(\\s+)/).filter(Boolean).map(bit => {
        if (!bit.trim()) return document.createTextNode(bit);
        const w = el("span", "w", bit); w.style.animationDelay = Math.min(.15 + order++ * .02, 1.4) + "s"; return w; });
      child.replaceWith(...bits); });
    speak(answer);
    const note = (title, text) => { const n = add(top, el("div", "gap")); add(n, el("b", "", title)); n.append(text); };
    if (R.gaps) note("부족한 근거", R.gaps);
    if (R.warning) note("주의", R.warning);
    if (R.chains.length) {
      const [flow, flowHead] = part(!R.relation ? "인용 흐름" : R.chains.flat().length === 2 ? "두 논문의 인용 관계" : "질문한 논문의 인용 관계", "flow");
      add(flowHead, el("span", "note-r", "화살표는 인용한 논문에서 인용된 논문으로"));
      R.chains.forEach(chain => { const line = add(flow, el("div", "chain" + (chain.length > 3 ? " tall" : "")));
        chain.forEach(step => {
          if (step.how != null) { const go = add(line, el("div", "go")); add(go, el("i"));
            const how = add(go, el("div", "how")); step.how.split(", ").forEach(word => add(how, el("span", "", word))); }
          const node = add(line, el("div", "paper"));
          add(node, el("span", "y", step.year)); add(add(node, el("h3")), link(step.name, step.url));
          add(node, el("p", "", step.title)).title = step.title; }); });
    }
    if (R.sources.length) {
      const [proof, proofHead] = part("근거");
      add(proofHead, el("span", "note-r", R.sources.length + "건"));
      const list = add(proof, el("div", "sources"));
      R.sources.forEach(s => { const src = add(list, el("div", "src"));
        add(src, el("span", "from", s.title)); if (s.where) add(src, el("span", "where", s.where));
        if (s.url) add(src, link("원문 보기", s.url)).className = "open";
        if (s.quote) add(src, el("q", "", s.quote)); });
    }
    add(box, el("p", "credit", "데이터 OpenAlex, Semantic Scholar, arXiv. 번역은 Claude, 사람 검토 전."));
    root.scrollIntoView();
  }

  // 인용 지구본: 점 하나가 논문 한 편, 선은 인용 관계. 위는 먼저 나온 논문, 아래는 최근 논문
  const G = data.graph, x = canvas.getContext("2d"), N = G.nodes.length;
  const order = G.nodes.map((y, i) => i).sort((a, b) => G.nodes[a] - G.nodes[b] || a - b), P = new Array(N);
  order.forEach((i, k) => { const h = 1 - 2 * (k + .5) / N, r = Math.sqrt(1 - h * h), a = k * 2.399963; P[i] = [r * Math.cos(a), -h, r * Math.sin(a)]; });
  const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  // 인용 관계를 지구 위로 띄운 호
  const angle = (a, b) => Math.acos(Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2])));
  const lifted = (a, b, w, u, high) => { const so = Math.sin(w), f = Math.sin((1 - u) * w) / so, g = Math.sin(u * w) / so, up = 1 + Math.sin(u * Math.PI) * (high ?? .025 + w * .075);
    return [(a[0] * f + b[0] * g) * up, (a[1] * f + b[1] * g) * up, (a[2] * f + b[2] * g) * up]; };
  const far = G.edges.filter(([a, b]) => { const w = angle(P[a], P[b]); return w > .55 && w < 1.9; });
  const flights = [];
  const earth = data.map ? makeEarth(land, data.map) : null;
  let next = 0, since = null, spin = -2.45, before = 0, aim = 0, lean = 0;
  const hits = [], packed = new Float32Array(16);
  const follow = e => { aim = e.clientX / window.innerWidth - .5; };
  if (!still) window.addEventListener("pointermove", follow);
  let raf = 0, t0 = null, seed = 11;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const frame = now => {
    raf = requestAnimationFrame(frame);
    const W = canvas.clientWidth, H = canvas.clientHeight, dpr = window.devicePixelRatio || 1;
    if (!W) return;
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) { canvas.width = W * dpr; canvas.height = H * dpr; }
    t0 = t0 ?? now; const t = still ? 6000 : now - t0;
    x.setTransform(dpr, 0, 0, dpr, 0, 0); x.clearRect(0, 0, W, H);
    let g;
    const rise = still ? 1 : 1 - Math.pow(1 - Math.min(t / 1600, 1), 3);
    const busy = page.classList.contains("busy");
    since = busy ? since ?? t : null;
    const near = busy ? 1 - Math.pow(1 - Math.min((t - since) / 1400, 1), 3) : 0;
    const small = R && !busy, rad = small ? Math.max(W * .46, 600) : Math.max(W * .46, H * .7), cx = W * .5, base = small ? H * .46 : H * .60, cy = base - near * H * .05 + rad + (1 - rise) * 140;
    x.globalAlpha = rise;
    spin += (t - before) * (.00014 + near * .00012); before = t;
    lean += (aim - lean) * .04;
    packed.fill(-1);
    for (let i = hits.length - 1; i >= 0; i--) if ((t - hits[i].at) > 1800) hits.splice(i, 1);
    hits.slice(-4).forEach((h, i) => packed.set([h.v[0], h.v[1], h.v[2], (t - h.at) / 1800], i * 4));
    const turn = still ? 0 : spin + lean * .22, c = Math.cos(turn), s = Math.sin(turn), tc = .97590, ts = -.21823;
    const proj = ([px, py, pz]) => { const X = px * c + pz * s, Z0 = pz * c - px * s, Y = py * tc - Z0 * ts, Z = py * ts + Z0 * tc; return [cx + X * rad, cy + Y * rad, Z]; };
    const seen = q => q[2] > 0 && q[1] < H + 20 && q[0] > -20 && q[0] < W + 20;

    if (earth) earth.draw(cx, cy, rad, turn, t, rise, packed);
    else { x.fillStyle = "#D8E7FF"; x.beginPath(); x.arc(cx, cy, rad, 0, 7); x.fill(); }
    const S = P.map(proj);
    x.globalAlpha = rise;


    // 검색 중: 부드러운 빛이 좌우로 천천히 훑고, 빛이 닿은 논문이 켜진다
    if (busy) {
      const sx = cx + (still ? 0 : Math.sin((t - since) / 1500)) * W * .34, top = cy - rad;
      x.save(); x.beginPath(); x.arc(cx, cy, rad, 0, 7); x.clip();
      x.translate(sx, top + H * .16); x.scale(1, 1.5);
      g = x.createRadialGradient(0, 0, 0, 0, 0, W * .2);
      g.addColorStop(0, "rgba(96,165,255," + .16 * near + ")"); g.addColorStop(1, "rgba(96,165,255,0)");
      x.fillStyle = g; x.beginPath(); x.arc(0, 0, W * .2, 0, 7); x.fill(); x.restore();
      x.globalAlpha = 1;
    }

    // 빛줄기: 인용한 논문에서 인용된 논문으로 날아가고, 닿으면 물결이 퍼진다
    if (!still) {
      // 최대 네 줄기. 다음 출발 시각, 속도, 높이, 꼬리 길이를 매번 다르게 한다
      if (t >= next && flights.length < (busy ? 6 : 3) && far.length) {
        for (let tries = 0; tries < 80; tries++) {
          const [a, b] = far[Math.floor(rnd() * far.length)];
          if (!seen(S[a]) || !seen(S[b]) || S[a][2] < .15 || S[b][2] < .15 || S[a][1] > H - 30 || S[b][1] > H - 30) continue;
          const w = angle(P[a], P[b]);
          flights.push({a, b, w, at: t, ms: 2200 + w * 1200 + rnd() * 1800, high: .06 + w * .05 + rnd() * .11, tail: .3 + rnd() * .3});
          next = t + (busy ? 180 + rnd() * 500 : 250 + rnd() * rnd() * 2400);
          break;
        }
      }
      x.lineCap = "round";
      for (let i = flights.length - 1; i >= 0; i--) {
        const f = flights[i], u = (t - f.at) / f.ms;
        if (u < 0) continue;
        if (u >= 1 + f.tail) { flights.splice(i, 1); continue; }
        const ease = v => v * v * (3 - 2 * v) * .5 + v * .5, head = ease(Math.min(u, 1)), tail = ease(Math.max(0, Math.min(u - f.tail, 1))), steps = 48;
        if (head - tail < .002) continue;
        const Q = [];
        for (let k = 0; k <= steps; k++) Q.push(proj(lifted(P[f.a], P[f.b], f.w, tail + (head - tail) * k / steps, f.high)));
        if (Q.some(q => q[2] <= 0)) continue;
        const A = Q[0], B = Q[steps], fade = Math.min(u * 4, 1);
        if (u >= 1 && !f.hit) { f.hit = true; hits.push({v: P[f.b], at: t}); }
        g = x.createLinearGradient(A[0], A[1], B[0], B[1]);
        g.addColorStop(0, "rgba(46,120,240,0)"); g.addColorStop(1, "rgba(46,120,240," + .8 * fade + ")");
        x.strokeStyle = g; x.globalAlpha = .16; x.lineWidth = 6; x.beginPath(); x.moveTo(A[0], A[1]); Q.forEach(q => x.lineTo(q[0], q[1])); x.stroke(); x.globalAlpha = 1; x.lineWidth = 1.3; x.beginPath(); x.moveTo(A[0], A[1]); Q.forEach(q => x.lineTo(q[0], q[1])); x.stroke();
        x.fillStyle = "rgba(31,95,224," + (u < 1 ? fade : Math.max(1 - (u - 1) / f.tail, 0)) + ")"; x.beginPath(); x.arc(B[0], B[1], 2.6, 0, 7); x.fill();
        if (u >= 1) { const w = Math.min((u - 1) / f.tail, 1), rr = 4 + (1 - Math.pow(1 - w, 3)) * 16;
          x.strokeStyle = "rgba(31,95,224," + (1 - w) * .55 + ")"; x.lineWidth = 1.2; x.beginPath(); x.arc(B[0], B[1], rr, 0, 7); x.stroke(); }
      }
    }
    x.globalAlpha = 1;
  };
  raf = requestAnimationFrame(frame);
  return () => { cancelAnimationFrame(raf); window.removeEventListener("pointermove", follow); if (earth) earth.close(); };
}
"""

_mount = st.components.v2.component("lineage_page", html='<div id="app"></div>', css=CSS, js=JS, isolate_styles=True)


@lru_cache(maxsize=1)
def earth_map() -> str:
    """대륙을 채우는 지도(data URL). 파일이 없으면 빈 값이고 구는 단색이다."""
    return f"data:image/png;base64,{b64encode(MAP_FILE.read_bytes()).decode()}" if MAP_FILE.is_file() else ""


def enabled() -> bool:
    return config.setting("LINEAGE_SIMPLE_VIEW", "off") == "on"


def read_graph(session) -> dict:
    """배경에 그릴 논문과 인용 관계를 읽는다(읽기만)."""
    nodes = [dict(r) for r in session.run(GRAPH_NODES, project=PROJECT)]
    index = {n["id"]: i for i, n in enumerate(nodes)}
    edges = [[index[r["a"]], index[r["b"]]] for r in session.run(GRAPH_EDGES, project=PROJECT)
             if r["a"] in index and r["b"] in index]
    return {"nodes": nodes, "edges": edges}


def short_name(title: str) -> str:
    name = (title or "").split(":")[0].strip()
    if name.startswith("Training language models to follow"):
        return "InstructGPT"
    return name if len(name) <= 28 else name[:28].rstrip() + "…"


def paper_name(pid: str, title: str) -> str:
    """널리 쓰는 약칭이 있으면 그것을, 없으면 제목을 줄여 쓴다."""
    return next((name for name, known in ALIASES.items() if known == pid), None) or short_name(title)


def asked_relations(s: dict) -> list:
    """질문에서 인식한 논문끼리의 인용. 검색에 잡힌 것만 쓰며 새로 만들지 않는다."""
    asked, found = set(s.get("papers") or []), {}
    for e in s.get("evidence") or []:
        if e["id"].startswith("E:") and e.get("citing") and e.get("cited"):
            a, b = e["id"][2:].split(">")[:2]
            if a in asked and b in asked:
                found.setdefault(e["id"], e)
    return list(found.values())


def brief(text: str, limit: int = 420) -> str:
    text = " ".join(re.sub(r"\(앞 쪽에서 이어서\)|[#*|]+", " ", text or "").split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(mark) for mark in (". ", "? ", "! "))
    return cut[:end + 1] if end > limit // 3 else cut.rsplit(" ", 1)[0] + "…"


def web_url(url: str | None) -> str:
    return url if url and urlsplit(url).scheme in ("http", "https") else ""


def chains_of(edges: list) -> list:
    """이어지는 인용끼리 묶는다. 앞 인용의 인용된 논문이 다음 인용의 인용한 논문이면 한 줄이다."""
    chains = []
    for edge in edges:
        start = edge["id"][2:].split(">")[0]
        for chain in chains:
            if chain[-1]["id"][2:].split(">")[1] == start:
                chain.append(edge)
                break
        else:
            chains.append([edge])
    return chains


def source_item(e: dict, urls: dict) -> dict:
    if e["kind"] == "body":
        return {"title": paper_name(e.get("pid"), e["title"]) + " 본문", "url": web_url(source_url(e.get("canonical_url"), e.get("url"))),
                "where": where(e), "quote": ""}
    if e["id"].startswith("E:"):
        said = [s.get("ko") or s.get("screen_ko") or s["text"] for s in shown_sentences(e)]
        a, b = e["id"][2:].split(">")[:2]
        return {"title": f"{paper_name(a, e['citing'])} → {paper_name(b, e['cited'])}", "where": "인용 문장",
                "url": web_url(urls.get(e["id"][2:].split(">")[0])), "quote": brief(said[0]) if said else ""}
    return {"title": e.get("title") or "; ".join(e.get("titles") or []), "url": "", "where": "", "quote": ""}


def result_data(s: dict, urls: dict, years: dict) -> dict:
    """실행 결과에서 답, 인용 계보, 근거만 뽑는다."""
    status = s.get("status") or ""
    label, color = STATUS.get(status, ("알 수 없음", "gray"))
    d = s.get("draft") or {}
    blocked = status.startswith("blocked")
    if blocked:
        answer = "논문 계보 질문-답변 범위를 벗어나거나 금지된 유형이라 답하지 않습니다."
    elif status == "answered":
        answer = plain(re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", d.get("answer") or ""))
    elif status == "out_of_scope":
        answer = "수집한 RAG·LLM 논문 그래프와 관련 없는 질문으로 보여 답하지 않았습니다."
    else:
        answer = "근거로 확인되지 않아 답을 보류했습니다."
    sources, edges = [], {}
    for claim in (d.get("claims") or []) if status == "answered" else []:
        for e in claim_entries(claim, s.get("evidence") or []) or []:
            if e["id"].startswith("E:"):
                edges[e["id"]] = e
            item = source_item(e, urls)
            if item not in sources:
                sources.append(item)

    def card(pid, title, how=None):
        return {"name": paper_name(pid, title), "title": title, "url": web_url(urls.get(pid)), "year": str(years.get(pid, "")), "how": how}

    # 답이 인용 근거를 쓰지 않았어도, 검색에 잡힌 두 논문의 인용은 따로 이름 붙여 보여 준다
    shown = list(edges.values())
    relation = not shown and status == "answered"
    if relation:
        shown = asked_relations(s)
    chains = []
    for chain in chains_of(shown):
        ids = [chain[0]["id"][2:].split(">")[0]] + [e["id"][2:].split(">")[1] for e in chain]
        chains.append([card(ids[0], chain[0]["citing"])]
                      + [card(ids[n + 1], e["cited"], labels_ko(e.get("labels")) or "인용") for n, e in enumerate(chain)])
    gaps = plain(d["gaps"]) if d.get("gaps") and status not in ("answered", "out_of_scope") and not blocked else ""
    warning = plain(d["warning"]) if status == "answered" and d.get("warning") else ""
    return {"label": label, "color": color, "answer": answer, "gaps": gaps, "warning": warning, "relation": relation, "chains": chains, "sources": sources}


def page(graph: dict, result: dict | None, question: str, turn: int):
    """화면 전체를 그린다. result 는 execute 가 돌려준 값(답이 있을 때). 반환: 부품 상태(ask, home)"""
    st.html(page_style())
    years = {n["id"]: n["year"] for n in graph["nodes"]}
    shown = result_data(result["state"], result.get("urls") or {}, years) if result and "state" in result else None
    data = {"map": earth_map(), "facts": FACTS, "question": question, "result": shown, "turn": turn,
            "graph": {"nodes": [n["year"] for n in graph["nodes"]], "edges": graph["edges"]}}
    return _mount(data=data, key="lineage_page", on_ask_change=lambda: None, on_home_change=lambda: None)
