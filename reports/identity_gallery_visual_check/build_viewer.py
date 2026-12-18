#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成身份图库可视化检查页面（只读）。

读取 data/identity_gallery/index.csv 与 data/identity/*.csv，
输出单文件 HTML：reports/identity_gallery_visual_check/identity_gallery_viewer.html
图片通过相对路径引用 data/identity_gallery/ 下的软链，不复制任何资产。
"""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from pathlib import Path

from PIL import Image

PROJ = Path("/data1/cow_multiview_new/cow_cross_time_reid")
DATA = PROJ / "data"
OUT = PROJ / "reports/identity_gallery_visual_check"
OUT.mkdir(parents=True, exist_ok=True)

PREFIX = "../../data/identity_gallery/"


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


idx = rows(DATA / "identity_gallery/index.csv")
obs = rows(DATA / "identity/identity_observations.csv")
rel = rows(DATA / "identity/identity_relations.csv")

by_ear: dict[str, list[dict]] = defaultdict(list)
for r in idx:
    by_ear[r["ear_id"]].append(r)

obs_by_ear: dict[str, list[dict]] = defaultdict(list)
for r in obs:
    obs_by_ear[r["ear_id"]].append(r)

samples = []
mask_stats = {}
for r in idx:
    has_mask = bool(r["link_mask"])
    invert = False
    fg = None
    if has_mask:
        mp = (DATA / "identity_gallery" / r["link_mask"]).resolve()
        with Image.open(mp) as im:
            g = im.convert("L")
            hist = g.histogram()
            total = sum(hist)
            bright = sum(i * c for i, c in enumerate(hist)) / total
            invert = bright > 127
            fg = round(sum(hist[128:]) / total, 3)
    samples.append({
        "image_id": r["image_id"], "ear_id": r["ear_id"],
        "observation_id": r["observation_id"], "date": r["date_label"],
        "grade": r["grade"], "review": r["review_decision"],
        "mask_reliable": r["mask_reliable"], "track": r["track_id"],
        "frame": r["frame_id"], "video": r["video_id"],
        "pose": r["pose_angle_deg"],
        "crop": PREFIX + r["link_image"],
        "mask": PREFIX + r["link_mask"] if has_mask else "",
        "mask_invert": invert, "mask_fg": fg,
        "status": "approved", "reason": "",
    })
    if fg is not None:
        mask_stats[r["image_id"]] = fg

# 剔除样本（仅供核对，不进入图库）
for g in rows(DATA / "gallery/gallery_manifest.csv"):
    if g["review_status"] == "approved":
        continue
    reason = {"discard": "人工判定丢弃", "interference": "遮挡/干扰隔离"}.get(
        g["review_decision"], g["review_decision"])
    samples.append({
        "image_id": g["image_id"], "ear_id": g["ear_id"],
        "observation_id": g["observation_id"], "date": g["date_label"],
        "grade": g["visual_grade"], "review": g["review_decision"],
        "mask_reliable": "no", "track": g["track_id"],
        "frame": g["frame_id"], "video": g["video_id"],
        "pose": "", "crop": os.path.relpath(PROJ / g["crop_path"], OUT),
        "mask": "", "mask_invert": False, "mask_fg": None,
        "status": "excluded", "reason": reason,
    })

ears = []
samples_by_ear: dict[str, list[dict]] = defaultdict(list)
for s in samples:
    samples_by_ear[s["ear_id"]].append(s)
for ear in sorted(set(samples_by_ear) | set(obs_by_ear)):
    ss = [s for s in samples_by_ear.get(ear, []) if s["status"] == "approved"]
    exc = [s for s in samples_by_ear.get(ear, []) if s["status"] == "excluded"]
    a = sum(1 for s in ss if s["grade"] == "A")
    tracks = len({s["track"] for s in ss})
    dates = sorted({s["date"] for s in ss})
    ears.append({
        "ear_id": ear, "samples": len(ss), "a": a, "b": len(ss) - a,
        "exc": len(exc),
        "tracks": tracks, "dates": dates,
        "insufficient": a <= 2,
        "no_good": a == 0,
        "obs": [{
            "observation_id": o["observation_id"],
            "review_status": o["review_status"],
            "proposed": o["proposed_source_ids"],
            "ocr": o["original_ocr_id"],
            "cross_date": o["cross_date_flag"],
            "conflict": o["cross_date_conflict"],
            "evidence": o["evidence_path"],
        } for o in obs_by_ear.get(ear, [])],
    })

payload = {
    "ears": ears,
    "samples": samples,
    "relations": [{
        "a": r["observation_id_a"], "b": r["observation_id_b"],
        "type": r["relation_type"], "review": r["review_status"],
    } for r in rel],
    "stats": {
        "ears": len(ears), "samples": sum(1 for s in samples if s["status"] == "approved"),
        "a": sum(1 for s in samples if s["status"] == "approved" and s["grade"] == "A"),
        "b": sum(1 for s in samples if s["status"] == "approved" and s["grade"] != "A"),
        "masks": sum(1 for s in samples if s["mask"]),
        "excluded": sum(1 for s in samples if s["status"] == "excluded"),
    },
}

HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>奶牛身份图库 · 可视化检查</title>
<style>
  :root{
    --bg:#0f1216; --panel:#171c22; --panel2:#1e252d; --line:#2b3540;
    --text:#e6edf3; --muted:#93a1b0; --accent:#4cc38a; --warn:#e0a33e; --bad:#d9534f;
    --a:#4cc38a; --b:#5b9bd5;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--text);
       font-family:-apple-system,"Segoe UI","Noto Sans CJK SC",sans-serif;height:100vh;display:flex;flex-direction:column}
  header{padding:12px 18px;border-bottom:1px solid var(--line);display:flex;gap:18px;align-items:center;flex-wrap:wrap}
  header h1{font-size:16px;margin:0;font-weight:600;letter-spacing:.5px}
  .stat{font-size:12px;color:var(--muted)}
  .stat b{color:var(--text);font-size:14px;margin:0 3px}
  .warn{color:var(--warn)}
  .layout{flex:1;display:flex;min-height:0}
  aside{width:290px;border-right:1px solid var(--line);display:flex;flex-direction:column;min-height:0;background:var(--panel)}
  .filters{padding:10px 12px;border-bottom:1px solid var(--line);display:grid;gap:7px}
  input,select{width:100%;background:var(--panel2);border:1px solid var(--line);color:var(--text);
                border-radius:6px;padding:6px 8px;font-size:12px;outline:none}
  input:focus,select:focus{border-color:#3e5468}
  .chk{display:flex;gap:6px;align-items:center;font-size:12px;color:var(--muted)}
  .chk input{width:auto}
  .earlist{overflow:auto;flex:1}
  .ear{padding:9px 12px;border-bottom:1px solid #202832;cursor:pointer;display:flex;justify-content:space-between;gap:8px}
  .ear:hover{background:#1b222a}
  .ear.active{background:#22303a;border-left:3px solid var(--accent);padding-left:9px}
  .ear .id{font-variant-numeric:tabular-nums;font-weight:600}
  .ear .meta{font-size:11px;color:var(--muted);margin-top:2px}
  .badges{display:flex;gap:4px;align-items:center;flex-wrap:wrap}
  .tag{font-size:10px;padding:1px 5px;border-radius:4px;border:1px solid var(--line);color:var(--muted)}
  .tag.a{color:var(--a);border-color:#2c5b45}
  .tag.b{color:var(--b);border-color:#2f4a63}
  .tag.low{color:var(--warn);border-color:#5a4520}
  .tag.none{color:var(--bad);border-color:#5a2a29}
  .tag.x{color:#d98c8a;border-color:#5a2a29}
  .sec{margin:22px 0 10px;font-size:13px;color:var(--muted);border-top:1px solid var(--line);padding-top:12px}
  .sec b{color:var(--text)}
  main{flex:1;overflow:auto;padding:16px 20px}
  .earhead{margin-bottom:14px}
  .earhead h2{margin:0 0 6px;font-size:20px;font-variant-numeric:tabular-nums}
  .obsline{font-size:12px;color:var(--muted);margin:2px 0}
  .notes{margin-top:8px;font-size:12px;color:var(--warn)}
  .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:14px}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden;display:flex;flex-direction:column}
  .media{background:#0a0d10;height:250px;display:flex;align-items:center;justify-content:center;position:relative}
  .media img,.media canvas{max-width:100%;max-height:100%;object-fit:contain;display:block}
  .media img{cursor:zoom-in}
  .badge{position:absolute;top:8px;left:8px;font-size:10px;padding:2px 6px;border-radius:4px;background:#0009;backdrop-filter:blur(2px)}
  .badge.A{color:var(--a)} .badge.B{color:var(--b)} .badge.X{color:#d98c8a}
  .body{padding:9px 11px;font-size:11.5px;line-height:1.55}
  .body .row{display:flex;justify-content:space-between;gap:8px;color:var(--muted)}
  .body .row span:last-child{color:var(--text);text-align:right;word-break:break-all}
  .acts{display:flex;gap:6px;padding:0 11px 11px}
  button{flex:1;background:var(--panel2);border:1px solid var(--line);color:var(--text);
         border-radius:6px;padding:5px 0;font-size:11px;cursor:pointer}
  button:hover{border-color:#41566b}
  button.on{background:#243a31;border-color:#2f6b4f;color:var(--a)}
  .empty{padding:40px;color:var(--muted);text-align:center}
  a{color:var(--b);text-decoration:none}
  ::-webkit-scrollbar{width:10px;height:10px}
  ::-webkit-scrollbar-thumb{background:#2b3540;border-radius:5px}
</style>
</head>
<body>
<header>
  <h1>奶牛身份图库 · 可视化检查</h1>
  <div class="stat"><b id="s-ears"></b>Ear ID</div>
  <div class="stat"><b id="s-samples"></b>合格样本</div>
  <div class="stat"><b id="s-a"></b>A 级（Mask）</div>
  <div class="stat"><b id="s-b"></b>B 级（仅 crop）</div>
  <div class="stat"><b id="s-exc"></b>剔除样本</div>
  <div class="stat warn">A 级 ≠ 一定适合训练，请逐张核对花纹可辨识度</div>
</header>
<div class="layout">
  <aside>
    <div class="filters">
      <input id="q" placeholder="搜索 Ear ID / observation…">
      <select id="date"><option value="">全部日期</option><option value="9_25">9_25</option><option value="9_26">9_26</option></select>
      <label class="chk"><input type="checkbox" id="low">只看样本不足（A ≤ 2）</label>
      <label class="chk"><input type="checkbox" id="noGood">只看无合格样本</label>
    </div>
    <div class="earlist" id="earlist"></div>
  </aside>
  <main id="main"></main>
</div>
<script type="application/json" id="data">__DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById('data').textContent);
const byEar = {};
DATA.samples.forEach(s => (byEar[s.ear_id] = byEar[s.ear_id] || []).push(s));
const fmt = n => n === '' || n === null || n === undefined ? '—' : String(n);
document.getElementById('s-ears').textContent = DATA.stats.ears;
document.getElementById('s-samples').textContent = DATA.stats.samples;
document.getElementById('s-a').textContent = DATA.stats.a;
document.getElementById('s-b').textContent = DATA.stats.b;
document.getElementById('s-exc').textContent = DATA.stats.excluded;

let current = null;

function earMatches(e){
  const q = document.getElementById('q').value.trim().toLowerCase();
  const d = document.getElementById('date').value;
  if (q && !(e.ear_id.includes(q) || e.obs.some(o => o.observation_id.toLowerCase().includes(q)))) return false;
  if (document.getElementById('low').checked && !(e.samples > 0 && e.a <= 2)) return false;
  if (document.getElementById('noGood').checked && e.samples !== 0) return false;
  if (d && !e.dates.includes(d)) return false;
  return true;
}

function renderList(){
  const box = document.getElementById('earlist');
  box.innerHTML = '';
  DATA.ears.filter(earMatches).forEach(e => {
    const div = document.createElement('div');
    div.className = 'ear' + (e.ear_id === current ? ' active' : '');
    div.onclick = () => selectEar(e.ear_id);
    const tags = [];
    if (e.a) tags.push(`<span class="tag a">A ${e.a}</span>`);
    if (e.b) tags.push(`<span class="tag b">B ${e.b}</span>`);
    if (e.exc) tags.push(`<span class="tag x">剔除 ${e.exc}</span>`);
    if (e.samples === 0) tags.push('<span class="tag none">无合格</span>');
    else if (e.a <= 2) tags.push('<span class="tag low">A 级偏少</span>');
    div.innerHTML = `<div><div class="id">${e.ear_id}</div>
      <div class="meta">${e.dates.join(' · ')} · ${e.tracks} 轨迹</div></div>
      <div class="badges">${tags.join('')}</div>`;
    box.appendChild(div);
  });
  if (!box.children.length) box.innerHTML = '<div class="empty">没有匹配的 Ear ID</div>';
}

function card(s, isExc){
  const el = document.createElement('div');
  el.className = 'card';
  const grade = s.grade === 'A' ? 'A' : (s.grade === 'B_crop_only' ? 'B' : 'X');
  const label = isExc ? `剔除 · ${s.reason}` : (grade === 'A' ? 'A' : 'B · 无 Mask');
  el.innerHTML = `
    <div class="media">
      <span class="badge ${isExc ? 'X' : grade}">${label}</span>
      <img loading="lazy" src="${s.crop}" alt="${s.image_id}">
      <canvas style="display:none"></canvas>
    </div>
    <div class="body">
      <div class="row"><span>日期</span><span>${s.date}</span></div>
      <div class="row"><span>observation</span><span>${s.observation_id}</span></div>
      <div class="row"><span>track / frame</span><span>${s.track} / ${s.frame}</span></div>
      <div class="row"><span>${isExc ? '剔除原因' : '审核'}</span><span>${isExc ? s.reason : s.review + (s.mask_fg !== null ? ' · 前景 ' + Math.round(s.mask_fg * 100) + '%' : '')}</span></div>
      <div class="row"><span>image_id</span><span>${s.image_id}</span></div>
    </div>
    <div class="acts">
      ${s.mask ? '<button data-act="mask">Mask</button><button data-act="overlay">叠加</button>' : ''}
      <button data-act="open">原图</button>
    </div>`;
  const img = el.querySelector('img');
  const canvas = el.querySelector('canvas');
  if (s.mask) {
    const maskBtn = el.querySelector('[data-act="mask"]');
    const ovBtn = el.querySelector('[data-act="overlay"]');
    maskBtn.onclick = () => {
      const showMask = maskBtn.classList.toggle('on');
      ovBtn.classList.remove('on');
      canvas.style.display = 'none';
      img.style.display = '';
      img.src = showMask ? s.mask : s.crop;
      img.style.imageRendering = showMask ? 'pixelated' : 'auto';
    };
    ovBtn.onclick = async () => {
      const on = ovBtn.classList.toggle('on');
      maskBtn.classList.remove('on');
      if (!on) { canvas.style.display = 'none'; img.style.display = ''; return; }
      if (!canvas.dataset.ready) {
        const ci = new Image(); ci.src = s.crop; await ci.decode();
        canvas.width = ci.naturalWidth; canvas.height = ci.naturalHeight;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(ci, 0, 0);
        const mi = new Image(); mi.src = s.mask; await mi.decode();
        ctx.globalCompositeOperation = 'multiply';
        if (s.mask_invert) ctx.filter = 'invert(1)';
        ctx.drawImage(mi, 0, 0, canvas.width, canvas.height);
        ctx.filter = 'none'; ctx.globalCompositeOperation = 'source-over';
        canvas.dataset.ready = '1';
      }
      img.style.display = 'none'; canvas.style.display = '';
    };
  }
  el.querySelector('[data-act="open"]').onclick = () => window.open(s.crop, '_blank');
  img.onclick = () => window.open(s.crop, '_blank');
  return el;
}

function selectEar(ear){
  current = ear;
  const e = DATA.ears.find(x => x.ear_id === ear);
  const list = (byEar[ear] || []).filter(s => s.status === 'approved')
    .sort((x, y) => x.date.localeCompare(y.date) || x.image_id.localeCompare(y.image_id));
  const excList = (byEar[ear] || []).filter(s => s.status === 'excluded')
    .sort((x, y) => x.date.localeCompare(y.date) || x.image_id.localeCompare(y.image_id));
  const main = document.getElementById('main');
  const obsHtml = e.obs.map(o =>
    `<div class="obsline">${o.observation_id} · 审核 <b>${o.review_status}</b>
      · 原 OCR ${fmt(o.ocr)} · 备选 ${fmt(o.proposed)}
      ${o.cross_date && o.cross_date !== 'no' ? ' · 跨日期标记 ' + o.cross_date : ''}
      ${o.conflict && o.conflict !== 'none' ? ' · 冲突 ' + o.conflict : ''}</div>`).join('');
  const rels = DATA.relations.filter(r => r.a.includes(ear) || r.b.includes(ear));
  const relHtml = rels.map(r => `<div class="obsline">跨日期关系：${r.a} ↔ ${r.b} · ${r.type} · ${r.review}</div>`).join('');
  const note = e.samples === 0
    ? '<div class="notes">该 Ear ID 没有 A/B 合格样本，仅保留身份记录；下方为剔除样本，仅供核对。</div>'
    : (e.a <= 2 ? '<div class="notes">A 级样本 ≤ 2，暂不建议用于训练；请重点核对花纹可辨识度。</div>' : '');
  main.innerHTML = `<div class="earhead">
      <h2>${ear}</h2>
      <div class="obsline">${e.samples} 张合格样本 · A ${e.a} · B ${e.b} · 剔除 ${e.exc} · ${e.tracks} 条轨迹 · 日期 ${e.dates.join(' / ') || '—'}</div>
      ${obsHtml}${relHtml}${note}
    </div>
    <div class="grid" id="grid"></div>
    <div id="excwrap"></div>`;
  const grid = document.getElementById('grid');
  if (!list.length) {
    grid.innerHTML = '<div class="empty">该身份暂无合格样本</div>';
  } else {
    list.forEach(s => grid.appendChild(card(s, false)));
  }
  if (excList.length) {
    const wrap = document.getElementById('excwrap');
    const sec = document.createElement('div');
    sec.className = 'sec';
    sec.innerHTML = `<b>剔除样本 ${excList.length} 条</b> · 未进入图库，仅用于核对人工审核是否合理`;
    const eg = document.createElement('div');
    eg.className = 'grid';
    excList.forEach(s => eg.appendChild(card(s, true)));
    wrap.appendChild(sec); wrap.appendChild(eg);
  }
  renderList();
  location.hash = ear;
  main.scrollTop = 0;
}

['q', 'date', 'low', 'noGood'].forEach(id =>
  document.getElementById(id).addEventListener('input', renderList));
document.addEventListener('keydown', ev => {
  if (ev.target.tagName === 'INPUT' || ev.target.tagName === 'SELECT') return;
  const ears = DATA.ears.filter(earMatches);
  const i = ears.findIndex(e => e.ear_id === current);
  if (ev.key === 'ArrowDown' && i < ears.length - 1) selectEar(ears[i + 1].ear_id);
  if (ev.key === 'ArrowUp' && i > 0) selectEar(ears[i - 1].ear_id);
});
renderList();
selectEar(location.hash.slice(1) && DATA.ears.some(e => e.ear_id === location.hash.slice(1))
  ? location.hash.slice(1) : DATA.ears[0].ear_id);
</script>
</body>
</html>
"""

html = HTML.replace("__DATA__", json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
out = OUT / "identity_gallery_viewer.html"
out.write_text(html, encoding="utf-8")

# 自检
miss = [s["image_id"] for s in samples if not (OUT / s["crop"]).resolve().is_file()]
print(f"页面: {out}")
print(f"Ear={payload['stats']['ears']} 合格={payload['stats']['samples']} "
      f"A={payload['stats']['a']} B={payload['stats']['b']} Mask={payload['stats']['masks']} "
      f"剔除={payload['stats']['excluded']}")
print(f"缺失图片={len(miss)} 页面体积={out.stat().st_size/1024:.0f}KB")
