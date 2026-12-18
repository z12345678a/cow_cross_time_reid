#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成奶牛身份图库白底图浏览页（单文件、浅色主题、数据内嵌）。

数据源：data/gallery/gallery_manifest.csv（review_status=approved）
输出：reports/identity_gallery_viewer/index.html
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

PROJ = Path("/data1/cow_multiview_new/cow_cross_time_reid")
MANIFEST = PROJ / "data/gallery/gallery_manifest.csv"
OUT = PROJ / "reports/identity_gallery_viewer/index.html"
PREFIX = "../../"
DEC_LABEL = {"ok": "裁剪正确", "seg_bad": "分割不完整",
             "interference": "有干扰", "discard": "丢弃"}


def rel(p: str) -> str:
    if not p:
        return ""
    q = Path(p)
    if q.is_absolute():
        try:
            return str(q.relative_to(PROJ))
        except ValueError:
            return ""
    return p


def main() -> None:
    with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    items = []
    for r in rows:
        if r["review_status"] != "approved":
            continue
        white = rel(r["masked_white_reference_path"])
        if not white:
            continue
        items.append({
            "ear": r["ear_id"],
            "date": r["date_label"],
            "grade": "A" if r["visual_grade"] == "A" else "B",
            "track": r["track_id"],
            "frame": r["frame_id"],
            "obs": r["observation_id"],
            "dec": DEC_LABEL.get(r["review_decision"], r["review_decision"]),
            "img": PREFIX + white,
            "crop": PREFIX + rel(r["crop_path"]),
            "mask": PREFIX + rel(r["mask_path"]) if r["mask_path"] else "",
        })

    by_ear: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_ear[it["ear"]].append(it)
    ears = []
    for ear in sorted(by_ear):
        lst = sorted(by_ear[ear], key=lambda x: (x["date"], -int(x["frame"])))
        ears.append({
            "ear": ear,
            "total": len(lst),
            "a": sum(1 for x in lst if x["grade"] == "A"),
            "b": sum(1 for x in lst if x["grade"] == "B"),
            "dates": sorted({x["date"] for x in lst}),
            "images": lst,
        })

    dates = sorted({i["date"] for i in items})
    data = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "latest": dates[-1] if dates else "",
        "stats": {
            "images": len(items),
            "ears": len(ears),
            "a": sum(1 for i in items if i["grade"] == "A"),
            "b": sum(1 for i in items if i["grade"] == "B"),
            "by_date": dict(sorted(Counter(i["date"] for i in items).items())),
        },
        "dates": dates,
        "ears": ears,
    }
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(TEMPLATE.replace("__DATA__", payload), encoding="utf-8")
    print(f"生成 {OUT}")
    print(f"图片 {data['stats']['images']} 张 · 编号 {data['stats']['ears']} 个 · 日期 {dates}")


TEMPLATE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>奶牛身份图库 · 白底图</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#f5f7fb;--card:#ffffff;--line:#e4e9f2;--ink:#1a2333;--muted:#6b7a90;
  --blue:#2563eb;--blue-soft:#eff4ff;--green:#0f9d76;--green-soft:#e9f8f2;
  --amber:#b45309;--amber-soft:#fef6e7;--shadow:0 1px 2px rgba(16,24,40,.04),0 8px 24px rgba(16,24,40,.06);
}
body{background:var(--bg);color:var(--ink);min-height:100vh;
  font-family:system-ui,-apple-system,"PingFang SC","Microsoft YaHei",sans-serif}
header{position:sticky;top:0;z-index:30;background:rgba(255,255,255,.92);
  backdrop-filter:saturate(160%) blur(10px);border-bottom:1px solid var(--line);
  padding:18px 28px 14px}
.title{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap}
h1{font-size:21px;font-weight:700;letter-spacing:.3px}
.sub{color:var(--muted);font-size:12.5px}
.stats{display:flex;gap:9px;flex-wrap:wrap;margin-top:13px}
.chip{background:#fff;border:1px solid var(--line);border-radius:999px;padding:5px 12px;
  font-size:12.5px;color:var(--muted);box-shadow:0 1px 1px rgba(16,24,40,.02)}
.chip b{color:var(--ink);font-size:14px;margin-left:5px;font-weight:700}
.chip.new{background:var(--blue-soft);border-color:#c7dbff;color:#1d4ed8}
.chip.new b{color:#1d4ed8}
.chip.a{background:var(--blue-soft);border-color:#c7dbff;color:#1d4ed8}
.chip.b{background:var(--amber-soft);border-color:#f5e0b7;color:var(--amber)}
.toolbar{display:flex;gap:9px;flex-wrap:wrap;align-items:center;margin-top:13px}
input[type=text]{background:#fff;border:1px solid var(--line);border-radius:10px;
  padding:8px 12px;color:var(--ink);font-size:13px;width:230px;outline:none;transition:.15s}
input[type=text]:focus{border-color:#9dbcff;box-shadow:0 0 0 3px #e8f0ff}
.btn{background:#fff;border:1px solid var(--line);border-radius:999px;padding:7px 14px;
  color:#4a5a70;font-size:12.5px;cursor:pointer;transition:.15s;font-family:inherit}
.btn:hover{border-color:#b9c9e4;color:var(--ink)}
.btn.on{background:var(--blue);color:#fff;border-color:var(--blue);box-shadow:0 3px 10px rgba(37,99,235,.22)}
.btn.hot{background:var(--blue-soft);border-color:#c7dbff;color:#1d4ed8;font-weight:600}
.btn.hot.on{background:var(--blue);color:#fff}
main{padding:24px 28px 90px;max-width:2200px;margin:0 auto;display:grid;gap:20px}
.ear{background:var(--card);border:1px solid var(--line);border-radius:16px;
  overflow:hidden;box-shadow:var(--shadow)}
.ear-hd{display:flex;align-items:center;gap:10px;flex-wrap:wrap;
  padding:14px 18px;border-bottom:1px solid #eef2f8;background:#fcfdff}
.ear-id{font-size:21px;font-weight:750;letter-spacing:1.6px}
.badge{font-size:11.5px;border-radius:999px;padding:3px 9px;background:#f1f4f9;color:var(--muted);font-weight:500}
.badge.a{background:var(--blue-soft);color:#1d4ed8}
.badge.b{background:var(--amber-soft);color:var(--amber)}
.badge.d{background:#f1f4f9;color:#55617a}
.badge.n{background:var(--green-soft);color:var(--green);font-weight:650}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(196px,1fr));gap:14px;padding:16px 18px}
.cell{position:relative;background:#fff;border:1px solid #e9eef6;border-radius:12px;
  overflow:hidden;cursor:zoom-in;transition:transform .16s,box-shadow .16s,border-color .16s}
.cell:hover{transform:translateY(-3px);border-color:#c9d9f5;
  box-shadow:0 10px 26px rgba(16,24,40,.10)}
.cell img{width:100%;height:152px;object-fit:contain;display:block;
  background:repeating-conic-gradient(#f2f5fa 0% 25%,#fff 0% 50%) 50%/18px 18px}
.cell .meta{display:flex;justify-content:space-between;gap:6px;padding:8px 10px;
  font-size:11px;color:var(--muted);border-top:1px solid #f0f3f9;background:#fdfefe}
.gde{font-weight:750}
.gde.A{color:var(--green)} .gde.B{color:var(--amber)}
.flagnew{position:absolute;top:8px;left:8px;background:var(--green);color:#fff;
  font-size:10.5px;font-weight:700;border-radius:999px;padding:2px 8px;letter-spacing:.5px;
  box-shadow:0 2px 6px rgba(15,157,118,.35)}
.empty{padding:56px;text-align:center;color:var(--muted);font-size:13px}
.lb{position:fixed;inset:0;background:rgba(20,28,42,.55);backdrop-filter:blur(3px);
  display:none;align-items:center;justify-content:center;z-index:99;padding:26px}
.lb.on{display:flex}
.lb-box{display:flex;gap:18px;max-width:1400px;width:100%;align-items:flex-start}
.lb-img{flex:1;background:#fff;border-radius:16px;overflow:hidden;display:flex;
  align-items:center;justify-content:center;box-shadow:0 24px 60px rgba(16,24,40,.28)}
.lb-img img{max-width:100%;max-height:78vh;object-fit:contain}
.lb-side{width:308px;background:#fff;border:1px solid var(--line);border-radius:16px;
  padding:18px;box-shadow:var(--shadow)}
.lb-side h3{font-size:23px;letter-spacing:1.6px;margin-bottom:12px}
.kv{display:flex;justify-content:space-between;font-size:12.5px;color:var(--muted);
  padding:7px 0;border-bottom:1px dashed #edf1f8}
.kv:last-child{border:none}
.kv b{color:var(--ink);font-weight:650}
.thumbs{display:flex;gap:8px;margin-top:14px}
.thumbs img{width:84px;height:68px;object-fit:cover;border-radius:9px;border:1px solid var(--line);
  background:#fff;cursor:pointer;transition:.15s}
.thumbs img:hover{border-color:#9dbcff}
.close{position:absolute;top:18px;right:24px;background:#fff;border:1px solid var(--line);
  color:#4a5a70;border-radius:10px;padding:6px 13px;cursor:pointer;font-size:13px;
  box-shadow:var(--shadow);font-family:inherit}
.close:hover{color:var(--ink)}
</style></head><body>
<header>
  <div class="title"><h1>奶牛身份图库 · 白底图</h1><span class="sub" id="gen"></span></div>
  <div class="stats" id="stats"></div>
  <div class="toolbar">
    <input type="text" id="q" placeholder="搜索耳标编号…">
    <span id="dateBtns" style="display:flex;gap:8px;flex-wrap:wrap"></span>
    <button class="btn" id="gradeBtn">仅看 A 级</button>
    <button class="btn" id="decBtn">仅看裁剪正确</button>
  </div>
</header>
<main id="app"></main>
<div class="lb" id="lb">
  <button class="close" onclick="closeLb()">关闭</button>
  <div class="lb-box">
    <div class="lb-img"><img id="lbImg" alt=""></div>
    <aside class="lb-side">
      <h3 id="lbEar"></h3>
      <div id="lbKv"></div>
      <div class="thumbs" id="lbThumbs"></div>
    </aside>
  </div>
</div>
<script>
const DATA = __DATA__;
const $=s=>document.querySelector(s);
document.getElementById('gen').textContent='更新于 '+DATA.generated_at.replace('T',' ').slice(0,16);
const s=DATA.stats;
document.getElementById('stats').innerHTML=
  '<span class="chip">图库图片<b>'+s.images+'</b></span>'+
  '<span class="chip">耳标编号<b>'+s.ears+'</b></span>'+
  '<span class="chip a">A 级<b>'+s.a+'</b></span>'+
  '<span class="chip b">B 级<b>'+s.b+'</b></span>'+
  Object.entries(s.by_date).map(([d,n])=>'<span class="chip">'+d+'<b>'+n+'</b></span>').join('');

let fDate='',fGrade=false,fDec=false,q='';
const wrap=document.getElementById('dateBtns');
wrap.innerHTML='<button class="btn on" data-d="">全部日期</button>'+
  DATA.dates.map(d=>'<button class="btn" data-d="'+d+'">'+d+'</button>').join('');
wrap.querySelectorAll('button').forEach(b=>b.onclick=()=>{
  fDate=b.dataset.d;wrap.querySelectorAll('button').forEach(x=>x.classList.toggle('on',x===b));render();});
document.getElementById('q').oninput=e=>{q=e.target.value.trim().toLowerCase();render();};
document.getElementById('gradeBtn').onclick=e=>{fGrade=!fGrade;e.target.classList.toggle('on',fGrade);render();};
document.getElementById('decBtn').onclick=e=>{fDec=!fDec;e.target.classList.toggle('on',fDec);render();};

function render(){
  const app=document.getElementById('app');
  const ears=DATA.ears.filter(e=>{
    if(q && !e.ear.includes(q)) return false;
    if(fDate && !e.dates.includes(fDate)) return false;
    return true;
  });
  let html='',shown=0;
  for(const e of ears){
    const imgs=e.images.filter(i=>!fDate||i.date===fDate)
      .filter(i=>!fGrade||i.grade==='A')
      .filter(i=>!fDec||i.dec==='裁剪正确');
    if(!imgs.length) continue;
    shown+=imgs.length;
    html+='<section class="ear"><div class="ear-hd"><span class="ear-id">'+e.ear+'</span>'+
      '<span class="badge">共 '+imgs.length+' 张</span>'+
      '<span class="badge a">A '+imgs.filter(i=>i.grade==='A').length+'</span>'+
      '<span class="badge b">B '+imgs.filter(i=>i.grade==='B').length+'</span>'+
      e.dates.map(d=>'<span class="badge d">'+d+'</span>').join('')+
      '</div><div class="grid">'+imgs.map(i=>
        '<div class="cell" onclick="openLb(this)" data-i=\''+JSON.stringify(i)+'\'>'+
        '<img loading="lazy" src="'+i.img+'" alt="">'+
        '<div class="meta"><span class="gde '+i.grade+'">'+i.grade+'</span><span>'+i.date+' · f'+i.frame+'</span></div>'+
        '</div>').join('')+'</div></section>';
  }
  app.innerHTML=shown?html:'<div class="empty">没有匹配的样本</div>';
}

function openLb(el){
  const i=JSON.parse(el.dataset.i);
  document.getElementById('lbImg').src=i.img;
  document.getElementById('lbEar').textContent=i.ear;
  document.getElementById('lbKv').innerHTML=
    '<div class="kv"><span>日期</span><b>'+i.date+'</b></div>'+
    '<div class="kv"><span>等级</span><b>'+i.grade+'</b></div>'+
    '<div class="kv"><span>审核结论</span><b>'+i.dec+'</b></div>'+
    '<div class="kv"><span>Track</span><b>'+i.track+'</b></div>'+
    '<div class="kv"><span>帧号</span><b>'+i.frame+'</b></div>'+
    '<div class="kv"><span>观察</span><b>'+i.obs+'</b></div>';
  document.getElementById('lbThumbs').innerHTML=
    '<img src="'+i.crop+'" title="原始裁剪" onclick="document.getElementById(\'lbImg\').src=this.src">'+
    (i.mask?'<img src="'+i.mask+'" title="二值 Mask" onclick="document.getElementById(\'lbImg\').src=this.src">':'');
  document.getElementById('lb').classList.add('on');
}
function closeLb(){document.getElementById('lb').classList.remove('on');}
document.getElementById('lb').onclick=ev=>{if(ev.target.id==='lb')closeLb();};
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeLb();});
render();
</script></body></html>"""


if __name__ == "__main__":
    main()
