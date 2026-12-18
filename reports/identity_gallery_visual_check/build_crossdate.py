#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跨日期对照页（浅色）：每个 Ear ID 一行日期一组，用于检查同一编号在不同日期的样本一致性。

数据源：data/gallery/gallery_manifest.csv（review_status=approved）
输出：reports/identity_gallery_visual_check/identity_gallery_viewer.html
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

PROJ = Path("/data1/cow_multiview_new/cow_cross_time_reid")
MANIFEST = PROJ / "data/gallery/gallery_manifest.csv"
OUT = PROJ / "reports/identity_gallery_visual_check/identity_gallery_viewer.html"
PREFIX = "../../"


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

    ears: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["review_status"] != "approved":
            continue
        white = rel(r["masked_white_reference_path"])
        if not white:
            continue
        ears[r["ear_id"]][r["date_label"]].append({
            "img": PREFIX + white,
            "crop": PREFIX + rel(r["crop_path"]),
            "mask": PREFIX + rel(r["mask_path"]) if r["mask_path"] else "",
            "grade": "A" if r["visual_grade"] == "A" else "B",
            "track": r["track_id"],
            "frame": r["frame_id"],
        })

    data_ears = []
    for ear in sorted(ears):
        by_date = {}
        total_a = total_b = 0
        for d, lst in sorted(ears[ear].items()):
            lst.sort(key=lambda x: -int(x["frame"]))
            a = sum(1 for x in lst if x["grade"] == "A")
            total_a += a
            total_b += len(lst) - a
            by_date[d] = {"a": a, "b": len(lst) - a, "images": lst}
        data_ears.append({"ear": ear, "dates": sorted(by_date), "by_date": by_date,
                          "total": sum(len(v["images"]) for v in by_date.values()),
                          "a": total_a, "b": total_b})

    all_dates = sorted({r["date_label"] for r in rows if r["review_status"] == "approved"})
    data = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dates": all_dates,
        "stats": {
            "ears": len(data_ears),
            "images": sum(e["total"] for e in data_ears),
            "a": sum(e["a"] for e in data_ears),
            "b": sum(e["b"] for e in data_ears),
            "by_date": dict(sorted(Counter(
                r["date_label"] for r in rows if r["review_status"] == "approved").items())),
            "multi_date": sum(1 for e in data_ears if len(e["dates"]) > 1),
        },
        "ears": data_ears,
    }
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(TEMPLATE.replace("__DATA__", payload), encoding="utf-8")
    print(f"生成 {OUT}")
    print(f"编号 {data['stats']['ears']} · 图片 {data['stats']['images']} · 跨日期编号 {data['stats']['multi_date']}")


TEMPLATE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>奶牛身份图库 · 跨日期对照</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
:root{--bg:#f5f7fb;--card:#fff;--line:#e4e9f2;--ink:#1a2333;--muted:#6b7a90;
  --blue:#2563eb;--blue-soft:#eff4ff;--green:#0f9d76;--green-soft:#e9f8f2;
  --amber:#b45309;--amber-soft:#fef6e7;--shadow:0 1px 2px rgba(16,24,40,.04),0 8px 24px rgba(16,24,40,.06)}
body{background:var(--bg);color:var(--ink);min-height:100vh;
  font-family:system-ui,-apple-system,"PingFang SC","Microsoft YaHei",sans-serif}
header{position:sticky;top:0;z-index:30;background:rgba(255,255,255,.93);
  backdrop-filter:saturate(160%) blur(10px);border-bottom:1px solid var(--line);padding:18px 28px 14px}
.title{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap}
h1{font-size:21px;font-weight:700}
.sub{color:var(--muted);font-size:12.5px}
.stats{display:flex;gap:9px;flex-wrap:wrap;margin-top:13px}
.chip{background:#fff;border:1px solid var(--line);border-radius:999px;padding:5px 12px;
  font-size:12.5px;color:var(--muted)}
.chip b{color:var(--ink);font-size:14px;margin-left:5px;font-weight:700}
.chip.a{background:var(--blue-soft);border-color:#c7dbff;color:#1d4ed8}
.chip.b{background:var(--amber-soft);border-color:#f5e0b7;color:var(--amber)}
.toolbar{display:flex;gap:9px;flex-wrap:wrap;align-items:center;margin-top:13px}
input[type=text]{background:#fff;border:1px solid var(--line);border-radius:10px;padding:8px 12px;
  font-size:13px;width:230px;outline:none;transition:.15s;color:var(--ink)}
input[type=text]:focus{border-color:#9dbcff;box-shadow:0 0 0 3px #e8f0ff}
.btn{background:#fff;border:1px solid var(--line);border-radius:999px;padding:7px 14px;
  color:#4a5a70;font-size:12.5px;cursor:pointer;font-family:inherit;transition:.15s}
.btn:hover{border-color:#b9c9e4;color:var(--ink)}
.btn.on{background:var(--blue);color:#fff;border-color:var(--blue);box-shadow:0 3px 10px rgba(37,99,235,.22)}
main{padding:24px 28px 90px;max-width:2200px;margin:0 auto;display:grid;gap:18px}
.ear{background:var(--card);border:1px solid var(--line);border-radius:16px;box-shadow:var(--shadow);overflow:hidden}
.ear-hd{display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:13px 18px;
  border-bottom:1px solid #eef2f8;background:#fcfdff}
.ear-id{font-size:21px;font-weight:750;letter-spacing:1.6px}
.badge{font-size:11.5px;border-radius:999px;padding:3px 9px;background:#f1f4f9;color:var(--muted)}
.badge.a{background:var(--blue-soft);color:#1d4ed8}
.badge.b{background:var(--amber-soft);color:var(--amber)}
.badge.m{background:var(--green-soft);color:var(--green);font-weight:650}
.drow{display:flex;gap:14px;padding:14px 18px;border-top:1px solid #f2f5fa;align-items:flex-start}
.drow:first-of-type{border-top:none}
.dlab{width:118px;flex:none;font-size:13px;font-weight:650;color:#33415c;padding-top:4px}
.dlab small{display:block;font-weight:500;color:var(--muted);font-size:11px;margin-top:1px}
.thumbs{display:flex;gap:10px;flex-wrap:wrap}
.tb{position:relative;width:132px;border:1px solid #e9eef6;border-radius:10px;overflow:hidden;
  cursor:zoom-in;transition:.16s;background:#fff}
.tb:hover{transform:translateY(-2px);border-color:#c9d9f5;box-shadow:0 8px 20px rgba(16,24,40,.10)}
.tb img{width:100%;height:104px;object-fit:contain;display:block;
  background:repeating-conic-gradient(#f2f5fa 0% 25%,#fff 0% 50%) 50%/16px 16px}
.tb .g{position:absolute;top:5px;right:6px;font-size:10.5px;font-weight:750;padding:1px 6px;
  border-radius:999px;background:rgba(255,255,255,.92)}
.g.A{color:var(--green)} .g.B{color:var(--amber)}
.tb .f{font-size:10.5px;color:var(--muted);text-align:center;padding:4px 0;border-top:1px solid #f2f5fa}
.more{display:flex;align-items:center;color:var(--muted);font-size:12px;padding:0 6px}
.empty{padding:56px;text-align:center;color:var(--muted);font-size:13px}
.lb{position:fixed;inset:0;background:rgba(20,28,42,.55);backdrop-filter:blur(3px);
  display:none;align-items:center;justify-content:center;z-index:99;padding:26px}
.lb.on{display:flex}
.lb-box{display:flex;gap:18px;max-width:1400px;width:100%;align-items:flex-start}
.lb-img{flex:1;background:#fff;border-radius:16px;display:flex;align-items:center;justify-content:center;
  box-shadow:0 24px 60px rgba(16,24,40,.28);overflow:hidden}
.lb-img img{max-width:100%;max-height:78vh;object-fit:contain}
.lb-side{width:300px;background:#fff;border:1px solid var(--line);border-radius:16px;padding:18px;box-shadow:var(--shadow)}
.lb-side h3{font-size:23px;letter-spacing:1.6px;margin-bottom:12px}
.kv{display:flex;justify-content:space-between;font-size:12.5px;color:var(--muted);
  padding:7px 0;border-bottom:1px dashed #edf1f8}
.kv:last-child{border:none}
.kv b{color:var(--ink);font-weight:650}
.lb-thumbs{display:flex;gap:8px;margin-top:14px}
.lb-thumbs img{width:84px;height:68px;object-fit:cover;border-radius:9px;border:1px solid var(--line);cursor:pointer;background:#fff}
.close{position:absolute;top:18px;right:24px;background:#fff;border:1px solid var(--line);color:#4a5a70;
  border-radius:10px;padding:6px 13px;cursor:pointer;font-size:13px;box-shadow:var(--shadow);font-family:inherit}
</style></head><body>
<header>
  <div class="title"><h1>奶牛身份图库 · 跨日期对照</h1><span class="sub" id="gen"></span></div>
  <div class="stats" id="stats"></div>
  <div class="toolbar">
    <input type="text" id="q" placeholder="搜索耳标编号…">
    <span id="dbs" style="display:flex;gap:8px;flex-wrap:wrap"></span>
    <button class="btn" id="multiBtn">仅看跨日期编号</button>
  </div>
</header>
<main id="app"></main>
<div class="lb" id="lb"><button class="close" onclick="closeLb()">关闭</button>
  <div class="lb-box"><div class="lb-img"><img id="lbImg" alt=""></div>
    <aside class="lb-side"><h3 id="lbEar"></h3><div id="lbKv"></div><div class="lb-thumbs" id="lbTh"></div></aside>
  </div></div>
<script>
const DATA=__DATA__;
document.getElementById('gen').textContent='更新于 '+DATA.generated_at.replace('T',' ').slice(0,16);
const s=DATA.stats;
document.getElementById('stats').innerHTML=
 '<span class="chip">耳标编号<b>'+s.ears+'</b></span>'+
 '<span class="chip">图库图片<b>'+s.images+'</b></span>'+
 '<span class="chip a">A 级<b>'+s.a+'</b></span>'+
 '<span class="chip b">B 级<b>'+s.b+'</b></span>'+
 '<span class="chip">跨日期编号<b>'+s.multi_date+'</b></span>'+
 Object.entries(s.by_date).map(([d,n])=>'<span class="chip">'+d+'<b>'+n+'</b></span>').join('');
let fd='',qm=false,q='';
const dbs=document.getElementById('dbs');
dbs.innerHTML='<button class="btn on" data-d="">全部日期</button>'+
 DATA.dates.map(d=>'<button class="btn" data-d="'+d+'">'+d+'</button>').join('');
dbs.querySelectorAll('button').forEach(b=>b.onclick=()=>{fd=b.dataset.d;
 dbs.querySelectorAll('button').forEach(x=>x.classList.toggle('on',x===b));render();});
document.getElementById('q').oninput=e=>{q=e.target.value.trim().toLowerCase();render();};
document.getElementById('multiBtn').onclick=e=>{qm=!qm;e.target.classList.toggle('on',qm);render();};
function render(){
 const app=document.getElementById('app');
 const ears=DATA.ears.filter(e=>(!q||e.ear.includes(q))&&(!fd||e.dates.includes(fd))&&(!qm||e.dates.length>1));
 if(!ears.length){app.innerHTML='<div class="empty">没有匹配的编号</div>';return;}
 app.innerHTML=ears.map(e=>{
  const rows=e.dates.filter(d=>!fd||d===fd).map(d=>{
   const v=e.by_date[d], imgs=v.images.slice(0,6), rest=v.images.length-imgs.length;
   return '<div class="drow"><div class="dlab">'+d+'<small>A '+v.a+' · B '+v.b+'</small></div>'+
    '<div class="thumbs">'+imgs.map(i=>
      '<div class="tb" onclick=\'openLb(this)\' data-i=\''+JSON.stringify(i)+'\' data-ear=\''+e.ear+'\'>'+
      '<img loading="lazy" src="'+i.img+'"><span class="g '+i.grade+'">'+i.grade+'</span>'+
      '<div class="f">f'+i.frame+'</div></div>').join('')+
    (rest>0?'<div class="more">+' + rest + ' 张</div>':'')+'</div></div>';
  }).join('');
  return '<section class="ear"><div class="ear-hd"><span class="ear-id">'+e.ear+'</span>'+
   '<span class="badge">共 '+e.total+' 张</span>'+
   '<span class="badge a">A '+e.a+'</span><span class="badge b">B '+e.b+'</span>'+
   (e.dates.length>1?'<span class="badge m">跨日期 '+e.dates.length+' 天</span>':'')+
   '</div>'+rows+'</section>';
 }).join('');
}
function openLb(el){
 const i=JSON.parse(el.dataset.i);
 document.getElementById('lbImg').src=i.img;
 document.getElementById('lbEar').textContent=el.dataset.ear;
 document.getElementById('lbKv').innerHTML=
  '<div class="kv"><span>等级</span><b>'+i.grade+'</b></div>'+
  '<div class="kv"><span>Track</span><b>'+i.track+'</b></div>'+
  '<div class="kv"><span>帧号</span><b>'+i.frame+'</b></div>';
 document.getElementById('lbTh').innerHTML=
  '<img src="'+i.crop+'" title="原始裁剪" onclick="document.getElementById(\'lbImg\').src=this.src">'+
  (i.mask?'<img src="'+i.mask+'" title="二值 Mask" onclick="document.getElementById(\'lbImg\').src=this.src">':'');
 document.getElementById('lb').classList.add('on');
}
function closeLb(){document.getElementById('lb').classList.remove('on');}
document.getElementById('lb').onclick=e=>{if(e.target.id==='lb')closeLb();};
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeLb();});
render();
</script></body></html>"""


if __name__ == "__main__":
    main()
