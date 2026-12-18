(() => {
  "use strict";

  const DATA = window.GALLERY_DATA;
  const app = document.getElementById("app");
  const compareBar = document.getElementById("compare-bar");
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightbox-img");
  const lightboxError = document.getElementById("lightbox-error");
  const state = {
    query: "", date: "all", selected: new Set(),
    detailTab: "date", detailSource: "all", cleanOnly: false,
  };

  const esc = (value) => String(value ?? "")
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");

  const poseLabel = (image) => image.pose === "未评估"
    ? "未评估"
    : `${image.pose} · 估计 ${image.angle}°`;

  const sourceName = (key) => ({
    reviewed: "页面审核", all: "全部来源", v2: "V2 正式", stage3: "Stage3 审核", old25: "9_25 旧图库", old26: "9_26 确认图库",
  }[key] || key);

  const isReviewed = (image) => image.source === "v2" || image.source === "stage3";
  const reviewedImages = (ear) => ear.images.filter(isReviewed);
  const reviewedA = (ear) => reviewedImages(ear).filter((image) => image.quality === "A");
  const allImages = DATA.ears.flatMap((ear) => ear.images);
  const reviewedTotal = allImages.filter(isReviewed).length;
  const reviewedATotal = allImages.filter((image) => isReviewed(image) && image.quality === "A").length;
  const reviewedBTotal = allImages.filter((image) => isReviewed(image) && image.quality === "B").length;
  const reviewedInterferenceTotal = allImages.filter((image) => isReviewed(image) && image.quality_label === "有干扰").length;
  const earsWithReviewed = DATA.ears.filter((ear) => reviewedImages(ear).length > 0).length;

  const qualityClass = (image) => {
    if (image.quality === "A" || image.quality === "verified") return "a";
    if (image.quality === "B" || image.quality === "provisional") return "b";
    return "danger";
  };

  function earBadges(ear) {
    const rev = reviewedImages(ear);
    const ok = reviewedA(ear);
    const interference = ear.images.filter((image) => image.quality_label === "有干扰").length;
    const parts = [
      `<span class="badge">页面审核 ${rev.length}</span>`,
      `<span class="badge a">可用 A ${ok.length}</span>`,
      `<span class="badge b">B ${ear.b}</span>`,
      `<span class="badge b">有干扰 ${interference}</span>`,
    ];
    if (ear.unknown) parts.push('<span class="badge warn">跨日期 UNKNOWN</span>');
    if (ear.conflict) parts.push('<span class="badge danger">编号冲突</span>');
    if (ear.total > 0 && ok.length === 0) parts.push('<span class="badge warn">页面审核无可用 A</span>');
    return parts.join("");
  }

  function imageCard(image) {
    const qc = qualityClass(image);
    return `
      <figure class="image-card${image.clean ? "" : " not-clean"}" data-action="lightbox" data-image-id="${esc(image.id)}" tabindex="0" role="button" aria-label="查看白底大图 ${esc(image.id)}">
        <div class="image-wrap">
          <img loading="lazy" src="${esc(image.src)}" alt="Ear ${esc(image.ear)} ${esc(image.date)} 白底分割图" onerror="window.galleryImageError(this)">
          <span class="badge ${qc} grade-flag">${esc(image.quality_label)}</span>
          <span class="badge track track-flag">${esc(image.source_label)}</span>
        </div>
        <figcaption class="image-meta">
          <div class="row"><b>${esc(image.date)} · Track ${esc(image.track)}</b><span>帧 ${esc(image.frame)}</span></div>
          <div class="row"><span>姿态 ${esc(poseLabel(image))}</span><span>${image.clean ? "可信白底" : "仅供追溯"}</span></div>
        </figcaption>
      </figure>`;
  }

  function earSection(ear) {
    const checked = state.selected.has(ear.ear) ? "checked" : "";
    const selected = state.selected.has(ear.ear) ? " selected" : "";
    const rev = reviewedImages(ear);
    const ok = reviewedA(ear);
    const all = ear.images;
    const interference = all.filter((image) => image.quality_label === "有干扰").length;
    const imageDates = [...new Set(all.map((x) => x.date))];
    const badges = [
      `<span class="badge a">共 ${ear.total} 张</span>`,
      `<span class="badge">页面审核 ${rev.length}</span>`,
      `<span class="badge a">可用 A ${ok.length}</span>`,
      `<span class="badge b">B ${ear.b}</span>`,
      `<span class="badge b">有干扰 ${interference}</span>`,
    ];
    if (ear.unknown) badges.push('<span class="badge warn">跨日期 UNKNOWN</span>');
    if (ear.conflict) badges.push('<span class="badge danger">编号冲突</span>');
    return `
      <section class="ear-section${selected}" data-ear="${esc(ear.ear)}"
               data-dates="${esc(imageDates.join(","))}"
               data-search="${esc((ear.ear + " " + ear.dates.join(" ") + " " + ear.observations.map(o => o.id).join(" ")).toLowerCase())}">
        <header class="ear-section-head">
          <div>
            <a class="ear-id" href="#/ear/${encodeURIComponent(ear.ear)}">Ear ${esc(ear.ear)}</a>
            <span class="ear-total">共 ${ear.total} 张</span>
            <span class="muted small">${esc(ear.dates.join(" / ") || "无日期")}</span>
            <div class="badge-row" style="margin-top:6px">${badges.join("")}</div>
          </div>
          <div class="ear-actions">
            ${ok.length > 0
              ? `<label class="compare-check"><input type="checkbox" data-compare="${esc(ear.ear)}" ${checked}> 加入对比</label>`
              : '<span class="muted small">无可用 A 图</span>'}
            <a class="btn" href="#/ear/${encodeURIComponent(ear.ear)}">详情 / 筛选</a>
          </div>
        </header>
        <div class="ear-strip">
          ${all.length
            ? all.map(imageCard).join("")
            : '<div class="placeholder-thumb" style="min-height:120px">该编号没有图片<small>只有身份观察记录</small></div>'}
        </div>
      </section>`;
  }

  function renderTopStats() {
    document.getElementById("top-stats").innerHTML = `
      <span class="stat-chip"><strong>${reviewedTotal}</strong> 张页面审核</span>
      <span class="stat-chip"><strong>${reviewedATotal}</strong> 张可用 A</span>
      <span class="stat-chip"><strong>${reviewedBTotal}</strong> 张 B</span>
      <span class="stat-chip"><strong>${reviewedInterferenceTotal}</strong> 张有干扰</span>
      <span class="stat-chip">${DATA.stats.ears} 个编号 · ${DATA.stats.withImages} 个有图</span>`;
  }

  function renderOverview() {
    const s = DATA.stats;
    app.innerHTML = `
      <section class="hero">
        <div class="hero-card">
          <h2>每个耳钉编号下面的图，全部放进来。</h2>
          <p>主视图只放你在页面端审核过的 ${s.total} 张白底奶牛分割图，全部按 Ear 编号平铺；每个编号标题旁直接标出总张数、可用 A、B 和有干扰数量。旧图库不再进入页面，丢弃图已排除。</p>
        </div>
        <aside class="hero-note">
          <h3>数据口径</h3>
          <ul>
            <li>只含页面审核数据：V2 正式 ${s.sources["V2 正式"] || 0} 张 + Stage3 审核 ${s.sources["Stage3 审核"] || 0} 张，共 ${s.total} 张。</li>
            <li>A 级不是唯一展示对象；B 和有干扰都显示并标注，丢弃图不展示。</li>
            <li>同号跨日期仍为 UNKNOWN；按编号聚合只为浏览，不代表同一头牛。</li>
          </ul>
        </aside>
      </section>

      <section class="controls" aria-label="筛选">
        <label class="search">
          <span>搜索</span>
          <input id="identity-search" type="search" placeholder="输入 Ear 编号或日期，例如 0770、9_25" value="${esc(state.query)}">
        </label>
        <div class="seg" aria-label="日期筛选">
          <button data-date-filter="all" class="${state.date === "all" ? "active" : ""}">全部日期</button>
          <button data-date-filter="9_25" class="${state.date === "9_25" ? "active" : ""}">9_25</button>
          <button data-date-filter="9_26" class="${state.date === "9_26" ? "active" : ""}">9_26</button>
        </div>
        <span class="count-pill">${s.ears} 个编号 · 全部 ${s.total} 张 · 页面审核 ${reviewedTotal} 张</span>
      </section>

      <div class="section-head">
        <div>
          <h2>Ear 编号档案</h2>
          <p>每个编号下面平铺该号全部图片；标题旁显示“共 N 张”。点击图片放大，点击“详情 / 筛选”进入来源和 Track 筛选。</p>
        </div>
        <span class="count-pill">全部 ${s.total} · 可用 A ${reviewedATotal}</span>
      </div>
      <div class="ear-list" id="identity-grid">
        ${[...DATA.ears].sort((a, b) => b.total - a.total || a.ear.localeCompare(b.ear)).map(earSection).join("")}
      </div>
      <div id="no-results" class="compare-empty hidden">没有匹配的编号，换一个 Ear 编号或日期。</div>

      <footer>
        主视图只包含页面审核数据：V2 正式 + Stage3 审核，共 ${s.total} 张；旧图库不进入页面。
        B、有干扰图均标注为不可靠，不当作 A 级；丢弃图已排除。
        同号跨日期 UNKNOWN，不自动合并；本页不修改任何正式数据。
      </footer>`;
    updateCompareBar();
    applyFilter();
  }

  function applyFilter() {
    const q = state.query.trim().toLowerCase();
    let visible = 0;
    document.querySelectorAll("#identity-grid .ear-section").forEach((card) => {
      const dates = (card.dataset.dates || "").split(",");
      const okDate = state.date === "all" || dates.includes(state.date);
      const okQuery = !q || card.dataset.search.includes(q);
      const ok = okDate && okQuery;
      card.classList.toggle("hidden", !ok);
      if (ok) visible += 1;
    });
    document.getElementById("no-results")?.classList.toggle("hidden", visible > 0);
  }

  function updateCompareBar() {
    if (location.hash === "#/compare" || state.selected.size === 0) {
      compareBar.classList.add("hidden");
      compareBar.innerHTML = "";
      return;
    }
    const items = DATA.ears.filter((e) => state.selected.has(e.ear));
    const names = items.map((e) => `Ear ${e.ear}`).join(" · ");
    compareBar.innerHTML = `
      <span><strong>已选 ${items.length}</strong> <span class="names">${esc(names)}</span></span>
      <button class="btn primary" data-action="open-compare" ${items.length >= 2 ? "" : "disabled"}>开始对比</button>
      <button class="btn" data-action="clear-compare">清空</button>`;
    compareBar.classList.remove("hidden");
  }

  function sourceCounts(ear) {
    const counts = { all: ear.images.length, reviewed: 0, v2: 0, stage3: 0, old25: 0, old26: 0 };
    for (const image of ear.images) {
      counts[image.source] = (counts[image.source] || 0) + 1;
      if (isReviewed(image)) counts.reviewed += 1;
    }
    return counts;
  }

  function filteredImages(ear) {
    return ear.images.filter((image) =>
      (state.detailSource === "all" || (state.detailSource === "reviewed" ? isReviewed(image) : image.source === state.detailSource)) &&
      (!state.cleanOnly || image.clean));
  }

  function observationCounts(ear) {
    const counts = {};
    for (const image of ear.images) counts[image.observation] = (counts[image.observation] || 0) + 1;
    return ear.observations.map((o) => ({ ...o, total: counts[o.id] || 0 }));
  }

  function renderDetail(ear) {
    if (!ear) {
      app.innerHTML = `<div class="compare-empty">没有找到这个 Ear 编号。<a href="#/">返回总览</a></div>`;
      return;
    }
    const warnings = [];
    if (ear.unknown) {
      warnings.push(`<div class="alert"><strong>跨日期 UNKNOWN：</strong>Ear ${esc(ear.ear)} 在多个日期出现。本页按耳钉编号聚合，只为浏览该号的全部分割图，不代表这些日期是同一头牛，也不改变 identity_relations 的 UNKNOWN 状态。</div>`);
    }
    if (ear.conflict) {
      warnings.push(`<div class="alert"><strong>编号修正冲突：</strong>该编号在 9_25/9_26 之间存在修正记录，跨日期关系仍需花纹比对确认。</div>`);
    }
    const rev = reviewedImages(ear);
    const ok = reviewedA(ear);
    if (ear.total === 0) {
      warnings.push(`<div class="alert"><strong>无可用图片：</strong>该编号只有身份观察记录，没有页面审核图可展示。</div>`);
    } else if (ok.length === 0) {
      warnings.push(`<div class="alert"><strong>页面审核无可用的 A 图：</strong>该编号的审核结论是 B 或有干扰，没有可用的白底 A 级图。</div>`);
    }

    const counts = sourceCounts(ear);
    const selected = state.selected.has(ear.ear);
    const shown = filteredImages(ear);
    const interference = ear.images.filter((image) => image.quality_label === "有干扰").length;
    app.innerHTML = `
      <section class="detail-head">
        <div>
          <div class="badge-row" style="margin-bottom:8px">
            <a class="btn" href="#/">返回总览</a>
            <span class="badge">${ear.dates.length} 个日期</span>
            <span class="badge track">页面审核 ${rev.length}</span>
            <span class="badge a">可用 A ${ok.length}</span>
          </div>
          <h2>Ear ${esc(ear.ear)}</h2>
          <p>${esc(ear.dates.join(" / ") || "无日期")} · 页面审核 ${rev.length} 张 · 可用 A ${ok.length} 张</p>
        </div>
        ${ok.length > 0 ? `<button class="btn ${selected ? "danger" : "primary"}" data-action="toggle-compare" data-obs="${esc(ear.ear)}">${selected ? "移出对比" : "加入对比"}</button>` : ""}
      </section>

      <div class="detail-stats">
        <span class="stat-chip"><strong>${rev.length}</strong> 页面审核</span>
        <span class="stat-chip"><strong>${ok.length}</strong> 可用 A</span>
        <span class="stat-chip"><strong>${ear.b}</strong> B</span>
        <span class="stat-chip"><strong>${interference}</strong> 有干扰</span>
        <span class="stat-chip"><strong>${ear.cleanTracks}</strong> 可信 Track</span>
        <span class="stat-chip">姿态 横${ear.pose.h} / 斜${ear.pose.d} / 纵${ear.pose.v}</span>
      </div>
      <div class="obs-list">
        ${observationCounts(ear).map((o) => `<span class="stat-chip"><strong>${esc(o.id)}</strong> ${o.total} 张</span>`).join("")}
      </div>
      ${warnings.join("")}

      ${ear.total > 0 ? `
        <section class="detail-filters">
          <div class="seg" aria-label="来源筛选">
            ${["reviewed", "v2", "stage3"].map((key) => `
              <button data-action="source-filter" data-source="${key}" class="${state.detailSource === key ? "active" : ""}">
                ${sourceName(key)} ${counts[key] || 0}
              </button>`).join("")}
          </div>
          <button class="btn ${state.cleanOnly ? "primary" : ""}" data-action="toggle-clean">
            ${state.cleanOnly ? "仅看可信白底" : "显示全部质量"}
          </button>
          <span class="count-pill">当前显示 ${shown.length} / ${ear.total}</span>
        </section>

        <div class="tabs" role="tablist">
          <button data-action="detail-tab" data-tab="date" class="${state.detailTab === "date" ? "active" : ""}">按日期 / Track</button>
          <button data-action="detail-tab" data-tab="pose" class="${state.detailTab === "pose" ? "active" : ""}">按姿态比较</button>
        </div>
        <div id="detail-groups">${detailGroups(ear, shown)}</div>
      ` : ""}

      <footer>
        只显示页面审核数据（V2 + Stage3）；旧图库和丢弃图均不进入本页。
        主图均为白底 Mask 抠图；同号跨日期 UNKNOWN，不自动合并。
      </footer>`;
    updateCompareBar();
  }

  function detailGroups(ear, images) {
    if (!images.length) {
      return `<div class="compare-empty">当前筛选下没有图片，换一个来源或关闭“仅看可信白底”。</div>`;
    }
    if (state.detailTab === "pose") {
      const order = ["横向", "斜向", "纵向", "未评估"];
      return order.map((pose) => {
        const group = images.filter((image) => (image.pose || "未评估") === pose)
          .sort((a, b) => a.date.localeCompare(b.date) || Number(a.track) - Number(b.track) || Number(a.frame) - Number(b.frame));
        if (!group.length) return "";
        return `
          <section class="pose-block">
            <div class="block-head">
              <h3>${esc(pose === "未评估" ? "姿态未评估" : pose + " 姿态")}</h3>
              <span class="badge pose">${group.length} 张</span>
              <span class="muted small">按日期、Track、帧号排列</span>
            </div>
            <div class="image-grid">${group.map(imageCard).join("")}</div>
          </section>`;
      }).join("");
    }

    const keys = [...new Set(images.map((image) => `${image.date}|${image.track}`))]
      .sort((a, b) => {
        const [da, ta] = a.split("|");
        const [db, tb] = b.split("|");
        return da.localeCompare(db) || Number(ta) - Number(tb);
      });
    return keys.map((key) => {
      const [date, track] = key.split("|");
      const group = images.filter((image) => image.date === date && image.track === track)
        .sort((a, b) => Number(a.frame) - Number(b.frame));
      const poses = [...new Set(group.map((image) => image.pose || "未评估"))].join(" / ");
      const sources = [...new Set(group.map((image) => image.source_label))].join(" / ");
      return `
        <section class="track-block">
          <div class="block-head">
            <h3>${esc(date)} · Track ${esc(track)}</h3>
            <span class="badge track">${group.length} 张</span>
            <span class="badge pose">姿态 ${esc(poses)}</span>
            <span class="muted small">${esc(sources)} · 帧 ${group[0].frame}–${group[group.length - 1].frame}</span>
          </div>
          <div class="image-grid">${group.map(imageCard).join("")}</div>
        </section>`;
    }).join("");
  }

  function renderCompare() {
    const items = DATA.ears.filter((e) => state.selected.has(e.ear) && reviewedA(e).length > 0);
    if (items.length < 2) {
      app.innerHTML = `
        <div class="compare-empty">
          <p>请先在总览中勾选至少 2 个页面审核有 A 图的 Ear 编号。</p>
          <a class="btn primary" href="#/">返回总览选择</a>
        </div>`;
      updateCompareBar();
      return;
    }
    app.innerHTML = `
      <section class="detail-head">
        <div>
          <div class="badge-row" style="margin-bottom:8px"><a class="btn" href="#/">返回总览</a></div>
          <h2>跨编号白底对比</h2>
          <p>${items.length} 个 Ear 编号并排；只使用页面审核结论为 A 的图，避免把 B 或有干扰图混入比较。</p>
        </div>
        <button class="btn danger" data-action="clear-compare">清空对比</button>
      </section>
      <div class="compare-wrap">
        <div class="compare-grid">
          ${items.map((ear) => {
            const imgs = reviewedA(ear);
            return `
              <section class="compare-col">
                <header class="compare-col-head">
                  <h3>Ear ${esc(ear.ear)}</h3>
                  <p>${esc(ear.dates.join(" / "))} · 页面审核可用 A ${imgs.length}</p>
                  <div class="badge-row" style="margin-top:8px">
                    ${earBadges(ear)}
                    <button class="btn danger" data-action="remove-compare" data-obs="${esc(ear.ear)}">移出</button>
                  </div>
                </header>
                <div class="compare-col-body">${imgs.map(imageCard).join("")}</div>
              </section>`;
          }).join("")}
        </div>
      </div>
      <footer>对比只使用页面审核 A 图；同号跨日期仍为 UNKNOWN，不能据此合并身份。</footer>`;
    updateCompareBar();
  }

  function findImage(imageId) {
    for (const ear of DATA.ears) {
      const image = ear.images.find((x) => x.id === imageId);
      if (image) return { ear, image };
    }
    return null;
  }

  function openLightbox(imageId) {
    const found = findImage(imageId);
    if (!found) return;
    const { ear, image } = found;
    document.getElementById("lightbox-title").textContent = `Ear ${ear.ear} · ${image.date}`;
    document.getElementById("lightbox-badges").innerHTML = `
      <span class="badge ${qualityClass(image)}">${esc(image.quality_label)}</span>
      <span class="badge track">${esc(image.source_label)}</span>
      <span class="badge track">Track ${esc(image.track)}</span>
      <span class="badge pose">姿态 ${esc(poseLabel(image))}</span>`;
    const links = [];
    if (image.cropSrc) links.push(`<a href="${esc(image.cropSrc)}" target="_blank" rel="noreferrer">原始裁剪图</a>`);
    if (image.maskSrc) links.push(`<a href="${esc(image.maskSrc)}" target="_blank" rel="noreferrer">原始 Mask</a>`);
    document.getElementById("lightbox-details").innerHTML = `
      <dt>Ear 编号</dt><dd>${esc(ear.ear)}</dd>
      <dt>来源</dt><dd>${esc(image.source_label)}</dd>
      <dt>质量</dt><dd>${esc(image.quality_label)}${image.clean ? " · 可信白底" : " · 仅供追溯"}</dd>
      <dt>observation</dt><dd>${esc(image.observation)}</dd>
      <dt>日期 / Track / 帧</dt><dd>${esc(image.date)} / ${esc(image.track)} / ${esc(image.frame)}</dd>
      <dt>姿态</dt><dd>${esc(poseLabel(image))}</dd>
      <dt>追溯</dt><dd>${links.join(" · ") || "无"}</dd>
      <dt>白底图</dt><dd class="mono">${esc(image.src)}</dd>`;
    lightboxError.hidden = true;
    lightboxError.innerHTML = "";
    lightboxImg.hidden = false;
    lightboxImg.onerror = () => {
      lightboxImg.hidden = true;
      lightboxError.hidden = false;
      lightboxError.innerHTML = `图片无法加载<br><code>${esc(image.src)}</code><br>请检查原始白底图是否存在。`;
    };
    lightboxImg.src = image.src;
    lightboxImg.alt = `Ear ${ear.ear} 白底分割图`;
    lightbox.showModal();
  }

  function syncSelectionUI() {
    document.querySelectorAll("[data-compare]").forEach((box) => {
      box.checked = state.selected.has(box.dataset.compare);
      box.closest(".ear-section, .identity-card")?.classList.toggle("selected", box.checked);
    });
    const toggle = document.querySelector('[data-action="toggle-compare"]');
    if (toggle) {
      const on = state.selected.has(toggle.dataset.obs);
      toggle.textContent = on ? "移出对比" : "加入对比";
      toggle.classList.toggle("danger", on);
      toggle.classList.toggle("primary", !on);
    }
    updateCompareBar();
  }

  function toggleCompare(earId) {
    if (state.selected.has(earId)) {
      state.selected.delete(earId);
    } else {
      if (state.selected.size >= 6) {
        window.alert("最多选择 6 个 Ear 编号进行横向对比。");
        return;
      }
      state.selected.add(earId);
    }
    syncSelectionUI();
  }

  document.addEventListener("click", (event) => {
    const actionEl = event.target.closest("[data-action]");
    if (actionEl) {
      const action = actionEl.dataset.action;
      if (action === "lightbox") {
        event.preventDefault();
        openLightbox(actionEl.dataset.imageId);
        return;
      }
      if (action === "open-compare") {
        location.hash = "#/compare";
        return;
      }
      if (action === "clear-compare") {
        state.selected.clear();
        syncSelectionUI();
        if (location.hash === "#/compare") renderCompare();
        return;
      }
      if (action === "remove-compare") {
        state.selected.delete(actionEl.dataset.obs);
        renderCompare();
        return;
      }
      if (action === "toggle-compare") {
        toggleCompare(actionEl.dataset.obs);
        return;
      }
      if (action === "source-filter") {
        state.detailSource = actionEl.dataset.source;
        rerenderDetail();
        return;
      }
      if (action === "toggle-clean") {
        state.cleanOnly = !state.cleanOnly;
        rerenderDetail();
        return;
      }
      if (action === "detail-tab") {
        state.detailTab = actionEl.dataset.tab;
        rerenderDetail();
        return;
      }
    }

    const dateBtn = event.target.closest("[data-date-filter]");
    if (dateBtn) {
      state.date = dateBtn.dataset.dateFilter;
      document.querySelectorAll("[data-date-filter]").forEach((b) => {
        b.classList.toggle("active", b.dataset.dateFilter === state.date);
      });
      applyFilter();
      return;
    }

    const card = event.target.closest(".identity-card");
    if (card && !event.target.closest("a, button, input, label")) {
      location.hash = `#/ear/${encodeURIComponent(card.dataset.ear)}`;
    }
  });

  function rerenderDetail() {
    const raw = (location.hash.match(/^#\/ear\/(.+)$/) || [])[1] || "";
    const id = decodeURIComponent(raw);
    renderDetail(DATA.ears.find((x) => x.ear === id));
  }

  document.addEventListener("input", (event) => {
    if (event.target.id === "identity-search") {
      state.query = event.target.value;
      applyFilter();
    }
  });

  document.addEventListener("change", (event) => {
    const box = event.target.closest("[data-compare]");
    if (!box) return;
    const id = box.dataset.compare;
    if (box.checked) {
      if (state.selected.size >= 6 && !state.selected.has(id)) {
        window.alert("最多选择 6 个 Ear 编号进行横向对比。");
        box.checked = false;
        return;
      }
      state.selected.add(id);
    } else {
      state.selected.delete(id);
    }
    syncSelectionUI();
  });

  document.addEventListener("keydown", (event) => {
    if ((event.key === "Enter" || event.key === " ") && event.target.matches(".image-card")) {
      event.preventDefault();
      openLightbox(event.target.dataset.imageId);
    }
  });

  lightbox.addEventListener("click", (event) => {
    if (event.target === lightbox) lightbox.close();
  });

  window.galleryImageError = function galleryImageError(img) {
    const wrap = img.closest(".image-wrap") || img.closest(".card-thumb");
    if (!wrap || wrap.dataset.failed === "1") return;
    wrap.dataset.failed = "1";
    wrap.classList.add("has-error");
    const error = document.createElement("div");
    error.className = "img-error";
    const title = document.createElement("div");
    title.textContent = "图片无法加载";
    const path = document.createElement("code");
    path.textContent = img.getAttribute("src") || "";
    error.append(title, path);
    wrap.append(error);
  };

  function render() {
    const hash = location.hash || "#/";
    const match = hash.match(/^#\/ear\/(.+)$/);
    if (match) {
      renderDetail(DATA.ears.find((x) => x.ear === decodeURIComponent(match[1])));
    } else if (hash === "#/compare") {
      renderCompare();
    } else {
      renderOverview();
    }
  }

  window.addEventListener("hashchange", () => {
    state.detailTab = "date";
    state.detailSource = "all";
    state.cleanOnly = false;
    render();
    window.scrollTo({ top: 0, behavior: "auto" });
  });

  renderTopStats();
  render();
})();
