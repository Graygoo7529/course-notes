// 纸上 · 双视图人像画室主控制器

import { clearBlobSlots, request, setBlobSlot } from "./api.js";
import { createCameraController } from "./camera.js";
import { makeRenderer } from "./renderer.js";

const $ = id => document.getElementById(id);

const THEMES = ["paper", "stone", "luminous"];
const THEME_NAMES = { paper: "暖纸", stone: "玄石", luminous: "星夜" };
const CATEGORY_ICONS = {
  sketch: "✎",
  mood: "✦",
  color: "🎨",
  shape: "〰",
  stroke: "✎",
  luster: "◐",
  backdrop: "▨",
  restyle: "🎨",
};

const state = {
  view: "create", // "create" | "edit"
  themeIndex: 0,
  adviser: "rules",
  decision: "off",
  presets: [],
  activePresetId: "sketch_artist",
  designId: null,
  designMeta: null,
  hasUserDesign: false,
  createHistory: [],
  createTurn: 0,
  works: [],
  currentWorkId: null,
  workState: null,
  editHistory: [],
  editTurn: 0,
  busy: false,
  holdingOriginal: false,
  alignedUrl: "",
  currentUrl: "",
  candidateUrl: "",
  viewSeq: 0,
};

let toastTimer = null;
function showToast(text, duration = 2800) {
  const el = $("toast");
  if (!text) {
    el.hidden = true;
    return;
  }
  el.textContent = text;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, duration);
}

function setBusy(active, badgeText = "") {
  state.busy = active;
  $("create-mat").dataset.busy = String(active && state.view === "create");
  $("edit-mat").dataset.busy = String(active && state.view === "edit");
  $("btn-paint").disabled = active || !camera.canPaint();
  $("paint-label").textContent = active && state.view === "create" ? (badgeText || "落笔成画…") : "定格成画";
  if (badgeText && state.view === "create") {
    $("create-badge").textContent = badgeText;
  }
}

const camera = createCameraController({
  videoEl: $("video"),
  canvasEl: $("preview-canvas"),
  makeRenderer,
  onStatus(status) {
    if (status.error || status.info) showToast(status.error || status.info);
    if (status.busy) $("create-badge").textContent = status.busy;
  },
  onFrameReady({ kind, live, canPaint }) {
    $("camera-label").textContent = live ? "关相机" : "相机";
    $("btn-camera").setAttribute("aria-pressed", String(live));
    $("create-badge").textContent = live
      ? "实时取景"
      : kind === "sample"
        ? "示例人像"
        : kind === "photo"
          ? "已选照片"
          : "拖入或选入人像";
    $("btn-paint").disabled = state.busy || !canPaint;
  },
});

function setDots(container, colors) {
  const [c1, c2] = colors && colors.length >= 2 ? colors : ["#2c2b29", "#f4f1ea"];
  const dots = container.querySelectorAll("i");
  if (dots[0]) dots[0].style.background = c1;
  if (dots[1]) dots[1].style.background = c2;
}

function switchView(nextView) {
  if (nextView === "edit" && !state.currentWorkId) {
    if (state.works.length > 0) {
      openArtwork(state.works[0].id);
      return;
    }
    showToast("先定格生成第一幅画作，即可进入作品画室细画");
    return;
  }
  state.view = nextView;
  if (nextView === "edit") {
    camera.stopStream();
  }
  $("view-create").hidden = nextView !== "create";
  $("view-edit").hidden = nextView !== "edit";
  $("tab-create").classList.toggle("active", nextView === "create");
  $("tab-edit").classList.toggle("active", nextView === "edit");
  $("tab-create").setAttribute("aria-selected", String(nextView === "create"));
  $("tab-edit").setAttribute("aria-selected", String(nextView === "edit"));
  history.replaceState(null, "", nextView === "edit" ? "#edit" : "#create");
}

function renderFilmstrip() {
  const strip = $("style-strip");
  strip.replaceChildren();

  const origBtn = document.createElement("button");
  origBtn.type = "button";
  origBtn.className = "style-pill";
  origBtn.dataset.id = "original";
  origBtn.textContent = "原画面";
  origBtn.setAttribute("aria-pressed", String(state.activePresetId === "original"));
  origBtn.onclick = () => {
    state.activePresetId = "original";
    camera.setPreviewParams({ medium: "original" });
    syncFilmstripSelection();
  };
  strip.append(origBtn);

  for (const preset of state.presets) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "style-pill";
    btn.dataset.id = preset.id;
    const dots = document.createElement("span");
    dots.className = "dual-dots";
    dots.innerHTML = "<i></i><i></i>";
    setDots(dots, preset.dots);
    const txt = document.createElement("span");
    txt.textContent = preset.label;
    btn.append(dots, txt);
    btn.setAttribute("aria-pressed", String(state.activePresetId === preset.id));
    btn.onclick = () => applyDesignText(preset.id, { fromPreset: preset.id });
    strip.append(btn);
  }
}

function syncFilmstripSelection() {
  for (const btn of $("style-strip").children) {
    btn.setAttribute("aria-pressed", String(btn.dataset.id === state.activePresetId));
  }
}

function updateDesignCard(proposal) {
  state.designId = proposal.design_id;
  state.designMeta = proposal;
  setDots($("design-dots"), proposal.dots);
  $("design-title").textContent = proposal.title;
  $("design-summary").textContent = proposal.summary;
  const auditFlag = $("audit-flag");
  if (proposal.audit?.needs_review) {
    auditFlag.hidden = false;
    auditFlag.title = "意图核对提示：建议核对媒介或配色是否完全贴合原话";
  } else {
    auditFlag.hidden = true;
  }
  $("design-badges").replaceChildren(
    ...(proposal.badges || []).map(b => {
      const span = document.createElement("span");
      span.className = "meta-badge";
      span.textContent = b;
      return span;
    }),
  );
  camera.setPreviewParams(proposal.preview_params);
}

function renderBubbles(container, items, onPick, inputEl) {
  container.replaceChildren(
    ...items.map(item => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "inspire-chip";

      const main = document.createElement("span");
      main.className = "chip-main";

      const icon = document.createElement("span");
      icon.className = "chip-icon";
      icon.textContent = CATEGORY_ICONS[item.category] || "✦";

      const text = document.createElement("span");
      text.className = "chip-text";
      text.textContent = item.text;

      const fill = document.createElement("span");
      fill.className = "chip-fill";
      fill.title = "填入输入框微调";
      fill.textContent = "↗";
      fill.onclick = ev => {
        ev.stopPropagation();
        inputEl.value = item.text;
        inputEl.focus();
      };

      main.append(icon, text);
      btn.append(main, fill);
      btn.onclick = ev => {
        if (ev.shiftKey) {
          inputEl.value = item.text;
          inputEl.focus();
          return;
        }
        onPick(item.text);
      };
      return btn;
    }),
  );
}

async function refreshCreateSuggestions({ useLlm = false } = {}) {
  const btn = $("btn-refresh-create");
  btn.classList.add("spinning");
  try {
    const res = await request("/suggestions", {
      mode: "create",
      design_id: state.designId,
      history: state.createHistory,
      adviser: state.adviser,
      turn: state.createTurn++,
      use_llm: useLlm,
    }, { priority: false });
    if (res?.items) {
      renderBubbles($("create-bubbles"), res.items, txt => applyDesignText(txt), $("create-input"));
    }
  } catch {
    // 后台灵感刷新失败不打断用户当前取景
  } finally {
    btn.classList.remove("spinning");
  }
}

async function refreshEditSuggestions({ useLlm = false } = {}) {
  if (!state.currentWorkId) return;
  const workId = state.currentWorkId;
  const btn = $("btn-refresh-edit");
  btn.classList.add("spinning");
  try {
    const res = await request("/suggestions", {
      mode: "edit",
      artwork: workId,
      history: state.editHistory,
      adviser: state.adviser,
      turn: state.editTurn++,
      use_llm: useLlm,
    }, { priority: false });
    if (res?.items && state.currentWorkId === workId) {
      renderBubbles($("edit-bubbles"), res.items, txt => runEditAction(txt), $("edit-input"));
    }
  } catch {
    // 静默容错
  } finally {
    btn.classList.remove("spinning");
  }
}

async function applyDesignText(text, { fromPreset = null } = {}) {
  const clean = text.trim();
  if (!clean) return;
  try {
    const previous = (fromPreset || !state.hasUserDesign) ? null : state.designId;
    const res = await request("/atelier/design", {
      text: clean,
      previous,
      adviser: fromPreset ? "rules" : state.adviser,
      decision: fromPreset ? "off" : state.decision,
    });
    state.activePresetId = fromPreset || res.design?.base_style || "custom";
    state.hasUserDesign = true;
    syncFilmstripSelection();
    updateDesignCard(res);
    if (fromPreset) {
      state.createHistory = [];
    } else {
      state.createHistory.push(clean);
      refreshCreateSuggestions({ useLlm: state.adviser !== "rules" });
    }
  } catch (err) {
    showToast(err.message);
  }
}

async function freezeAndPaint() {
  if (state.busy) return;
  let blob;
  try {
    blob = await camera.captureRawBlob();
  } catch (err) {
    showToast(err.message);
    return;
  }

  setBusy(true, "配准人像…");
  const overlay = $("draft-overlay");
  try {
    if (!state.designId) {
      const initPlan = await request("/atelier/design", {
        text: state.activePresetId === "original" ? "sketch_artist" : state.activePresetId,
        adviser: "rules",
      });
      updateDesignCard(initPlan);
    }
    const frozen = await request("/frames", blob);
    setBusy(true, "勾勒起稿…");
    const draftRes = await request("/atelier/draft", {
      frame: frozen.frame,
      design_id: state.designId,
    });
    if (draftRes?.draft) {
      overlay.src = draftRes.draft;
      overlay.hidden = false;
    }
    setBusy(true, "落笔精修…");
    const created = await request("/atelier/create", {
      frame: frozen.frame,
      design_id: state.designId,
    });
    if (created.filtered || !created.artwork) {
      showToast("本次生成触发了安全过滤，可微调光线或换一种画风再试");
      return;
    }
    await loadWorksIndex();
    $("edit-feed").replaceChildren();
    state.editHistory = [];
    await openArtwork(created.artwork);
  } catch (err) {
    showToast(err.message);
  } finally {
    overlay.hidden = true;
    overlay.removeAttribute("src");
    setBusy(false);
  }
}

function setSplitPercent(pct) {
  const clamped = Math.max(0, Math.min(100, Number(pct)));
  $("compare-viewport").style.setProperty("--split", `${clamped}%`);
  $("split-range").value = String(Math.round(clamped));
  $("label-left").hidden = clamped < 16;
  $("label-right").hidden = clamped > 84;
}

function syncCompareStage() {
  const ws = state.workState;
  if (!ws) return;
  const hasCandidate = Boolean(ws.pending_id && state.candidateUrl);
  if (state.holdingOriginal && state.alignedUrl) {
    $("art-after").src = state.alignedUrl;
    $("art-before").hidden = true;
    $("split-line").hidden = true;
    $("split-range").hidden = true;
    $("compare-labels").hidden = true;
    return;
  }
  if (hasCandidate) {
    $("art-before").src = state.currentUrl;
    $("art-after").src = state.candidateUrl;
    $("art-before").hidden = false;
    $("split-line").hidden = false;
    $("split-range").hidden = false;
    $("compare-labels").hidden = false;
    $("label-left").textContent = `当前 V${ws.current}`;
    $("label-right").textContent = "试画预览";
    setSplitPercent($("split-range").value || 50);
  } else {
    $("art-after").src = state.currentUrl;
    $("art-before").hidden = true;
    $("split-line").hidden = true;
    $("split-range").hidden = true;
    $("compare-labels").hidden = true;
  }
}

function appendFeedBubble(text, role = "studio") {
  if (!text) return;
  const feed = $("edit-feed");
  const div = document.createElement("div");
  div.className = `chat-item ${role}`;
  div.textContent = text;
  feed.append(div);
  while (feed.children.length > 12) feed.firstElementChild.remove();
  feed.scrollTop = feed.scrollHeight;
}

function renderSiblings(siblings, activeId) {
  const strip = $("sibling-strip");
  if (!siblings || siblings.length <= 1) {
    strip.hidden = true;
    strip.replaceChildren();
    return;
  }
  strip.hidden = false;
  strip.replaceChildren(
    ...siblings.map(item => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "style-pill";
      btn.setAttribute("aria-pressed", String(item.id === activeId));
      const dots = document.createElement("span");
      dots.className = "dual-dots";
      dots.innerHTML = "<i></i><i></i>";
      setDots(dots, item.dots);
      const label = document.createElement("span");
      label.textContent = `${item.title} · V${item.current}`;
      btn.append(dots, label);
      btn.onclick = () => {
        if (item.id !== state.currentWorkId) openArtwork(item.id);
      };
      return btn;
    }),
  );
}

function renderWorkHeader(ws) {
  setDots($("work-dots"), ws.dots);
  $("work-title").textContent = ws.title;
  $("edit-version-pill").textContent = `V${ws.current}`;
  $("btn-undo").disabled = !ws.can_undo || Boolean(ws.pending_id);
  $("btn-hold-orig").hidden = !ws.has_aligned;

  const pills = [...(ws.badges || [])];
  if (ws.strokes > 0) pills.push(`发丝层 ${ws.strokes} 笔`);
  if (ws.finish && ws.finish !== "none") {
    const finishNames = {
      depth: "明暗层次", fullness: "丰盈发束", shine: "柔和光泽",
      gold: "暖金反光", glaze: "水彩罩染", cel: "漫画分色", graphite: "铅笔排线",
    };
    pills.push(finishNames[ws.finish] || ws.finish);
  }
  $("work-meta-pills").replaceChildren(
    ...pills.map(t => {
      const s = document.createElement("span");
      s.className = "meta-badge";
      s.textContent = t;
      return s;
    }),
  );

  const bar = $("decision-bar");
  if (ws.pending_id) {
    bar.hidden = false;
    $("decision-text").textContent = ws.pending_summary || "拖动画面滑块对比细节，决定是否留下这一笔";
  } else {
    bar.hidden = true;
  }
  renderSiblings(ws.siblings, ws.id);
}

async function openArtwork(workId) {
  const seq = ++state.viewSeq;
  state.currentWorkId = workId;
  switchView("edit");
  setBusy(true);
  try {
    const ws = await request(`/atelier/works/${workId}`);
    if (seq !== state.viewSeq) return;
    state.workState = ws;

    const curBlob = await request(`/atelier/works/${workId}/layer?kind=current`);
    if (seq !== state.viewSeq) return;
    state.currentUrl = setBlobSlot("art:current", curBlob);

    if (ws.has_aligned) {
      const alBlob = await request(`/atelier/works/${workId}/layer?kind=aligned`);
      if (seq !== state.viewSeq) return;
      state.alignedUrl = setBlobSlot("art:aligned", alBlob);
    } else {
      state.alignedUrl = setBlobSlot("art:aligned", null);
    }

    if (ws.pending_id) {
      const candBlob = await request(`/atelier/works/${workId}/layer?kind=candidate&candidate=${ws.pending_id}`);
      if (seq !== state.viewSeq) return;
      state.candidateUrl = setBlobSlot("art:candidate", candBlob);
      setSplitPercent(50);
    } else {
      state.candidateUrl = setBlobSlot("art:candidate", null);
    }

    renderWorkHeader(ws);
    syncCompareStage();
    refreshEditSuggestions({ useLlm: false });
  } catch (err) {
    showToast(err.message);
  } finally {
    if (seq === state.viewSeq) setBusy(false);
  }
}

async function runEditAction(text) {
  const clean = text.trim();
  if (!clean || !state.currentWorkId || state.busy) return;
  if (state.workState?.pending_id) {
    showToast("请先决定「留下这一笔」或「放弃」当前试画");
    return;
  }
  const workId = state.currentWorkId;
  appendFeedBubble(clean, "user");
  setBusy(true);
  try {
    const res = await request(`/atelier/works/${workId}/act`, {
      base: state.workState.current,
      text: clean,
      adviser: state.adviser,
    });
    if (res.status === "restyle" && res.artwork) {
      state.editHistory.push(clean);
      appendFeedBubble(res.message, "studio");
      await loadWorksIndex();
      await openArtwork(res.artwork);
      return;
    }
    if (res.status === "preview" && res.candidate) {
      state.editHistory.push(clean);
      appendFeedBubble(res.summary || res.message, "studio");
      await openArtwork(workId);
      if (res.summary) $("decision-text").textContent = res.summary;
      return;
    }
    appendFeedBubble(res.message || "未能直接执行，可换一种更具体的说法试试", "studio");
  } catch (err) {
    appendFeedBubble(err.message, "studio");
  } finally {
    setBusy(false);
  }
}

async function confirmCandidate() {
  const ws = state.workState;
  if (!ws?.pending_id || !state.currentWorkId || state.busy) return;
  setBusy(true);
  try {
    await request(`/works/${state.currentWorkId}/confirm`, { candidate: ws.pending_id });
    await loadWorksIndex();
    await openArtwork(state.currentWorkId);
    if (state.adviser !== "rules") {
      refreshEditSuggestions({ useLlm: true });
    }
  } catch (err) {
    showToast(err.message);
  } finally {
    setBusy(false);
  }
}

async function cancelCandidate() {
  const ws = state.workState;
  if (!ws?.pending_id || !state.currentWorkId || state.busy) return;
  setBusy(true);
  try {
    await request(`/works/${state.currentWorkId}/cancel`, { candidate: ws.pending_id });
    await openArtwork(state.currentWorkId);
  } catch (err) {
    showToast(err.message);
  } finally {
    setBusy(false);
  }
}

async function undoVersion() {
  const ws = state.workState;
  if (!ws || !ws.can_undo || ws.pending_id || !state.currentWorkId || state.busy) return;
  setBusy(true);
  try {
    await request(`/works/${state.currentWorkId}/undo`, { base: ws.current });
    appendFeedBubble("已退回上一版画稿", "studio");
    await loadWorksIndex();
    await openArtwork(state.currentWorkId);
  } catch (err) {
    showToast(err.message);
  } finally {
    setBusy(false);
  }
}

function downloadCurrentPng() {
  if (!state.currentUrl || !state.workState) return;
  const a = document.createElement("a");
  const safeTitle = (state.workState.title || "portrait").replace(/[^\w\u4e00-\u9fa5-]+/g, "-");
  a.href = state.currentUrl;
  a.download = `${safeTitle}-v${state.workState.current}.png`;
  a.click();
}

async function loadWorksIndex() {
  try {
    const res = await request("/atelier/works");
    state.works = res.works || [];
    const pill = $("works-count");
    pill.textContent = String(state.works.length);
    pill.hidden = state.works.length === 0;
  } catch {
    state.works = [];
  }
}

async function openDrawer() {
  $("drawer-backdrop").hidden = false;
  $("works-drawer").hidden = false;
  clearBlobSlots("thumb:");
  await loadWorksIndex();
  const grid = $("works-grid");
  grid.replaceChildren();
  if (!state.works.length) {
    const empty = document.createElement("div");
    empty.className = "empty-hint";
    empty.textContent = "还没有保存的画作，定格成画后会自动收录在这里";
    grid.append(empty);
    return;
  }
  for (const item of state.works) {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "work-card";
    card.setAttribute("aria-current", String(item.id === state.currentWorkId));
    const img = document.createElement("img");
    img.alt = item.title;
    const title = document.createElement("div");
    title.className = "work-card-title";
    title.textContent = item.title;
    const sub = document.createElement("div");
    sub.className = "work-card-sub";
    sub.textContent = `版本 V${item.current}`;
    card.append(img, title, sub);
    card.onclick = () => {
      closeDrawer();
      $("edit-feed").replaceChildren();
      openArtwork(item.id);
    };
    grid.append(card);
    // 顺序串行加载缩略图，避免并发触发单锁 409
    request(`/atelier/works/${item.id}/layer?kind=current`, undefined, { priority: false })
      .then(blob => {
        if (blob && !$("works-drawer").hidden) {
          img.src = setBlobSlot(`thumb:${item.id}`, blob);
        }
      })
      .catch(() => {});
  }
}

function closeDrawer() {
  $("drawer-backdrop").hidden = true;
  $("works-drawer").hidden = true;
  clearBlobSlots("thumb:");
}

function bindEvents() {
  $("tab-create").onclick = () => switchView("create");
  $("tab-edit").onclick = () => switchView("edit");

  $("btn-theme").onclick = () => {
    state.themeIndex = (state.themeIndex + 1) % THEMES.length;
    const theme = THEMES[state.themeIndex];
    document.documentElement.dataset.theme = theme;
    showToast(`已切换至「${THEME_NAMES[theme]}」主题`, 1500);
  };

  const pop = $("model-popover");
  $("btn-models").onclick = ev => {
    ev.stopPropagation();
    const nextHidden = !pop.hidden;
    pop.hidden = nextHidden;
    $("btn-models").setAttribute("aria-expanded", String(!nextHidden));
  };
  document.addEventListener("click", ev => {
    if (!pop.hidden && !pop.contains(ev.target) && ev.target !== $("btn-models")) {
      pop.hidden = true;
      $("btn-models").setAttribute("aria-expanded", "false");
    }
  });

  $("select-adviser").onchange = ev => {
    state.adviser = ev.target.value;
    if (state.view === "create") refreshCreateSuggestions({ useLlm: state.adviser !== "rules" });
    else refreshEditSuggestions({ useLlm: state.adviser !== "rules" });
  };
  $("select-decision").onchange = ev => {
    state.decision = ev.target.value;
  };

  $("btn-camera").onclick = () => camera.toggleCamera();
  $("btn-upload").onclick = () => $("file-input").click();
  $("file-input").onchange = async ev => {
    const file = ev.target.files?.[0];
    ev.target.value = "";
    if (file) await camera.loadBlob(file, "photo");
  };

  $("btn-sample").onclick = async () => {
    try {
      const sampleBlob = await request("/sample");
      await camera.loadBlob(sampleBlob, "sample");
    } catch (err) {
      showToast(err.message);
    }
  };

  // 拖拽与剪贴板 Ctrl+V 粘贴人像照片
  const mat = $("create-mat");
  mat.addEventListener("dragover", ev => {
    ev.preventDefault();
    mat.dataset.drop = "true";
  });
  mat.addEventListener("dragleave", () => { mat.dataset.drop = "false"; });
  mat.addEventListener("drop", async ev => {
    ev.preventDefault();
    mat.dataset.drop = "false";
    const file = ev.dataTransfer?.files?.[0];
    if (file) await camera.loadBlob(file, "photo");
  });
  window.addEventListener("paste", async ev => {
    if (state.view !== "create") return;
    const items = ev.clipboardData?.items || [];
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const blob = item.getAsFile();
        if (blob) {
          ev.preventDefault();
          await camera.loadBlob(blob, "photo");
          showToast("已从剪贴板载入照片", 1600);
          break;
        }
      }
    }
  });

  $("btn-paint").onclick = freezeAndPaint;

  $("create-form").onsubmit = ev => {
    ev.preventDefault();
    const text = $("create-input").value;
    if (!text.trim()) return;
    $("create-input").value = "";
    applyDesignText(text);
  };
  $("btn-refresh-create").onclick = () => refreshCreateSuggestions({ useLlm: state.adviser !== "rules" });

  $("edit-form").onsubmit = ev => {
    ev.preventDefault();
    const text = $("edit-input").value;
    if (!text.trim()) return;
    $("edit-input").value = "";
    runEditAction(text);
  };
  $("btn-refresh-edit").onclick = () => refreshEditSuggestions({ useLlm: state.adviser !== "rules" });

  $("btn-confirm-edit").onclick = confirmCandidate;
  $("btn-cancel-edit").onclick = cancelCandidate;
  $("btn-undo").onclick = undoVersion;
  $("btn-save").onclick = downloadCurrentPng;

  // 按住对比原照
  const holdBtn = $("btn-hold-orig");
  const startHold = () => {
    if (!state.alignedUrl) return;
    state.holdingOriginal = true;
    holdBtn.setAttribute("aria-pressed", "true");
    syncCompareStage();
  };
  const endHold = () => {
    if (!state.holdingOriginal) return;
    state.holdingOriginal = false;
    holdBtn.setAttribute("aria-pressed", "false");
    syncCompareStage();
  };
  holdBtn.addEventListener("pointerdown", startHold);
  window.addEventListener("pointerup", endHold);
  holdBtn.addEventListener("pointercancel", endHold);
  holdBtn.addEventListener("keydown", ev => {
    if (ev.key === " " || ev.key === "Enter") startHold();
  });
  holdBtn.addEventListener("keyup", endHold);

  // 画布滑动对比手柄与滑条同步
  $("split-range").oninput = ev => setSplitPercent(ev.target.value);
  const viewport = $("compare-viewport");
  let draggingSplit = false;
  const moveSplit = clientX => {
    const rect = viewport.getBoundingClientRect();
    if (!rect.width) return;
    setSplitPercent(((clientX - rect.left) / rect.width) * 100);
  };
  viewport.addEventListener("pointerdown", ev => {
    if ($("split-line").hidden) return;
    if (ev.target.closest(".stage-top")) return;
    draggingSplit = true;
    viewport.setPointerCapture(ev.pointerId);
    moveSplit(ev.clientX);
  });
  viewport.addEventListener("pointermove", ev => {
    if (draggingSplit) moveSplit(ev.clientX);
  });
  viewport.addEventListener("pointerup", () => { draggingSplit = false; });
  viewport.addEventListener("pointercancel", () => { draggingSplit = false; });

  $("btn-works").onclick = openDrawer;
  $("btn-close-drawer").onclick = closeDrawer;
  $("drawer-backdrop").onclick = closeDrawer;
  window.addEventListener("keydown", ev => {
    if (ev.key === "Escape") {
      if (!$("works-drawer").hidden) closeDrawer();
      if (!pop.hidden) pop.hidden = true;
    }
  });
}

async function bootstrap() {
  bindEvents();
  camera.drawPlaceholder();

  try {
    const opts = await request("/options");
    state.presets = opts.atelier?.presets || [];
    renderFilmstrip();

    const advSelect = $("select-adviser");
    advSelect.replaceChildren();
    let preferredAdviser = "rules";
    for (const [key, info] of Object.entries(opts.advisers || {})) {
      const opt = new Option(
        info.available ? info.model : `${info.model} (未配置)`,
        key,
      );
      opt.disabled = !info.available;
      advSelect.add(opt);
      if (key === "qwen" && info.available) preferredAdviser = "qwen";
    }
    state.adviser = preferredAdviser;
    advSelect.value = preferredAdviser;

    const decSelect = $("select-decision");
    decSelect.replaceChildren();
    for (const [key, info] of Object.entries(opts.decisions || {})) {
      const opt = new Option(
        info.available ? info.model : `${info.model} (未配置)`,
        key,
      );
      opt.disabled = !info.available;
      decSelect.add(opt);
    }
    decSelect.value = "off";

    const initProposal = await request("/atelier/design", {
      text: "sketch_artist",
      adviser: "rules",
    });
    updateDesignCard(initProposal);

    if (opts.atelier?.has_sample) {
      $("btn-sample").hidden = false;
      const sampleBlob = await request("/sample");
      await camera.loadBlob(sampleBlob, "sample");
    }

    await loadWorksIndex();
    await refreshCreateSuggestions({ useLlm: false });

    if (location.hash === "#edit" && state.works.length > 0) {
      await openArtwork(state.works[0].id);
    }
  } catch (err) {
    showToast(err.message || "无法连接本机画室服务");
  }
}

bootstrap();
