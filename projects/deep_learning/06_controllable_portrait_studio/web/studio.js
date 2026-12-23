// 纸上 · 双视图人像画室主控制器

import { clearBlobSlots, request, setBlobSlot } from "./api.js?v=3";
import { createCameraController } from "./camera.js?v=3";
import { makeRenderer } from "./renderer.js?v=3";

const $ = id => document.getElementById(id);

const THEMES = ["paper", "stone", "luminous"];
const THEME_NAMES = { paper: "暖纸", stone: "玄石", luminous: "星夜" };
const THEME_ICONS = {
  paper: '<circle cx="12" cy="12" r="4.2"/><path d="M12 2v2.2M12 19.8V22M4.9 4.9l1.6 1.6M17.5 17.5l1.6 1.6M2 12h2.2M19.8 12H22M4.9 19.1l1.6-1.6M17.5 6.5l1.6-1.6"/>',
  stone: '<path d="M20.5 14.5A8.5 8.5 0 0 1 9.5 3.5a8.5 8.5 0 1 0 11 11Z"/>',
  luminous: '<path d="m12 3 1.8 4.4L18.2 9l-4.4 1.8L12 15.2l-1.8-4.4L5.8 9l4.4-1.6L12 3Z"/><path d="M18.5 15.5l.8 1.9 1.9.8-1.9.8-.8 1.9-.8-1.9-1.9-.8 1.9-.8.8-1.9Z"/><circle cx="6.5" cy="17.5" r="1"/>',
};
const PROVIDER_LABELS = {
  rules: "本地规则",
  qwen: "本地 Qwen3 + BGE",
  openai: "OpenAI",
  gemini: "Gemini",
  deepseek: "DeepSeek",
  jev: "JEV",
  off: "关闭",
};
const CATEGORY_TAGS = {
  sketch: "素描",
  watercolor: "水彩",
  comic: "漫画",
  mood: "意境",
  tweak: "微调",
  shape: "侧发",
  inpaint: "重绘",
  stroke: "笔触",
  luster: "光泽",
  glaze: "罩染",
  backdrop: "纸底",
  restyle: "换风",
};

const state = {
  view: "create", // "create" | "edit"
  themeIndex: 0,
  adviser: "rules",
  decision: "off",
  adviserMap: {},
  decisionMap: {},
  presets: [],
  samples: [],
  sampleIndex: 0,
  preparedFrameToken: null,
  activePresetId: "sketch_artist",
  activeCreateBubble: "",
  previewOriginal: false,
  shutterDelay: false,
  countdownTimer: null,
  countdownLeft: 0,
  designId: null,
  designMeta: null,
  hasUserDesign: false,
  designing: false,
  createHistory: [],
  createTurn: 0,
  hoveringCreateBubbles: false,
  deferredCreateItems: null,
  works: [],
  currentWorkId: null,
  workState: null,
  editHistory: [],
  editTurn: 0,
  hoveringEditBubbles: false,
  deferredEditItems: null,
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

function setStageVeil(which, visible, labelText = "", { transparent = false } = {}) {
  const veil = $(which === "create" ? "create-veil" : "edit-veil");
  const label = $(which === "create" ? "create-veil-text" : "edit-veil-text");
  if (!veil) return;
  if (!visible) {
    veil.hidden = true;
    delete veil.dataset.transparent;
    return;
  }
  if (labelText && label) label.textContent = labelText;
  veil.dataset.transparent = String(transparent);
  veil.hidden = false;
}

function setBusy(active, badgeText = "", { veil = null, transparentVeil = false } = {}) {
  state.busy = active;
  $("create-mat").dataset.busy = String(active && state.view === "create");
  $("edit-mat").dataset.busy = String(active && state.view === "edit");
  $("btn-paint").disabled = active || state.designing || !camera.canPaint();
  $("paint-label").textContent = active && state.view === "create" ? (badgeText || "落笔成画…") : "定格成画";
  if (badgeText && state.view === "create") {
    $("create-badge").textContent = badgeText;
  }
  if (veil === "create" || (!active && !$("create-veil").hidden)) {
    setStageVeil("create", active, badgeText || "铺展画纸…", { transparent: transparentVeil });
  }
  if (veil === "edit" || (!active && !$("edit-veil").hidden)) {
    setStageVeil("edit", active, badgeText || "落笔试画…", { transparent: transparentVeil });
  }
}

async function preloadImage(url) {
  if (!url) return;
  const probe = new Image();
  probe.src = url;
  try {
    await probe.decode();
  } catch {
    // 个别浏览器或空图容错
  }
}

async function dataUrlToBlob(dataUrl) {
  const resp = await fetch(dataUrl);
  return resp.blob();
}

function triggerReveal(el, cls = "revealing") {
  if (!el) return;
  el.classList.remove(cls);
  void el.offsetWidth;
  el.classList.add(cls);
}

function cancelShutterCountdown({ notify = false } = {}) {
  if (state.countdownTimer) {
    clearInterval(state.countdownTimer);
    state.countdownTimer = null;
  }
  state.countdownLeft = 0;
  $("countdown-overlay").hidden = true;
  delete $("btn-paint").dataset.counting;
  if (!state.busy) {
    $("paint-label").textContent = "定格成画";
    if (camera.isLive()) $("create-badge").textContent = "实时取景";
  }
  if (notify) showToast("已取消延时快门", 1400);
}

function triggerShutterFlash() {
  const fl = $("shutter-flash");
  if (!fl) return;
  fl.hidden = false;
  fl.style.animation = "none";
  void fl.offsetWidth;
  fl.style.animation = "";
  setTimeout(() => { fl.hidden = true; }, 230);
}

function startShutterCountdown(seconds = 3) {
  if (state.busy || state.designing || !camera.isLive()) return;
  cancelShutterCountdown();
  state.countdownLeft = seconds;
  const overlay = $("countdown-overlay");
  const numEl = $("countdown-num");
  const paintTick = left => {
    numEl.textContent = String(left);
    numEl.style.animation = "none";
    void numEl.offsetWidth;
    numEl.style.animation = "";
    $("btn-paint").dataset.counting = "true";
    $("paint-label").textContent = `取消倒数 (${left}s)`;
    $("create-badge").textContent = `请看镜头 · ${left}s`;
  };
  overlay.hidden = false;
  paintTick(state.countdownLeft);

  state.countdownTimer = setInterval(() => {
    if (!camera.isLive() || state.view !== "create" || state.busy) {
      cancelShutterCountdown();
      return;
    }
    state.countdownLeft -= 1;
    if (state.countdownLeft > 0) {
      paintTick(state.countdownLeft);
    } else {
      cancelShutterCountdown();
      triggerShutterFlash();
      freezeAndPaint();
    }
  }, 1000);
}

function handlePaintClick() {
  if (state.countdownTimer) {
    cancelShutterCountdown({ notify: true });
    return;
  }
  if (camera.isLive() && state.shutterDelay) {
    startShutterCountdown(3);
    return;
  }
  freezeAndPaint();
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
    if (live) {
      state.preparedFrameToken = null;
    } else if (state.countdownTimer) {
      cancelShutterCountdown();
    }
    $("btn-delay").hidden = !live;
    $("camera-label").textContent = live ? "关相机" : "相机";
    $("btn-camera").setAttribute("aria-pressed", String(live));
    $("create-badge").textContent = live
      ? "实时取景"
      : kind === "sample"
        ? "示例人像"
        : kind === "photo"
          ? "已选照片"
          : "拖入或选入人像";
    $("btn-paint").disabled = state.busy || state.designing || !canPaint;
  },
});

async function loadAndAlignUserPhoto(fileOrBlob) {
  state.preparedFrameToken = null;
  setStageVeil("create", true, "端详与配准人像…");
  try {
    const frozen = await request("/frames", fileOrBlob);
    if (frozen?.aligned) {
      const alignedBlob = await dataUrlToBlob(frozen.aligned);
      const ok = await camera.loadBlob(alignedBlob, "photo");
      if (ok) state.preparedFrameToken = frozen.frame;
      return;
    }
    await camera.loadBlob(fileOrBlob, "photo");
  } catch (err) {
    await camera.loadBlob(fileOrBlob, "photo");
    showToast(err.message);
  } finally {
    setStageVeil("create", false);
  }
}

function setDots(container, colors) {
  const [c1, c2] = colors && colors.length >= 2 ? colors : ["#2c2b29", "#f4f1ea"];
  const dots = container.querySelectorAll("i");
  if (dots[0]) dots[0].style.background = c1;
  if (dots[1]) dots[1].style.background = c2;
}

function applyTheme(index, { notify = false } = {}) {
  state.themeIndex = ((index % THEMES.length) + THEMES.length) % THEMES.length;
  const theme = THEMES[state.themeIndex];
  document.documentElement.dataset.theme = theme;
  $("icon-theme").innerHTML = THEME_ICONS[theme];
  $("btn-theme").title = `切换主题（当前：${THEME_NAMES[theme]}）`;
  if (notify) showToast(`已切换至「${THEME_NAMES[theme]}」主题`, 1450);
}

function syncModelStatusHint() {
  const advInfo = state.adviserMap[state.adviser];
  const decInfo = state.decisionMap[state.decision];
  const advName = PROVIDER_LABELS[state.adviser] || state.adviser;
  const advDetail = advInfo && !advInfo.model.includes(advName) && state.adviser !== "qwen" && state.adviser !== "rules"
    ? `${advName} · ${advInfo.model}`
    : (advInfo?.model || advName);
  const decText = state.decision === "off"
    ? "独立核对关闭"
    : `${PROVIDER_LABELS[state.decision] || state.decision} (${decInfo?.model || state.decision}) 盲审`;
  $("model-hint").textContent = `当前：${advDetail} · ${decText}`;
  const isOnlineActive = ["openai", "gemini", "deepseek"].includes(state.adviser) || state.decision !== "off";
  $("model-active-dot").hidden = !isOnlineActive;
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
    cancelShutterCountdown();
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

function renderStyleGrid() {
  const strip = $("style-strip");
  strip.replaceChildren();

  for (const preset of state.presets) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "style-tile";
    btn.dataset.id = preset.id;
    const dots = document.createElement("span");
    dots.className = "dual-dots";
    dots.innerHTML = "<i></i><i></i>";
    setDots(dots, preset.dots);
    const txt = document.createElement("span");
    txt.textContent = preset.label;
    btn.append(dots, txt);
    btn.setAttribute("aria-pressed", String(!state.previewOriginal && state.activePresetId === preset.id));
    btn.onclick = () => {
      state.activeCreateBubble = "";
      syncActiveCreateBubble();
      applyDesignText(preset.id, { fromPreset: preset.id });
    };
    strip.append(btn);
  }
}

function syncStyleSelection() {
  $("btn-orig-toggle").setAttribute("aria-pressed", String(state.previewOriginal));
  $("design-card").dataset.clickable = String(state.previewOriginal && Boolean(state.designMeta));
  for (const btn of $("style-strip").children) {
    const active = !state.previewOriginal && btn.dataset.id === state.activePresetId;
    btn.setAttribute("aria-pressed", String(active));
  }
}

function syncActiveCreateBubble() {
  for (const chip of $("create-bubbles").querySelectorAll(".inspire-chip")) {
    chip.dataset.active = String(Boolean(state.activeCreateBubble) && chip.dataset.text === state.activeCreateBubble);
  }
}

function updateDesignCard(proposal, { animate = true } = {}) {
  state.designId = proposal.design_id;
  state.designMeta = proposal;
  state.previewOriginal = false;
  setDots($("design-dots"), proposal.dots);
  $("design-title").textContent = proposal.title;
  $("design-summary").textContent = proposal.summary;

  const srcEl = $("design-source");
  if (proposal.source && proposal.source !== "rules") {
    srcEl.textContent = PROVIDER_LABELS[proposal.source] || proposal.source;
    srcEl.hidden = false;
  } else {
    srcEl.hidden = true;
  }

  const auditFlag = $("audit-flag");
  if (proposal.audit) {
    auditFlag.hidden = false;
    if (proposal.audit.needs_review) {
      auditFlag.dataset.kind = "warn";
      auditFlag.textContent = "核对提示：留意画种或色调细节";
      const diffs = (proposal.audit.differences || []).join("、");
      auditFlag.title = diffs ? `独立核对检测到分歧字段：${diffs}` : "独立核对建议复核原句条件";
    } else {
      auditFlag.dataset.kind = "ok";
      auditFlag.textContent = "✓ 意图已核对";
      auditFlag.title = `已通过 ${PROVIDER_LABELS[proposal.audit.provider] || proposal.audit.provider} 独立盲审`;
    }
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
  if (animate) triggerReveal($("design-card"), "card-refresh");
  camera.setPreviewParams(proposal.preview_params, { transition: animate });
  syncStyleSelection();
}

function syncSuggestSource(elId, source) {
  const el = $(elId);
  if (!el) return;
  if (source && source !== "curated" && source !== "rules") {
    el.textContent = PROVIDER_LABELS[source] || source;
    el.hidden = false;
  } else {
    el.hidden = true;
  }
}

function renderBubbles(container, items, onPick, inputEl, { activeText = "" } = {}) {
  container.replaceChildren(
    ...items.map((item, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "inspire-chip";
      btn.dataset.text = item.text;
      btn.dataset.cat = item.category || "mood";
      btn.dataset.active = String(Boolean(activeText) && item.text === activeText);
      btn.style.setProperty("--i", String(idx));

      const main = document.createElement("span");
      main.className = "chip-main";

      const tag = document.createElement("span");
      tag.className = "chip-tag";
      tag.dataset.cat = item.category || "mood";
      tag.textContent = item.tag || CATEGORY_TAGS[item.category] || "灵感";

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

      main.append(tag, text);
      btn.append(main, fill);
      btn.onclick = ev => {
        if (ev.shiftKey) {
          inputEl.value = item.text;
          inputEl.focus();
          return;
        }
        onPick(item);
      };
      return btn;
    }),
  );
}

function commitCreateBubbles(items, source = "curated") {
  state.activeCreateBubble = "";
  syncSuggestSource("create-suggest-source", source);
  renderBubbles(
    $("create-bubbles"),
    items,
    item => {
      state.activeCreateBubble = item.text;
      syncActiveCreateBubble();
      applyDesignText(item.text);
    },
    $("create-input"),
    { activeText: state.activeCreateBubble },
  );
}

function commitEditBubbles(items, source = "curated") {
  syncSuggestSource("edit-suggest-source", source);
  renderBubbles(
    $("edit-bubbles"),
    items,
    item => runEditAction(item.text, { commandHint: item.command || item.text }),
    $("edit-input"),
  );
}

async function refreshCreateSuggestions({ useLlm = false, manual = false } = {}) {
  const btn = $("btn-refresh-create");
  const cloud = $("create-bubbles");
  btn.classList.add("spinning");
  if (manual && useLlm) cloud.dataset.loading = "true";
  try {
    const res = await request("/suggestions", {
      mode: "create",
      design_id: state.designId,
      history: state.createHistory,
      adviser: state.adviser,
      turn: state.createTurn++,
      use_llm: useLlm,
    }, { priority: manual });
    if (res?.items) {
      const payload = { items: res.items, source: res.source || "curated" };
      if (!manual && state.hoveringCreateBubbles) {
        state.deferredCreateItems = payload;
      } else {
        state.deferredCreateItems = null;
        commitCreateBubbles(payload.items, payload.source);
      }
    }
  } catch {
    // 后台灵感刷新失败不打断用户当前取景
  } finally {
    cloud.dataset.loading = "false";
    btn.classList.remove("spinning");
  }
}

async function refreshEditSuggestions({ useLlm = false, manual = false } = {}) {
  if (!state.currentWorkId) return;
  const workId = state.currentWorkId;
  const btn = $("btn-refresh-edit");
  const cloud = $("edit-bubbles");
  btn.classList.add("spinning");
  if (manual && useLlm) cloud.dataset.loading = "true";
  try {
    const res = await request("/suggestions", {
      mode: "edit",
      artwork: workId,
      history: state.editHistory,
      adviser: state.adviser,
      turn: state.editTurn++,
      use_llm: useLlm,
    }, { priority: manual });
    if (res?.items && state.currentWorkId === workId) {
      const payload = { items: res.items, source: res.source || "curated" };
      if (!manual && state.hoveringEditBubbles) {
        state.deferredEditItems = payload;
      } else {
        state.deferredEditItems = null;
        commitEditBubbles(payload.items, payload.source);
      }
    }
  } catch {
    // 静默容错
  } finally {
    cloud.dataset.loading = "false";
    btn.classList.remove("spinning");
  }
}

async function applyDesignText(text, { fromPreset = null } = {}) {
  const clean = text.trim();
  if (!clean || state.designing) return false;
  const card = $("design-card");
  const form = $("create-form");
  const srcEl = $("design-source");

  if (!fromPreset) {
    state.designing = true;
    card.dataset.loading = "true";
    form.dataset.loading = "true";
    $("btn-send-create").disabled = true;
    $("btn-paint").disabled = true;
    srcEl.textContent = `${PROVIDER_LABELS[state.adviser] || "模型"} 构思画风…`;
    srcEl.hidden = false;
  }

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
    updateDesignCard(res, { animate: true });
    if (fromPreset) {
      state.createHistory = [];
    } else {
      state.createHistory.push(clean);
      // 保持当前灵感气泡原位不自动跳变；仅在用户主动点右上角 ↻ 时才换新一组
    }
    return true;
  } catch (err) {
    if (state.designMeta) updateDesignCard(state.designMeta, { animate: false });
    showToast(err.message);
    return false;
  } finally {
    state.designing = false;
    card.dataset.loading = "false";
    form.dataset.loading = "false";
    $("btn-send-create").disabled = false;
    $("btn-paint").disabled = state.busy || !camera.canPaint();
  }
}

async function freezeAndPaint() {
  if (state.busy || state.designing) return;
  const wasLive = camera.isLive();
  let blob;
  try {
    blob = await camera.captureRawBlob();
  } catch (err) {
    showToast(err.message);
    return;
  }

  setBusy(true, "端详神态与配准…", { veil: "create" });
  const overlay = $("draft-overlay");
  try {
    if (!state.designId) {
      const initPlan = await request("/atelier/design", {
        text: !state.activePresetId || state.activePresetId === "original" ? "sketch_artist" : state.activePresetId,
        adviser: "rules",
      });
      updateDesignCard(initPlan, { animate: false });
    }
    let frameToken = !wasLive ? state.preparedFrameToken : null;
    if (!frameToken) {
      const frozen = await request("/frames", blob);
      frameToken = frozen.frame;
      state.preparedFrameToken = frameToken;
    }

    setBusy(true, "勾勒结构起稿…", { veil: "create" });
    let draftRes;
    try {
      draftRes = await request("/atelier/draft", {
        frame: frameToken,
        design_id: state.designId,
      });
    } catch (err) {
      if (err.reason === "stale_frame") {
        const refrozen = await request("/frames", blob);
        frameToken = refrozen.frame;
        state.preparedFrameToken = frameToken;
        draftRes = await request("/atelier/draft", {
          frame: frameToken,
          design_id: state.designId,
        });
      } else {
        throw err;
      }
    }

    let draftShownAt = 0;
    if (draftRes?.draft) {
      await preloadImage(draftRes.draft);
      overlay.src = draftRes.draft;
      overlay.hidden = false;
      draftShownAt = performance.now();
    }
    setBusy(true, "落笔晕染成画…", { veil: "create", transparentVeil: Boolean(draftRes?.draft) });
    const created = await request("/atelier/create", {
      frame: frameToken,
      design_id: state.designId,
    });
    if (created.filtered || !created.artwork) {
      showToast("本次生成触发了安全过滤，可微调光线或换一种画风再试");
      return;
    }
    if (draftShownAt > 0) {
      const elapsed = performance.now() - draftShownAt;
      if (elapsed < 220) await new Promise(r => setTimeout(r, 220 - elapsed));
    }
    await loadWorksIndex();
    $("edit-feed").replaceChildren();
    state.editHistory = [];
    await openArtwork(created.artwork, {
      transitionLabel: "装裱入室…",
      refreshSuggestions: true,
      useLlmSuggestions: state.adviser !== "rules",
    });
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

function syncCompareStage({ animateReveal = false } = {}) {
  const ws = state.workState;
  if (!ws) return;
  const hasCandidate = Boolean(ws.pending_id && state.candidateUrl);
  $("compare-viewport").dataset.comparing = String(hasCandidate && !state.holdingOriginal);

  if (state.holdingOriginal && state.alignedUrl) {
    $("art-after").src = state.alignedUrl;
    $("art-before").hidden = true;
    $("split-line").hidden = true;
    $("split-range").hidden = true;
    $("compare-labels").hidden = true;
    $("edit-version-pill").textContent = "原照对照";
    return;
  }
  $("edit-version-pill").textContent = `V${ws.current}`;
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
  if (animateReveal) triggerReveal($("art-after"), "revealing");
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
        if (item.id !== state.currentWorkId && !state.busy) {
          openArtwork(item.id, { transitionLabel: `展开「${item.title}」…` });
        }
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

async function openArtwork(workId, {
  transitionLabel = "展开画卷…",
  refreshSuggestions = true,
  useLlmSuggestions = false,
} = {}) {
  const seq = ++state.viewSeq;
  state.currentWorkId = workId;
  switchView("edit");
  setBusy(true, transitionLabel, { veil: "edit" });
  try {
    const ws = await request(`/atelier/works/${workId}`);
    if (seq !== state.viewSeq) return;
    state.workState = ws;

    const curBlob = await request(`/atelier/works/${workId}/layer?kind=current`);
    if (seq !== state.viewSeq) return;
    const nextCurUrl = setBlobSlot("art:current", curBlob);
    await preloadImage(nextCurUrl);
    state.currentUrl = nextCurUrl;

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
      const nextCandUrl = setBlobSlot("art:candidate", candBlob);
      await preloadImage(nextCandUrl);
      state.candidateUrl = nextCandUrl;
      setSplitPercent(50);
    } else {
      state.candidateUrl = setBlobSlot("art:candidate", null);
    }

    if (refreshSuggestions && !ws.pending_id) {
      await refreshEditSuggestions({ useLlm: useLlmSuggestions, manual: false });
      if (seq !== state.viewSeq) return;
    }
    renderWorkHeader(ws);
    syncCompareStage({ animateReveal: true });
  } catch (err) {
    showToast(err.message);
  } finally {
    if (seq === state.viewSeq) setBusy(false);
  }
}

function inferEditTransitionLabel(text) {
  if (/局部重绘|重绘.*?(头发|发束|发丝|发型|发区)|(头发|发束|发型).*?(重画|重绘|蓬松|飘逸)/.test(text)) {
    return "锁住五官，局部晕染重绘发束…";
  }
  if (/两侧|耳下|齐唇|留到下巴|留长|波浪|微卷|直发/.test(text)) {
    return "勾勒侧发轮廓与波浪笔迹…";
  }
  if (/(换成|改成|重画|画成|演绎).*?(素描|铅笔|炭笔|速写|水彩|漫画|彩漫)/.test(text)) {
    return "研墨换风，演绎同源新作…";
  }
  if (/暖米|旧书页|冷灰|白纸|背景|薄荷绿|浅蓝|底纹/.test(text)) {
    return "调和画纸与背景呼吸感…";
  }
  return "落笔试画局部细节…";
}

async function runEditAction(text, { commandHint = null } = {}) {
  const clean = text.trim();
  const execText = (commandHint || clean).trim();
  if (!clean || !state.currentWorkId || state.busy) return false;
  if (state.workState?.pending_id) {
    showToast("请先决定「留下这一笔」或「放弃」当前试画");
    return false;
  }
  const workId = state.currentWorkId;
  const form = $("edit-form");
  appendFeedBubble(clean, "user");
  form.dataset.loading = "true";
  $("btn-send-edit").disabled = true;
  setBusy(true, inferEditTransitionLabel(execText), { veil: "edit" });
  try {
    const res = await request(`/atelier/works/${workId}/act`, {
      base: state.workState.current,
      text: execText,
      adviser: state.adviser,
    });
    if (res.status === "restyle" && res.artwork) {
      state.editHistory.push(clean);
      appendFeedBubble(res.message, "studio");
      await loadWorksIndex();
      await openArtwork(res.artwork, {
        transitionLabel: `展开「${res.title || "新风格"}」…`,
        refreshSuggestions: true,
        useLlmSuggestions: state.adviser !== "rules",
      });
      return true;
    }
    if (res.status === "preview" && res.candidate) {
      state.editHistory.push(clean);
      appendFeedBubble(res.summary || res.message, "studio");
      await openArtwork(workId, { transitionLabel: "呈递试画对比…", refreshSuggestions: false });
      if (res.summary) $("decision-text").textContent = res.summary;
      return true;
    }
    appendFeedBubble(res.message || "未能直接执行，可换一种更具体的说法试试", "studio");
    return false;
  } catch (err) {
    appendFeedBubble(err.message, "studio");
    return false;
  } finally {
    form.dataset.loading = "false";
    $("btn-send-edit").disabled = false;
    setBusy(false);
  }
}

async function confirmCandidate() {
  const ws = state.workState;
  if (!ws?.pending_id || !state.currentWorkId || state.busy) return;
  setBusy(true, "落版定稿…", { veil: "edit" });
  try {
    await request(`/works/${state.currentWorkId}/confirm`, { candidate: ws.pending_id });
    await loadWorksIndex();
    // 落版后仅用毫秒级本地状态感知池同步更新一次推荐句，绝不后台异步延迟顶替
    await openArtwork(state.currentWorkId, { transitionLabel: "落版定稿…", refreshSuggestions: true });
  } catch (err) {
    showToast(err.message);
  } finally {
    setBusy(false);
  }
}

async function cancelCandidate() {
  const ws = state.workState;
  if (!ws?.pending_id || !state.currentWorkId || state.busy) return;
  setBusy(true, "收起试画…", { veil: "edit" });
  try {
    await request(`/works/${state.currentWorkId}/cancel`, { candidate: ws.pending_id });
    await openArtwork(state.currentWorkId, { transitionLabel: "收起试画…", refreshSuggestions: false });
  } catch (err) {
    showToast(err.message);
  } finally {
    setBusy(false);
  }
}

async function undoVersion() {
  const ws = state.workState;
  if (!ws || !ws.can_undo || ws.pending_id || !state.currentWorkId || state.busy) return;
  setBusy(true, "退回上一笔…", { veil: "edit" });
  try {
    await request(`/works/${state.currentWorkId}/undo`, { base: ws.current });
    appendFeedBubble("已退回上一版画稿", "studio");
    await loadWorksIndex();
    await openArtwork(state.currentWorkId, { transitionLabel: "退回上一笔…", refreshSuggestions: true });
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

    const wrap = document.createElement("div");
    wrap.className = "work-thumb-wrap";
    const img = document.createElement("img");
    img.alt = item.title;
    wrap.append(img);

    const title = document.createElement("div");
    title.className = "work-card-title";
    title.textContent = item.title;
    const sub = document.createElement("div");
    sub.className = "work-card-sub";
    sub.textContent = `版本 V${item.current}`;
    card.append(wrap, title, sub);
    card.onclick = () => {
      closeDrawer();
      $("edit-feed").replaceChildren();
      openArtwork(item.id, { transitionLabel: `展开「${item.title}」…` });
    };
    grid.append(card);
    request(`/atelier/works/${item.id}/layer?kind=current`, undefined, { priority: false })
      .then(async blob => {
        if (blob && !$("works-drawer").hidden) {
          const url = setBlobSlot(`thumb:${item.id}`, blob);
          await preloadImage(url);
          img.src = url;
          wrap.dataset.ready = "true";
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

  $("btn-theme").onclick = () => applyTheme(state.themeIndex + 1, { notify: true });

  const pop = $("model-popover");
  $("btn-models").onclick = ev => {
    ev.stopPropagation();
    const nextHidden = !pop.hidden;
    pop.hidden = nextHidden;
    $("btn-models").setAttribute("aria-expanded", String(!nextHidden));
  };
  document.addEventListener("click", ev => {
    if (!pop.hidden && !pop.contains(ev.target) && !ev.target.closest("#btn-models")) {
      pop.hidden = true;
      $("btn-models").setAttribute("aria-expanded", "false");
    }
  });

  $("select-adviser").onchange = ev => {
    state.adviser = ev.target.value;
    syncModelStatusHint();
    showToast(`设计模型已切换为「${PROVIDER_LABELS[state.adviser] || state.adviser}」`, 1600);
    // 切换模型不自动顶掉当前屏幕上的推荐气泡，待用户主动点 ↻ 时按新模型换新
  };
  $("select-decision").onchange = ev => {
    state.decision = ev.target.value;
    syncModelStatusHint();
    const label = state.decision === "off" ? "已关闭独立意图核对" : `已启用「${PROVIDER_LABELS[state.decision] || state.decision}」独立盲审`;
    showToast(label, 1600);
  };

  // 画框顶角「原画面」双向切换 + 点击配方卡切回风格预览
  $("btn-orig-toggle").onclick = () => {
    if (state.previewOriginal && state.designMeta) {
      state.previewOriginal = false;
      camera.setPreviewParams(state.designMeta.preview_params);
    } else {
      state.previewOriginal = true;
      camera.setPreviewParams({ medium: "original" });
    }
    syncStyleSelection();
  };
  $("design-card").onclick = () => {
    if (state.previewOriginal && state.designMeta) {
      state.previewOriginal = false;
      camera.setPreviewParams(state.designMeta.preview_params);
      syncStyleSelection();
    }
  };

  // 气泡区指针悬停锁定保护
  const cBubbles = $("create-bubbles");
  cBubbles.addEventListener("pointerenter", () => { state.hoveringCreateBubbles = true; });
  cBubbles.addEventListener("pointerleave", () => {
    state.hoveringCreateBubbles = false;
    if (state.deferredCreateItems) {
      const pending = state.deferredCreateItems;
      state.deferredCreateItems = null;
      commitCreateBubbles(pending.items, pending.source);
    }
  });

  const eBubbles = $("edit-bubbles");
  eBubbles.addEventListener("pointerenter", () => { state.hoveringEditBubbles = true; });
  eBubbles.addEventListener("pointerleave", () => {
    state.hoveringEditBubbles = false;
    if (state.deferredEditItems) {
      const pending = state.deferredEditItems;
      state.deferredEditItems = null;
      commitEditBubbles(pending.items, pending.source);
    }
  });

  $("btn-camera").onclick = () => camera.toggleCamera();
  $("btn-upload").onclick = () => $("file-input").click();
  $("file-input").onchange = async ev => {
    const file = ev.target.files?.[0];
    ev.target.value = "";
    if (file) await loadAndAlignUserPhoto(file);
  };

  $("btn-sample").onclick = async () => {
    if (state.samples.length > 1) {
      state.sampleIndex = (state.sampleIndex + 1) % state.samples.length;
    }
    state.preparedFrameToken = null;
    const meta = state.samples[state.sampleIndex];
    setStageVeil("create", true, "载入示例人像…");
    try {
      const sampleBlob = await request(`/sample?index=${state.sampleIndex}`);
      await camera.loadBlob(sampleBlob, "sample");
      if (meta?.label) showToast(`已载入：${meta.label}`, 1700);
    } catch (err) {
      showToast(err.message);
    } finally {
      setStageVeil("create", false);
    }
  };

  // 拖拽与剪贴板 Ctrl+V 粘贴人像照片（自动对齐到成画一致构图）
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
    if (file) await loadAndAlignUserPhoto(file);
  });
  window.addEventListener("paste", async ev => {
    if (state.view !== "create") return;
    const items = ev.clipboardData?.items || [];
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const blob = item.getAsFile();
        if (blob) {
          ev.preventDefault();
          await loadAndAlignUserPhoto(blob);
          showToast("已从剪贴板载入并配准人像", 1600);
          break;
        }
      }
    }
  });

  $("btn-paint").onclick = handlePaintClick;
  $("btn-delay").onclick = () => {
    state.shutterDelay = !state.shutterDelay;
    $("btn-delay").setAttribute("aria-pressed", String(state.shutterDelay));
    if (!state.shutterDelay && state.countdownTimer) {
      cancelShutterCountdown();
    }
    showToast(state.shutterDelay ? "已开启相机 3 秒延时定格" : "已切换为即时定格", 1500);
  };

  $("create-form").onsubmit = async ev => {
    ev.preventDefault();
    const input = $("create-input");
    const text = input.value.trim();
    if (!text) return;
    if (state.designing || state.busy) {
      showToast("正在构思或落笔中，请稍候");
      return;
    }
    state.activeCreateBubble = "";
    syncActiveCreateBubble();
    input.value = "";
    const ok = await applyDesignText(text);
    if (!ok && !input.value) input.value = text;
  };
  $("btn-refresh-create").onclick = () =>
    refreshCreateSuggestions({ useLlm: state.adviser !== "rules", manual: true });

  $("edit-form").onsubmit = async ev => {
    ev.preventDefault();
    const input = $("edit-input");
    const text = input.value.trim();
    if (!text) return;
    if (state.busy) {
      showToast("画室正在处理上一笔，请稍候");
      return;
    }
    if (state.workState?.pending_id) {
      showToast("请先决定「留下这一笔」或「放弃」当前试画");
      return;
    }
    input.value = "";
    await runEditAction(text);
  };
  $("btn-refresh-edit").onclick = () =>
    refreshEditSuggestions({ useLlm: state.adviser !== "rules", manual: true });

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
      if (state.countdownTimer) {
        cancelShutterCountdown({ notify: true });
        return;
      }
      if (!$("works-drawer").hidden) closeDrawer();
      if (!pop.hidden) {
        pop.hidden = true;
        $("btn-models").setAttribute("aria-expanded", "false");
      }
    }
  });
}

async function bootstrap() {
  const urlTheme = new URLSearchParams(location.search).get("theme");
  const initThemeIdx = THEMES.indexOf(urlTheme);
  applyTheme(initThemeIdx >= 0 ? initThemeIdx : 0);

  bindEvents();
  camera.drawPlaceholder();
  setStageVeil("create", true, "铺展画纸…");

  try {
    const opts = await request("/options");
    state.presets = opts.atelier?.presets || [];
    state.samples = opts.atelier?.samples || [];
    state.adviserMap = opts.advisers || {};
    state.decisionMap = opts.decisions || {};
    renderStyleGrid();

    const advSelect = $("select-adviser");
    advSelect.replaceChildren();
    for (const [key, info] of Object.entries(state.adviserMap)) {
      const prefix = ["openai", "gemini", "deepseek"].includes(key) ? `${PROVIDER_LABELS[key]} · ` : "";
      const label = `${prefix}${info.model}`;
      const opt = new Option(info.available ? label : `${label} (未配置)`, key);
      opt.disabled = !info.available;
      advSelect.add(opt);
    }
    const urlAdviser = new URLSearchParams(location.search).get("adviser");
    const priorityOrder = ["openai", "gemini", "deepseek", "qwen", "rules"];
    const preferredAdviser = (urlAdviser && state.adviserMap[urlAdviser]?.available)
      ? urlAdviser
      : (priorityOrder.find(k => state.adviserMap[k]?.available) || "rules");
    state.adviser = preferredAdviser;
    advSelect.value = preferredAdviser;

    const decSelect = $("select-decision");
    decSelect.replaceChildren();
    for (const [key, info] of Object.entries(state.decisionMap)) {
      const prefix = ["openai", "gemini", "jev"].includes(key) ? `${PROVIDER_LABELS[key]} · ` : "";
      const label = `${prefix}${info.model}`;
      const opt = new Option(info.available ? label : `${label} (未配置)`, key);
      opt.disabled = !info.available;
      decSelect.add(opt);
    }
    decSelect.value = "off";
    syncModelStatusHint();

    const initProposal = await request("/atelier/design", {
      text: "sketch_artist",
      adviser: "rules",
    });
    updateDesignCard(initProposal, { animate: false });

    if (opts.atelier?.has_sample) {
      $("btn-sample").hidden = false;
      const sampleBlob = await request("/sample?index=0");
      await camera.loadBlob(sampleBlob, "sample");
    }

    await loadWorksIndex();
    await refreshCreateSuggestions({ useLlm: state.adviser !== "rules", manual: false });

    if (location.hash === "#edit" && state.works.length > 0) {
      await openArtwork(state.works[0].id, { useLlmSuggestions: state.adviser !== "rules" });
    }
  } catch (err) {
    showToast(err.message || "无法连接本机画室服务");
  } finally {
    setStageVeil("create", false);
  }
}

bootstrap();
