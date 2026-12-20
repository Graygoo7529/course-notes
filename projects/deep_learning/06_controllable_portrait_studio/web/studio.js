// No network or persistent storage: raw pixels live only in this tab.
const $ = id => document.getElementById(id);
const screenCanvas = $("screen"), ctx = screenCanvas.getContext("2d");
const W = screenCanvas.width, H = screenCanvas.height;
const canvas = (width, height) => Object.assign(document.createElement("canvas"), {width, height});
const source = canvas(W, H).getContext("2d", {willReadFrequently: true});
const thumb = canvas(96, 76).getContext("2d", {willReadFrequently: true});
const render = makeRenderer(W,H), thumbnail = makeRenderer(96,76);
const video = $("video");
let recipe = {style: "pencil", power: styles.pencil.power, dense: false};
let raw, sample, lastStill, comparing = false;
let stream = null, epoch = 0, requesting = false, frameCallback, animation;
let sequence = 0, selected = null;
const undoStack = [], prints = [];

function notify(text = "") {
  $("notice").textContent = text;
  $("notice").hidden = !text;
}

function message(text, user = false) {
  const el = document.createElement("div");
  el.className = user ? "bubble user" : "bubble";
  el.textContent = text;
  const log = $("messages");
  log.append(el);
  while (log.children.length > 18) log.firstElementChild.remove();
  log.scrollTop = log.scrollHeight;
}

function readFrame(input, width, height, mirror) {
  const k = Math.max(W / width, H / height);
  source.setTransform(mirror ? -1 : 1, 0, 0, 1, mirror ? W : 0, 0);
  source.fillStyle = "#fff";
  source.fillRect(0, 0, W, H);
  source.drawImage(input, (W-width*k)/2, (H-height*k)/2, width*k, height*k);
  return source.getImageData(0,0,W,H);
}

// Each render reads the original, never the output of the previous effect.
function draw() {
  if (raw) ctx.putImageData(comparing ? raw : render(raw, recipe), 0, 0);
}

function drawThumbnails() {
  if (!raw) return;
  source.putImageData(raw,0,0);
  thumb.drawImage(source.canvas, 0,82,W,304,0,0,96,76);
  const pixels = thumb.getImageData(0,0,96,76);
  for (const button of $("styles").children) {
    const style = button.dataset.style;
    const rendered = thumbnail(pixels, {style, power: styles[style].power, dense: false});
    button.querySelector("canvas").getContext("2d").putImageData(rendered,0,0);
  }
}

function refresh() {
  $("camera").querySelector("span").textContent = requesting ? "取消开启" : stream ? "关闭相机" : "打开相机";
  $("capture").textContent = stream ? "定格" : "留一版";
  for (const id of ["capture", "download", "compare"]) $(id).disabled = !raw || requesting;
  $("compare").textContent = comparing ? "看画稿" : "对比原图";
  $("compare").setAttribute("aria-pressed", String(comparing));
  $("state").classList.toggle("live", !!stream);
  $("handoff").hidden = !!stream || requesting || !lastStill?.label.startsWith("定格");
  $("state").textContent = requesting ? "等待授权" : stream ? "实时取景" : lastStill?.label || "准备中";
  $("look").textContent = comparing ? "原图" :
    `${styles[recipe.style].name}${recipe.dense ? " · 密排" : ""} · ${recipe.power}%`;
  $("power").value = recipe.power;
  $("amount").textContent = `${recipe.power}%`;
  $("undo").disabled = !undoStack.length;
  for (const b of $("styles").children) b.setAttribute("aria-pressed", String(b.dataset.style === recipe.style));
  for (const b of $("strip").children) b.setAttribute("aria-pressed", String(Number(b.dataset.id) === selected));
  draw();
}

function remember() {
  undoStack.push(recipe);
  if (undoStack.length > 30) undoStack.shift();
}

function change(next, save = true) {
  if (save && (recipe.style !== next.style || recipe.power !== next.power || recipe.dense !== next.dense)) remember();
  recipe = next;
  comparing = false;
  selected = null;
  refresh();
  suggestions();
}

function pickStyle(style) {
  change({style, power: styles[style].power, dense: false});
  message(`已切换到${styles[style].name}，可继续调整强度。`);
}

function undo() {
  if (!undoStack.length) return "已经是这张画的第一种设置。";
  change(undoStack.pop(), false);
  return `已恢复${styles[recipe.style].name}，强度 ${recipe.power}%。`;
}

// Small, explicit command vocabulary. Unknown or partial requests never
// silently turn a regional constraint into a whole-frame operation.
const commands = {
  pencil: ["素描","铅笔","铅笔排线","铅笔素描"],
  ink: ["木刻","黑白木刻","黑白版画"],
  comic: ["彩漫","漫画","彩色漫画","撞色漫画"],
  wash: ["水彩","淡彩","透明水彩"],
};
function interpret(text) {
  const chunks = text.replace(/\s/g,"").split(/[，,、。！!；;]/).filter(Boolean);
  if (!chunks.length) return "试试下方的画法。";
  if (chunks.length === 1 && ["撤销","撤销调节","上一步"].includes(chunks[0])) return undo();
  const next = {...recipe};
  for (const chunk of chunks) {
    const word = chunk.replace(/^(请|帮我)?(换成|改成|画成|切换到|来一张)?/,"");
    const style = Object.keys(commands).find(key => commands[key].includes(word));
    const percent = word.match(/^(?:画风)?强度(?:调到|设为)?(\d{1,3})%?$/);
    if (style) {
      Object.assign(next, {style, power: styles[style].power, dense: false});
    } else if (percent && Number(percent[1]) <= 100) {
      next.power = Number(percent[1]);
    } else if (["更浓","颜色更浓","下笔重一点","浓一点","更鲜明"].includes(word)) {
      next.power = Math.min(100,next.power+30);
    } else if (["淡一点","下笔轻一点","轻一点","颜色淡一点"].includes(word)) {
      next.power = Math.max(0,next.power-35);
    } else if (["排线更密","排线再密些","排线更疏","排线稀一点"].includes(word)) {
      if (!["pencil","ink"].includes(next.style)) return "排线只适用于铅笔和木刻。可以说「换成素描，排线更密」。";
      next.dense = !["排线更疏","排线稀一点"].includes(word);
    } else {
      return "这次没改画面。现在只支持整幅短指令，例如「换成素描，排线更密」「强度 60%」或「撤销」。";
    }
  }
  change(next);
  return `已调成${styles[recipe.style].name}，强度 ${recipe.power}%${next.dense ? "，密排线" : ""}。`;
}

function send(text) {
  if (!text.trim()) return;
  message(text,true);
  message(interpret(text));
}

function suggestions() {
  const names = {pencil:"换成素描",ink:"黑白木刻",comic:"换成彩漫",wash:"透明水彩"};
  const choices = Object.keys(names).filter(key => key !== recipe.style).map(key => names[key]);
  if (["pencil","ink"].includes(recipe.style)) choices.unshift(recipe.dense ? "排线更疏" : "排线更密");
  choices.push(recipe.power > 65 ? "淡一点" : "更鲜明");
  $("chips").replaceChildren(...choices.map(text => {
    const b = document.createElement("button");
    b.textContent = text;
    b.onclick = () => send(text);
    return b;
  }));
}

for (const [key,style] of Object.entries(styles)) {
  const b = document.createElement("button");
  b.dataset.style = key;
  b.append(canvas(96,76), style.name);
  b.onclick = () => pickStyle(key);
  $("styles").append(b);
}
$("chat").onsubmit = event => {
  event.preventDefault();
  send($("prompt").value);
  $("prompt").value = "";
};
$("undo").onclick = () => message(undo());
let sliding = false;
$("power").oninput = event => {
  change({...recipe, power: Number(event.target.value)}, !sliding);
  sliding = true;
};
$("power").onchange = () => { sliding = false; };
$("compare").onclick = () => { comparing = !comparing; refresh(); };

function release() {
  ++epoch; // invalidates late permission grants, file reads and queued frames
  requesting = false;
  if (frameCallback != null) video.cancelVideoFrameCallback(frameCallback);
  if (animation != null) cancelAnimationFrame(animation);
  frameCallback = animation = null;
  const old = stream;
  stream = null;
  video.srcObject = null;
  old?.getTracks().forEach(t => t.stop());
  $("fps").textContent = "";
}

function still(pixels, label) {
  release();
  raw = pixels;
  lastStill = {pixels, label};
  selected = null;
  comparing = false;
  undoStack.length = 0;
  drawThumbnails();
  refresh();
}

function stop() {
  release();
  raw = lastStill?.pixels || sample;
  if (raw) drawThumbnails();
  else {
    ctx.clearRect(0,0,W,H);
    source.clearRect(0,0,W,H);
  }
  refresh();
}

async function openCamera() {
  if (stream || requesting) { stop(); return; }
  if (!navigator.mediaDevices?.getUserMedia) {
    notify("当前页面无法访问相机。请在本机浏览器用 localhost 打开，或选择一张照片。");
    return;
  }
  const ticket = ++epoch;
  notify();
  requesting = true;
  refresh();
  try {
    const feed = await navigator.mediaDevices.getUserMedia({
      audio: false, video: {facingMode: "user", width: {ideal: 640}, height: {ideal: 480}},
    });
    if (ticket !== epoch || document.hidden) {
      feed.getTracks().forEach(t => t.stop());
      if (ticket === epoch) stop();
      return;
    }
    stream = feed;
    feed.getVideoTracks()[0].onended = () => {
      if (ticket !== epoch) return;
      stop();
      notify("摄像头已断开，可重新开启。");
    };
    video.srcObject = feed;
    await video.play();
    if (ticket !== epoch) return;
    comparing = false;
    selected = null;
    let frames = 0, since = performance.now(), lastTime = -1;
    const tick = () => {
      if (ticket !== epoch) return;
      // Synchronous, one frame at a time. Never enqueue frames behind a slow draw.
      if (video.readyState >= 2 && video.videoWidth && video.currentTime !== lastTime) {
        const first = lastTime < 0;
        lastTime = video.currentTime;
        raw = readFrame(video, video.videoWidth, video.videoHeight, true);
        if (first) {
          requesting = false;
          since = performance.now();
          undoStack.length = 0;
          drawThumbnails();
          refresh();
        }
        else draw();
        if (!first) frames++;
        const now = performance.now();
        if (now-since >= 1000) {
          $("fps").textContent = `${(frames*1000/(now-since)).toFixed(1)} fps`;
          frames = 0;
          since = now;
          drawThumbnails();
        }
      }
      if (video.requestVideoFrameCallback) frameCallback = video.requestVideoFrameCallback(tick);
      else animation = requestAnimationFrame(tick);
    };
    tick();
  } catch (error) {
    if (ticket !== epoch) return;
    stop();
    notify(error.name === "NotAllowedError"
      ? "未获相机权限。可改用照片，或在本机 localhost 页面允许相机。"
      : "相机不可用或被占用，请检查设备，也可选择照片。");
  }
}
$("camera").onclick = openCamera;
document.addEventListener("visibilitychange", () => {
  if (document.hidden && (requesting || stream)) stop();
});
window.addEventListener("pagehide", stop);

function showPrints() {
  $("counter").textContent = `${prints.length} / 8`;
  $("clear").hidden = !prints.length;
  $("strip").replaceChildren(...prints.map(item => {
    const b = document.createElement("button");
    b.dataset.id = item.id;
    b.setAttribute("aria-label",`恢复第 ${item.id} 版 ${styles[item.recipe.style].name}`);
    b.append(item.thumb, `V${item.id} · ${item.recipe.power}%`);
    b.onclick = () => {
      notify();
      recipe = item.recipe;
      still(item.pixels,`定格 · V${item.id}`);
      selected = item.id;
      refresh();
      suggestions();
      message(`已取回 V${item.id} · ${styles[recipe.style].name}，强度 ${recipe.power}%。`);
    };
    return b;
  }));
}

$("capture").onclick = () => {
  if (!raw) return;
  notify();
  const id = ++sequence;
  still(raw,`定格 · V${id}`);
  const thumb = canvas(72,90);
  thumb.getContext("2d").drawImage(screenCanvas,0,0,72,90);
  prints.unshift({id, pixels: raw, recipe, thumb});
  prints.length = Math.min(8, prints.length);
  selected = id;
  showPrints();
  refresh();
};
$("clear").onclick = () => {
  prints.length = 0;
  selected = null;
  if (lastStill?.label.startsWith("定格")) {
    lastStill = sample ? {pixels: sample, label: "示例"} : null;
    if (!stream) {
      raw = sample;
      undoStack.length = 0;
      if (raw) drawThumbnails();
      else ctx.clearRect(0,0,W,H);
    }
  }
  showPrints();
  refresh();
};
function savePixels(pixels, name) {
  const link = document.createElement("a");
  link.download = name;
  const sheet = canvas(W,H);
  sheet.getContext("2d").putImageData(pixels,0,0);
  link.href = sheet.toDataURL("image/png");
  link.click();
}
$("download").onclick = () => savePixels(render(raw, recipe), `portrait-${recipe.style}-${Date.now()}.png`);
$("frame").onclick = () => {
  if (!$("handoff").hidden && lastStill && lastStill.pixels === raw) {
    savePixels(raw, `frame-${Date.now()}.png`);
  }
};
$("upload").onclick = () => $("file").click();
$("file").onchange = async event => {
  const file = event.target.files[0];
  if (!file) return;
  event.target.value = "";
  stop();
  const ticket = epoch;
  try {
    if (!["image/jpeg","image/png","image/webp"].includes(file.type)) throw new Error();
    const bitmap = await createImageBitmap(file);
    try {
      if (epoch !== ticket) return;
      still(readFrame(bitmap,bitmap.width,bitmap.height,false),"照片");
      notify();
    } finally { bitmap.close(); }
  } catch {
    if (epoch === ticket) notify("无法读取照片，请选择 JPG、PNG 或 WebP。");
  }
};

// A local illustration lets the controls work before granting camera access.
async function init() {
  const image = new Image();
  image.src = sampleURL;
  message("试试「黑白木刻」和「撞色漫画」。取景时也能改画法，喜欢哪一帧就定格。");
  suggestions();
  refresh();
  try {
    await image.decode();
    sample = readFrame(image,image.naturalWidth,image.naturalHeight,false);
    if (!lastStill) lastStill = {pixels: sample, label: "示例"};
    if (!stream && !raw) {
      raw = sample;
      drawThumbnails();
      refresh();
    }
    $("sample").onclick = () => { notify(); still(sample,"示例"); };
  } catch {
    $("sample").hidden = true;
    if (!raw) notify("示例图加载失败。可以选择照片或打开相机。");
  }
}
init();
