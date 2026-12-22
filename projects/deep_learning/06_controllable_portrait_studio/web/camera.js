// 取景输入管理：按需相机取流、自拍镜像显示与离屏无镜像定格、文件选择、拖拽、剪贴板粘贴与纸上水色渐变过渡

export function createCameraController({ videoEl, canvasEl, makeRenderer, onStatus, onFrameReady }) {
  const W = canvasEl.width;
  const H = canvasEl.height;
  const ctx = canvasEl.getContext("2d", { willReadFrequently: true });
  const workCanvas = Object.assign(document.createElement("canvas"), { width: W, height: H });
  const workCtx = workCanvas.getContext("2d", { willReadFrequently: true });
  const render = makeRenderer(W, H);
  const blendBuf = new ImageData(W, H);

  let stream = null;
  let requesting = false;
  let epoch = 0;
  let frameCallback = null;
  let animation = null;
  let fadeRaf = null;
  let rawPixels = null;
  let originalBlob = null;
  let sourceKind = "empty"; // "camera" | "photo" | "sample" | "placeholder"
  let previewParams = null;
  let hasPaintedOnce = false;

  const reducedMotion = () =>
    typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;

  function cancelFade() {
    if (fadeRaf !== null) {
      cancelAnimationFrame(fadeRaf);
      fadeRaf = null;
    }
  }

  function cropToPreview(imgSource, srcW, srcH, mirror) {
    const k = Math.max(W / srcW, H / srcH);
    workCtx.setTransform(mirror ? -1 : 1, 0, 0, 1, mirror ? W : 0, 0);
    workCtx.fillStyle = "#faf9f5";
    workCtx.fillRect(0, 0, W, H);
    workCtx.drawImage(imgSource, (W - srcW * k) / 2, (H - srcH * k) / 2, srcW * k, srcH * k);
    workCtx.setTransform(1, 0, 0, 1, 0, 0);
    return workCtx.getImageData(0, 0, W, H);
  }

  function paintBlended(fromData, toData, alpha) {
    const dst = blendBuf.data;
    const inv = 1 - alpha;
    for (let i = 0; i < dst.length; i += 4) {
      dst[i] = fromData[i] * inv + toData[i] * alpha;
      dst[i + 1] = fromData[i + 1] * inv + toData[i + 1] * alpha;
      dst[i + 2] = fromData[i + 2] * inv + toData[i + 2] * alpha;
      dst[i + 3] = 255;
    }
    ctx.putImageData(blendBuf, 0, 0);
  }

  function redraw({ transition = false } = {}) {
    if (!rawPixels) return;
    cancelFade();
    const styled = render(rawPixels, previewParams);
    if (!transition || !hasPaintedOnce || stream || reducedMotion()) {
      ctx.putImageData(styled, 0, 0);
      hasPaintedOnce = true;
      return;
    }
    // 拷贝旧帧与目标帧，首拍同步推进 24% 确保即时可见反馈，随后平滑水色过渡至 100%
    const fromCopy = new Uint8ClampedArray(ctx.getImageData(0, 0, W, H).data);
    const toCopy = new Uint8ClampedArray(styled.data);
    paintBlended(fromCopy, toCopy, 0.24);
    const start = performance.now();
    const duration = 210;
    const step = now => {
      const rawT = Math.min(1, (now - start) / duration);
      const eased = 0.24 + 0.76 * (1 - (1 - rawT) ** 3);
      if (rawT >= 1) {
        fadeRaf = null;
        ctx.putImageData(new ImageData(toCopy, W, H), 0, 0);
        return;
      }
      paintBlended(fromCopy, toCopy, eased);
      fadeRaf = requestAnimationFrame(step);
    };
    fadeRaf = requestAnimationFrame(step);
  }

  function setPreviewParams(params, { transition = true } = {}) {
    previewParams = params;
    redraw({ transition });
  }

  function stopStream() {
    ++epoch;
    requesting = false;
    cancelFade();
    if (frameCallback !== null && videoEl.cancelVideoFrameCallback) {
      videoEl.cancelVideoFrameCallback(frameCallback);
    }
    if (animation !== null) {
      cancelAnimationFrame(animation);
    }
    frameCallback = animation = null;
    const prev = stream;
    stream = null;
    videoEl.srcObject = null;
    if (prev) prev.getTracks().forEach(t => t.stop());
  }

  async function loadBlob(blob, kind = "photo") {
    if (!blob || !["image/jpeg", "image/png", "image/webp"].includes(blob.type)) {
      onStatus?.({ error: "请选择 JPG、PNG 或 WebP 格式的人像照片" });
      return false;
    }
    stopStream();
    const ticket = epoch;
    try {
      const bitmap = await createImageBitmap(blob);
      try {
        if (ticket !== epoch) return false;
        rawPixels = cropToPreview(bitmap, bitmap.width, bitmap.height, false);
        originalBlob = blob;
        sourceKind = kind;
        redraw({ transition: true });
        onFrameReady?.({ kind, live: false, canPaint: true });
        return true;
      } finally {
        bitmap.close();
      }
    } catch {
      if (ticket === epoch) {
        onStatus?.({ error: "未能读取这张图片，请换一张清晰正脸照片" });
      }
      return false;
    }
  }

  function drawPlaceholder() {
    stopStream();
    workCtx.setTransform(1, 0, 0, 1, 0, 0);
    const grad = workCtx.createLinearGradient(0, 0, 0, H);
    grad.addColorStop(0, "#f5f3ec");
    grad.addColorStop(1, "#ebe7dc");
    workCtx.fillStyle = grad;
    workCtx.fillRect(0, 0, W, H);
    workCtx.fillStyle = "#d9d4c7";
    workCtx.beginPath();
    workCtx.arc(W / 2, H * 0.39, 54, 0, Math.PI * 2);
    workCtx.fill();
    workCtx.beginPath();
    workCtx.ellipse(W / 2, H * 0.78, 108, 92, 0, Math.PI, 0, false);
    workCtx.fill();
    rawPixels = workCtx.getImageData(0, 0, W, H);
    originalBlob = null;
    sourceKind = "placeholder";
    redraw({ transition: false });
    onFrameReady?.({ kind: "placeholder", live: false, canPaint: false });
  }

  async function toggleCamera() {
    if (stream || requesting) {
      stopStream();
      onFrameReady?.({ kind: sourceKind, live: false, canPaint: !!originalBlob });
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      onStatus?.({ error: "当前浏览器环境未开放相机接口，请选择或拖入本地照片" });
      return;
    }
    const ticket = ++epoch;
    requesting = true;
    onStatus?.({ busy: "等待相机授权…" });
    try {
      const feed = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: "user", width: { ideal: 768 }, height: { ideal: 960 } },
      });
      if (ticket !== epoch || document.hidden) {
        feed.getTracks().forEach(t => t.stop());
        requesting = false;
        return;
      }
      stream = feed;
      sourceKind = "camera";
      feed.getVideoTracks()[0].onended = () => {
        if (ticket !== epoch) return;
        stopStream();
        onStatus?.({ info: "摄像头已断开，可重新开启或选入照片" });
        onFrameReady?.({ kind: sourceKind, live: false, canPaint: !!originalBlob });
      };
      videoEl.srcObject = feed;
      await videoEl.play();
      if (ticket !== epoch) return;

      let lastTime = -1;
      const tick = () => {
        if (ticket !== epoch) return;
        if (videoEl.readyState >= 2 && videoEl.videoWidth && videoEl.currentTime !== lastTime) {
          const first = lastTime < 0;
          lastTime = videoEl.currentTime;
          rawPixels = cropToPreview(videoEl, videoEl.videoWidth, videoEl.videoHeight, true);
          redraw({ transition: false });
          if (first) {
            requesting = false;
            onStatus?.({ clear: true });
            onFrameReady?.({ kind: "camera", live: true, canPaint: true });
          }
        }
        if (videoEl.requestVideoFrameCallback) {
          frameCallback = videoEl.requestVideoFrameCallback(tick);
        } else {
          animation = requestAnimationFrame(tick);
        }
      };
      tick();
    } catch (err) {
      if (ticket !== epoch) return;
      stopStream();
      const noDevice = err?.name === "NotFoundError" || err?.name === "DevicesNotFoundError";
      onStatus?.({
        info: noDevice
          ? "未检测到摄像头，可直接选图、拖入或 Ctrl+V 粘贴人像照片"
          : "未开启相机权限，可选择或拖入人像照片创作",
      });
      onFrameReady?.({ kind: sourceKind, live: false, canPaint: !!originalBlob });
    }
  }

  async function captureRawBlob() {
    if (stream && videoEl.readyState >= 2 && videoEl.videoWidth) {
      // 离屏无镜像、无滤镜提取原始方向视频帧，随后关闭视频轨道
      const rawCanvas = Object.assign(document.createElement("canvas"), {
        width: videoEl.videoWidth,
        height: videoEl.videoHeight,
      });
      rawCanvas.getContext("2d").drawImage(videoEl, 0, 0);
      const blob = await new Promise(resolve => rawCanvas.toBlob(resolve, "image/png"));
      if (blob) {
        originalBlob = blob;
        rawPixels = cropToPreview(rawCanvas, rawCanvas.width, rawCanvas.height, false);
        stopStream();
        sourceKind = "photo";
        redraw({ transition: false });
        onFrameReady?.({ kind: "photo", live: false, canPaint: true });
        return blob;
      }
    }
    if (originalBlob instanceof Blob) {
      return originalBlob;
    }
    throw new Error("请先选入一张人像照片或打开相机取景");
  }

  document.addEventListener("visibilitychange", () => {
    if (document.hidden && (stream || requesting)) {
      stopStream();
      onFrameReady?.({ kind: sourceKind, live: false, canPaint: !!originalBlob });
    }
  });
  window.addEventListener("pagehide", stopStream);

  return {
    loadBlob,
    drawPlaceholder,
    toggleCamera,
    stopStream,
    setPreviewParams,
    captureRawBlob,
    isLive: () => !!stream,
    canPaint: () => !!stream || originalBlob instanceof Blob,
  };
}
