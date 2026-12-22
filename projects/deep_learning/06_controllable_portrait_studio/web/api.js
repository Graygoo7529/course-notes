// 同源单飞串行请求队列与 ObjectURL 生命周期托管

const HEADER = { "X-Portrait-Studio": "1" };
const objectUrls = new Map();

let tail = Promise.resolve();
let pendingLowPriority = null;

export function setBlobSlot(slot, blob) {
  const prev = objectUrls.get(slot);
  if (prev) URL.revokeObjectURL(prev);
  if (!blob) {
    objectUrls.delete(slot);
    return "";
  }
  const url = URL.createObjectURL(blob);
  objectUrls.set(slot, url);
  return url;
}

export function clearBlobSlots(prefix = "") {
  for (const [key, url] of objectUrls.entries()) {
    if (!prefix || key.startsWith(prefix)) {
      URL.revokeObjectURL(url);
      objectUrls.delete(key);
    }
  }
}

async function rawFetch(path, body) {
  const headers = { ...HEADER };
  const init = {
    method: body === undefined ? "GET" : "POST",
    headers,
    cache: "no-store",
  };
  if (body !== undefined) {
    const isBinary = body instanceof Blob;
    headers["Content-Type"] = isBinary ? (body.type || "image/png") : "application/json";
    init.body = isBinary ? body : JSON.stringify(body);
  }
  let res = await fetch("/v1" + path, init);
  if (res.status === 409) {
    const peek = await res.clone().json().catch(() => null);
    if (peek?.reason === "busy") {
      await new Promise(r => setTimeout(r, 240));
      res = await fetch("/v1" + path, init);
    }
  }
  const ctype = res.headers.get("content-type") || "";
  if (res.ok && ctype.startsWith("image/")) {
    return res.blob();
  }
  const data = await res.json().catch(() => null);
  if (!res.ok || data === null) {
    const err = new Error(data?.message || data?.detail || "操作未能完成");
    err.httpStatus = res.status;
    err.reason = data?.reason || "http_error";
    throw err;
  }
  return data;
}

export function request(path, body, { priority = true } = {}) {
  if (!priority) {
    if (pendingLowPriority) pendingLowPriority.cancelled = true;
    const token = { cancelled: false };
    pendingLowPriority = token;
    const job = tail.then(async () => {
      if (token.cancelled) return null;
      if (pendingLowPriority === token) pendingLowPriority = null;
      return rawFetch(path, body);
    });
    tail = job.catch(() => {});
    return job;
  }

  if (pendingLowPriority) {
    pendingLowPriority.cancelled = true;
    pendingLowPriority = null;
  }
  const job = tail.then(() => rawFetch(path, body));
  tail = job.catch(() => {});
  return job;
}
