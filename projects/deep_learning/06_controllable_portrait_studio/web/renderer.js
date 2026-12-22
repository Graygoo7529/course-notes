// 参数化 30fps 实时取景渲染器：支持四档素描笔性与纸张色温、自定义双色水彩与漫画底纹

export function makeRenderer(width, height) {
  const n = width * height;
  const stride = width + 1;
  const lum = new Float32Array(n);
  const integral = new Float64Array(stride * (height + 1));
  const tooth = new Float32Array(n);
  const dot = new Float32Array(n);
  const stripe = new Uint8Array(n);
  const ray = new Uint8Array(n);
  const pigment = new Float32Array(n);
  const fiber = new Uint8Array(n);
  const vignette = new Float32Array(n);
  const output = new ImageData(width, height);
  const clip = v => (v < 0 ? 0 : v > 1 ? 1 : v);

  // 固定画布随机纹理相位，保证静止人像或摄像头微动时纸纹与网点零闪烁
  let seed = 2026;
  for (let y = 0, i = 0; y < height; y++) {
    for (let x = 0; x < width; x++, i++) {
      seed = (Math.imul(1664525, seed) + 1013904223) | 0;
      tooth[i] = seed / 2147483648;
      dot[i] = ((x + 3 * (Math.floor(y / 6) % 2)) % 6 - 2.5) ** 2 + (y % 6 - 2.5) ** 2;
      stripe[i] = (y + x * 0.75) % 18 < 8 ? 1 : 0;
      const angle = Math.atan2(y - 0.48 * height, x - 0.5 * width);
      ray[i] = Math.cos(16 * angle) > -0.15 ? 1 : 0;
      const wave = 0.46 * Math.sin(19 * x / width + 2 * Math.sin(11 * y / height))
        + 0.32 * Math.sin(29 * y / height + 3 * Math.cos(24 * x / width))
        + 0.22 * Math.sin(77 * (x + y) / width);
      pigment[i] = wave;
      fiber[i] = Math.sin(x * 0.42 + wave * 1.8) + tooth[i] * 0.55 > 0.92 ? 1 : 0;
      const dx = x / width - 0.5;
      const dy = (y / height - 0.46) * (height / width);
      vignette[i] = Math.hypot(dx, dy);
    }
  }

  function mean(x, y, r) {
    const l = Math.max(0, x - r);
    const t = Math.max(0, y - r);
    const b = Math.min(height, y + r + 1);
    const right = Math.min(width, x + r + 1);
    return (
      integral[b * stride + right] -
      integral[b * stride + l] -
      integral[t * stride + right] +
      integral[t * stride + l]
    ) / ((b - t) * (right - l));
  }

  return function render(input, params) {
    if (!params || params.medium === "original") return input;
    const src = input.data;
    const dst = output.data;

    for (let y = 0, i = 0; y < height; y++) {
      let sum = 0;
      for (let x = 0; x < width; x++, i++) {
        const p = i * 4;
        lum[i] = (src[p] * 0.299 + src[p + 1] * 0.587 + src[p + 2] * 0.114) / 255;
        sum += lum[i];
        integral[(y + 1) * stride + x + 1] = sum + integral[y * stride + x + 1];
      }
    }

    const med = params.medium || "pencil";
    const baseStyle = params.base_style || "sketch_artist";
    const p1 = params.primary_rgb || [36, 98, 138];
    const p2 = params.accent_rgb || [236, 152, 98];
    const paperRgb = params.paper_rgb || [255, 255, 255];
    const strong = params.contrast === "strong" || baseStyle === "pencil" || baseStyle === "bold";
    const soft = params.contrast === "soft" || baseStyle === "soft";
    const muted = params.chroma === "muted";
    const openPaper = params.paper === "open";
    const texture = params.texture || "hatch";
    const spacing = params.detail === "sharp" ? 6 : 8;

    for (let y = 0, i = 0; y < height; y++) {
      for (let x = 0; x < width; x++, i++) {
        const p = i * 4;
        const v = lum[i];
        const local = mean(x, y, 2);
        const broad = mean(x, y, 9);
        const edge = Math.max(0, broad - local, (local - v) * (soft ? 1.25 : 1.72));
        const line = clip((edge - (baseStyle === "sketch_line" ? 0.016 : 0.022)) * (strong ? 11.5 : 9.2));
        const grain = tooth[i];
        const hatch = (x + y * 2 + Math.floor(y / 13)) % spacing < 1.55;
        const cross = (x * 2 - y + height) % (spacing + 1) < 1.48;

        let r, g, b;
        if (med === "pencil") {
          let ink;
          if (baseStyle === "sketch_line") {
            const dark = clip((0.52 - local) * 1.45);
            ink = clip(0.86 * line + (hatch ? 0.36 * dark : 0) + 0.16 * dark);
          } else if (baseStyle === "soft") {
            const shade = clip((0.80 - (0.65 * local + 0.35 * broad)) * 1.32);
            ink = clip(0.52 * shade + 0.48 * line + (hatch ? 0.24 * shade : 0) + grain * 0.04 * shade);
          } else if (baseStyle === "pencil" || texture === "grain") {
            const shade = clip((0.84 - local) * (strong ? 1.72 : 1.52));
            const charcoal = Math.abs(grain) * (0.14 + 0.24 * shade);
            ink = clip(0.58 * shade + 0.78 * line + (hatch ? 0.34 * shade : 0) + (cross ? 0.38 * clip(2 * shade - 0.82) : 0) + charcoal);
          } else {
            // 清雅画师素描：保留高光区通透纸白，暗部细腻排线
            const shade = clip((0.76 - local) * 1.48);
            ink = clip(0.38 * shade + 0.76 * line + 0.18 * clip(1 - v / (broad + 0.002))
              + (hatch ? 0.44 * shade : 0) + (cross ? 0.36 * clip(2 * shade - 0.95) : 0)
              + grain * 0.05 * shade);
          }
          const bright = 1 - ink * (soft ? 0.82 : 0.91);
          r = paperRgb[0] * bright;
          g = paperRgb[1] * bright;
          b = paperRgb[2] * bright;
        } else if (med === "comic") {
          const tone = local - edge * 0.92;
          const patternHit = texture === "rays" ? ray[i] === 1 : (texture === "stripes" ? stripe[i] === 1 : dot[i] < 1.85);
          const isBorderOpen = openPaper && vignette[i] > 0.42 && tone > 0.56;
          if (line > 0.58 || tone < (strong ? 0.22 : 0.18)) {
            r = p1[0] * 0.24 + 14;
            g = p1[1] * 0.24 + 16;
            b = p1[2] * 0.28 + 26;
          } else if (isBorderOpen) {
            r = 252; g = 250; b = 245;
          } else if (tone < 0.45) {
            const k = patternHit ? 0.82 : 1.0;
            r = p1[0] * k; g = p1[1] * k; b = p1[2] * k;
          } else if (tone < 0.68) {
            const mixC = patternHit ? 0.68 : 0.35;
            r = p2[0] * (1 - mixC * 0.25) + p1[0] * (mixC * 0.25);
            g = p2[1] * (1 - mixC * 0.25) + p1[1] * (mixC * 0.25);
            b = p2[2] * (1 - mixC * 0.25) + p1[2] * (mixC * 0.25);
          } else {
            r = 255 * 0.72 + p2[0] * 0.28;
            g = 252 * 0.72 + p2[1] * 0.28;
            b = 244 * 0.72 + p2[2] * 0.28;
          }
          if (muted) {
            const gr = r * 0.3 + g * 0.59 + b * 0.11;
            r = gr + (r - gr) * 0.68;
            g = gr + (g - gr) * 0.68;
            b = gr + (b - gr) * 0.68;
          }
        } else {
          // 透明水彩与层次水彩：主辅双色颜料场 + 纸纹留白 / 干笔飞白
          const body = clip(0.66 * local + 0.34 * broad + 0.08 + grain * 0.03 + pigment[i] * 0.07);
          const blend = clip(x / width * 0.65 + 0.18 + pigment[i] * 0.28);
          const cR = p1[0] * (1 - blend) + p2[0] * blend;
          const cG = p1[1] * (1 - blend) + p2[1] * blend;
          const cB = p1[2] * (1 - blend) + p2[2] * blend;
          let wash = clip((0.92 - body) * (baseStyle === "wash" ? 1.48 : 1.24));
          if (openPaper) {
            wash *= clip((0.56 - vignette[i]) * 3.8);
          }
          if (texture === "dry" && fiber[i] === 1 && wash < 0.62) {
            wash *= 0.18;
          }
          const lineStain = 1 - 0.38 * line;
          r = (253 * (1 - wash) + cR * wash) * lineStain;
          g = (251 * (1 - wash) + cG * wash) * lineStain;
          b = (245 * (1 - wash) + cB * wash) * lineStain;
          if (muted) {
            const gr = r * 0.3 + g * 0.59 + b * 0.11;
            r = gr + (r - gr) * 0.66;
            g = gr + (g - gr) * 0.66;
            b = gr + (b - gr) * 0.66;
          }
        }

        dst[p] = clip(r / 255) * 255;
        dst[p + 1] = clip(g / 255) * 255;
        dst[p + 2] = clip(b / 255) * 255;
        dst[p + 3] = 255;
      }
    }
    return output;
  };
}

if (typeof window !== "undefined") {
  window.makeRenderer = makeRenderer;
}
