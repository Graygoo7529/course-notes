// The same 4:5 RGB frame feeds the preview, thumbnails, and saved stills.
// This is a fast image-space renderer, not the learned SD/LoRA pipeline.
const styles = {
  pencil: {name: "铅笔排线", power: 92},
  ink:    {name: "黑白木刻", power: 100},
  comic:  {name: "撞色漫画", power: 96},
  wash:   {name: "透明水彩", power: 90},
};

function makeRenderer(width, height) {
  const n = width * height, stride = width + 1;
  const lum = new Float32Array(n), integral = new Float64Array(stride * (height + 1));
  const tooth = new Float32Array(n), dot = new Float32Array(n), pigment = new Float32Array(n);
  const output = new ImageData(width, height);
  const clip = value => Math.max(0, Math.min(1, value));
  // Keep paper grain and screen dots stationary between frames. Random noise
  // sampled per frame would flicker even on a completely still portrait.
  let seed = 2026;
  for (let y = 0, i = 0; y < height; y++) {
    for (let x = 0; x < width; x++, i++) {
      seed = Math.imul(1664525, seed) + 1013904223 | 0;
      tooth[i] = seed / 2147483648;
      dot[i] = ((x + 3 * (Math.floor(y / 6) % 2)) % 6 - 2.5) ** 2 + (y % 6 - 2.5) ** 2;
      pigment[i] = 0.46*Math.sin(19*x/width + 2*Math.sin(11*y/height))
        + 0.32*Math.sin(29*y/height + 3*Math.cos(24*x/width)) + 0.22*Math.sin(77*(x+y)/width);
    }
  }
  function mean(x, y, r) {
    const l = Math.max(0, x-r), t = Math.max(0, y-r);
    const b = Math.min(height, y+r+1), right = Math.min(width, x+r+1);
    return (integral[b*stride+right] - integral[b*stride+l] - integral[t*stride+right] + integral[t*stride+l])
      / ((b-t)*(right-l));
  }
  return function render(input, {style, power, dense}) {
    if (power === 0) return input;
    const src = input.data, dst = output.data, mix = power / 100;
    for (let y = 0, i = 0; y < height; y++) {
      let sum = 0;
      for (let x = 0; x < width; x++, i++) {
        const p = i*4;
        lum[i] = (src[p]*0.299 + src[p+1]*0.587 + src[p+2]*0.114) / 255;
        sum += lum[i];
        integral[(y+1)*stride+x+1] = sum + integral[y*stride+x+1];
      }
    }
    for (let y = 0, i = 0; y < height; y++) {
      for (let x = 0; x < width; x++, i++) {
        const p = i*4, v = lum[i], local = mean(x,y,2), broad = mean(x,y,9);
        const edge = Math.max(0, broad-local, (local-v)*1.65);
        const line = clip((edge-0.022)*10);
        const grain = tooth[i], spacing = dense ? 4 : 8;
        const hatch = (x + y*2 + Math.floor(y/13)) % spacing < 1.55;
        const cross = (x*2 - y + height) % (spacing+1) < 1.5;
        let r, g, b;
        if (style === "pencil") {
          const shade = clip((0.82 - local)*1.55);
          const ink = clip(0.46*shade + 0.72*line + 0.20*clip(1-v/(broad+0.001))
            + (hatch ? 0.48*shade : 0) + (cross ? 0.48*clip(2*shade-0.9) : 0)
            + grain*(0.025 + shade*0.12));
          r = 253 - ink*233;
          g = 249 - ink*224;
          b = 236 - ink*200;
        } else if (style === "ink") {
          const tone = local - 1.4*edge;
          const dark = tone < 0.34 || (tone < 0.54 && hatch) || line > 0.55;
          r = dark ? 22 : 255;
          g = dark ? 29 : 248;
          b = dark ? 38 : 222;
        } else if (style === "comic") {
          const cool = src[p+2] > src[p]+12;
          const tone = local - edge*0.9;
          if (line > 0.6 || tone < 0.19 || (tone < 0.45 && dot[i] < 1.7)) {
            r = 21; g = 26; b = 54;
          } else if (cool) {
            r = 10; g = tone < 0.48 ? 100 : 189; b = tone < 0.48 ? 157 : 201;
          } else if (tone < 0.39) {
            r = 202; g = 48; b = 65;
          } else if (tone < 0.57) {
            r = 255; g = 103; b = 60;
          } else if (tone < 0.75) {
            r = 255; g = 199; b = 89;
          } else {
            r = 255; g = 240; b = 192;
          }
          if (dot[i] < 1 && tone < 0.70) {
            r *= 0.78; g *= 0.7; b *= 0.83;
          }
        } else {
          const body = clip(0.68*local + 0.32*broad + 0.10 + grain*0.036 + pigment[i]*0.066);
          const wash = Math.round(body*10)*0.055 + body*0.45;
          const shade = clip((0.46-wash)*2.25);
          const cold = clip((src[p+2]-src[p]+14)/88);
          const stain = 1 - 0.52*line;
          const paper = clip((wash - 0.57)*2.4 + cold*0.22 + pigment[i]*0.42);
          r = 255*paper + (1-paper)*(255 - (1-wash)*(85 + 290*cold) - shade*134)*stain;
          g = 252*paper + (1-paper)*(255 - (1-wash)*(250 - 114*cold) + shade*16)*stain;
          b = 240*paper + (1-paper)*(249 - (1-wash)*(240 - 163*cold) + shade*71)*stain;
        }
        dst[p]   = src[p]   + (r-src[p])*mix;
        dst[p+1] = src[p+1] + (g-src[p+1])*mix;
        dst[p+2] = src[p+2] + (b-src[p+2])*mix;
        dst[p+3] = 255;
      }
    }
    return output;
  };
}
