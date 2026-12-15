// Photo to network input, the same steps as eval_transform in models/resnet50/model.py:
// resize the short side to 255 px with PIL's bilinear filter, crop the center 224x224,
// scale to 0..1 and normalize with the ImageNet mean and std.
//
// The resize repeats PIL's fixed-point arithmetic, and the browser's color management is turned off
// because PIL does not apply color profiles.

const BITS = 22; // PIL's PRECISION_BITS for 8-bit images
const ONE = 2 ** BITS;

// For each output pixel: the first input pixel it reads and the fixed-point weights of the triangle filter.
function coefficients(inSize, outSize) {
  const scale = inSize / outSize;
  const support = Math.max(scale, 1);
  const out = [];
  for (let i = 0; i < outSize; i++) {
    const center = (i + 0.5) * scale;
    const first = Math.max(Math.trunc(center - support + 0.5), 0);
    const last = Math.min(Math.trunc(center + support + 0.5), inSize);
    const weights = [];
    let total = 0;
    for (let x = first; x < last; x++) {
      const d = Math.abs((x - center + 0.5) / support);
      const w = d < 1 ? 1 - d : 0;
      weights.push(w);
      total += w;
    }
    out.push({ first, weights: weights.map((w) => Math.trunc(0.5 + (total ? w / total : w) * ONE)) });
  }
  return out;
}

function clip8(v) {
  if (v <= 0) return 0;
  if (v >= 255 * ONE) return 255;
  return Math.floor(v / ONE);
}

// Python's round() rounds halves to the even neighbor; torchvision's CenterCrop uses it.
function roundHalfEven(v) {
  const f = Math.floor(v);
  const d = v - f;
  return d > 0.5 || (d === 0.5 && f % 2 !== 0) ? f + 1 : f;
}

// Resize rgba (width x height) to resizedW x resizedH, keeping only the crop x crop window at left, top.
// Horizontal pass first, then vertical, each rounded to 8 bits, as PIL does.
function resizeCrop(rgba, width, height, resizedW, resizedH, left, top, crop) {
  const cols = coefficients(width, resizedW).slice(left, left + crop);
  const rows = coefficients(height, resizedH).slice(top, top + crop);
  const rowStart = rows[0].first;
  const rowEnd = rows[crop - 1].first + rows[crop - 1].weights.length;

  const half = 2 ** (BITS - 1);
  const tmp = new Uint8ClampedArray((rowEnd - rowStart) * crop * 3);
  for (let y = rowStart; y < rowEnd; y++) {
    for (let x = 0; x < crop; x++) {
      const { first, weights } = cols[x];
      let r = half, g = half, b = half;
      for (let i = 0; i < weights.length; i++) {
        const o = (y * width + first + i) * 4;
        r += rgba[o] * weights[i];
        g += rgba[o + 1] * weights[i];
        b += rgba[o + 2] * weights[i];
      }
      const t = ((y - rowStart) * crop + x) * 3;
      tmp[t] = clip8(r);
      tmp[t + 1] = clip8(g);
      tmp[t + 2] = clip8(b);
    }
  }

  const out = new Uint8ClampedArray(crop * crop * 3);
  for (let y = 0; y < crop; y++) {
    const { first, weights } = rows[y];
    for (let x = 0; x < crop; x++) {
      let r = half, g = half, b = half;
      for (let i = 0; i < weights.length; i++) {
        const t = ((first - rowStart + i) * crop + x) * 3;
        r += tmp[t] * weights[i];
        g += tmp[t + 1] * weights[i];
        b += tmp[t + 2] * weights[i];
      }
      const o = (y * crop + x) * 3;
      out[o] = clip8(r);
      out[o + 1] = clip8(g);
      out[o + 2] = clip8(b);
    }
  }
  return out;
}

// Decode the photo at full size, upright (EXIF orientation applied), without color conversion.
async function decode(file) {
  const bitmap = await createImageBitmap(file, {
    imageOrientation: "from-image",
    colorSpaceConversion: "none",
    premultiplyAlpha: "none",
  });
  const { width, height } = bitmap;
  const ctx = new OffscreenCanvas(width, height).getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0);
  bitmap.close();
  return { rgba: ctx.getImageData(0, 0, width, height).data, width, height };
}

// Returns a Float32Array of shape [3, crop, crop] in channel order R, G, B.
export async function toInput(file, { resize, crop, mean, std }) {
  const { rgba, width, height } = await decode(file);
  const [resizedW, resizedH] = width <= height
    ? [resize, Math.trunc((resize * height) / width)]
    : [Math.trunc((resize * width) / height), resize];
  const left = roundHalfEven((resizedW - crop) / 2);
  const top = roundHalfEven((resizedH - crop) / 2);
  const pixels = resizeCrop(rgba, width, height, resizedW, resizedH, left, top, crop);

  const n = crop * crop;
  const input = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) {
      input[c * n + i] = (pixels[i * 3 + c] / 255 - mean[c]) / std[c];
    }
  }
  return input;
}
