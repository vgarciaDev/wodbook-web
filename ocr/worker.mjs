// Lector de texto (OCR) de la versión web, con PaddleOCR (PP-OCRv5).
//
// Es un "worker": corre en otro hilo, así la pantalla no se congela. Todo pasa
// en el dispositivo; la imagen no se envía a ningún sitio.
//
// Recibe { id, url } (la imagen, como dirección "blob:") y responde
// { id, lines } o { id, error }. Las cajas van en proporción (0–1).
import * as ort from './v1/ort.wasm.min.mjs';

const base = new URL('./v1/', import.meta.url).href;
ort.env.wasm.wasmPaths = base;
ort.env.wasm.numThreads = 1; // varios hilos exigirían cabeceras que Pages no da

let engine;
const load = () => (engine ??= Promise.all([
  ort.InferenceSession.create(`${base}det.onnx`),
  ort.InferenceSession.create(`${base}rec.onnx`),
  fetch(`${base}chars.json`).then((r) => r.json()),
]).catch((e) => {
  engine = undefined; // p. ej. sin conexión la primera vez: se podrá reintentar
  throw e;
}));

self.onmessage = async ({ data: { id, url } }) => {
  try {
    const [[det, rec, chars], blob] = await Promise.all([
      load(),
      fetch(url).then((r) => r.blob()),
    ]);
    const image = await createImageBitmap(blob);
    const lines = [];
    for (const box of await findLines(det, image)) {
      const { text, score } = await readLine(rec, chars, image, box);
      if (text.trim() && score >= 0.5) lines.push({ text, ...bounds(box, image) });
    }
    image.close();
    self.postMessage({ id, lines });
  } catch (e) {
    self.postMessage({ id, error: String(e) });
  }
};

// --- 1. Localizar las líneas de texto ------------------------------------

const DET_LONG_SIDE = 960;

async function findLines(det, image) {
  const scale = DET_LONG_SIDE / Math.max(image.width, image.height);
  const w = Math.max(32, Math.round(image.width * scale / 32) * 32);
  const h = Math.max(32, Math.round(image.height * scale / 32) * 32);
  const ctx = canvas(w, h);
  ctx.drawImage(image, 0, 0, w, h);
  const input = tensor(ctx, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]);
  const output = await det.run({ [det.inputNames[0]]: input });
  const heat = output[det.outputNames[0]].data; // probabilidad de "aquí hay texto"

  const kx = image.width / w, ky = image.height / h;
  return regions(heat, w, h).map((hull) => {
    const points = hull.map(([x, y]) => [x * kx, y * ky]);
    const box = minRect(points);
    // El modelo marca el centro de las letras: hay que ensanchar la caja.
    const grow = box.w * box.h * 1.5 / (2 * (box.w + box.h));
    return { ...box, w: box.w + 2 * grow, h: box.h + 2 * grow };
  }).filter((b) => b.w > 5 && b.h > 5);
}

/** Zonas conectadas del mapa de probabilidad, como puntos de su contorno. */
function regions(heat, w, h) {
  const seen = new Uint8Array(w * h);
  const stack = [];
  const found = [];
  for (let start = 0; start < w * h; start++) {
    if (seen[start] || heat[start] <= 0.3) continue;
    let count = 0, sum = 0;
    const rows = new Map(); // fila → [x mínima, x máxima]: basta para la caja
    seen[start] = 1;
    stack.push(start);
    while (stack.length) {
      const i = stack.pop();
      const x = i % w, y = (i - x) / w;
      count++;
      sum += heat[i];
      const row = rows.get(y);
      if (!row) rows.set(y, [x, x]);
      else if (x < row[0]) row[0] = x;
      else if (x > row[1]) row[1] = x;
      for (let ny = Math.max(0, y - 1); ny <= Math.min(h - 1, y + 1); ny++) {
        for (let nx = Math.max(0, x - 1); nx <= Math.min(w - 1, x + 1); nx++) {
          const n = ny * w + nx;
          if (!seen[n] && heat[n] > 0.3) {
            seen[n] = 1;
            stack.push(n);
          }
        }
      }
    }
    if (count < 10 || sum / count < 0.6) continue;
    const points = [];
    for (const [y, [a, b]] of rows) {
      points.push([a, y], [b + 1, y], [a, y + 1], [b + 1, y + 1]);
    }
    found.push(points);
  }
  return found;
}

/** Rectángulo (quizá girado) más pequeño que contiene los puntos. */
function minRect(points) {
  const hull = convexHull(points);
  let best;
  for (let i = 0; i < hull.length; i++) {
    const [ax, ay] = hull[i], [bx, by] = hull[(i + 1) % hull.length];
    const angle = Math.atan2(by - ay, bx - ax);
    const cos = Math.cos(angle), sin = Math.sin(angle);
    let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
    for (const [x, y] of hull) {
      const u = x * cos + y * sin, v = y * cos - x * sin;
      u0 = Math.min(u0, u); u1 = Math.max(u1, u);
      v0 = Math.min(v0, v); v1 = Math.max(v1, v);
    }
    const w = u1 - u0, h = v1 - v0;
    if (best && best.w * best.h <= w * h) continue;
    const u = (u0 + u1) / 2, v = (v0 + v1) / 2;
    best = { cx: u * cos - v * sin, cy: u * sin + v * cos, w, h, angle };
  }
  // Que "ancho" sea el sentido de lectura: giro entre -45° y 45°.
  while (best.angle > Math.PI / 4) {
    best = { ...best, w: best.h, h: best.w, angle: best.angle - Math.PI / 2 };
  }
  while (best.angle <= -Math.PI / 4) {
    best = { ...best, w: best.h, h: best.w, angle: best.angle + Math.PI / 2 };
  }
  return best;
}

function convexHull(points) {
  const p = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const half = (list) => {
    const out = [];
    for (const q of list) {
      while (out.length > 1) {
        const [a, b] = out.slice(-2);
        if ((b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]) > 0) break;
        out.pop();
      }
      out.push(q);
    }
    out.pop();
    return out;
  };
  return [...half(p), ...half(p.reverse())];
}

function bounds(box, image) {
  const cos = Math.abs(Math.cos(box.angle)), sin = Math.abs(Math.sin(box.angle));
  // Altura por el centro, sin lo que añade el giro: una línea larga algo
  // torcida no debe parecer tan alta como dos.
  const halfW = (box.w * cos + box.h * sin) / 2, halfH = box.h / 2;
  return {
    left: (box.cx - halfW) / image.width,
    right: (box.cx + halfW) / image.width,
    top: (box.cy - halfH) / image.height,
    bottom: (box.cy + halfH) / image.height,
  };
}

// --- 2. Enderezar y leer cada línea --------------------------------------

const REC_HEIGHT = 48;
const SPACE_HINT = 0.1;

async function readLine(rec, chars, image, box) {
  const scale = REC_HEIGHT / box.h;
  const w = Math.min(3200, Math.max(16, Math.round(box.w * scale)));
  const ctx = canvas(Math.max(320, w), REC_HEIGHT);
  ctx.fillStyle = '#808080'; // el relleno neutro que espera el modelo
  ctx.fillRect(0, 0, ctx.canvas.width, REC_HEIGHT);
  ctx.beginPath();
  ctx.rect(0, 0, w, REC_HEIGHT);
  ctx.clip();
  ctx.translate(w / 2, REC_HEIGHT / 2);
  ctx.scale(scale, scale);
  ctx.rotate(-box.angle);
  ctx.drawImage(image, -box.cx, -box.cy);

  const input = tensor(ctx, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);
  const output = (await rec.run({ [rec.inputNames[0]]: input }))[rec.outputNames[0]];
  return decode(output, chars);
}

/** CTC: en cada columna, la letra más probable; se juntan las repetidas. */
function decode({ data, dims: [, steps, classes] }, chars) {
  let text = '', sum = 0, count = 0, previous = 0;
  for (let t = 0; t < steps; t++) {
    let best = 0;
    for (let c = 1; c < classes; c++) {
      if (data[t * classes + c] > data[t * classes + best]) best = c;
    }
    // El modelo se come espacios en letra a mano: si duda entre "nada" y
    // "espacio", nos quedamos con el espacio.
    if (best === 0 && data[t * classes + classes - 1] > SPACE_HINT) best = classes - 1;
    if (best !== 0 && best !== previous) { // 0 = "nada"
      text += chars[best - 1] ?? ' '; // la última clase es el espacio
      sum += data[t * classes + best];
      count++;
    }
    previous = best;
  }
  return { text, score: count ? sum / count : 0 };
}

// --- Utilidades ----------------------------------------------------------

function canvas(w, h) {
  const ctx = new OffscreenCanvas(w, h).getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  return ctx;
}

/** Píxeles → números que entiende el modelo (canales en orden B, G, R). */
function tensor(ctx, mean, std) {
  const { width: w, height: h } = ctx.canvas;
  const pixels = ctx.getImageData(0, 0, w, h).data;
  const size = w * h;
  const out = new Float32Array(3 * size);
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < size; i++) {
      out[c * size + i] = (pixels[i * 4 + 2 - c] / 255 - mean[c]) / std[c];
    }
  }
  return new ort.Tensor('float32', out, [1, 3, h, w]);
}
