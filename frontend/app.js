// AI Handwritten Digit Recognizer — frontend logic.
// Draws on a 280x280 canvas, downscales to the 8x8 grid the model
// was trained on (pixel values 0..16), and asks the API to predict.

const canvas = document.getElementById("pad");
const ctx = canvas.getContext("2d");
const GRID = 8;
const MAX_VALUE = 16;

let drawing = false;

function resetCanvas() {
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 18;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
}
resetCanvas();

function pos(event) {
  const rect = canvas.getBoundingClientRect();
  const x = (event.clientX - rect.left) * (canvas.width / rect.width);
  const y = (event.clientY - rect.top) * (canvas.height / rect.height);
  return { x, y };
}

canvas.addEventListener("pointerdown", (e) => {
  drawing = true;
  const { x, y } = pos(e);
  ctx.beginPath();
  ctx.moveTo(x, y);
  canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener("pointermove", (e) => {
  if (!drawing) return;
  const { x, y } = pos(e);
  ctx.lineTo(x, y);
  ctx.stroke();
});
canvas.addEventListener("pointerup", () => { drawing = false; });
canvas.addEventListener("pointerleave", () => { drawing = false; });

// Downscale the 280x280 canvas to 8x8 by averaging each 35x35 block,
// then map brightness 0..255 onto the model's 0..16 scale.
function canvasToPixels() {
  const img = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
  const block = canvas.width / GRID;
  const pixels = [];
  for (let gy = 0; gy < GRID; gy++) {
    for (let gx = 0; gx < GRID; gx++) {
      let sum = 0;
      let count = 0;
      for (let y = Math.floor(gy * block); y < Math.floor((gy + 1) * block); y++) {
        for (let x = Math.floor(gx * block); x < Math.floor((gx + 1) * block); x++) {
          const i = (y * canvas.width + x) * 4;
          sum += img[i]; // red channel; strokes are white on black
          count++;
        }
      }
      pixels.push(Math.round((sum / count / 255) * MAX_VALUE * 10) / 10);
    }
  }
  return pixels;
}

// Paint a given 8x8 pixel array back onto the canvas (used for samples).
function pixelsToCanvas(pixels) {
  resetCanvas();
  const block = canvas.width / GRID;
  for (let gy = 0; gy < GRID; gy++) {
    for (let gx = 0; gx < GRID; gx++) {
      const v = pixels[gy * GRID + gx] / MAX_VALUE;
      ctx.fillStyle = `rgb(${Math.round(v * 255)},${Math.round(v * 255)},${Math.round(v * 255)})`;
      ctx.fillRect(gx * block, gy * block, block, block);
    }
  }
}

function showError(msg) {
  const el = document.getElementById("error");
  el.textContent = msg;
  el.hidden = false;
}
function clearError() { document.getElementById("error").hidden = true; }

async function predict(pixels) {
  clearError();
  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ pixels }),
  });
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    throw new Error(data.detail || `Server error (${res.status})`);
  }
  return res.json();
}

function showResult(data) {
  document.getElementById("placeholder").hidden = true;
  const result = document.getElementById("result");
  result.hidden = false;
  document.getElementById("bigDigit").textContent = data.digit;
  document.getElementById("confText").textContent = `${(data.confidence * 100).toFixed(1)}%`;
  document.getElementById("confBar").style.width = `${data.confidence * 100}%`;
  const top = Object.entries(data.probabilities)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3);
  document.getElementById("topList").innerHTML = top
    .map(([d, p]) => `<li><span>Digit ${d}</span><strong>${(p * 100).toFixed(1)}%</strong></li>`)
    .join("");
}

document.getElementById("predictBtn").addEventListener("click", async () => {
  try {
    showResult(await predict(canvasToPixels()));
  } catch (err) {
    showError(err.message);
  }
});

document.getElementById("clearBtn").addEventListener("click", () => {
  resetCanvas();
  document.getElementById("result").hidden = true;
  document.getElementById("placeholder").hidden = false;
  clearError();
});

document.getElementById("sampleBtn").addEventListener("click", async () => {
  try {
    const digit = Math.floor(Math.random() * 10);
    const res = await fetch(`/api/example/${digit}`);
    if (!res.ok) throw new Error(`Could not load a sample (${res.status})`);
    const data = await res.json();
    pixelsToCanvas(data.pixels);
    showResult(await predict(data.pixels));
  } catch (err) {
    showError(err.message);
  }
});

// Model info in the "How the AI works" section.
fetch("/api/model-info")
  .then((r) => r.json())
  .then((info) => {
    document.getElementById("modelInfoText").textContent =
      `${info.model}. Dataset: ${info.dataset}. ` +
      `Trained on ${info.train_size} images, tested on ${info.test_size} ` +
      `— test accuracy ${(info.test_accuracy * 100).toFixed(1)}% ` +
      `(train ${(info.train_accuracy * 100).toFixed(1)}%). ` +
      `Your drawing is shrunk to an 8x8 grid of brightness values (0-16) ` +
      `and the model picks the digit whose pattern it matches best.`;
  })
  .catch(() => {
    document.getElementById("modelInfoText").textContent = "Could not load model info.";
  });
