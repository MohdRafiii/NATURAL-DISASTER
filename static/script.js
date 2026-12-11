// Disaster Check - frontend logic
// Picks a photo, sends it to /predict, and shows the result with safety steps.

const MAX_MB = 10;

const $ = (id) => document.getElementById(id);
const fileInput = $("file");
const drop = $("drop");
const dropEmpty = $("dropEmpty");
const preview = $("preview");
const predictBtn = $("predictBtn");
const resetBtn = $("resetBtn");
const errorBox = $("error");
const result = $("result");

let selectedFile = null;

// ---------- Choosing a photo ----------
fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) setFile(fileInput.files[0]);
});

["dragenter", "dragover"].forEach((evt) =>
  drop.addEventListener(evt, (e) => {
    e.preventDefault();
    drop.classList.add("is-dragging");
  })
);
["dragleave", "drop"].forEach((evt) =>
  drop.addEventListener(evt, (e) => {
    e.preventDefault();
    drop.classList.remove("is-dragging");
  })
);
drop.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files[0];
  if (file) setFile(file);
});

// Stop clicks on the preview from reopening the file picker
drop.addEventListener("click", (e) => {
  if (selectedFile) e.preventDefault();
});

function setFile(file) {
  hideError();
  if (!file.type.startsWith("image/")) {
    return showError("That file isn't an image. Choose a JPG, PNG or WEBP photo.");
  }
  if (file.size > MAX_MB * 1024 * 1024) {
    return showError(`That photo is larger than ${MAX_MB} MB. Choose a smaller one.`);
  }
  selectedFile = file;
  if (preview.src) URL.revokeObjectURL(preview.src);
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  dropEmpty.hidden = true;
  drop.classList.add("has-image");
  predictBtn.disabled = false;
  resetBtn.hidden = false;
  result.hidden = true;
}

resetBtn.addEventListener("click", () => {
  selectedFile = null;
  fileInput.value = "";
  preview.hidden = true;
  dropEmpty.hidden = false;
  drop.classList.remove("has-image");
  predictBtn.disabled = true;
  resetBtn.hidden = true;
  result.hidden = true;
  hideError();
  fileInput.click();
});

// ---------- Predicting ----------
predictBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  hideError();
  setLoading(true);

  const form = new FormData();
  form.append("image", selectedFile);

  try {
    const res = await fetch("/predict", { method: "POST", body: form });
    let data;
    try {
      data = await res.json();
    } catch {
      throw new Error("The server sent an unexpected response. Check that app.py is running.");
    }
    if (!res.ok) throw new Error(data.error || "The photo couldn't be checked. Try again.");
    showResult(data);
  } catch (err) {
    const offline = err instanceof TypeError;
    showError(offline ? "Can't reach the server. Check that app.py is running, then try again." : err.message);
  } finally {
    setLoading(false);
  }
});

function setLoading(on) {
  predictBtn.disabled = on;
  predictBtn.classList.toggle("is-loading", on);
  predictBtn.textContent = on ? "Checking photo…" : "Identify disaster";
}

// ---------- Showing the result ----------
function showResult(data) {
  const tips = data.tips;
  const isUncertain = data.label === "uncertain";
  const pct = Math.round(data.confidence * 100);

  result.dataset.disaster = data.label;
  $("kicker").textContent = isUncertain ? "Result" : "Detected";
  $("title").textContent = tips.title;
  $("summary").textContent = tips.summary;
  $("meterValue").textContent = isUncertain ? `Top guess ${pct}%` : `${pct}% confident`;
  $("meter").setAttribute("aria-label", `Model confidence ${pct} percent`);

  fillList("nowList", "nowBlock", tips.do_now);
  fillList("avoidList", "avoidBlock", tips.avoid);
  fillList("afterList", "afterBlock", tips.after);

  // All class scores, highest first
  const scoreList = $("scoreList");
  scoreList.replaceChildren();
  Object.entries(data.probabilities)
    .sort((a, b) => b[1] - a[1])
    .forEach(([name, p], i) => {
      const row = document.createElement("div");
      row.className = "score-row" + (i === 0 && !isUncertain ? " is-top" : "");
      row.innerHTML = `
        <span class="score-name"></span>
        <div class="score-track"><div class="score-fill" style="width:${(p * 100).toFixed(1)}%"></div></div>
        <span class="score-pct">${(p * 100).toFixed(1)}%</span>`;
      row.querySelector(".score-name").textContent = name;
      scoreList.appendChild(row);
    });

  $("disclaimer").textContent = data.disclaimer || "";

  // Reveal with one entrance animation
  $("meterFill").style.width = "0";
  result.hidden = false;
  result.classList.remove("is-entering");
  void result.offsetWidth; // restart animation
  result.classList.add("is-entering");
  requestAnimationFrame(() => ($("meterFill").style.width = `${pct}%`));

  // On phones the result is below the photo, so scroll to it
  if (window.matchMedia("(max-width: 899px)").matches) {
    result.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

function fillList(listId, blockId, items) {
  const list = $(listId);
  list.replaceChildren();
  (items || []).forEach((text) => {
    const li = document.createElement("li");
    li.textContent = text; // textContent keeps it safe from HTML injection
    list.appendChild(li);
  });
  $(blockId).hidden = !items || items.length === 0;
}

// ---------- Errors ----------
function showError(msg) {
  errorBox.textContent = msg;
  errorBox.hidden = false;
}
function hideError() {
  errorBox.hidden = true;
}