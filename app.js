const form = document.querySelector("#generatorForm");
const videoUrlInput = document.querySelector("#videoUrl");
const angleInput = document.querySelector("#articleAngle");
const audienceInput = document.querySelector("#audience");
const articlePreview = document.querySelector("#articlePreview");
const statusPill = document.querySelector("#statusPill");
const thumbnail = document.querySelector("#thumbnail");
const videoLabel = document.querySelector("#videoLabel");
const videoIdLabel = document.querySelector("#videoIdLabel");
const copyButton = document.querySelector("#copyButton");
const downloadButton = document.querySelector("#downloadButton");
const printButton = document.querySelector("#printButton");
const sampleButton = document.querySelector("#sampleButton");
const generateButton = document.querySelector("#generateButton");

let currentMarkdown = "";

function extractVideoId(url) {
  if (!url.trim()) return "";

  try {
    const parsed = new URL(url.trim());
    if (parsed.hostname.includes("youtu.be")) {
      return parsed.pathname.replace("/", "").slice(0, 20);
    }

    if (parsed.searchParams.get("v")) {
      return parsed.searchParams.get("v").slice(0, 20);
    }

    const shortsMatch = parsed.pathname.match(/\/shorts\/([^/?]+)/);
    if (shortsMatch) return shortsMatch[1].slice(0, 20);
  } catch {
    return "";
  }

  return "";
}

function refreshVideoPreview() {
  const videoId = extractVideoId(videoUrlInput.value);
  if (videoId) {
    thumbnail.src = `https://img.youtube.com/vi/${videoId}/hqdefault.jpg`;
    videoLabel.textContent = "Source video";
    videoIdLabel.textContent = videoId;
  } else {
    thumbnail.removeAttribute("src");
    videoLabel.textContent = "Awaiting source";
    videoIdLabel.textContent = "No video selected";
  }
}

function setLoading(isLoading) {
  generateButton.disabled = isLoading;
  generateButton.textContent = isLoading ? "Fetching..." : "Fetch Transcript & Summarize";
  statusPill.textContent = isLoading ? "Working" : statusPill.textContent;
}

function renderArticle(article) {
  articlePreview.innerHTML = `
    <h2>${escapeHtml(article.title)}</h2>
    <p class="dek">${escapeHtml(article.summary)}</p>
    <div class="meta">
      <span>${escapeHtml(article.angle_label)}</span>
      <span>${article.reading_minutes} min read</span>
      <span>${article.summary_words} words</span>
      <span>${escapeHtml(article.audience)}</span>
      <span>${article.transcript_segments} transcript lines cleaned</span>
      <span>${article.chunk_count} chunks</span>
      <span>${escapeHtml(article.provider || "model")}</span>
      <span>${escapeHtml(article.model)}</span>
    </div>
    ${article.used_ai ? "" : `
      <p class="notice">
        AI model unavailable, so an extractive fallback summary was generated.
        ${article.ai_error ? `<span>${escapeHtml(article.ai_error)}</span>` : ""}
      </p>
    `}

    <div class="takeaway">
      <strong>Core summary</strong>
      <span>${escapeHtml(article.core_summary)}</span>
    </div>

    <h3>Detailed Summary</h3>
    ${article.detailed_summary.map((paragraph) => `<p>${escapeHtml(paragraph)}</p>`).join("")}

    <h3>Key Ideas</h3>
    <ul>
      ${article.key_ideas.map((idea) => `<li>${escapeHtml(idea)}</li>`).join("")}
    </ul>

    <h3>Why It Matters</h3>
    <p>${escapeHtml(article.why_it_matters)}</p>

    <h3>Practical Takeaway</h3>
    <p>${escapeHtml(article.practical_takeaway)}</p>
  `;

  currentMarkdown = `# ${article.title}

${article.summary}

${article.angle_label} | ${article.reading_minutes} min read | ${article.summary_words} words | ${article.audience} | ${article.chunk_count} chunks | ${article.model}

## Core summary

${article.core_summary}

## Detailed Summary

${article.detailed_summary.join("\n\n")}

## Key Ideas

${article.key_ideas.map((idea) => `- ${idea}`).join("\n")}

## Why It Matters

${article.why_it_matters}

## Practical Takeaway

${article.practical_takeaway}
`;
}

async function generateArticle() {
  const url = videoUrlInput.value.trim();
  if (!url) {
    articlePreview.innerHTML = '<p class="empty-state">Paste a YouTube URL to generate a clean summary.</p>';
    statusPill.textContent = "Draft";
    currentMarkdown = "";
    return;
  }

  setLoading(true);
  refreshVideoPreview();

  try {
    const response = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        url,
        angle: angleInput.value,
        audience: audienceInput.value
      })
    });

    const contentType = response.headers.get("content-type") || "";
    if (!contentType.includes("application/json")) {
      throw new Error("The backend API is not running. Stop Live Server or python -m http.server, then run: python server.py");
    }

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || "Could not generate summary.");
    }

    renderArticle(payload.article);
    statusPill.textContent = "Ready";
  } catch (error) {
    articlePreview.innerHTML = `<p class="empty-state">${escapeHtml(error.message)}</p>`;
    statusPill.textContent = "Error";
    currentMarkdown = "";
  } finally {
    setLoading(false);
  }
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  generateArticle();
});

videoUrlInput.addEventListener("input", refreshVideoPreview);

sampleButton.addEventListener("click", () => {
  videoUrlInput.value = "https://www.youtube.com/watch?v=dQw4w9WgXcQ";
  angleInput.value = "insight";
  audienceInput.value = "curious readers";
  refreshVideoPreview();
});

copyButton.addEventListener("click", async () => {
  if (!currentMarkdown) await generateArticle();
  if (!currentMarkdown) return;
  await navigator.clipboard.writeText(currentMarkdown);
  statusPill.textContent = "Copied";
});

downloadButton.addEventListener("click", async () => {
  if (!currentMarkdown) await generateArticle();
  if (!currentMarkdown) return;
  const blob = new Blob([currentMarkdown], { type: "text/markdown" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "video-summary.md";
  link.click();
  URL.revokeObjectURL(link.href);
});

printButton.addEventListener("click", async () => {
  if (!currentMarkdown) await generateArticle();
  if (!currentMarkdown) return;
  window.print();
});

refreshVideoPreview();
