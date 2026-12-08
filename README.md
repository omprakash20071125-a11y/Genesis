<div align="center">

# 🚀 Genesis Studio

### Describe it. Watch it build.

Turn a few plain sentences, or a rough sketch, into a complete multi-file website.
See it render live, read every line of source, and download it as a ready-to-deploy `.zip`.

<a href="https://genesis-frontend-flax.vercel.app"><img src="https://img.shields.io/badge/Live%20Demo-Try%20Genesis-6D28D9?style=for-the-badge" alt="Live demo"></a>

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C)
![Gemini](https://img.shields.io/badge/Google%20Gemini-4285F4?logo=google&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

**[🔗 genesis-frontend-flax.vercel.app](https://genesis-frontend-flax.vercel.app)**

</div>

---

## Contents

[Overview](#overview) · [Features](#-features) · [Try it](#-try-it) · [How it works](#-how-it-works) · [Architecture](#-architecture) · [Quick start](#-quick-start) · [API](#-api-reference) · [Limits](#-limits) · [Roadmap](#-roadmap)

---

## Overview

Most AI coding tools hand you loose snippets to wire together yourself. Genesis plans the whole project first (product identity, design tokens, screens, components, interactions), writes every file against that plan, checks its own work, and shows you the running result.

**1 prompt** in → **multi-file** HTML, CSS and JS out → **live** device-sized preview → **.zip** ready to deploy.

No setup, no templates to wrestle with, and the code is plain and editable.

---

## ✨ Features

| | Feature | What you get |
|---|---|---|
| 🌐 | **Live preview** | The site renders in a sandboxed frame, with refresh and open-in-new-tab |
| 📱 | **Responsive testing** | Switch between desktop, tablet and mobile widths |
| 🗂️ | **Source explorer** | File tree with syntax highlighting, line counts and one-click copy |
| 🖼️ | **Sketch to site** | Attach a wireframe or screenshot (PNG, JPG, WebP, up to 8 MB) as visual guidance |
| 🔍 | **Self-checking builds** | A check-and-fix stage catches broken links, missing fonts, contrast and accessibility gaps |
| 📦 | **One-click export** | Download the full project as a `.zip` |
| 📡 | **Live build timeline** | Design brief → Plan → Write files → Check & fix → Package |
| 🌗 | **Light and dark themes** | Matches your system, remembers your choice |

---

## 🎯 Try it

Open the [live demo](https://genesis-frontend-flax.vercel.app) and click **Try Genesis**, or start from one of these prompts:

| Idea | Prompt |
|---|---|
| 🧘 Meditation app | *Breathing animation, session cards and a plan picker.* |
| 💰 Finance dashboard | *Budget tracker, category chart and savings goals.* |
| 📷 Photographer portfolio | *Full-screen hero, filterable gallery and a contact form.* |
| ☕ Coffee shop site | *Tabbed menu, order cart, hours and location.* |

Not happy with the first result? Change the prompt and hit **Update bundle**.

---

## 🧭 How it works

1. **Describe your app.** Write what you want in plain English, and optionally attach a sketch.
2. **Watch it build.** Follow the live timeline: design brief, structure plan, file writing, then an automatic check-and-fix pass.
3. **Preview, refine, ship.** Test on desktop, tablet and mobile, tweak the prompt to iterate, then download the project.

---

## 🏗️ Architecture

```
Prompt (+ optional reference image)
        │
        ▼
 Query optimizer ──► Image → layout schema (if image given)
        │
        ▼
 Requirements ──► Product identity ──► Design system (tokens)
                                            │
                         ┌──────────────────┴──────────────────┐
                         ▼                                     ▼
              UX spec → Component spec →             Design direction
                   Interaction spec                (signature element, copy voice)
                         └──────────────────┬──────────────────┘
                                            ▼
                                 Planner (file blueprint)
                                            │
                                            ▼
                      Code generator (dependency order)
                                            │
                                            ▼
                    Auto-fix → Static analyzer → warnings
                                            │
                                            ▼
                  Preview bundler (one self-contained HTML)
                                            │
                                            ▼
                    Dashboard: preview · files · download .zip
```

The pipeline is a [LangGraph](https://github.com/langchain-ai/langgraph) state graph. Every node retries with exponential backoff on transient model errors (429/503).

**Automatic checks:** broken `<link>`/`<script>` references, missing `alt` text, dead links, missing viewport meta, WCAG AA contrast, unloaded Google Fonts, hardcoded colors that bypass design tokens, and malformed HTML/CSS.

**Stack:** Python · FastAPI · LangGraph · LangChain · Pydantic · Google Gemini (`gemini-2.5-flash` by default) · HTML · Tailwind · vanilla JS

---

## 📁 Project structure

```
genesis/
├── server.py            # FastAPI app: API, landing and dashboard routes
├── pipeline.py          # LangGraph generation pipeline
├── preview_bundler.py   # Inlines CSS/JS/images into one preview document
├── landing.html         # Landing page
├── dashboard.html       # Studio: prompt, timeline, preview, files, download
├── requirements.txt
├── .env                 # not committed
└── README.md
```

---

## 🚀 Quick start

```bash
git clone https://github.com/omprakash20071125-a11y/ziporg-ai.git
cd ziporg-ai

python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` next to `server.py`:

```env
GOOGLE_API_KEY=your_gemini_api_key

# optional
GEMINI_MODEL=gemini-2.5-flash
GEMINI_CODING_MODEL=gemini-2.5-flash
```

Run it:

```bash
uvicorn server:app --reload --port 8000
```

| URL | Page |
|---|---|
| `http://127.0.0.1:8000/` | Landing page |
| `http://127.0.0.1:8000/dashboard` | Studio |
| `http://127.0.0.1:8000/docs` | Swagger API docs |

### Deploying

The live demo serves the frontend from Vercel. Generation needs the **backend running and reachable**, so host `server.py` on any Python host (Render, Railway, Fly.io, a VPS) and point the frontend at it before the dashboard script runs:

```html
<script>window.GENESIS_API_BASE = "https://your-backend.example.com";</script>
```

Allow your frontend's origin in the backend's CORS settings.

---

## 📡 API reference

Builds run as background jobs. The studio starts one, then polls for progress.

**`POST /api/generate`**: `multipart/form-data` with `prompt` (required) and `reference_image` (optional). Returns `{ "job_id": "..." }`.

**`GET /api/generate/status/{job_id}`**

```json
{
  "status": "running | done | error",
  "stage": "designing | planning | generating | analyzing | packaging | done",
  "detail": "Writing styles.css (2/3)",
  "steps": [{ "stage": "designing", "detail": "..." }],
  "elapsed_ms": 18240,
  "error": null
}
```

**`GET /api/generate/result/{job_id}`**: available once `status` is `done`.

```json
{
  "project_name": "calm-meditation",
  "stack": "HTML + CSS + JavaScript",
  "file_count": 6,
  "total_bytes": 18842,
  "files": [{ "name": "index.html", "language": "HTML", "bytes": 5120, "content": "..." }],
  "preview_html": "<!doctype html>...",
  "warnings": []
}
```

**`GET /api/generate/zip/{job_id}`**: downloads `genesis-site.zip`.

---

## ❓ FAQ

**What does Genesis produce?**
A complete static website: HTML, CSS and JavaScript files that run in any browser without a build step.

**Can I edit the result?**
Yes. It is plain, readable code. Refine by changing the prompt and hitting **Update bundle**, or download the `.zip` and edit it in your own editor.

**Can I use a sketch instead of words?**
Attach a PNG, JPG or WebP (up to 8 MB) next to your prompt and Genesis uses it to guide layout and style.

**Do I need to install anything?**
Not to use the hosted studio. To run it yourself you need Python and a Gemini API key.

---

## ⚠️ Limits

- Output is a **static site** only. Genesis does not generate backends or build tooling.
- The preview is one self-contained document, so links between pages in a multi-page site show only the first page. The downloaded `.zip` keeps the real files.
- Jobs are stored in memory and are lost when the server restarts.
- Free-tier Gemini quotas can slow or interrupt long builds. Failed calls are retried automatically.

---

## 🗺️ Roadmap

**Done**: prompt-to-project generation · reference-image analysis · design, UX, component and interaction specs · automatic checks and fixes · live timeline, preview and source viewer · landing page and studio · `.zip` export

**Next**: follow-up prompts that refine the same project · working page-to-page navigation in the preview · parallel file generation for faster builds · reading an existing site by URL as a reference · persistent job storage

**Later**: authentication and project history · cloud storage · Git export and one-click deploy · pluggable AI models

---

## 🤝 Contributing

Issues and pull requests are welcome.

## 📜 License

[MIT](LICENSE)

## 👨‍💻 Author

**Om Prakash Gupta**: AI Engineer, Full-Stack AI Developer · [GitHub](https://github.com/omprakash20071125-a11y)

---

<div align="center">

**Describe it. Watch it build.**

If Genesis helped you, a ⭐ on GitHub helps others find it.

</div>
