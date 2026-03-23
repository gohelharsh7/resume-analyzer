# AI-Powered Resume Analyzer

Flask web app: upload a **Resume (PDF)** + paste a **Job Description** to get:

- Match score (%)
- Missing / matched keywords
- Keyword coverage chart

---

## Prerequisites

- **Python 3.10+** recommended (3.11 or 3.12 are safest for all optional packages).
- **Windows**: PowerShell (or Command Prompt).
- Internet for the first `pip install` (and optional NLTK data downloads).

---

## 1. Go to the project folder

In PowerShell:

```powershell
cd C:\Users\gohel\Desktop\portfoliyoProject\resume-analyzer
```

(Change the path if your project is somewhere else.)

---

## 2. Create a virtual environment (recommended)

Isolates dependencies from your system Python.

```powershell
python -m venv .venv
```

If `python` is not found, try:

```powershell
py -3 -m venv .venv
```

---

## 3. Activate the virtual environment

**PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

If you get an execution policy error, run once (as Administrator optional):

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then activate again.

**Command Prompt (`cmd.exe`):**

```cmd
.venv\Scripts\activate.bat
```

You should see `(.venv)` at the start of your prompt.

---

## 4. Upgrade pip (optional but helpful)

```powershell
python -m pip install --upgrade pip
```

---

## 5. Install dependencies

**Main app (Flask) — always use this first:**

```powershell
pip install -r requirements.txt
```

This installs **Flask**, PDF libraries, and **NLTK**.

**Optional — Streamlit + Plotly** (only if you want `app.py`; needs a Python version where **Pillow** installs easily, e.g. 3.11–3.12):

```powershell
pip install -r requirements-streamlit.txt
```

If that fails, keep using **Flask only** — you don’t need Streamlit.

---

## 6. Run the app (Flask — default)

With the virtual environment **activated**:

```powershell
python flask_app.py
```

Or explicitly:

```powershell
.\.venv\Scripts\python.exe flask_app.py
```

Open in your browser:

**http://127.0.0.1:8501**

Stop the server: press `Ctrl + C` in the terminal.

---

## 7. Optional: Run with Streamlit

Only after **`pip install -r requirements-streamlit.txt`** succeeds:

```powershell
streamlit run app.py
```

Streamlit prints its own URL (often **http://localhost:8501**). If Flask is already on 8501, stop Flask first or change the port in `flask_app.py` / Streamlit config.

---

## Quick reference (copy-paste)

```powershell
cd C:\Users\gohel\Desktop\portfoliyoProject\resume-analyzer
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python flask_app.py
```

Then open **http://127.0.0.1:8501**.

Optional Streamlit: `pip install -r requirements-streamlit.txt` then `streamlit run app.py`.

---

## Production / security

Set a random secret key so sessions stay secure:

```powershell
$env:FLASK_SECRET_KEY = "paste-a-long-random-string-here"
python flask_app.py
```

---

## Behavior notes

- **Analyze** stores results in your session and shows them at `/?analyzed=1` until you **refresh (F5)** — then the form resets.
- The **job description** box is **empty** on the results screen; after **errors**, the job text is filled again so you can fix it.
- PDF quality depends on the file (scanned PDFs may need OCR elsewhere first).
- Matching uses TF‑IDF-style keywords + NLTK-based text processing; optional NLTK data may download on first use.

---

## GitHub पर code डालना / Push this project to GitHub

मैं तुम्हारी तरफ से GitHub login नहीं कर सकता — नीचे के steps **अपने PC** पर चलाओ।

### 1) Git इंस्टॉल करो (अगर पहले से नहीं है)

- डाउनलोड: [https://git-scm.com/download/win](https://git-scm.com/download/win)
- इंस्टॉल के दौरान default options ठीक रहते हैं।
- PowerShell बंद करके फिर खोलो, फिर चेक करो: `git --version`

### 2) GitHub पर नया repository बनाओ

1. [github.com](https://github.com) पर login करो  
2. **+** → **New repository**  
3. नाम दो (जैसे `resume-analyzer`)  
4. **Add a README** को *unchecked* रखो (तुम्हारे पास पहले से `README.md` है)  
5. **Create repository**  

पेज पर जो **HTTPS** URL दिखे उसे कॉपी करो — जैसे  
`https://github.com/YOUR_USERNAME/resume-analyzer.git`

### 3) Terminal में commands (सिर्फ `resume-analyzer` folder GitHub पर भेजना)

PowerShell:

```powershell
cd C:\Users\gohel\Desktop\portfoliyoProject\resume-analyzer
git init
git add .
git commit -m "Initial commit: AI Resume Analyzer (Flask)"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
git push -u origin main
```

`YOUR_USERNAME` और `YOUR_REPO_NAME` अपने GitHub वाले से बदलो।

पहली बार push पर GitHub **username + password** माँगेगा — password की जगह **Personal Access Token** use करो:  
GitHub → **Settings** → **Developer settings** → **Personal access tokens** → generate (repo permission)।

### पूरा `portfoliyoProject` folder एक ही repo में चाहिए हो तो

Repo root `portfoliyoProject` रखो (ऊपर वाला `.gitignore` वहीं है):

```powershell
cd C:\Users\gohel\Desktop\portfoliyoProject
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
git push -u origin main
```

`.venv` और `__pycache__` **push नहीं होंगे** — `.gitignore` में हैं।

### बाद में code अपडेट करके फिर भेजना

```powershell
cd C:\Users\gohel\Desktop\portfoliyoProject\resume-analyzer
git add .
git commit -m "Describe your change"
git push
```

---

## Project layout (short)

| Path | Role |
|------|------|
| `requirements.txt` | Core deps (Flask app) |
| `requirements-streamlit.txt` | Optional Streamlit + Plotly |
| `flask_app.py` | Run this for the web UI |
| `app.py` | Streamlit version (optional) |
| `templates/index.html` | Flask HTML + chart |
| `src/` | Parsing, scoring, NLP helpers |
