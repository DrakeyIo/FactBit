<p align="center">
  <img src="static/factbit-wordmark.png" alt="FactBit" width="300">
</p>

<h1 align="center">AI-assisted news claim checker using Gemini, Bing News RSS, and local OCR</h1>

FactBit checks a claim against related news coverage and returns a **FAKE**,
**REAL**, **MIXED**, or **UNVERIFIED** assessment with a short explanation and
source links. Weak or conflicting evidence can result in **UNVERIFIED**.

## How it works

```mermaid
flowchart TD
    A["Enter a claim"] --> C["Review claim and optional context"]
    B["Upload or take a photo"] --> O["Local Tesseract OCR"]
    O --> C
    C --> D["Search Bing News RSS"]
    D --> E["Gemini text-only assessment"]
    E --> F["Validate verdict and source references"]
    F --> G["Show verdict, explanation, and links"]
    G --> H["Show local model scores separately"]
```

FactBit searches Bing News for the claim and for fact-check coverage, then
sends the claim, optional context, and up to five article summaries to Gemini.
Search results are cached for 15 minutes. Gemini does not use Google Search
grounding; when a model is unavailable, FactBit tries Gemini 4 Hydrogen and
Gemini 3.8 Flash.

## Features

- Check typed claims or extract text from a photo.
- Use JPG, PNG, or WebP images up to 10 MB; OCR text is placed in the claim
  and context fields for review.
- See a clear verdict, explanation, confidence estimate, and related articles.
- Inspect local model scores separately; its saved class labels are unknown,
  so those scores do **not** determine the verdict. Local model files are
  intentionally excluded from this GitHub repo.

## Setup

1. Create a virtual environment and install dependencies:

   ```powershell
   py -m venv FactBit.venv
   .\FactBit.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

2. Create a `.env` file in the project folder:

   ```text
   GEMINI_API_KEY=your_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```

   Keep `.env` private; it is ignored by Git. API quota or billing limits may
   apply.

3. To use photo OCR, install
   [Tesseract for Windows](https://github.com/UB-Mannheim/tesseract/wiki).

4. Start the app:

   ```powershell
   python -m streamlit run app.py
   ```

   Then open the local URL printed in the terminal.

## Privacy and limitations

- Photo text is extracted locally; the image itself is not sent to Gemini.
- The claim, optional context, and retrieved news summaries are sent to Gemini.
- Bing News requires an internet connection. If it is unavailable, FactBit
  warns you and continues without retrieved articles.
- AI verdicts can be wrong, and confidence is not a calibrated probability.
  Gemini receives article summaries, not full pages; open the source links to
  verify important claims. The local model is not a factual verifier.
- Without the excluded model files, the optional local-score panel will show
  a warning; Gemini fact-checking and OCR remain available.

## Project files

| File or folder | Purpose |
| --- | --- |
| `app.py` | Streamlit interface, OCR, news search, and result display |
| `fact_checker.py` | Gemini request, response validation, and model fallbacks |
| `model/` | Optional local classifier files (not included) |
| `static/` | FactBit icon, banner, and wordmark |
| `tests/` | Fact-check API tests |
