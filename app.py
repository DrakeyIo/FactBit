import base64
import html
import os
import re
import shutil
import xml.etree.ElementTree as ET
from io import BytesIO
from pathlib import Path
from typing import TypedDict
from urllib.parse import parse_qs, urlparse

import pytesseract
import requests
import streamlit as st
import torch
from dotenv import load_dotenv
from PIL import Image, ImageOps
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from fact_checker import FactCheckError, FactCheckResult, check_claim_with_gemini


ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "model"
BING_NEWS_RSS_URL = "https://www.bing.com/news/search"
MAX_CLAIM_LENGTH = 500
MAX_IMAGE_SIZE = 10 * 1024 * 1024

load_dotenv(ROOT_DIR / ".env")

if not shutil.which("tesseract"):
    default_tesseract = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if default_tesseract.is_file():
        pytesseract.pytesseract.tesseract_cmd = str(default_tesseract)


class NewsResult(TypedDict):
    title: str
    link: str
    source: str
    published: str
    description: str


@st.cache_resource(show_spinner=False)
def load_pattern_model():
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"Model folder was not found: {MODEL_DIR}")

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device


def clean_text(value: str) -> str:
    value = html.unescape(re.sub(r"<[^>]*>", " ", value))
    return re.sub(r"\s+", " ", value).strip()


def publisher_url(bing_link: str) -> str:
    parsed = urlparse(bing_link)
    if parsed.hostname and parsed.hostname.endswith("bing.com"):
        candidate = parse_qs(parsed.query).get("url", [""])[0]
        if candidate.startswith(("https://", "http://")):
            return candidate
    return bing_link


@st.cache_data(ttl=900, show_spinner=False)
def search_news_evidence(search_text: str) -> list[NewsResult]:
    results: list[NewsResult] = []
    seen_links: set[str] = set()
    for query in (search_text, f"{search_text} fact check"):
        response = requests.get(
            BING_NEWS_RSS_URL,
            params={"q": query, "format": "RSS"},
            headers={"User-Agent": "Mozilla/5.0 FactBit/1.0"},
            timeout=20,
        )
        response.raise_for_status()
        root = ET.fromstring(response.content)

        for item in root.findall(".//item"):
            title = clean_text(item.findtext("title", default=""))
            link = publisher_url(item.findtext("link", default="").strip())
            description = clean_text(item.findtext("description", default=""))
            if (
                not title
                or not link.startswith(("https://", "http://"))
                or link in seen_links
            ):
                continue

            source = ""
            for element in item.iter():
                if element.tag.rsplit("}", 1)[-1].lower() == "source" and element.text:
                    source = clean_text(element.text)
                    break
            if not source:
                source = urlparse(link).hostname or "News outlet"

            seen_links.add(link)
            results.append(
                {
                    "title": title,
                    "link": link,
                    "source": source,
                    "published": clean_text(item.findtext("pubDate", default="")),
                    "description": description,
                }
            )
            if len(results) == 5:
                return results
    return results


def extract_text_from_image(image_bytes: bytes) -> str:
    try:
        with Image.open(BytesIO(image_bytes)) as uploaded_image:
            image = ImageOps.exif_transpose(uploaded_image).convert("L")
            image = ImageOps.autocontrast(image)
        text = pytesseract.image_to_string(image, lang="eng")
    except pytesseract.TesseractNotFoundError as exc:
        raise RuntimeError(
            "Tesseract OCR is not installed. Install it using the instructions in README.md."
        ) from exc
    except pytesseract.TesseractError as exc:
        raise RuntimeError(f"Local OCR failed: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"Could not open the image: {exc}") from exc

    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        raise ValueError("No readable text was found in the image.")
    return text


def classify_text_classes(
    text: str,
    tokenizer,
    model,
    device,
) -> tuple[float, float]:
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=256,
    )
    encoded = {name: tensor.to(device) for name, tensor in encoded.items()}

    with torch.inference_mode():
        scores = torch.softmax(model(**encoded).logits, dim=-1)[0].cpu().tolist()

    if len(scores) != 2:
        raise ValueError("The saved model must have exactly two output classes.")
    return float(scores[0]), float(scores[1])


def show_fact_check_result(result: FactCheckResult) -> None:
    verdict_styles = {
        "FAKE": ("fake", "✕", "FALSE CLAIM"),
        "REAL": ("real", "✓", "SUPPORTED CLAIM"),
        "MIXED": ("mixed", "±", "PARTLY TRUE"),
        "UNVERIFIED": ("unverified", "?", "NEEDS MORE EVIDENCE"),
    }
    style, icon, eyebrow = verdict_styles[result["verdict"]]
    confidence = result["confidence"]
    reasoning = html.escape(result["reasoning"])
    model_name = html.escape(result["model_used"])
    st.markdown(
        f"""
        <section class="verdict-card verdict-{style}">
            <div class="verdict-eyebrow"><span>{icon}</span> {eyebrow}</div>
            <div class="verdict-main">
                <h2>{result['verdict']}</h2>
                <div class="verdict-confidence">
                    <strong>{confidence}%</strong>
                    <span>AI estimate</span>
                </div>
            </div>
            <div class="confidence-track"><span style="width: {confidence}%"></span></div>
            <p class="verdict-reasoning">{reasoning}</p>
            <div class="verdict-footer">
                <span>Not a calibrated probability</span>
                <span>Model: {model_name}</span>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    if result["verdict"] in ("FAKE", "REAL") and not result["source_indexes"]:
        st.warning("No retrieved article was cited. Treat this verdict as tentative.")


def show_evidence(
    evidence: list[NewsResult],
    used_source_indexes: list[int],
) -> None:
    if not evidence:
        st.info("Bing News returned no matching articles.")
        return

    st.markdown(
        '<div class="section-heading"><span class="section-kicker">EVIDENCE</span>'
        "<h3>Related coverage</h3>"
        "<p>Open the original articles to verify the details.</p></div>",
        unsafe_allow_html=True,
    )
    for index, item in enumerate(evidence, start=1):
        used_label = " — cited in verdict" if index in used_source_indexes else ""
        source = html.escape(item["source"])
        citation = (
            '<span class="cited-badge">USED IN VERDICT</span>'
            if index in used_source_indexes
            else ""
        )
        with st.container(border=True):
            st.markdown(
                f'<div class="source-meta"><span>ARTICLE {index:02d}</span>'
                f'<span>{source}{used_label}</span>{citation}</div>',
                unsafe_allow_html=True,
            )
            st.link_button(item["title"], item["link"])
            if item["published"]:
                st.caption(item["published"])
            if item["description"]:
                st.write(item["description"])


def check_claim(claim: str, context: str) -> None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    if not api_key:
        st.error("GEMINI_API_KEY is missing. Add it to the project .env file.")
        return

    with st.spinner("Searching news and checking the claim with Gemini..."):
        try:
            evidence = search_news_evidence(claim)
        except requests.RequestException as exc:
            st.warning(
                f"News search failed ({exc}). Gemini will assess the claim "
                "without retrieved articles."
            )
            evidence = []

        try:
            result = check_claim_with_gemini(
                claim,
                context,
                evidence,
                api_key,
                model_name,
            )
        except FactCheckError as exc:
            st.error(str(exc))
            return
        except requests.RequestException as exc:
            st.error(f"Could not reach Gemini: {exc}")
            return

    show_fact_check_result(result)
    show_evidence(evidence, result["source_indexes"])

    with st.expander("Local model signal (not used as the verdict)"):
        try:
            tokenizer, model, device = load_pattern_model()
            text = " ".join(part for part in (claim, context) if part)
            class_0_score, class_1_score = classify_text_classes(
                text,
                tokenizer,
                model,
                device,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            st.warning(f"Could not run the local model: {exc}")
        else:
            st.write(
                f"Class 0: {class_0_score:.1%} · Class 1: {class_1_score:.1%}"
            )
            st.caption(
                f"Ran locally on {device.type.upper()}; the saved model does "
                "not identify which class is fake or real."
            )


def select_image_source(source: str) -> None:
    other_source = "camera_image" if source == "uploaded_image" else "uploaded_image"
    if st.session_state.get(source) is not None:
        st.session_state["active_image_source"] = source
    elif st.session_state.get(other_source) is not None:
        st.session_state["active_image_source"] = other_source
    else:
        st.session_state["active_image_source"] = None


ICON_PATH = ROOT_DIR / "static" / "factbit-icon.png"
WORDMARK_PATH = ROOT_DIR / "static" / "factbit-wordmark.png"
WORDMARK_DATA = base64.b64encode(WORDMARK_PATH.read_bytes()).decode("ascii")

st.set_page_config(
    page_title="FactBit | News Fact Checker",
    page_icon=str(ICON_PATH),
    layout="centered",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #f4f4f0;
        --muted: #a7aaa3;
        --line: rgba(198, 255, 61, 0.16);
        --panel: rgba(24, 25, 24, 0.9);
        --accent: #c6ff3d;
        --accent-strong: #a7df25;
    }

    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(198, 255, 61, 0.09), transparent 34rem),
            radial-gradient(ellipse at 92% 20%, rgba(244, 244, 240, 0.045), transparent 31rem),
            #0b0c0e;
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: rgba(11, 12, 14, 0.72);
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 880px;
        padding: 2.2rem 1.4rem 5rem;
    }

    h1, h2, h3, p, label {
        letter-spacing: -0.015em;
    }

    .hero {
        position: relative;
        overflow: hidden;
        padding: 2rem 2.2rem 1.8rem;
        margin: 0 0 1.25rem;
        border: 1px solid rgba(198, 255, 61, 0.2);
        border-radius: 24px;
        background:
            linear-gradient(125deg, rgba(22, 24, 22, 0.98), rgba(12, 13, 14, 0.98) 58%, rgba(25, 29, 17, 0.96));
        box-shadow: 0 24px 70px rgba(0, 0, 0, 0.24);
    }

    .hero:after {
        position: absolute;
        top: -110px;
        right: -80px;
        width: 290px;
        height: 290px;
        border: 1px solid rgba(198, 255, 61, 0.17);
        border-radius: 50%;
        box-shadow: 0 0 0 34px rgba(198, 255, 61, 0.025), 0 0 0 70px rgba(198, 255, 61, 0.015);
        content: "";
        pointer-events: none;
    }

    .brand-row, .hero-tags, .verdict-main, .verdict-footer, .source-meta {
        display: flex;
        align-items: center;
        justify-content: space-between;
    }

    .brand-row {
        position: relative;
        z-index: 1;
        justify-content: flex-start;
        gap: 0.8rem;
        margin-bottom: 2.3rem;
    }

    .brand-wordmark {
        display: block;
        width: min(300px, 78%);
        height: auto;
        border-radius: 8px;
        mix-blend-mode: lighten;
    }

    .brand-caption, .hero-kicker, .section-kicker, .verdict-eyebrow {
        color: var(--accent);
        font-size: 0.68rem;
        font-weight: 750;
        letter-spacing: 0.15em;
    }

    .hero-kicker {
        margin: 0 0 0.55rem;
    }

    .hero h1 {
        position: relative;
        z-index: 1;
        margin: 0;
        color: var(--ink);
        font-size: clamp(2.4rem, 6vw, 3.8rem);
        font-weight: 780;
        line-height: 1.04;
        letter-spacing: -0.055em;
    }

    .hero h1 span {
        color: var(--accent);
    }

    .hero-copy {
        position: relative;
        z-index: 1;
        max-width: 590px;
        margin: 0.9rem 0 1.3rem;
        color: #c4c6bf;
        font-size: 1rem;
        line-height: 1.65;
    }

    .hero-tags {
        position: relative;
        z-index: 1;
        justify-content: flex-start;
        flex-wrap: wrap;
        gap: 0.55rem;
    }

    .hero-tag {
        padding: 0.38rem 0.68rem;
        border: 1px solid rgba(244, 244, 240, 0.14);
        border-radius: 999px;
        background: rgba(11, 12, 14, 0.55);
        color: #e0e1dc;
        font-size: 0.76rem;
    }

    .privacy-note {
        display: flex;
        gap: 0.55rem;
        align-items: flex-start;
        padding: 0.95rem 1.1rem;
        margin: 0.8rem 0 1.15rem;
        border: 1px solid rgba(198, 255, 61, 0.2);
        border-radius: 14px;
        background: rgba(32, 38, 21, 0.48);
        color: #c8cabe;
        font-size: 0.84rem;
        line-height: 1.5;
    }

    .privacy-note strong {
        flex: 0 0 auto;
        color: var(--accent);
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--line) !important;
        border-radius: 18px !important;
        background: linear-gradient(145deg, rgba(25, 27, 25, 0.9), rgba(16, 17, 17, 0.88));
        box-shadow: 0 12px 35px rgba(0, 0, 0, 0.14);
    }

    [data-testid="stTextArea"] label, [data-testid="stFileUploader"] label {
        color: #e5e6df;
        font-size: 0.86rem;
        font-weight: 650;
    }

    [data-testid="stTextArea"] textarea {
        min-height: 118px;
        border: 1px solid rgba(244, 244, 240, 0.17);
        border-radius: 12px;
        background: rgba(8, 9, 10, 0.72);
        color: var(--ink);
        line-height: 1.55;
        transition: border-color 160ms ease, box-shadow 160ms ease;
    }

    [data-testid="stTextArea"] textarea:focus {
        border-color: rgba(198, 255, 61, 0.82);
        box-shadow: 0 0 0 3px rgba(198, 255, 61, 0.13);
    }

    [data-testid="stTextArea"] textarea::placeholder {
        color: #83867e;
    }

    [data-testid="stButton"] > button[kind="primary"] {
        min-height: 3rem;
        border: 0;
        border-radius: 12px;
        background: linear-gradient(100deg, #c6ff3d, #a7df25);
        color: #10120b;
        font-weight: 750;
        box-shadow: 0 9px 24px rgba(198, 255, 61, 0.14);
        transition: transform 160ms ease, filter 160ms ease, box-shadow 160ms ease;
    }

    [data-testid="stButton"] > button[kind="primary"]:hover {
        filter: brightness(1.09);
        box-shadow: 0 12px 29px rgba(198, 255, 61, 0.24);
        transform: translateY(-1px);
    }

    [data-testid="stLinkButton"] > a {
        border: 1px solid rgba(198, 255, 61, 0.22);
        border-radius: 10px;
        background: rgba(37, 43, 24, 0.42);
        color: #d7f993;
        font-weight: 650;
    }

    [data-testid="stLinkButton"] > a:hover {
        border-color: rgba(198, 255, 61, 0.58);
        color: #ecffc5;
    }

    [data-testid="stExpander"] {
        border: 1px solid var(--line);
        border-radius: 15px;
        background: rgba(17, 18, 18, 0.82);
    }

    [data-testid="stAlert"] {
        border-radius: 13px;
    }

    .section-heading {
        padding: 1.4rem 0 0.35rem;
    }

    .section-heading h3 {
        margin: 0.18rem 0;
        color: var(--ink);
        font-size: 1.45rem;
    }

    .section-heading p {
        margin: 0 0 0.55rem;
        color: var(--muted);
        font-size: 0.88rem;
    }

    .source-meta {
        gap: 0.7rem;
        justify-content: flex-start;
        flex-wrap: wrap;
        margin-bottom: 0.65rem;
        color: #b8b9b2;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
    }

    .source-meta > span:first-child {
        color: var(--accent);
    }

    .cited-badge {
        padding: 0.22rem 0.48rem;
        border: 1px solid rgba(198, 255, 61, 0.25);
        border-radius: 999px;
        background: rgba(92, 123, 23, 0.2);
        color: #d7f993;
        font-size: 0.62rem;
    }

    .verdict-card {
        padding: 1.55rem 1.7rem 1.3rem;
        margin: 1.3rem 0 0.8rem;
        border: 1px solid var(--verdict-border);
        border-radius: 20px;
        background: linear-gradient(140deg, var(--verdict-bg), rgba(16, 17, 17, 0.96) 68%);
        box-shadow: 0 18px 48px rgba(0, 0, 0, 0.22);
    }

    .verdict-fake {
        --verdict: #ff8291;
        --verdict-bg: rgba(100, 34, 49, 0.42);
        --verdict-border: rgba(255, 130, 145, 0.28);
    }

    .verdict-real {
        --verdict: #c6ff3d;
        --verdict-bg: rgba(65, 87, 19, 0.35);
        --verdict-border: rgba(198, 255, 61, 0.3);
    }

    .verdict-mixed {
        --verdict: #f3d37a;
        --verdict-bg: rgba(83, 67, 25, 0.36);
        --verdict-border: rgba(243, 211, 122, 0.28);
    }

    .verdict-unverified {
        --verdict: #c4c6bf;
        --verdict-bg: rgba(62, 64, 59, 0.35);
        --verdict-border: rgba(196, 198, 191, 0.24);
    }

    .verdict-eyebrow {
        display: flex;
        align-items: center;
        gap: 0.45rem;
        color: var(--verdict);
    }

    .verdict-eyebrow span {
        display: grid;
        width: 1.25rem;
        height: 1.25rem;
        place-items: center;
        border: 1px solid var(--verdict-border);
        border-radius: 50%;
        font-size: 0.82rem;
        letter-spacing: 0;
    }

    .verdict-main {
        gap: 1rem;
        margin: 0.45rem 0 0.8rem;
    }

    .verdict-main h2 {
        margin: 0;
        color: var(--verdict);
        font-size: clamp(2rem, 5vw, 2.7rem);
        font-weight: 800;
        letter-spacing: -0.045em;
    }

    .verdict-confidence {
        text-align: right;
    }

    .verdict-confidence strong {
        display: block;
        color: var(--ink);
        font-size: 1.3rem;
    }

    .verdict-confidence span {
        color: var(--muted);
        font-size: 0.7rem;
    }

    .confidence-track {
        overflow: hidden;
        height: 5px;
        border-radius: 99px;
        background: rgba(244, 244, 240, 0.12);
    }

    .confidence-track span {
        display: block;
        height: 100%;
        border-radius: inherit;
        background: var(--verdict);
    }

    .verdict-reasoning {
        margin: 1rem 0 1.1rem;
        color: #e1e2dc;
        font-size: 0.98rem;
        line-height: 1.65;
    }

    .verdict-footer {
        gap: 0.5rem;
        flex-wrap: wrap;
        color: #a7aaa3;
        font-size: 0.72rem;
    }

    @media (max-width: 640px) {
        [data-testid="stMainBlockContainer"] {
            padding: 1.1rem 0.8rem 3rem;
        }

        .hero {
            padding: 1.4rem 1.25rem;
            border-radius: 19px;
        }

        .brand-row {
            margin-bottom: 1.7rem;
        }

        .hero:after {
            right: -185px;
        }

        .privacy-note {
            flex-wrap: wrap;
        }

        .verdict-card {
            padding: 1.25rem 1.15rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <section class="hero">
        <div class="brand-row">
            <img class="brand-wordmark"
                 src="data:image/png;base64,{WORDMARK_DATA}"
                 alt="FactBit">
        </div>
        <p class="hero-kicker">VERIFY BEFORE YOU SHARE</p>
        <h1>Get the facts.<br><span>Skip the noise.</span></h1>
        <p class="hero-copy">
            Check a news claim against current coverage, then open the sources
            behind the verdict.
        </p>
        <div class="hero-tags">
            <span class="hero-tag">✦ Gemini analysis</span>
            <span class="hero-tag">↗ Source links</span>
            <span class="hero-tag">▣ On-device photo OCR</span>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="privacy-note">
        <strong>How it works</strong>
        <span>Your claim and optional context go to Gemini; Bing headlines are
        used as evidence. Photo OCR runs locally. Search grounding is off.</span>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("📷 Read text from a photo", expanded=False):
    st.caption("OCR runs locally with Tesseract. Your image is not uploaded.")
    upload_column, camera_column = st.columns(2)
    with upload_column:
        uploaded_image = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png", "webp"],
            key="uploaded_image",
            on_change=select_image_source,
            args=("uploaded_image",),
        )
    with camera_column:
        camera_image = st.camera_input(
            "Take a picture",
            key="camera_image",
            on_change=select_image_source,
            args=("camera_image",),
        )

    active_source = st.session_state.get("active_image_source")
    image = (
        camera_image
        if active_source == "camera_image"
        else uploaded_image
        if active_source == "uploaded_image"
        else camera_image or uploaded_image
    )
    if image:
        st.image(image, caption="Image selected", width=360)
        if image.size > MAX_IMAGE_SIZE:
            st.error("Choose an image smaller than 10 MB.")

    if st.button(
        "✨ Extract text locally",
        disabled=image is None or image.size > MAX_IMAGE_SIZE,
        key="extract_image_text",
    ):
        try:
            with st.spinner("Reading text locally..."):
                extracted_text = extract_text_from_image(image.getvalue())
        except (RuntimeError, ValueError) as exc:
            st.error(str(exc))
        else:
            st.session_state["claim_input"] = re.sub(
                r"\s+", " ", extracted_text
            )[:MAX_CLAIM_LENGTH]
            st.session_state["context_input"] = extracted_text[:50000]
            st.success(
                "Text extracted. The first 500 characters are the claim; "
                "the full text is in context. Review both below."
            )

with st.container(border=True):
    st.subheader("Check a claim")
    st.caption("Start with one specific, factual statement from the story.")
    claim = st.text_area(
        "Enter one specific claim",
        height=110,
        max_chars=MAX_CLAIM_LENGTH,
        placeholder="Example: The city council approved a new transit budget on Monday.",
        key="claim_input",
    )
    context = st.text_area(
        "Article text or extra context (optional)",
        height=150,
        max_chars=50000,
        key="context_input",
    )
    check_button = st.button(
        "Check claim",
        type="primary",
        use_container_width=True,
    )

st.caption(
    "AI verdicts can be wrong. Check the linked sources, especially for "
    "breaking news."
)

if check_button:
    claim = re.sub(r"\s+", " ", claim.strip())
    context = context.strip()
    if claim:
        check_claim(claim, context)
    else:
        st.warning("Enter a claim, or extract text from a photo first.")
