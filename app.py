import os
import json
import re
from textwrap import dedent
from typing import List, Optional, Dict  # NEW

import streamlit as st
from dotenv import load_dotenv

from google import genai
from google.genai import types as gtypes

from openai import OpenAI

from youtube_transcript_api import YouTubeTranscriptApi, NoTranscriptFound


# -----------------------
# ENV & CLIENTS
# -----------------------

load_dotenv()

# Gemini client (google-genai)
gemini_client = genai.Client(
    api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
)

# OpenAI client (GPT-5 family)
openai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# Default models – tweak as needed
DEFAULT_GEMINI_MODEL = "gemini-2.5-pro"
DEFAULT_CHATGPT_MODEL = "gpt-5-mini"   # used for structuring + other GPT work
DEFAULT_FACTCHECK_MODEL = "gpt-5-nano"    # used for fact-checking with web_search and sources extraction

# -----------------------
# SIMPLE LOGIN FOR STREAMLIT
# -----------------------

def require_login() -> bool:
    """
    Very simple username/password login.

    Set these in your environment (e.g. .env):
      APP_USERNAME=yourname
      APP_PASSWORD=supersecret
    """
    # Read credentials from env
    valid_username = (os.environ.get("APP_USERNAME") or "").strip()
    valid_password = (os.environ.get("APP_PASSWORD") or "").strip()

    if not valid_username or not valid_password:
        st.warning(
            "Login is enabled but APP_USERNAME / APP_PASSWORD are not set in the environment. "
            "Set them in your .env or deployment settings."
        )

    # Initialise session state
    if "logged_in" not in st.session_state:
        st.session_state["logged_in"] = False
        st.session_state["username"] = ""

    # If already logged in, show status + logout button
    if st.session_state["logged_in"]:
        with st.sidebar:
            st.success(f"✅ Logged in as {st.session_state['username']}")
            if st.button("Log out"):
                # Clear only auth-related things to avoid nuking datasets if you prefer
                st.session_state["logged_in"] = False
                st.session_state["username"] = ""
                st.rerun()
        return True

    # --- Login form (shown if not logged in) ---
    st.title("🔒 Unlocking Growth – Research Wiz")
    st.subheader("Login required")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    login_btn = st.button("Log in")

    if login_btn:
        if username == valid_username and password == valid_password:
            st.session_state["logged_in"] = True
            st.session_state["username"] = username
            st.success("Logged in successfully. Loading app…")
            st.rerun()
        else:
            st.error("Invalid username or password")

    # Not logged in yet
    return False


# -----------------------
# SMALL UTILS
# -----------------------

def _safe_json_loads(raw: str) -> dict:
    """
    Try to load JSON robustly:
    1) direct json.loads
    2) extract first {...} block and parse
    """
    raw = (raw or "").strip()
    if not raw:
        return {}
    # First try vanilla
    try:
        return json.loads(raw)
    except Exception:
        pass

    # Try to find first JSON object with a simple brace-balance scan
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        candidate = raw[start:end + 1]
        try:
            return json.loads(candidate)
        except Exception:
            pass

    return {}


# -----------------------
# UNLOCKING GROWTH MASTER PROMPT
# -----------------------

UG_MASTER_PROMPT = dedent("""
Here is a dataset/script/research dump. Take only the relevant information and reorganize it into the Unlocking Growth Master Format (v1.2). Do NOT rewrite narration, do NOT create new sentences, do NOT add opinions. Only extract existing information and place it into the correct sections of UG v1.2.

Output must be:
All sections of UG v1.2 in order
English only
Bullet points only
No full VO lines
No summarization — only extraction
One-line descriptors per section
Include every data point from my material
No missing numbers, names, CAPEX/OPEX, players, trends, policies, success stories

If any UG section has no data in my material, leave it intentionally blank with: ‘[No data provided]’

Then start structuring.

Unlocking Growth Master Format v1.2 sections:

Hook
Intro / Positioning
Global Market — Size & Growth
Global Players — Incumbent
Global Players — Emerging
Local Market — Pakistan Today
Pakistan’s Right to Win
Sector Developments (Govt / Industry / Academia)
Success Stories (Proof of Model)
How It Works (Process)
Setup Types (High-Level CAPEX)
High-Level Economics (Unit Economics)
Value Ladder (Raw → Processed → Branded → Export)
Key Unlock
Challenges & Bottlenecks
Who This Is For
Road to $1B (Growth Path)
Closing Call to Action
""").strip()

# Canonical UG section headers for post-processing
UG_SECTION_HEADERS = [
    "Hook",
    "Intro / Positioning",
    "Global Market — Size & Growth",
    "Global Players — Incumbent",
    "Global Players — Emerging",
    "Local Market — Pakistan Today",
    "Pakistan’s Right to Win",
    "Sector Developments (Govt / Industry / Academia)",
    "Success Stories (Proof of Model)",
    "How It Works (Process)",
    "Setup Types (High-Level CAPEX)",
    "High-Level Economics (Unit Economics)",
    "Value Ladder (Raw → Processed → Branded → Export)",
    "Key Unlock",
    "Challenges & Bottlenecks",
    "Who This Is For",
    "Road to $1B (Growth Path)",
    "Closing Call to Action",
]


# -----------------------
# GEMINI: DEEP RESEARCH
# -----------------------

def deep_research_with_gemini(
    topic: str,
    extra_instructions: Optional[str] = None,
    model: str = DEFAULT_GEMINI_MODEL,
    depth_passes: int = 3,
    ug_examples: Optional[List[str]] = None,
) -> str:
    """
    Uses Gemini + Google Search grounding to produce a dense research dump
    for the topic. Multiple 'passes' give broader coverage.

    If ug_examples are provided (extracted UG v1.2 outputs), they are used as
    few-shot guidance for what kind of data is most useful to surface.
    """
    all_passes = []

    # Configure Google Search tool for grounding
    search_tool = gtypes.Tool(google_search=gtypes.GoogleSearch())
    config = gtypes.GenerateContentConfig(
        tools=[search_tool],
        temperature=0.3,
        max_output_tokens=4096,
    )

    examples_blob = ""
    if ug_examples:
        examples_blob = "\n\n---\n\n".join(
            f"EXAMPLE #{i+1} – sample Unlocking Growth v1.2 output:\n\n{ex}"
            for i, ex in enumerate(ug_examples)
        )

    base_prompt = f"""
    You are a desktop research assistant for an investment + industrial strategy show
    called "Unlocking Growth" focused on Pakistan.

    TASK:
    • Do deep, fact-focused, up-to-date research on the following opportunity/sector:
      "{topic}"

    • Use Google Search grounding to pull in the most recent and credible data
      (market reports, government data, industry bodies, multilateral orgs etc).

    • Output a dense, BULLET-POINT data dump only.
    • Avoid opinions and fluff. Focus on:
      - Global market size, growth, CAGR, future projections
      - Key global incumbents and their export numbers
      - Emerging players and their growth unlocks
      - Pakistan: production, exports, imports, consumption trends
      - Government / policy moves (Pakistan + global)
      - Academic / industry developments
      - Success cases and unit economics where available
      - Constraints, bottlenecks, certifications, logistics
      - Any Pakistan-specific comparative advantages or disadvantages

    • Where possible, attach the year with every number.

    FORMAT:
    • Markdown bullet points only
    • No narration, no storytelling – just compressed facts.
    """

    if extra_instructions:
        base_prompt += f"\nEXTRA INSTRUCTIONS FROM PRODUCER:\n{extra_instructions}\n"

    if examples_blob:
        base_prompt += (
            "\n\nThe following are sample final outputs in the Unlocking Growth v1.2 "
            "format for other topics. Use them as guidance for the type and granularity "
            "of data you should prioritise in your research (what sections typically "
            "need numbers, which actors matter, etc.). Do NOT copy their wording; just "
            "let them inform what you look for.\n\n"
            f"{examples_blob}\n"
        )

    for i in range(depth_passes):
        pass_prompt = base_prompt + f"\n\nPASS #{i+1}: Add new facts and angles. Do not repeat earlier bullets."
        response = gemini_client.models.generate_content(
            model=model,
            contents=pass_prompt,
            config=config,
        )
        text = response.text or ""
        all_passes.append(f"# PASS {i+1}\n\n{text.strip()}")

    return "\n\n\n".join(all_passes)


# -----------------------
# YOUTUBE TRANSCRIPTS + GEMINI SUMMARIZATION
# -----------------------

def extract_video_id(url: str) -> Optional[str]:
    """
    Very simple YouTube ID extractor (handles watch?v= and youtu.be).
    """
    import re as _re
    # youtu.be/VIDEOID
    m = _re.search(r"youtu\.be/([^?&]+)", url)
    if m:
        return m.group(1)
    # youtube.com/watch?v=VIDEOID
    m = _re.search(r"v=([^?&]+)", url)
    if m:
        return m.group(1)
    return None


def get_youtube_transcript(video_url: str, languages: Optional[List[str]] = None) -> Optional[str]:
    """
    Fetches the transcript for a YouTube video as plain text.
    Uses youtube_transcript_api under the hood.
    """
    if languages is None:
        languages = ["en", "en-US"]

    video_id = extract_video_id(video_url)
    if not video_id:
        return None

    try:
        transcript = YouTubeTranscriptApi.get_transcript(video_id, languages=languages)
    except NoTranscriptFound:
        return None
    except Exception:
        return None

    text = " ".join(chunk["text"] for chunk in transcript)
    return text.strip() or None


def summarize_video_with_gemini(
    video_url: str,
    transcript_text: str,
    model: str = DEFAULT_GEMINI_MODEL,
) -> str:
    """
    Use Gemini (no need for search here) to turn a transcript into
    a tight factual bullet dump.
    """
    prompt = f"""
    You are helping build a research pack for a show called "Unlocking Growth" about Pakistan.

    Below is a transcript from a YouTube video that is relevant to the topic.
    URL: {video_url}

    TASK:
    • Extract only factual, verifiable information from this transcript.
    • Focus on numbers, policies, players, process steps, constraints,
      CAPEX/OPEX hints, success cases, and anything directly useful for research.
    • Remove all opinions, anecdotes, jokes, filler, and narration style.

    FORMAT:
    • Markdown bullet points only
    • Tag bullets with one of:
      [GLOBAL], [PAKISTAN], [POLICY], [CAPEX], [OPEX],
      [PROCESS], [SUCCESS STORY], [BOTTLENECK], [OTHER]
    • Include year with any number if mentioned.

    TRANSCRIPT:
    \"\"\"{transcript_text[:45000]}\"\"\"  # truncated if huge
    """

    response = gemini_client.models.generate_content(
        model=model,
        contents=prompt,
        config=gtypes.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=3072,
        ),
    )
    return response.text or ""


def process_youtube_links(links_raw: str) -> str:
    """
    Takes a textarea string with newline/comma-separated links,
    fetches transcripts, runs Gemini summarization, and returns one big block.
    """
    if not links_raw.strip():
        return ""

    urls = [
        u.strip()
        for u in links_raw.replace(",", "\n").splitlines()
        if u.strip()
    ]

    all_video_blocks = []
    for url in urls:
        transcript = get_youtube_transcript(url)
        if not transcript:
            all_video_blocks.append(f"## VIDEO: {url}\n\n[No transcript available]\n")
            continue

        summary = summarize_video_with_gemini(url, transcript)
        all_video_blocks.append(f"## VIDEO: {url}\n\n{summary.strip()}\n")

    return "\n\n".join(all_video_blocks)


# -----------------------
# FILE UPLOAD INGESTION (PDF / EXCEL / CSV / TXT, etc.)
# -----------------------

def extract_text_from_uploaded_files(files: List["st.runtime.uploaded_file_manager.UploadedFile"]) -> str:
    """
    Ingests uploaded research docs and turns them into plain text chunks
    that get appended to the research dataset.
    """
    if not files:
        return ""

    from io import BytesIO

    chunks = []

    for uploaded in files:
        raw_bytes = uploaded.read()
        buffer = BytesIO(raw_bytes)
        name = uploaded.name or "uploaded_file"

        suffix = os.path.splitext(name)[1].lower()
        text = ""

        try:
            if suffix == ".pdf":
                try:
                    from pypdf import PdfReader  # type: ignore
                    reader = PdfReader(buffer)
                    pages_text = []
                    for page in reader.pages:
                        pages_text.append(page.extract_text() or "")
                    text = "\n".join(pages_text)
                except ImportError:
                    st.warning("To extract text from PDFs, install `pypdf`.")
            elif suffix in [".xlsx", ".xls", ".csv"]:
                try:
                    import pandas as pd  # type: ignore
                    buffer.seek(0)
                    if suffix == ".csv":
                        df = pd.read_csv(buffer)
                    else:
                        df = pd.read_excel(buffer)
                    text = df.to_csv(index=False)
                except ImportError:
                    st.warning("To extract table data from Excel/CSV, install `pandas`.")
            elif suffix in [".txt", ".md"]:
                text = raw_bytes.decode("utf-8", errors="ignore")
            else:
                # Fallback: attempt direct UTF-8 decode
                text = raw_bytes.decode("utf-8", errors="ignore")
        except Exception as e:
            st.warning(f"Could not extract text from {name}: {e}")

        if text and text.strip():
            chunks.append(f"# FILE: {name}\n\n{text.strip()}")

    return "\n\n\n".join(chunks)


# -----------------------
# GPT-5 MINI: STRUCTURE INTO UG FORMAT (NO FEW-SHOT)
# -----------------------

def structure_with_unlocking_growth(
    dataset: str,
    model: str = DEFAULT_CHATGPT_MODEL,
) -> str:
    """
    Sends the big research dump to an OpenAI chat model with the UG master prompt
    you provided.

    NOTE:
    - Few-shot examples from the UG example PDF are now used to guide the research
      step (Gemini), not the structuring step, so this function is purely
      extraction/structuring.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are an extraction-only structuring engine. "
                "You are NOT allowed to invent any new facts, numbers, or sentences. "
                "Your job is only to copy and relocate data into the Unlocking Growth template."
            ),
        },
        {
            "role": "user",
            "content": UG_MASTER_PROMPT + "\n\n---\n\nDATASET:\n\n" + dataset,
        },
    ]

    response = openai_client.chat.completions.create(
        model=model,
        messages=messages,
    )

    return response.choices[0].message.content


# -----------------------
# FACTCHECKING (NEW) – BACKEND-ONLY DATASET REWRITE
# -----------------------

def factcheck_dataset_with_gpt(
    dataset: str,
    model: str = DEFAULT_FACTCHECK_MODEL,
) -> str:
    """
    Backend-only fact-checking:
    - Uses GPT-5.x Responses API + web_search
    - Verifies quantitative claims in the given text
    - Returns a *rewritten* version of the same text with corrected / updated numbers
    - No JSON, no table; just the corrected text.
    """
    if not dataset.strip():
        return dataset

    prompt = f"""
You are a rigorous quantitative fact-checking engine with live web access.

INPUT:
A block of research notes / bullet points related to an economic / industrial topic.

TASK:
1. For every quantitative claim (numbers, years, %, monetary amounts, volumes, counts):
   - Use credible and recent web sources (official stats, multilaterals, reputable industry reports)
     to verify the claim.
2. If a value is out of date, clearly wrong, or inconsistent with credible sources:
   - Correct the number / year directly in the text.
3. If a claim is unverifiable or likely wrong:
   - Either remove that bullet, OR rewrite it into a nearby, well-verified quantitative statement.
4. Preserve:
   - Overall structure
   - Headings
   - Bullet formatting and section ordering as much as possible.

OUTPUT:
- Return ONLY the corrected text in the same format as the input (plain text / markdown).
- Do NOT add any commentary, explanation, or metadata around it.

TEXT TO FACT-CHECK:

\"\"\"{dataset[:45000]}\"\"\"
""".strip()

    response = openai_client.responses.create(
        model=model,
        input=prompt,
        text={"verbosity": "medium"},
        reasoning={
            "effort": "medium",
            "summary": "auto"
        },
        tools=[
            {
                "type": "web_search",
                "user_location": {
                    "type": "approximate"
                },
                "search_context_size": "medium"
            }
        ],
        store=True,
        include=[
            "reasoning.encrypted_content",
            "web_search_call.action.sources"
        ]
    )

    corrected = ""
    try:
        for item in response.output:
            for content in item.content:
                if getattr(content, "type", None) == "output_text":
                    corrected += str(content.text)
    except Exception:
        # Fallback – if anything goes wrong, return original dataset
        return dataset

    corrected = (corrected or "").strip()
    return corrected or dataset


# -----------------------
# (OLD) FACTCHECK HELPERS – LEFT IN CASE YOU NEED THEM, NOT USED IN PIPELINE
# -----------------------

def extract_quant_facts_with_chatgpt(dataset: str, model: str) -> List[str]:
    """
    (LEGACY – not used in main pipeline now)
    Extract atomic quantitative facts from a dataset using JSON mode.
    Kept for potential debugging / future use.
    """
    system_msg = {
        "role": "system",
        "content": (
            "You extract quantitative factual claims from research notes. "
            "Return a JSON object with a list of SHORT atomic facts. "
            "Only include claims that contain at least one number, date, percentage, "
            "monetary amount, volume, count, or year. "
            "You MUST output valid JSON only."
        ),
    }

    user_msg = {
        "role": "user",
        "content": (
            "From the dataset below, extract up to 80 distinct atomic quantitative facts. "
            "Output STRICT JSON of the form:\n\n"
            "{ \"facts\": [\"fact 1\", \"fact 2\", ...] }\n\n"
            "Do not include any commentary or markdown. Only JSON.\n\n"
            "DATASET:\n" + dataset
        ),
    }

    resp = openai_client.chat.completions.create(
        model=model,
        messages=[system_msg, user_msg],
        response_format={"type": "json_object"},
    )

    raw = resp.choices[0].message.content or ""

    data = _safe_json_loads(raw)
    facts = data.get("facts", []) if isinstance(data, dict) else []

    facts = [str(f).strip() for f in facts if str(f).strip()]

    if not facts:
        regex_facts = re.findall(r"[^.\n]*\d[^.\n]*[.\n]", dataset)
        return [f.strip() for f in regex_facts][:80]

    return facts


# -----------------------
# SOURCE EXTRACTION (NEW: GPT-5-NANO JSON → TABLE/MD)
# -----------------------

def extract_sources_with_gpt(research_dump: str, model: str = DEFAULT_FACTCHECK_MODEL) -> str:
    """
    Use GPT-5-nano to turn the research dump into a structured list of sources,
    then format them as markdown bullets for the Sources box.

    This is more robust than the old free-form Gemini approach, and is designed
    so you can also feed the same JSON into a table if you want.
    """
    if not research_dump.strip():
        return ""

    system_msg = {
        "role": "system",
        "content": (
            "You extract bibliographic sources from research notes. "
            "Return STRICT JSON only, no markdown or commentary."
        ),
    }

    user_msg = {
        "role": "user",
        "content": (
            "From the research notes below, identify 5–15 key sources (reports, "
            "datasets, URLs, official statistics, multilateral orgs, etc.).\n\n"
            "Return STRICT JSON of the form:\n\n"
            "{\n"
            '  \"sources\": [\n'
            '    {\n'
            '      \"name\": \"short human-readable name\",\n'
            '      \"publisher\": \"optional org or institution\",\n'
            '      \"year\": \"optional year as string\",\n'
            '      \"url\": \"optional URL if present or inferable\"\n'
            "    }\n"
            "  ]\n"
            "}\n\n"
            "Do not include any keys other than 'sources', 'name', 'publisher', 'year', 'url'.\n"
            "If you are not sure about a field, omit it.\n\n"
            "RESEARCH NOTES:\n" + research_dump[:30000]
        ),
    }

    resp = openai_client.chat.completions.create(
        model=model,
        messages=[system_msg, user_msg],
        response_format={"type": "json_object"},
    )

    raw = resp.choices[0].message.content or ""
    data = _safe_json_loads(raw)
    if not isinstance(data, dict):
        return ""

    sources = data.get("sources", [])
    if not isinstance(sources, list):
        return ""

    bullets = []
    for s in sources:
        if not isinstance(s, dict):
            continue
        name = str(s.get("name") or "").strip()
        if not name:
            continue
        publisher = str(s.get("publisher") or "").strip()
        year = str(s.get("year") or "").strip()
        url = str(s.get("url") or "").strip()

        label_parts = [name]
        if publisher:
            label_parts.append(publisher)
        if year:
            label_parts.append(year)

        label = " – ".join(label_parts)
        if url:
            bullets.append(f"- [{label}]({url})")
        else:
            bullets.append(f"- {label}")

    return "\n".join(bullets)


# -----------------------
# UG EXAMPLE PDF PARSING (FEW-SHOT FOR GEMINI)
# -----------------------

def extract_ug_examples_from_pdf(
    uploaded_pdf: "st.runtime.uploaded_file_manager.UploadedFile",
    model: str,
) -> List[str]:
    """
    Extract up to 3 Unlocking Growth v1.2 final outputs from a PDF
    and return them as a list of strings (few-shot examples).

    NOTE:
    - This now uses Gemini to parse the PDF text and return JSON,
      so the examples can be used as few-shot guidance for the
      research step (deep_research_with_gemini).
    """
    from io import BytesIO
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError:
        st.warning("To parse UG example PDF, install `pypdf`.")
        return []

    raw_bytes = uploaded_pdf.read()
    buffer = BytesIO(raw_bytes)

    try:
        reader = PdfReader(buffer)
        pages_text = []
        for page in reader.pages:
            pages_text.append(page.extract_text() or "")
        full_text = "\n".join(pages_text)
    except Exception as e:
        st.warning(f"Could not read UG example PDF: {e}")
        return []

    full_text = full_text.strip()
    if not full_text:
        return []

    prompt = """
The text below contains multiple final outputs in the Unlocking Growth v1.2 format
for different topics. Each output is a block containing all the UG sections
(Hook, Intro / Positioning, Global Market — Size & Growth, ... Closing Call to Action).

TASK:
- Identify and extract up to 3 COMPLETE outputs.
- Preserve their formatting (section headings, bulleting, etc.) as plain text.
- Each example should be self-contained and readable on its own.

RETURN STRICT JSON ONLY in this exact shape:

{
  "examples": [
    { "topic": "short topic name 1", "content": "full UG v1.2 output 1" },
    { "topic": "short topic name 2", "content": "full UG v1.2 output 2" }
  ]
}

If you are unsure about topic names, just put a short label like "Example 1".

Do NOT add any commentary or markdown outside of the JSON.

TEXT TO PARSE:
""" + full_text

    response = gemini_client.models.generate_content(
        model=model,
        contents=prompt,
        config=gtypes.GenerateContentConfig(
            temperature=0.1,
            max_output_tokens=4096,
        ),
    )

    raw = response.text or ""
    data = _safe_json_loads(raw)
    if not isinstance(data, dict):
        st.warning("Failed to parse UG examples JSON from the uploaded PDF.")
        return []

    examples = data.get("examples", [])
    contents: List[str] = []
    for ex in examples:
        if not isinstance(ex, dict):
            continue
        content = str(ex.get("content") or "").strip()
        if content:
            contents.append(content)
    return contents[:3]


# -----------------------
# NEW: FILL MISSING UG SECTIONS WITH GEMINI + FACTCHECK
# -----------------------

def _generate_ug_section_with_gemini(
    section_name: str,
    topic: str,
    extra_instructions: Optional[str],
    model: str = DEFAULT_GEMINI_MODEL,
) -> str:
    """
    Given a UG section name and topic, ask Gemini (with web grounding)
    to produce bullet points ONLY for that section.

    IMPORTANT:
    - This prompt explicitly asks Gemini to actively research and find
      concrete data points; not just avoid placeholders.
    """
    search_tool = gtypes.Tool(google_search=gtypes.GoogleSearch())
    config = gtypes.GenerateContentConfig(
        tools=[search_tool],
        temperature=0.3,
        max_output_tokens=1536,
    )

    prompt = f"""
You are a research assistant for an investment and industrial strategy show 
called "Unlocking Growth" focused on Pakistan.

Your task is to fill ONE specific section of the Unlocking Growth v1.2 template.

TOPIC:
"{topic}"

SECTION TO FILL:
"{section_name}"

TASK:
- Actively research and FIND concrete data and facts for this section using up-to-date,
  web-grounded sources (official statistics, multilateral orgs, credible industry reports,
  government documents, etc.).
- Emphasize Pakistan context where relevant, but include global context if important.
- Include quantitative data (market sizes, years, %, export volumes, etc.) whenever available,
  and attach years to numbers when possible.
- Avoid narration or storytelling; keep it as research bullets.
- 3–10 bullets is usually enough.
- Do NOT use the placeholder "[No data provided]" or leave the section empty. If information
  is scarce, still provide the best evidence-backed bullets you can find from the web.

FORMAT:
- Markdown bullet points only
- No headings
- No intro or outro sentences

EXTRA PRODUCER NOTES (may be empty):
{extra_instructions or "None"}
""".strip()

    response = gemini_client.models.generate_content(
        model=model,
        contents=prompt,
        config=config,
    )

    return (response.text or "").strip()


def fill_missing_ug_sections_with_gemini_and_factcheck(
    ug_structured: str,
    topic: str,
    extra_instructions: Optional[str],
    gemini_model: str = DEFAULT_GEMINI_MODEL,
    factcheck_model: str = DEFAULT_FACTCHECK_MODEL,
) -> str:
    """
    After UG structuring, ensure EVERY canonical section is present and filled.

    For each UG section:
    - If the section is missing entirely -> create it and fill via Gemini + factcheck.
    - If the section exists but contains '[No data provided]' -> re-research/fill.
    - If the section exists but its body is empty/whitespace -> re-research/fill.

    At the end, any leftover literal '[No data provided]' strings are stripped
    from the final output as a last safety.
    """
    lines = ug_structured.splitlines()

    # Map of existing section headers to their first line index
    heading_indices: List[tuple[int, str]] = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped in UG_SECTION_HEADERS:
            heading_indices.append((i, stripped))

    new_lines: List[str] = []
    cursor = 0

    # Helper to decide if a section's body is "missing" (empty or only placeholder)
    def section_needs_fill(block_lines: List[str]) -> bool:
        if not block_lines:
            return True
        text = "\n".join(block_lines)
        if "[No data provided]" in text:
            return True
        # Ignore heading line (index 0) for body emptiness check
        body = "\n".join(block_lines[1:]).strip()
        return not bool(body)

    for idx, (start_idx, section_name) in enumerate(heading_indices):
        # Add any content before this section unchanged
        if cursor < start_idx:
            new_lines.extend(lines[cursor:start_idx])

        # Determine end of this section
        if idx + 1 < len(heading_indices):
            end_idx = heading_indices[idx + 1][0]
        else:
            end_idx = len(lines)

        section_block_lines = lines[start_idx:end_idx]

        if not section_needs_fill(section_block_lines):
            # Section already has content and no placeholder
            new_lines.extend(section_block_lines)
        else:
            # Need to (re)fill this section via Gemini + factcheck
            section_bullets = _generate_ug_section_with_gemini(
                section_name=section_name,
                topic=topic,
                extra_instructions=extra_instructions,
                model=gemini_model,
            )

            section_bullets_corrected = factcheck_dataset_with_gpt(
                section_bullets,
                model=factcheck_model,
            )

            # Rebuild this section: heading + spacing + corrected bullets
            new_lines.append(section_block_lines[0])  # heading line
            new_lines.append("")  # spacing
            if section_bullets_corrected.strip():
                new_lines.extend(section_bullets_corrected.strip().splitlines())
            else:
                # If Gemini somehow failed, at least avoid surfacing the old placeholder
                # and leave a soft marker for manual follow-up.
                new_lines.append("- Further research required for this section.")

        cursor = end_idx

    # Any trailing content after last heading
    if cursor < len(lines):
        new_lines.extend(lines[cursor:])

    # Ensure all canonical UG sections exist at least once.
    present_headers = {line.strip() for line in new_lines if line.strip() in UG_SECTION_HEADERS}
    for header in UG_SECTION_HEADERS:
        if header not in present_headers:
            # Append missing section at the end and fill it
            new_lines.append("")  # spacing
            new_lines.append(header)
            new_lines.append("")
            section_bullets = _generate_ug_section_with_gemini(
                section_name=header,
                topic=topic,
                extra_instructions=extra_instructions,
                model=gemini_model,
            )
            section_bullets_corrected = factcheck_dataset_with_gpt(
                section_bullets,
                model=factcheck_model,
            )
            if section_bullets_corrected.strip():
                new_lines.extend(section_bullets_corrected.strip().splitlines())
            else:
                new_lines.append("- Further research required for this section.")

    final_text = "\n".join(new_lines)
    # Final safety: strip any leftover placeholder strings
    final_text = final_text.replace("[No data provided]", "").strip()
    return final_text


# -----------------------
# PIPELINE CALLBACK (FIXES SESSION_STATE ERROR)
# -----------------------

def run_pipeline_callback():
    """
    This runs when the 'Run pipeline' button is clicked.
    All writes to st.session_state that collide with widget keys
    happen here, which is allowed by Streamlit.
    """
    # Read values from session_state
    topic = (st.session_state.get("topic") or "").strip()
    extra_instructions = st.session_state.get("extra_instructions") or ""
    yt_links = st.session_state.get("yt_links") or ""
    uploaded_files = st.session_state.get("uploaded_files")
    gemini_model = st.session_state.get("gemini_model", DEFAULT_GEMINI_MODEL)
    chatgpt_model = st.session_state.get("chatgpt_model", DEFAULT_CHATGPT_MODEL)
    depth = st.session_state.get("depth", 3)
    run_research = st.session_state.get("run_research", True)
    run_factcheck = st.session_state.get("run_factcheck", True)
    run_structuring = st.session_state.get("run_structuring", True)
    run_backfill = st.session_state.get("run_backfill", True)

    # clear previous error
    st.session_state["pipeline_error"] = ""

    if not topic:
        st.session_state["pipeline_error"] = (
            "Please provide a topic/sector for context (even if you skip research)."
        )
        return

    ug_examples: List[str] = []
    ug_example_pdf = st.session_state.get("ug_example_pdf")
    if ug_example_pdf is not None:
        with st.spinner("Parsing UG example PDF for research-style guidance..."):
            ug_examples = extract_ug_examples_from_pdf(ug_example_pdf, model=gemini_model)

    # STEP 1: Deep research & ingestions
    if run_research:
        with st.spinner("Running deep research and ingesting sources..."):
            research_dump = deep_research_with_gemini(
                topic=topic,
                extra_instructions=extra_instructions or None,
                model=gemini_model,
                depth_passes=depth,
                ug_examples=ug_examples or None,
            )

            yt_dump = process_youtube_links(yt_links)
            uploads_text = extract_text_from_uploaded_files(uploaded_files) if uploaded_files else ""

            combined_dataset = "\n\n\n".join(
                part for part in [research_dump, yt_dump, uploads_text] if part and part.strip()
            )

            if not combined_dataset.strip():
                st.session_state["pipeline_error"] = (
                    "No dataset produced – check API keys / YouTube links / uploads."
                )
                return

            # SAFE: inside callback, we can assign to widget-backed state
            st.session_state["research_dataset"] = combined_dataset

            # Update sources from the latest research dump
            with st.spinner("Extracting key sources from research..."):
                # Use GPT-5-nano JSON → markdown bullets for robust source extraction
                st.session_state["sources_md"] = extract_sources_with_gpt(
                    combined_dataset,
                    model=DEFAULT_FACTCHECK_MODEL,
                )

    # STEP 2: Fact-checking
    if run_factcheck:
        base_dataset = (st.session_state.get("research_dataset") or "").strip()
        if not base_dataset:
            st.session_state["pipeline_error"] = (
                "No research dataset available to fact-check. "
                "Either run deep research first or paste a dataset into the "
                "'Research dataset' box."
            )
            return

        with st.spinner("Fact-checking quantitative data with web search (backend only)..."):
            corrected_dataset = factcheck_dataset_with_gpt(
                base_dataset,
                model=DEFAULT_FACTCHECK_MODEL,
            )
            st.session_state["factchecked_dataset"] = corrected_dataset

    # STEP 3: Structuring into UG v1.2
    if run_structuring:
        # Prefer fact-checked dataset if present; otherwise fall back to raw research
        dataset_for_structuring = (
            (st.session_state.get("factchecked_dataset") or "").strip()
            or (st.session_state.get("research_dataset") or "").strip()
        )

        if not dataset_for_structuring:
            st.session_state["pipeline_error"] = (
                "No dataset available to structure. "
                "Run research / fact-checking first or paste a dataset into "
                "one of the boxes above."
            )
            return

        with st.spinner("Structuring dataset into Unlocking Growth v1.2 format..."):
            ug_structured_raw = structure_with_unlocking_growth(
                dataset_for_structuring,
                model=chatgpt_model,
            )

        # Optional STEP 4: Backfill missing sections
        if run_backfill:
            with st.spinner("Filling missing UG sections with fresh research and fact-checking..."):
                ug_structured = fill_missing_ug_sections_with_gemini_and_factcheck(
                    ug_structured=ug_structured_raw,
                    topic=topic,
                    extra_instructions=extra_instructions or "",
                    gemini_model=gemini_model,
                    factcheck_model=DEFAULT_FACTCHECK_MODEL,
                )
        else:
            ug_structured = ug_structured_raw

        st.session_state["ug_structured"] = ug_structured


# -----------------------
# STREAMLIT UI
# -----------------------

def main():
    st.set_page_config(
        page_title="Unlocking Growth – Research Wiz",
        layout="wide",
    )

    # 🔐 Require login before showing the rest of the app
    if not require_login():
        # Stop rendering the rest of the UI until user logs in
        return

    # From here down, your existing UI code is unchanged
    st.title("🔎 Unlocking Growth – Research Wiz")

    # Sidebar config
    with st.sidebar:
        st.header("⚙️ Settings")
        st.text_input("Gemini model", DEFAULT_GEMINI_MODEL, key="gemini_model")
        st.text_input("GPT structuring / extraction model", DEFAULT_CHATGPT_MODEL, key="chatgpt_model")
        st.slider("Research depth passes", 1, 5, 3, key="depth")
        st.caption("More passes = broader, denser research (more tokens).")

        st.markdown("---")
        st.file_uploader(
            "UG example PDF (3 sample final outputs)",
            type=["pdf"],
            accept_multiple_files=False,
            key="ug_example_pdf",
            help=(
                "Optional: upload a PDF containing around 3 final Unlocking Growth v1.2 "
                "outputs for different topics. The tool will use these as style/coverage "
                "examples for the research step."
            ),
        )

        st.markdown("---")
        st.subheader("🔄 Pipeline steps")
        st.checkbox("Run deep research & ingestions", value=True, key="run_research")
        st.checkbox("Run fact-checking on dataset", value=True, key="run_factcheck")
        st.checkbox("Structure into UG v1.2 format", value=True, key="run_structuring")
        st.checkbox("Fill missing UG sections", value=True, key="run_backfill")

    # Initialise session state containers so user can reuse / edit between runs
    if "research_dataset" not in st.session_state:
        st.session_state["research_dataset"] = ""
    if "factchecked_dataset" not in st.session_state:
        st.session_state["factchecked_dataset"] = ""
    if "ug_structured" not in st.session_state:
        st.session_state["ug_structured"] = ""
    if "sources_md" not in st.session_state:
        st.session_state["sources_md"] = ""
    if "pipeline_error" not in st.session_state:
        st.session_state["pipeline_error"] = ""

    # Main inputs
    st.subheader("1️⃣ Define your research brief")

    st.text_input(
        "Topic",
        placeholder="e.g. Pakistan mango pulp processing, Pakistan shrimp farming, Pakistan nutraceuticals",
        key="topic",
    )

    st.text_area(
        "Optional producer notes for research",
        placeholder="e.g. Focus on EU export potential & certifications, ignore pre-2015 data except structural facts.",
        height=100,
        key="extra_instructions",
    )

    st.text_area(
        "YouTube links (newline or comma separated)",
        placeholder="https://www.youtube.com/watch?v=...\nhttps://youtu.be/...",
        height=120,
        key="yt_links",
    )

    st.file_uploader(
        "Upload additional research files (PDF, Excel, CSV, TXT, etc.)",
        type=["pdf", "csv", "xlsx", "xls", "txt", "md"],
        accept_multiple_files=True,
        key="uploaded_files",
        help=(
            "Research PDFs, market reports, Excel sheets, policy docs, etc. "
            "These will be auto-extracted and added to the research dataset when the "
            "deep research step runs."
        ),
    )

    st.markdown("---")
    st.subheader("2️⃣ Final Unlocking Growth structured output")

    st.caption(
        "Only the final UG v1.2 structure is shown here. "
        "Intermediate datasets (raw research, fact-checked research) are kept in memory "
        "and are available as downloads below."
    )

    # Only show the final structured UG output in the UI
    if (st.session_state.get("ug_structured") or "").strip():
        st.text_area(
            "Final UG v1.2 structured output",
            key="ug_structured",
            height=360,
        )
    else:
        st.info("Run the pipeline to generate the final UG v1.2 structured output.")

    st.markdown("---")
    st.button("🚀 Run selected pipeline steps", on_click=run_pipeline_callback)

    # Show pipeline errors (from callback)
    if st.session_state.get("pipeline_error"):
        st.error(st.session_state["pipeline_error"])

    # Display downloads & sources based on current session state
    st.markdown("---")
    st.subheader("3️⃣ Download datasets")

    if (st.session_state.get("research_dataset") or "").strip():
        st.download_button(
            label="💾 Download raw research (TXT)",
            data=st.session_state["research_dataset"],
            file_name=f"unlocking_growth_research_{(st.session_state.get('topic') or 'topic').replace(' ', '_')}.txt",
            mime="text/plain",
        )

    if (st.session_state.get("factchecked_dataset") or "").strip():
        st.download_button(
            label="💾 Download fact-checked research (TXT)",
            data=st.session_state["factchecked_dataset"],
            file_name=f"unlocking_growth_research_factchecked_{(st.session_state.get('topic') or 'topic').replace(' ', '_')}.txt",
            mime="text/plain",
        )

    if (st.session_state.get("ug_structured") or "").strip():
        st.download_button(
            label="💾 Download UG structure (TXT)",
            data=st.session_state["ug_structured"],
            file_name=f"unlocking_growth_UGv1_2_{(st.session_state.get('topic') or 'topic').replace(' ', '_')}.txt",
            mime="text/plain",
        )

    # Sources / citations box (links to all the sources used)
    st.markdown("---")
    st.subheader("4️⃣ Sources & citations from this research run")
    st.caption(
        "This box lists the key reports, datasets and URLs inferred from the research dump. "
        "These stay in sync with the latest deep research step."
    )

    if (st.session_state.get("sources_md") or "").strip():
        with st.expander("View sources and links", expanded=True):
            st.markdown(st.session_state["sources_md"])
    else:
        st.info("No sources extracted yet. Run the deep research step to populate this box.")


if __name__ == "__main__":
    main()
