import json
import requests
import streamlit as st
import urllib.parse


# =====================================================
# CONFIG
# =====================================================

ENSEMBLE_API_URL = "http://localhost:8000/predict_ensemble"
OLLAMA_URL = "http://localhost:11434/api/generate"
LLAMA_MODEL = "llama3:latest"

   # change if you use a different model name


# =====================================================
# HELPER: Call Ensemble
# =====================================================

def call_ensemble_api(text: str):
    try:
        resp = requests.post(ENSEMBLE_API_URL, json={"text": text}, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        return {"error": str(e)}
    
def fetch_wikipedia_evidence(query: str, max_chars: int = 2000) -> str:
    """
    Reliable Wikipedia retriever:
    - Includes required User-Agent header (fixes 403 errors)
    - Uses MediaWiki search + REST summary API
    - Returns concatenated extracts (cut to max_chars)
    """
    HEADERS = {
        "User-Agent": "FakeNewsChecker/1.0 (https://localhost)"
    }

    try:
        # 1) Search for relevant pages
        search_url = "https://en.wikipedia.org/w/api.php"
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "srlimit": 3,
        }

        r = requests.get(search_url, params=params, headers=HEADERS, timeout=10)
        r.raise_for_status()
        data = r.json()
        pages = data.get("query", {}).get("search", [])

        snippets = []

        # 2) For each page, get a summary
        for page in pages:
            title = page["title"]

            summary_url = (
                "https://en.wikipedia.org/api/rest_v1/page/summary/"
                + urllib.parse.quote(title)
            )

            rs = requests.get(summary_url, headers=HEADERS, timeout=10)

            if rs.status_code == 200:
                js = rs.json()
                extract = js.get("extract")
                if extract:
                    snippets.append(extract)

            # Stop when enough text is gathered
            if sum(len(s) for s in snippets) >= max_chars:
                break

        if not snippets:
            return ""

        return ("\n\n".join(snippets))[:max_chars]

    except Exception as e:
        return f"(Error fetching external evidence: {e})"




# =====================================================
# HELPER: LLaMA Explanation (Ollama REST API)
# =====================================================

def llama_explanation(text: str, ensemble: dict) -> str:
    """
    Generate a fact-check style explanation using:
    - External evidence from Wikipedia
    - Local LLaMA via Ollama

    It tries to:
      - Say SUPPORTED / CONTRADICTED / NOT CLEAR
      - Mention concrete facts (dates, counts) from evidence
      - Avoid hallucinating when evidence is missing
    """
    # If ensemble itself failed
    if "error" in ensemble:
        return f"(Could not explain because ensemble failed: {ensemble['error']})"

    # 1) Get external evidence
    evidence = fetch_wikipedia_evidence(text)

    # Decide evidence note
    if not evidence or evidence.startswith("(Error"):
        evidence_note = "No reliable external evidence could be fetched."
    else:
        evidence_note = "External evidence was successfully fetched from Wikipedia."

    # Compact system summary for the LLM
    summary = {
        "ensemble_label": ensemble.get("ensemble_label"),
        "domain": ensemble.get("domain"),
        "model_votes": [
            {
                "system": s.get("system"),
                "label": s.get("label_name"),
            }
            for s in (ensemble.get("per_system") or [])
        ],
    }

    prompt = f"""
You are an advanced REAL-WORLD fact-checking AI system.

Your tasks are:
1. **First line must be exactly one of**:
   - SUPPORTED
   - CONTRADICTED
   - NOT CLEAR

2. Then provide a factual explanation based ONLY on:
   - The external evidence text below (Wikipedia summaries, which may be partial)
   - Your general factual world knowledge, but do not contradict the evidence.

3. If the evidence mentions:
   - dates
   - casualty numbers
   - award counts (like Ballon d'Or)
   - event details
   you MUST include these numbers explicitly in your explanation.

4. If evidence clearly contradicts the user's claim, clearly say that the claim is inaccurate
   and provide the correction with the numbers/dates from evidence.

5. If evidence is missing, weak, or unrelated, say that it CANNOT be confidently verified
   and classify as NOT CLEAR.

USER STATEMENT:
\"\"\"{text}\"\"\"

SYSTEM CLASSIFICATION SUMMARY:
{json.dumps(summary, indent=2)}

EXTERNAL EVIDENCE (from Wikipedia, may be partial or outdated):
\"\"\"{evidence if evidence else "NO EVIDENCE"}\"\"\"

Now:
- First output the label (SUPPORTED / CONTRADICTED / NOT CLEAR) on its own line.
- Then write 4–7 simple sentences explaining your reasoning for a normal, non-technical user.
- Do not show JSON or code. Do not mention probabilities.
"""

    try:
        r = requests.post(
            OLLAMA_URL,
            json={
                "model": LLAMA_MODEL,   # e.g. "llama3:latest"
                "prompt": prompt,
                "stream": False,
            },
            timeout=120,
        )

        if r.status_code != 200:
            return f"(LLaMA HTTP {r.status_code}: {r.text})"

        data = r.json()
        text_out = (data.get("response") or "").strip()
        if not text_out:
            return "(LLaMA did not return any text.)"

        # Attach a note clarifying evidence status
        return text_out + f"\n\n_{evidence_note}_"

    except Exception as e:
        return f"(LLaMA error while calling API: {e})"


# =====================================================
# STREAMLIT UI (Chat-style, minimal)
# =====================================================

st.set_page_config(page_title="Fake News Detector", page_icon="🧠", layout="wide")

# --- Minimal CSS for chat look, but no big white bars / tables ---
st.markdown("""
<style>
body { background-color: #111827; color: #e5e7eb; }
.chat-container { max-width: 900px; margin: 0 auto; }
.chat-user {
    background-color: #0f766e; color: white;
    padding: 10px 14px; border-radius: 18px;
    margin: 8px 0; max-width: 70%; margin-left: auto;
}
.chat-bot {
    background-color: #111827; color: #e5e7eb;
    padding: 0; border-radius: 18px;
    margin: 8px 0; max-width: 90%; margin-right: auto;
}
.card {
    background: #020617;
    border-radius: 14px;
    padding: 14px 16px;
    margin-top: 8px;
    border: 1px solid #1f2937;
}
.badge-real {
    background: #22c55e; color: white;
    padding: 4px 10px; border-radius: 999px;
    font-weight: 600; font-size: 0.85rem;
}
.badge-fake {
    background: #ef4444; color: white;
    padding: 4px 10px; border-radius: 999px;
    font-weight: 600; font-size: 0.85rem;
}
.badge-domain {
    background: #0ea5e9; color: white;
    padding: 4px 10px; border-radius: 999px;
    font-weight: 500; font-size: 0.8rem;
    margin-left: 6px;
}
.small-text { font-size: 0.85rem; color: #9ca3af; }
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("🧠 Fake News Detector")
    st.markdown("This app combines three expert models:")
    st.markdown("- LIAR → political claims")
    st.markdown("- FEVER → fact-check style")
    st.markdown("- FNN → general news articles")
    st.markdown("---")
    st.markdown("The interface is simplified for lay-men users.")

# Chat history
if "history" not in st.session_state:
    st.session_state.history = []

st.markdown('<div class="chat-container">', unsafe_allow_html=True)
st.markdown("### Fake News Checker")

# Input box
with st.form("msg_form", clear_on_submit=True):
    user_input = st.text_area(
        "Type a statement or news snippet:",
        height=80,
        placeholder="e.g. The government has permanently banned the use of solar power..."
    )
    submitted = st.form_submit_button("Check")

if submitted and user_input.strip():
    text = user_input.strip()
    ensemble = call_ensemble_api(text)

    if "error" in ensemble:
        explanation = f"(Backend error: {ensemble['error']})"
    else:
        explanation = llama_explanation(text, ensemble)

    st.session_state.history.append({
        "user": text,
        "ensemble": ensemble,
        "explanation": explanation,
    })

# --- Render chat history ---
for msg in st.session_state.history:
    # USER message
    st.markdown(f"<div class='chat-user'>{msg['user']}</div>", unsafe_allow_html=True)

    # BOT bubble
    st.markdown("<div class='chat-bot'>", unsafe_allow_html=True)

    e = msg["ensemble"]
    if "error" in e:
        # Just show the error card
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("⚠️ Could not classify this statement.", unsafe_allow_html=True)
        st.markdown(f"<p class='small-text'>{e['error']}</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        # -------- Card 1: Simple decision (NO probabilities, NO table) --------
        label = e.get("ensemble_label", "unknown")
        domain = e.get("domain", "unknown")
        prob_real = float(e.get("ensemble_prob_real", 0.5))

        # turn prob into a qualitative confidence word
        if label == "real":
            conf_score = prob_real
        else:
            conf_score = 1.0 - prob_real

        if conf_score >= 0.8:
            conf_word = "very high"
        elif conf_score >= 0.6:
            conf_word = "high"
        elif conf_score >= 0.5:
            conf_word = "medium"
        else:
            conf_word = "low"

        badge_cls = "badge-real" if label == "real" else "badge-fake"
        label_text = "REAL" if label == "real" else "FAKE"

        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown(
            f"<span class='{badge_cls}'>{label_text}</span>"
            f"<span class='badge-domain'>{domain.replace('_', ' ')}</span>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<p class='small-text'>The system thinks this statement is "
            f"<b>{label_text}</b> with <b>{conf_word}</b> confidence.</p>",
            unsafe_allow_html=True,
        )

        # small plain-language summary of models (no numbers)
        per_system = e.get("per_system", []) or []
        if per_system:
            pieces = []
            for s in per_system:
                name = s.get("system", "").upper()
                lbl = s.get("label_name", "").upper()
                pieces.append(f"{name}: {lbl}")
            summary = "; ".join(pieces)
            st.markdown(
                f"<p class='small-text'>Model votes → {summary}</p>",
                unsafe_allow_html=True,
            )

        st.markdown("</div>", unsafe_allow_html=True)

        # -------- Card 2: LLaMA explanation (always some text) --------
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("#### 🤖 LLaMA Explanation")
        expl = msg.get("explanation") or "_No explanation was generated._"
        st.markdown(expl)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)  # close bot bubble

st.markdown("</div>", unsafe_allow_html=True)  # close container
