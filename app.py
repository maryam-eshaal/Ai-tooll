import base64
import difflib
import html
import io
import json
import os
import random
import re
import tempfile
import textwrap
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import requests
import streamlit as st
import streamlit.components.v1 as components
from openai import OpenAI

st.set_page_config(page_title="AI Learning Studio", page_icon="🎓", layout="wide")

st.markdown(
    """
<style>
.hero{padding:3rem 2rem;border-radius:24px;background:linear-gradient(135deg,#6366f1,#8b5cf6 50%,#ec4899);
      color:white;text-align:center;margin-bottom:1.5rem}
.hero h1{font-size:3rem;margin:0 0 .5rem 0;color:white}
.hero p{font-size:1.2rem;opacity:.95;margin:0}
.card{padding:1.1rem;border-radius:16px;background:rgba(99,102,241,.08);
      border:1px solid rgba(99,102,241,.25);min-height:120px;margin-bottom:1rem}
.card h4{margin:0 0 .3rem 0}
.flash{padding:2.5rem 1.5rem;border-radius:20px;text-align:center;font-size:1.4rem;min-height:190px;
       display:flex;align-items:center;justify-content:center;margin-bottom:1rem}
.front{background:linear-gradient(135deg,#e0e7ff,#fae8ff);color:#1e1b4b}
.back{background:linear-gradient(135deg,#dcfce7,#cffafe);color:#052e16}
</style>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# State & settings
# ----------------------------------------------------------------------------
DEFAULTS = {
    "started": False, "text": "", "fname": None, "out": {},
    "quiz_answers": None, "quiz_round": 0, "confetti_round": -1,
    "card_i": 0, "flipped": False, "edit_result": None,
}
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)


def secret(name):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name, "")


with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input("OpenAI API key", type="password", value=secret("OPENAI_API_KEY"))
    model = st.selectbox("Text model", ["gpt-4o-mini", "gpt-4.1-mini", "gpt-4o", "gpt-4.1"])
    replicate_token = st.text_input("Replicate token (only for FLUX)", type="password",
                                    value=secret("REPLICATE_API_TOKEN"))
    st.subheader("Voices")
    voice_n = st.selectbox("Narrator voice", ["alloy", "nova", "onyx", "echo", "shimmer", "fable"])
    voice_a = st.selectbox("Podcast host A (Alex)", ["onyx", "echo", "alloy", "fable"])
    voice_b = st.selectbox("Podcast host B (Sam)", ["nova", "shimmer", "alloy", "fable"])
    if st.session_state.started and st.button("🏠 Back to welcome screen"):
        st.session_state.started = False
        st.rerun()


def get_client():
    if not api_key:
        st.warning("Please enter your OpenAI API key in the sidebar.")
        st.stop()
    return OpenAI(api_key=api_key)


# ----------------------------------------------------------------------------
# AI helpers
# ----------------------------------------------------------------------------
def ask_json(system, user, temperature=0.4):
    r = get_client().chat.completions.create(
        model=model, temperature=temperature, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    return json.loads(r.choices[0].message.content)


def ask_text(system, user, temperature=0.5):
    r = get_client().chat.completions.create(
        model=model, temperature=temperature,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    return r.choices[0].message.content.strip()


def split_text(text, limit=3500):
    sentences = re.split(r"(?<=[.!?])\s+", text)
    parts, cur = [], ""
    for s in sentences:
        while len(s) > limit:
            if cur:
                parts.append(cur)
                cur = ""
            parts.append(s[:limit])
            s = s[limit:]
        if len(cur) + len(s) + 1 > limit and cur:
            parts.append(cur)
            cur = s
        else:
            cur = (cur + " " + s).strip()
    if cur:
        parts.append(cur)
    return parts


def tts(c, text, voice):
    data = b""
    for part in split_text(text):
        r = c.audio.speech.create(model="tts-1", voice=voice, input=part)
        data += r.content
    return data


def transcribe(c, name, data):
    if len(data) > 25 * 1024 * 1024:
        raise ValueError("Whisper accepts files up to 25 MB. Please upload a smaller file.")
    r = c.audio.transcriptions.create(model="whisper-1", file=(name, data))
    return r.text


# ----------------------------------------------------------------------------
# File reading / editing
# ----------------------------------------------------------------------------
def set_runs_text(runs, new):
    """Change only the characters that differ, keeping each run's formatting."""
    texts = [r.text for r in runs]
    if not runs:
        return
    old = "".join(texts)
    ops = [o for o in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes()
           if o[0] != "equal"]
    for tag, i1, i2, j1, j2 in reversed(ops):
        ins = new[j1:j2]
        starts, p = [], 0
        for t in texts:
            starts.append(p)
            p += len(t)
        lens = [len(t) for t in texts]
        for k in range(len(texts)):
            s, e = starts[k], starts[k] + lens[k]
            a, b = max(i1, s), min(i2, e)
            if a < b:
                texts[k] = texts[k][: a - s] + texts[k][b - s:]
        if ins:
            target = None
            for k in range(len(texts)):
                s, e = starts[k], starts[k] + lens[k]
                if i2 > i1 and s <= i1 < e:
                    target = k
                    break
                if i2 == i1 and s < i1 <= e:
                    target = k
                    break
            if target is None:
                target = 0
                for k in range(len(texts)):
                    if lens[k] > 0:
                        target = k
                        break
            off = max(0, min(i1 - starts[target], len(texts[target])))
            texts[target] = texts[target][:off] + ins + texts[target][off:]
    for r, t in zip(runs, texts):
        if r.text != t:
            r.text = t


def load_units(name, data):
    ext = name.lower().rsplit(".", 1)[-1]
    if ext == "docx":
        from docx import Document
        from docx.oxml.ns import qn
        from docx.text.paragraph import Paragraph
        doc = Document(io.BytesIO(data))
        paras = [Paragraph(p, doc._body) for p in doc.element.body.iter(qn("w:p"))]
        return {"kind": "docx", "obj": doc, "units": paras}
    if ext == "pptx":
        from pptx import Presentation
        prs = Presentation(io.BytesIO(data))
        out = []

        def walk(sh):
            if hasattr(sh, "shapes"):
                for s in sh.shapes:
                    walk(s)
            if getattr(sh, "has_text_frame", False) and sh.has_text_frame:
                out.extend(sh.text_frame.paragraphs)
            if getattr(sh, "has_table", False) and sh.has_table:
                for row in sh.table.rows:
                    for cell in row.cells:
                        out.extend(cell.text_frame.paragraphs)

        for slide in prs.slides:
            for sh in slide.shapes:
                walk(sh)
        return {"kind": "pptx", "obj": prs, "units": out}
    text = data.decode("utf-8")
    crlf = "\r\n" in text
    lines = text.split("\n")
    if crlf:
        lines = [l[:-1] if l.endswith("\r") else l for l in lines]
    return {"kind": "text", "obj": None, "units": lines, "crlf": crlf}


def unit_texts(f):
    if f["kind"] == "text":
        return f["units"]
    return ["".join(r.text for r in p.runs) for p in f["units"]]


def save_file(f):
    if f["kind"] == "text":
        return ("\r\n" if f["crlf"] else "\n").join(f["units"]).encode("utf-8")
    buf = io.BytesIO()
    f["obj"].save(buf)
    return buf.getvalue()


EDIT_SYS = (
    "You are a precise file editor. You receive numbered text units as JSON and one instruction. "
    "Return ONLY the units that must change to follow the instruction literally. "
    "Change only the exact words or parts the instruction targets and copy every other character of that "
    "unit unchanged (spacing, punctuation, capitalization). Do NOT fix typos, grammar, style or anything "
    "else that was not requested. Units that need no change must be omitted. "
    'Respond with JSON only: {"edits":[{"id":<int>,"text":"<full new text of that unit>"}]}'
)


def run_edit(f, instruction):
    texts = unit_texts(f)
    idx = [i for i, t in enumerate(texts) if t.strip()]
    batches, cur, size = [], [], 0
    for i in idx:
        if size + len(texts[i]) > 8000 and cur:
            batches.append(cur)
            cur, size = [], 0
        cur.append(i)
        size += len(texts[i]) + 20
    if cur:
        batches.append(cur)
    changes = []
    bar = st.progress(0.0, "Editing...")
    for n, b in enumerate(batches):
        payload = json.dumps([{"id": i, "text": texts[i]} for i in b], ensure_ascii=False)
        data = ask_json(EDIT_SYS, f"INSTRUCTION:\n{instruction}\n\nUNITS:\n{payload}", temperature=0)
        for e in data.get("edits", []):
            try:
                i = int(e["id"])
            except Exception:
                continue
            new = e.get("text")
            if i in b and isinstance(new, str) and new != texts[i]:
                changes.append((i, texts[i], new))
        bar.progress((n + 1) / len(batches), f"Editing... {n + 1}/{len(batches)}")
    bar.empty()
    for i, _old, new in changes:
        if f["kind"] == "text":
            f["units"][i] = new
        else:
            set_runs_text(f["units"][i].runs, new)
    return changes


def extract_text(c, up):
    name, data = up.name, up.getvalue()
    ext = name.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    if ext in ("docx", "pptx"):
        return "\n".join(t for t in unit_texts(load_units(name, data)) if t.strip())
    if ext in ("mp3", "wav", "m4a", "mp4", "webm", "mpeg", "mpga", "ogg"):
        return transcribe(c, name, data)
    return data.decode("utf-8", errors="replace")


# ----------------------------------------------------------------------------
# Quiz / confetti
# ----------------------------------------------------------------------------
QUOTES = [
    "Success is the sum of small efforts repeated day in and day out. — Robert Collier",
    "It does not matter how slowly you go as long as you do not stop. — Confucius",
    "Failure is simply the opportunity to begin again, this time more intelligently. — Henry Ford",
    "The expert in anything was once a beginner. — Helen Hayes",
    "Don't watch the clock; do what it does. Keep going. — Sam Levenson",
    "Fall seven times, stand up eight. — Japanese proverb",
    "Mistakes are proof that you are trying.",
    "Every master was once a disaster. Keep learning!",
]


def confetti():
    components.html(
        """
<script>
(function(){
  var P = window.parent, D = P.document;
  function fire(){
    var end = Date.now() + 3500;
    (function f(){
      P.confetti({particleCount:7,angle:60,spread:70,origin:{x:0,y:0.8}});
      P.confetti({particleCount:7,angle:120,spread:70,origin:{x:1,y:0.8}});
      if (Date.now() < end) P.requestAnimationFrame(f);
    })();
  }
  if (P.confetti) { fire(); }
  else {
    var s = D.createElement('script');
    s.src = 'https://cdn.jsdelivr.net/npm/canvas-confetti@1.9.3/dist/confetti.browser.min.js';
    s.onload = fire;
    D.head.appendChild(s);
  }
})();
</script>
""",
        height=0,
    )


def render_quiz(qs):
    rnd = st.session_state.quiz_round
    if st.session_state.quiz_answers is None:
        with st.form(f"quiz_form_{rnd}"):
            answers = []
            for i, q in enumerate(qs):
                answers.append(st.radio(f"{i + 1}. {q['question']}", q["options"], index=None,
                                        key=f"q{rnd}_{i}"))
            if st.form_submit_button("✅ Submit answers", type="primary"):
                st.session_state.quiz_answers = answers
                st.rerun()
        return
    answers = st.session_state.quiz_answers
    score = sum(1 for i, q in enumerate(qs) if answers[i] == q["options"][q["answer"]])
    pct = score / len(qs)
    st.subheader(f"Your score: {score}/{len(qs)} ({pct:.0%})")
    if pct >= 0.6:
        st.success("🎉 Congratulations! You passed the quiz. Great work!")
        if st.session_state.confetti_round != rnd:
            st.session_state.confetti_round = rnd
            confetti()
    else:
        st.warning("💪 " + random.choice(QUOTES))
        st.caption("Review the answers below and try again. You can do it!")
    for i, q in enumerate(qs):
        correct = q["options"][q["answer"]]
        chosen = answers[i]
        st.markdown(f"**{i + 1}. {q['question']}**")
        if chosen == correct:
            st.success(f"✅ {chosen}")
        else:
            st.error(f"❌ Your answer: {chosen if chosen else 'No answer'}")
            st.success(f"✔ Correct answer: {correct}")
        if q.get("explanation"):
            st.caption(f"💡 {q['explanation']}")
    if st.button("🔄 Retake quiz"):
        st.session_state.quiz_answers = None
        st.session_state.quiz_round += 1
        st.rerun()


# ----------------------------------------------------------------------------
# Mind map, images, video
# ----------------------------------------------------------------------------
def mindmap_dot(tree):
    colors = ["#c7d2fe", "#fbcfe8", "#bbf7d0", "#fde68a", "#bae6fd"]
    lines = ["digraph G {", "rankdir=LR;",
             'node [shape=box, style="rounded,filled", fontname="Helvetica", color="#6366f1"];']
    counter = [0]

    def esc(s):
        return str(s).replace("\\", " ").replace('"', "'")

    def walk(node, depth, parent):
        nid = f"n{counter[0]}"
        counter[0] += 1
        lines.append(f'{nid} [label="{esc(node.get("topic", ""))}", fillcolor="{colors[min(depth, 4)]}"];')
        if parent:
            lines.append(f"{parent} -> {nid};")
        for ch in node.get("children", []) or []:
            walk(ch, depth + 1, nid)

    walk(tree, 0, None)
    lines.append("}")
    return "\n".join(lines)


W, H = 1280, 720


@lru_cache(maxsize=None)
def get_font(size):
    from PIL import ImageFont
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf"]:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def make_frame(img_bytes, title, bullets):
    from PIL import Image, ImageDraw, ImageOps
    base = None
    if img_bytes:
        try:
            base = ImageOps.fit(Image.open(io.BytesIO(img_bytes)).convert("RGB"), (W, H))
        except Exception:
            base = None
    if base is None:
        base = Image.new("RGB", (W, H), (30, 27, 75))
    overlay = Image.new("RGBA", (W, H), (10, 10, 40, 165))
    base = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    d = ImageDraw.Draw(base)
    y = 60
    for line in textwrap.wrap(str(title), 30)[:2]:
        d.text((70, y), line, font=get_font(56), fill="white")
        y += 72
    y += 20
    for b in (bullets or [])[:5]:
        for j, line in enumerate(textwrap.wrap(str(b), 56)[:2]):
            d.text((90, y), ("• " if j == 0 else "   ") + line, font=get_font(34), fill=(230, 230, 255))
            y += 46
        y += 10
    return base


def gen_image(c, prompt, provider):
    if provider.startswith("None") or not prompt:
        return None
    prompt = "Clean, colorful educational illustration, no text or letters: " + prompt
    try:
        if provider.startswith("GPT"):
            r = c.images.generate(model="gpt-image-1", prompt=prompt, size="1536x1024", quality="low")
            return base64.b64decode(r.data[0].b64_json)
        import replicate
        os.environ["REPLICATE_API_TOKEN"] = replicate_token
        out = replicate.run("black-forest-labs/flux-schnell",
                            input={"prompt": prompt, "aspect_ratio": "16:9", "output_format": "png"})
        item = out[0] if isinstance(out, (list, tuple)) else out
        return item.read() if hasattr(item, "read") else requests.get(str(item), timeout=60).content
    except Exception as e:
        st.warning(f"Image generation failed, using a plain slide instead: {str(e)[:150]}")
        return None


def build_video(c, slides, provider, bar):
    import numpy as np
    from moviepy.editor import AudioFileClip, ImageClip, concatenate_videoclips
    tmp = tempfile.mkdtemp()
    clips = []
    for k, s in enumerate(slides):
        bar.progress((k + 0.2) / len(slides), f"Building slide {k + 1}/{len(slides)}...")
        img = gen_image(c, s.get("image_prompt", ""), provider)
        frame = make_frame(img, s.get("title", ""), s.get("bullets", []))
        ap = os.path.join(tmp, f"a{k}.mp3")
        with open(ap, "wb") as fh:
            fh.write(tts(c, s.get("narration") or s.get("title", ""), voice_n))
        ac = AudioFileClip(ap)
        clips.append(ImageClip(np.array(frame)).set_duration(ac.duration).set_audio(ac))
    bar.progress(0.95, "Rendering video...")
    out = os.path.join(tmp, "summary.mp4")
    final = concatenate_videoclips(clips, method="compose")
    final.write_videofile(out, fps=5, codec="libx264", audio_codec="aac", preset="ultrafast",
                          ffmpeg_params=["-pix_fmt", "yuv420p"], logger=None,
                          temp_audiofile=os.path.join(tmp, "tmp_audio.m4a"))
    with open(out, "rb") as fh:
        return fh.read()


# ----------------------------------------------------------------------------
# YouTube -> podcast
# ----------------------------------------------------------------------------
def youtube_text(c, url):
    m = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})", url)
    if not m:
        raise ValueError("Could not find a video ID in that URL.")
    vid = m.group(1)
    err1 = ""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        api = YouTubeTranscriptApi()
        try:
            snippets = api.fetch(vid, languages=["en"])
        except Exception:
            snippets = next(iter(api.list(vid))).fetch()
        return " ".join(s.text for s in snippets)
    except Exception as e:
        err1 = str(e)[:200]
    try:
        import yt_dlp
        d = tempfile.mkdtemp()
        opts = {"format": "worstaudio[filesize<24M]/worstaudio", "outtmpl": os.path.join(d, "a.%(ext)s"),
                "quiet": True}
        with yt_dlp.YoutubeDL(opts) as y:
            y.download([url])
        path = os.path.join(d, os.listdir(d)[0])
        with open(path, "rb") as fh:
            return transcribe(c, os.path.basename(path), fh.read())
    except Exception as e2:
        raise RuntimeError(f"Could not get the video text. Captions: {err1} | Audio fallback: {str(e2)[:200]}")


def make_podcast(c, transcript, minutes, bar):
    chunks = [transcript[i:i + 12000] for i in range(0, len(transcript), 12000)] or [transcript]

    def summarize(ch):
        return ask_text(
            "You write detailed, faithful study notes.",
            "Write detailed notes (200-300 words) for this part of a video transcript. Keep every key idea, "
            "example, name, number and conclusion, in order.\n\n" + ch, temperature=0.2)

    bar.progress(0.05, f"Reading the video ({len(chunks)} parts)...")
    with ThreadPoolExecutor(4) as ex:
        notes = list(ex.map(summarize, chunks))
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", "\n".join(notes)) if s.strip()]
    n_parts = max(5, round(minutes / 2))
    words_per_part = int(minutes * 150 / n_parts)
    step = len(sentences) / n_parts
    system = (
        "You write lively, natural two-host podcast scripts. Hosts: Alex (A) and Sam (B). They explain a "
        "video to listeners who have not seen it. Conversational, curious, with examples and friendly banter, "
        "but accurate to the notes; never invent facts. Each line is 1-4 sentences. Respond with JSON only: "
        '{"lines":[{"speaker":"A","text":"..."},{"speaker":"B","text":"..."}]}'
    )
    lines = []
    for i in range(n_parts):
        bar.progress(0.15 + 0.35 * i / n_parts, f"Writing script part {i + 1}/{n_parts}...")
        section = " ".join(sentences[int(i * step): int((i + 1) * step)])
        prev = "\n".join(f"{l['speaker']}: {l['text']}" for l in lines[-3:])
        intro = ("Start with a warm welcome and introduce the video topic." if i == 0
                 else "Continue naturally; do not re-introduce the show.")
        outro = ("End with a short recap and a friendly goodbye." if i == n_parts - 1
                 else "Do not wrap up yet.")
        user = (f"Podcast part {i + 1} of {n_parts}. Target about {words_per_part} words. {intro} {outro}\n\n"
                f"Previous lines:\n{prev}\n\nNOTES TO COVER:\n{section}")
        data = ask_json(system, user, temperature=0.7)
        for l in data.get("lines", []):
            if isinstance(l, dict) and l.get("text"):
                lines.append({"speaker": "B" if str(l.get("speaker", "A")).upper() == "B" else "A",
                              "text": str(l["text"])})
    bar.progress(0.55, f"Recording {len(lines)} lines with two AI voices...")

    def speak(l):
        return tts(c, l["text"], voice_a if l["speaker"] == "A" else voice_b)

    with ThreadPoolExecutor(4) as ex:
        parts = list(ex.map(speak, lines))
    words = sum(len(l["text"].split()) for l in lines)
    return lines, b"".join(parts), words


# ----------------------------------------------------------------------------
# Welcome screen
# ----------------------------------------------------------------------------
if not st.session_state.started:
    st.markdown(
        '<div class="hero"><h1>🎓 AI Learning Studio</h1>'
        "<p>Turn any file or YouTube video into quizzes, flashcards, mind maps, audio, video and podcasts.</p></div>",
        unsafe_allow_html=True,
    )
    feats = [
        ("📝", "Quizzes", "Red and green feedback, confetti when you pass"),
        ("🗂️", "Flashcards", "Flip through key ideas"),
        ("🧠", "Mind Maps", "See how concepts connect"),
        ("📊", "Graphs", "Charts from your material"),
        ("🔊", "Audio", "Listen to a spoken summary"),
        ("🎬", "Video Summaries", "Narrated slides with AI images"),
        ("🎙️", "YouTube Podcasts", "Two AI hosts explain a full video"),
        ("✏️", "Exact File Edits", "Edit files without touching anything else"),
    ]
    for row in (feats[:4], feats[4:]):
        cols = st.columns(4)
        for col, (icon, title, desc) in zip(cols, row):
            col.markdown(f'<div class="card"><h4>{icon} {title}</h4>{desc}</div>', unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1, 1])
    if mid.button("🚀 Get Started", type="primary", use_container_width=True):
        st.session_state.started = True
        st.rerun()
    st.stop()

# ----------------------------------------------------------------------------
# Main app
# ----------------------------------------------------------------------------
st.title("🎓 AI Learning Studio")
tab_study, tab_yt, tab_edit = st.tabs(["📚 Study Tools", "🎙️ YouTube → Podcast", "✏️ Edit a File"])

# ---------------------------- Study tools ----------------------------------
with tab_study:
    up = st.file_uploader(
        "Upload a file (PDF, Word, PowerPoint, text, audio or video)",
        type=["pdf", "docx", "pptx", "txt", "md", "csv", "json", "mp3", "wav", "m4a", "mp4", "webm"],
        key="study_up",
    )
    if up:
        key = f"{up.name}-{up.size}"
        if st.session_state.fname != key:
            with st.spinner("Reading your file..."):
                try:
                    st.session_state.text = extract_text(get_client(), up)
                except Exception as e:
                    st.session_state.text = ""
                    st.error(f"Could not read this file: {e}")
            st.session_state.fname = key
            st.session_state.out = {}
            st.session_state.quiz_answers = None
            st.session_state.card_i = 0
            st.session_state.flipped = False
    if not up:
        st.info("Upload a file to get started.")
    elif not st.session_state.text.strip():
        st.error("No readable text was found in this file.")
    else:
        src = st.session_state.text[:50000]
        with st.expander(f"Preview extracted text ({len(st.session_state.text):,} characters)"):
            st.text(st.session_state.text[:3000])
        out = st.session_state.out
        t_quiz, t_cards, t_map, t_graph, t_audio, t_video = st.tabs(
            ["📝 Quiz", "🗂️ Flashcards", "🧠 Mind Map", "📊 Graphs", "🔊 Audio", "🎬 Video"])

        # Quiz
        with t_quiz:
            n = st.slider("Number of questions", 5, 20, 10, key="nq")
            if st.button("Generate quiz", key="gq", type="primary"):
                with st.spinner("Writing questions..."):
                    data = ask_json(
                        "You are an expert teacher. Respond with JSON only: "
                        '{"questions":[{"question":"...","options":["A","B","C","D"],"answer":0,'
                        '"explanation":"..."}]}. "answer" is the index (0-3) of the correct option. '
                        "Exactly 4 distinct options, one clearly correct. Base everything on the content.",
                        f"Create {n} multiple-choice questions from this content:\n\n{src}")
                qs = []
                for q in data.get("questions", []):
                    try:
                        if isinstance(q["options"], list) and len(q["options"]) >= 2 \
                                and 0 <= int(q["answer"]) < len(q["options"]):
                            q["answer"] = int(q["answer"])
                            qs.append(q)
                    except Exception:
                        pass
                out["quiz"] = qs
                st.session_state.quiz_answers = None
                st.session_state.quiz_round += 1
            if out.get("quiz"):
                render_quiz(out["quiz"])

        # Flashcards
        with t_cards:
            n = st.slider("Number of flashcards", 5, 30, 12, key="nc")
            if st.button("Generate flashcards", key="gc", type="primary"):
                with st.spinner("Creating flashcards..."):
                    data = ask_json(
                        'You are an expert teacher. Respond with JSON only: {"cards":[{"front":"...",'
                        '"back":"..."}]}. Fronts are short questions or terms; backs are concise answers.',
                        f"Create {n} flashcards from this content:\n\n{src}")
                out["cards"] = [c for c in data.get("cards", []) if c.get("front") and c.get("back")]
                st.session_state.card_i = 0
                st.session_state.flipped = False
            if out.get("cards"):
                cards = out["cards"]

                def nav(d):
                    st.session_state.card_i = (st.session_state.card_i + d) % len(cards)
                    st.session_state.flipped = False

                def flip():
                    st.session_state.flipped = not st.session_state.flipped

                card = cards[st.session_state.card_i % len(cards)]
                side = "back" if st.session_state.flipped else "front"
                st.caption(f"Card {st.session_state.card_i % len(cards) + 1} of {len(cards)}")
                st.markdown(f'<div class="flash {side}">{html.escape(card[side])}</div>',
                            unsafe_allow_html=True)
                b1, b2, b3 = st.columns(3)
                b1.button("⬅ Previous", on_click=nav, args=(-1,), use_container_width=True)
                b2.button("🔄 Flip", on_click=flip, use_container_width=True)
                b3.button("Next ➡", on_click=nav, args=(1,), use_container_width=True)

        # Mind map
        with t_map:
            if st.button("Generate mind map", key="gm", type="primary"):
                with st.spinner("Mapping ideas..."):
                    out["mindmap"] = ask_json(
                        'Respond with JSON only: a tree {"topic":"main topic","children":[{"topic":"...",'
                        '"children":[...]}]}. Use 4-7 main branches, max depth 3, short labels (under 6 words).',
                        f"Build a mind map of this content:\n\n{src}")
            if out.get("mindmap"):
                st.graphviz_chart(mindmap_dot(out["mindmap"]), use_container_width=True)

        # Graphs
        with t_graph:
            if st.button("Generate graphs", key="gg", type="primary"):
                with st.spinner("Building charts..."):
                    data = ask_json(
                        'Respond with JSON only: {"charts":[{"title":"...","type":"bar|line|pie",'
                        '"labels":["..."],"values":[1,2],"note":"..."}]}. Create 2-4 charts. Use ONLY numbers '
                        "found in the content. If the content has little numeric data, make one chart of "
                        "relative emphasis (scores 1-10) of the main topics and say in the note that these "
                        "are estimated emphasis scores, not data from the file.",
                        f"Create charts from this content:\n\n{src}")
                out["charts"] = data.get("charts", [])
            if out.get("charts"):
                import plotly.express as px
                for ch in out["charts"]:
                    try:
                        labels = [str(x) for x in ch["labels"]]
                        values = [float(v) for v in ch["values"]]
                        if not labels or len(labels) != len(values):
                            continue
                        title, kind = ch.get("title", "Chart"), ch.get("type", "bar")
                        if kind == "pie":
                            fig = px.pie(names=labels, values=values, title=title)
                        elif kind == "line":
                            fig = px.line(x=labels, y=values, markers=True, title=title)
                        else:
                            fig = px.bar(x=labels, y=values, title=title)
                        st.plotly_chart(fig, use_container_width=True)
                        if ch.get("note"):
                            st.caption(ch["note"])
                    except Exception:
                        continue

        # Audio
        with t_audio:
            mins = st.slider("Approximate length (minutes)", 1, 8, 3, key="am")
            if st.button("Generate audio overview", key="ga", type="primary"):
                c = get_client()
                with st.spinner("Writing and recording..."):
                    script = ask_text(
                        "You write engaging spoken study summaries. Plain sentences only: no headings, "
                        "bullets or markdown.",
                        f"Write a clear spoken overview of about {mins * 150} words of this content:\n\n{src}")
                    out["audio"] = {"script": script, "bytes": tts(c, script, voice_n)}
            if out.get("audio"):
                st.audio(out["audio"]["bytes"], format="audio/mp3")
                st.download_button("⬇ Download MP3", out["audio"]["bytes"], "overview.mp3", "audio/mpeg")
                with st.expander("Script"):
                    st.write(out["audio"]["script"])

        # Video
        with t_video:
            nsl = st.slider("Number of slides", 4, 8, 6, key="nsl")
            prov = st.selectbox("Image model",
                                ["GPT Image (gpt-image-1)", "FLUX (via Replicate)", "None (text slides only)"],
                                key="prov")
            if st.button("Generate video summary", key="gv", type="primary"):
                c = get_client()
                if prov.startswith("FLUX") and not replicate_token:
                    st.warning("Add a Replicate token in the sidebar to use FLUX.")
                    st.stop()
                bar = st.progress(0.0, "Planning slides...")
                data = ask_json(
                    'You design short educational videos. Respond with JSON only: {"slides":[{"title":"...",'
                    '"bullets":["...","...","..."],"narration":"2-3 spoken sentences","image_prompt":"a '
                    'visual scene that illustrates the slide"}]}. Slides must cover the content in order.',
                    f"Create {nsl} slides summarizing this content:\n\n{src}")
                slides = data.get("slides", [])[:nsl]
                try:
                    out["video"] = build_video(c, slides, prov, bar)
                except Exception as e:
                    st.error(f"Video creation failed: {e}")
                bar.empty()
            if out.get("video"):
                st.video(out["video"])
                st.download_button("⬇ Download MP4", out["video"], "summary.mp4", "video/mp4")

# ---------------------------- YouTube podcast -------------------------------
with tab_yt:
    st.write("Paste a YouTube link and get a podcast where two AI hosts explain the whole video.")
    url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
    minutes = st.slider("Podcast length (minutes)", 10, 15, 12)
    if st.button("🎙️ Create podcast", type="primary"):
        if not url.strip():
            st.warning("Please paste a YouTube link.")
        else:
            c = get_client()
            bar = st.progress(0.0, "Getting the video text...")
            try:
                transcript = youtube_text(c, url.strip())
                lines, audio, words = make_podcast(c, transcript, minutes, bar)
                st.session_state.out["podcast"] = {"lines": lines, "audio": audio, "words": words}
            except Exception as e:
                st.error(str(e))
            bar.empty()
    pod = st.session_state.out.get("podcast")
    if pod:
        st.success(f"Podcast ready: about {pod['words'] / 150:.0f} minutes of speech.")
        st.audio(pod["audio"], format="audio/mp3")
        st.download_button("⬇ Download podcast MP3", pod["audio"], "podcast.mp3", "audio/mpeg")
        with st.expander("Script"):
            for l in pod["lines"]:
                st.markdown(f"**{'Alex' if l['speaker'] == 'A' else 'Sam'}:** {l['text']}")

# ---------------------------- Exact edit ------------------------------------
with tab_edit:
    st.write("Describe exactly what to change. Only the parts you mention are edited; everything else stays identical.")
    eup = st.file_uploader(
        "File to edit (Word, PowerPoint or text-based files)",
        type=["docx", "pptx", "txt", "md", "csv", "json", "html", "py", "js", "css", "xml", "yaml", "yml",
              "tex", "srt"],
        key="edit_up",
    )
    instr = st.text_area("Instruction", placeholder='e.g. Replace "Acme Corp" with "Globex Inc" everywhere.')
    if st.button("Apply edit", type="primary"):
        if not eup or not instr.strip():
            st.warning("Please upload a file and write an instruction.")
        else:
            try:
                f = load_units(eup.name, eup.getvalue())
                changes = run_edit(f, instr.strip())
                st.session_state.edit_result = {
                    "bytes": save_file(f) if changes else eup.getvalue(),
                    "name": "edited_" + eup.name,
                    "changes": changes,
                }
            except UnicodeDecodeError:
                st.error("This text file is not UTF-8 encoded, so it can't be edited safely.")
            except Exception as e:
                st.error(f"Could not edit this file: {e}")
    res = st.session_state.edit_result
    if res:
        if not res["changes"]:
            st.info("No changes were needed. The file is unchanged.")
        else:
            st.success(f"{len(res['changes'])} part(s) changed. Everything else was left untouched.")
            st.dataframe(
                [{"Item #": i + 1, "Before": o, "After": n} for i, o, n in res["changes"]],
                use_container_width=True,
            )
        st.download_button("⬇ Download edited file", res["bytes"], res["name"])
from openai import OpenAI
