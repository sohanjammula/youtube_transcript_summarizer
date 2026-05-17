from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import urllib.error
import urllib.request
from xml.etree.ElementTree import ParseError
from dotenv import load_dotenv

load_dotenv()

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
)


HOST = "127.0.0.1"
PORT = 4174
MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "huggingface").lower()
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
HF_MODEL = os.getenv("HF_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
HF_PROVIDER = os.getenv("HF_PROVIDER", "fireworks-ai")
HF_API_URL = os.getenv("HF_API_URL", "https://router.huggingface.co/v1/chat/completions")
HF_MAX_TOKENS = int(os.getenv("HF_MAX_TOKENS", "4096"))
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
CHUNK_WORDS = int(os.getenv("SUMMARY_CHUNK_WORDS", "1600"))


def extract_video_id(url):
    patterns = [
        r"(?:v=)([A-Za-z0-9_-]{6,})",
        r"youtu\.be/([A-Za-z0-9_-]{6,})",
        r"/shorts/([A-Za-z0-9_-]{6,})",
        r"/embed/([A-Za-z0-9_-]{6,})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)[:20]
    if re.fullmatch(r"[A-Za-z0-9_-]{6,20}", url.strip()):
        return url.strip()
    return ""


def clean_text(text):
    text = re.sub(r"\[[^\]]+\]", " ", text)
    text = re.sub(r"\([^)]*\d{1,2}:\d{2}[^)]*\)", " ", text)
    text = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def fetch_transcript(video_id):
    languages = ["en", "en-US", "en-GB"]

    if hasattr(YouTubeTranscriptApi, "list_transcripts"):
        try:
            transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
            try:
                transcript = transcript_list.find_transcript(languages).fetch()
            except NoTranscriptFound:
                transcript = transcript_list.find_generated_transcript(languages).fetch()
        except NoTranscriptFound:
            transcript = YouTubeTranscriptApi.get_transcript(video_id, languages=languages)
    else:
        api = YouTubeTranscriptApi()
        try:
            transcript_list = api.list(video_id)
            try:
                transcript = transcript_list.find_transcript(languages).fetch()
            except NoTranscriptFound:
                transcript = transcript_list.find_generated_transcript(languages).fetch()
        except NoTranscriptFound:
            transcript = api.fetch(video_id, languages=languages)

    cleaned_lines = []
    for segment in transcript:
        text = clean_text(segment_text(segment))
        if text:
            cleaned_lines.append(text)

    if not cleaned_lines:
        raise ValueError("YouTube returned an empty transcript for this video.")

    return cleaned_lines


def segment_text(segment):
    if isinstance(segment, dict):
        return segment.get("text", "")
    return getattr(segment, "text", "")


def split_sentences(text):
    sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip())
    return [sentence.strip() for sentence in sentences if len(sentence.strip()) > 35]


def split_into_chunks(text, max_words=CHUNK_WORDS):
    words = text.split()
    if not words:
        return []
    chunks = []
    for index in range(0, len(words), max_words):
        chunks.append(" ".join(words[index:index + max_words]))
    return chunks


def ollama_generate(prompt, model=OLLAMA_MODEL, timeout=180):
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_ctx": 8192,
        },
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))
    return clean_text(result.get("response", ""))


def huggingface_generate(prompt, model=HF_MODEL, timeout=180):
    if not HF_TOKEN:
        raise ValueError("HF_TOKEN is not set. Add your Hugging Face token before starting the server.")

    payload = {
        "model": huggingface_model_id(model),
        "messages": [
            {
                "role": "system",
                "content": "You are a precise video summarizer. Follow the requested output format exactly.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": HF_MAX_TOKENS,
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        HF_API_URL,
        data=data,
        headers={
            "Authorization": f"Bearer {HF_TOKEN}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise ValueError(f"Hugging Face API error {exc.code}: {readable_api_error(body)}") from exc

    return extract_huggingface_content(result)


def extract_huggingface_content(result):
    try:
        choice = result["choices"][0]
        message = choice.get("message", {})
        content = message.get("content")
        if content:
            return clean_text(content)

        finish_reason = choice.get("finish_reason", "")
        if message.get("reasoning_content") and finish_reason == "length":
            raise ValueError(
                "The model used all output tokens for reasoning and stopped before writing the final summary. "
                "Set HF_MAX_TOKENS=8192 in .env, restart the server, or use meta-llama/Llama-3.1-8B-Instruct."
            )
        if message.get("reasoning_content"):
            raise ValueError(
                "The model returned reasoning but no final answer. Try HF_MAX_TOKENS=8192 or switch to "
                "meta-llama/Llama-3.1-8B-Instruct."
            )
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"Unexpected Hugging Face response shape: {compact_json(result)}") from exc

    raise ValueError(f"Unexpected Hugging Face response: {compact_json(result)}")


def compact_json(value, limit=900):
    text = json.dumps(value, ensure_ascii=True)
    if len(text) > limit:
        return text[:limit - 3] + "..."
    return text


def huggingface_model_id(model):
    if ":" in model or not HF_PROVIDER:
        return model
    return f"{model}:{HF_PROVIDER}"


def readable_api_error(body):
    if "Cloudflare" in body and "api.cerebras.ai" in body:
        return (
            "Hugging Face routed this request to Cerebras, but Cerebras blocked it with Cloudflare. "
            "Set HF_PROVIDER to another provider such as fireworks-ai, together, groq, or novita."
        )
    if "not available on SambaNova Cloud" in body:
        return "This model is not available on SambaNova Cloud. Set HF_PROVIDER to fireworks-ai and restart the server."
    text = re.sub(r"<script.*?</script>", " ", body, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<style.*?</style>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = clean_text(text)
    if len(text) > 500:
        return text[:497] + "..."
    return text or "No readable error body returned."


def model_generate(prompt, timeout=180):
    if MODEL_PROVIDER == "huggingface":
        return huggingface_generate(prompt, timeout=timeout)
    if MODEL_PROVIDER == "ollama":
        return ollama_generate(prompt, timeout=timeout)
    raise ValueError("MODEL_PROVIDER must be 'huggingface' or 'ollama'.")


def active_model_name():
    if MODEL_PROVIDER == "huggingface":
        return huggingface_model_id(HF_MODEL)
    if MODEL_PROVIDER == "ollama":
        return OLLAMA_MODEL
    return MODEL_PROVIDER


def summarize_chunk(chunk, index, total):
    prompt = f"""
You are summarizing part {index} of {total} from a YouTube transcript.

Write a clear, factual summary of this chunk in 180-260 words.
Preserve the speaker's meaning, examples, claims, steps, and important details.
Do not mention timestamps. Do not say "this chunk". Do not add facts not present in the transcript.

Transcript chunk:
{chunk}
"""
    return model_generate(prompt)


def summarize_with_ollama(transcript, angle, audience, target_words):
    chunks = split_into_chunks(transcript)
    if not chunks:
        raise ValueError("The transcript did not contain enough text to summarize.")

    batch_summaries = []
    for index, chunk in enumerate(chunks, start=1):
        batch_summaries.append(summarize_chunk(chunk, index, len(chunks)))

    combined = "\n\n".join(
        f"Batch {index} summary:\n{summary}"
        for index, summary in enumerate(batch_summaries, start=1)
    )
    prompt = f"""
You are writing a time-saving article for someone who cannot watch the whole YouTube video.

Audience: {audience or "curious readers"}
Article angle: {angle}
Target length: about {target_words} words. Minimum 300 words when enough content exists. Maximum 2000 words.

Use the batch summaries below to write one coherent article-style summary.
Return ONLY valid JSON with these exact keys:
title, summary, core_summary, detailed_summary, key_ideas, why_it_matters, practical_takeaway.

Rules:
- detailed_summary must be an array of paragraphs.
- key_ideas must be an array of 5-9 concise bullets.
- why_it_matters must be specific to the video content.
- practical_takeaway must be specific to the video content.
- No timestamps.
- No markdown fences.
- No generic text about transcripts, PDFs, summarization, or the app.
- Do not invent facts beyond the summaries.

Batch summaries:
{combined}
"""
    raw = model_generate(prompt, timeout=240)
    return parse_model_article(raw, batch_summaries, target_words)


def parse_model_article(raw, batch_summaries, target_words):
    try:
        start = raw.index("{")
        end = raw.rindex("}") + 1
        article = json.loads(raw[start:end])
    except (ValueError, json.JSONDecodeError):
        paragraphs = paragraphize(split_sentences(" ".join(batch_summaries)), sentences_per_paragraph=3)
        return {
            "title": "Video Summary",
            "summary": paragraphs[0] if paragraphs else "Summary unavailable.",
            "core_summary": paragraphs[0] if paragraphs else "Summary unavailable.",
            "detailed_summary": paragraphs,
            "key_ideas": [trim_sentence(sentence) for sentence in split_sentences(" ".join(batch_summaries))[:7]],
            "why_it_matters": paragraphs[-1] if paragraphs else "The video contains ideas worth reviewing in a shorter form.",
            "practical_takeaway": "Use the key ideas above as the main takeaways from the video.",
        }

    detailed = article.get("detailed_summary") or []
    if isinstance(detailed, str):
        detailed = paragraphize(split_sentences(detailed), sentences_per_paragraph=4)

    key_ideas = article.get("key_ideas") or []
    if isinstance(key_ideas, str):
        key_ideas = [item.strip("- ") for item in key_ideas.splitlines() if item.strip()]

    summary = clean_text(article.get("summary", ""))
    core_summary = clean_text(article.get("core_summary", summary))
    detailed = [clean_text(paragraph) for paragraph in detailed if clean_text(paragraph)]
    key_ideas = [clean_text(item) for item in key_ideas if clean_text(item)]

    if not detailed:
        detailed = [summary or core_summary]
    if not key_ideas:
        key_ideas = [trim_sentence(sentence) for sentence in split_sentences(" ".join(detailed))[:5]]

    return {
        "title": clean_text(article.get("title", "Video Summary")) or "Video Summary",
        "summary": summary or detailed[0],
        "core_summary": core_summary or detailed[0],
        "detailed_summary": detailed,
        "key_ideas": key_ideas[:9],
        "why_it_matters": clean_text(article.get("why_it_matters", "")) or detailed[-1],
        "practical_takeaway": clean_text(article.get("practical_takeaway", "")) or key_ideas[-1],
    }


def get_keywords(text):
    stop_words = {
        "about", "after", "again", "because", "before", "being", "could", "every",
        "from", "have", "into", "just", "like", "more", "most", "that", "their",
        "there", "they", "this", "what", "when", "where", "which", "with", "would",
        "your", "you", "and", "the", "for", "are", "was", "were", "will", "can",
        "not", "but", "all", "our", "out", "one", "see", "get", "how", "why",
    }
    counts = {}
    for word in re.findall(r"[a-z0-9]{4,}", text.lower()):
        if word not in stop_words:
            counts[word] = counts.get(word, 0) + 1
    return [word for word, _ in sorted(counts.items(), key=lambda item: item[1], reverse=True)[:10]]


def score_sentence(sentence, keywords):
    lower = sentence.lower()
    return sum(1 for keyword in keywords if keyword in lower)


def select_sentences(sentences, keywords, limit):
    ranked = sorted(
        enumerate(sentences),
        key=lambda item: (score_sentence(item[1], keywords), -item[0]),
        reverse=True,
    )
    selected = sorted(ranked[:limit], key=lambda item: item[0])
    return [sentence for _, sentence in selected]


def target_summary_words(transcript_word_count):
    if transcript_word_count <= 450:
        return min(transcript_word_count, max(300, int(transcript_word_count * 0.65)))
    if transcript_word_count <= 1600:
        return max(300, int(transcript_word_count * 0.38))
    if transcript_word_count <= 5000:
        return min(1200, max(550, int(transcript_word_count * 0.24)))
    return min(2000, max(1200, int(transcript_word_count * 0.16)))


def detailed_summary(sentences, keywords, target_words):
    if not sentences:
        return ["The transcript did not contain enough readable text to summarize."]

    ranked = sorted(
        enumerate(sentences),
        key=lambda item: (
            score_sentence(item[1], keywords),
            len(item[1].split()),
            -item[0],
        ),
        reverse=True,
    )

    selected_indexes = set()
    total_words = 0
    for index, sentence in ranked:
        sentence_words = len(sentence.split())
        if sentence_words < 6:
            continue
        selected_indexes.add(index)
        total_words += sentence_words
        if total_words >= target_words:
            break

    if len(selected_indexes) < min(6, len(sentences)):
        for index in range(min(len(sentences), 10)):
            selected_indexes.add(index)

    selected = [trim_sentence(sentences[index], limit=260) for index in sorted(selected_indexes)]
    return paragraphize(selected)


def paragraphize(sentences, sentences_per_paragraph=4):
    paragraphs = []
    for index in range(0, len(sentences), sentences_per_paragraph):
        paragraph = ". ".join(sentence.rstrip(".") for sentence in sentences[index:index + sentences_per_paragraph])
        if paragraph:
            paragraphs.append(paragraph + ".")
    return paragraphs


def select_by_cues(sentences, keywords, cues, fallback_start=0):
    ranked = []
    for index, sentence in enumerate(sentences):
        lower = sentence.lower()
        cue_score = sum(1 for cue in cues if cue in lower)
        keyword_score = score_sentence(sentence, keywords)
        ranked.append((cue_score, keyword_score, index, sentence))

    ranked.sort(key=lambda item: (item[0], item[1], -item[2]), reverse=True)
    for cue_score, _, _, sentence in ranked:
        if cue_score > 0:
            return trim_sentence(sentence)

    if sentences:
        return trim_sentence(sentences[min(fallback_start, len(sentences) - 1)])
    return "The transcript did not contain enough detail to produce this section."


def title_for(keywords, angle):
    topic = " ".join(word.title() for word in keywords[:3]) or "This Video"
    prefixes = {
        "insight": "Key Insights From",
        "tutorial": "A Practical Guide To",
        "brief": "Executive Summary Of",
        "story": "The Main Story In",
    }
    return f"{prefixes.get(angle, 'Key Insights From')} {topic}"


def build_article(transcript_lines, angle, audience):
    transcript = clean_text(" ".join(transcript_lines))
    transcript_word_count = len(transcript.split())
    sentences = split_sentences(transcript)
    keywords = get_keywords(transcript)
    target_words = target_summary_words(transcript_word_count)
    angle_labels = {
        "insight": "Insight summary",
        "tutorial": "Practical summary",
        "brief": "Executive summary",
        "story": "Narrative summary",
    }
    audience = audience.strip() or "readers"
    ai_error = ""

    try:
        ai_article = summarize_with_ollama(transcript, angle, audience, target_words)
        summary_paragraphs = ai_article["detailed_summary"]
        summary_word_count = sum(len(paragraph.split()) for paragraph in summary_paragraphs)
        return {
            "title": ai_article["title"],
            "summary": ai_article["summary"],
            "angle_label": angle_labels.get(angle, "AI summary"),
            "audience": audience,
            "reading_minutes": max(1, round(summary_word_count / 220)),
            "summary_words": summary_word_count,
            "target_summary_words": target_words,
            "transcript_segments": len(transcript_lines),
            "chunk_count": len(split_into_chunks(transcript)),
            "model": active_model_name(),
            "provider": MODEL_PROVIDER,
            "used_ai": True,
            "detailed_summary": summary_paragraphs,
            "core_summary": ai_article["core_summary"],
            "key_ideas": ai_article["key_ideas"],
            "why_it_matters": ai_article["why_it_matters"],
            "practical_takeaway": ai_article["practical_takeaway"],
        }
    except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError, json.JSONDecodeError) as exc:
        ai_error = str(exc)

    summary_paragraphs = detailed_summary(sentences, keywords, target_words)
    selected = select_sentences(sentences, keywords, 10)

    if not selected:
        selected = [transcript[:500] or "The transcript did not contain enough readable text to summarize."]

    summary_word_count = sum(len(paragraph.split()) for paragraph in summary_paragraphs)
    reading_minutes = max(1, round(summary_word_count / 220))
    title = title_for(keywords, angle)
    summary = summary_paragraphs[0]
    key_ideas = [trim_sentence(sentence) for sentence in selected[2:7]]

    while len(key_ideas) < 3:
        key_ideas.append("The video reinforces its main idea through repeated examples and practical framing.")

    focus = keywords[0] if keywords else "the main idea"
    core_summary = summary_paragraphs[0] if summary_paragraphs else f"The video is mainly about {focus}."
    why_it_matters = select_by_cues(
        sentences,
        keywords,
        [
            "important", "matters", "because", "reason", "impact", "problem",
            "challenge", "risk", "change", "helps", "means", "need",
        ],
        fallback_start=1,
    )
    practical_takeaway = select_by_cues(
        sentences,
        keywords,
        [
            "use", "try", "start", "make", "do", "build", "create", "focus",
            "remember", "learn", "practice", "apply", "step", "should",
        ],
        fallback_start=2,
    )

    return {
        "title": title,
        "summary": summary,
        "angle_label": angle_labels.get(angle, "Insight summary"),
        "audience": audience,
        "reading_minutes": reading_minutes,
        "summary_words": summary_word_count,
        "target_summary_words": target_words,
        "transcript_segments": len(transcript_lines),
        "chunk_count": len(split_into_chunks(transcript)),
        "model": active_model_name(),
        "provider": f"{MODEL_PROVIDER} unavailable",
        "used_ai": False,
        "ai_error": ai_error,
        "detailed_summary": summary_paragraphs,
        "core_summary": core_summary,
        "key_ideas": key_ideas,
        "why_it_matters": why_it_matters,
        "practical_takeaway": practical_takeaway,
    }


def trim_sentence(sentence, limit=170):
    sentence = clean_text(sentence).rstrip(".!?")
    if len(sentence) > limit:
        return sentence[:limit - 3].rstrip() + "..."
    return sentence


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/health":
            self.send_json(
                {
                    "ok": True,
                    "message": "Video Article Studio API is running",
                    "provider": MODEL_PROVIDER,
                    "model": active_model_name(),
                    "hf_provider": HF_PROVIDER or "auto",
                    "hf_token_configured": bool(HF_TOKEN),
                    "chunk_words": CHUNK_WORDS,
                    "hf_max_tokens": HF_MAX_TOKENS,
                }
            )
            return
        super().do_GET()

    def do_POST(self):
        if self.path != "/api/generate":
            self.send_error(404)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            video_id = extract_video_id(payload.get("url", ""))
            if not video_id:
                self.send_json({"error": "Please enter a valid YouTube URL."}, status=400)
                return

            transcript_lines = fetch_transcript(video_id)
            article = build_article(
                transcript_lines,
                payload.get("angle", "insight"),
                payload.get("audience", "readers"),
            )
            self.send_json({"article": article})
        except (NoTranscriptFound, TranscriptsDisabled):
            self.send_json({"error": "No English transcript is available for this video."}, status=404)
        except VideoUnavailable:
            self.send_json({"error": "That YouTube video is unavailable."}, status=404)
        except ParseError:
            self.send_json(
                {
                    "error": (
                        "YouTube returned an empty transcript response. Try another video, "
                        "or upgrade the transcript package with: python -m pip install --upgrade youtube-transcript-api"
                    )
                },
                status=502,
            )
        except Exception as exc:
            self.send_json({"error": f"Could not fetch or summarize the transcript: {exc}"}, status=500)

    def send_json(self, payload, status=200):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    print(f"Video Article Studio running at http://{HOST}:{PORT}")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
