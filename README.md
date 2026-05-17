# Video Article Studio

A local MVP for turning a YouTube URL into a clean AI summary and PDF-ready page.

The app uses a map-reduce summarization flow for long videos:

1. Fetch the YouTube transcript.
2. Split the transcript into word-based chunks.
3. Ask a cloud Hugging Face model to summarize each chunk.
4. Ask the model to summarize the chunk summaries into one final article.

## Use

Install the Python dependency:

```powershell
pip install -r requirements.txt
```

Create a Hugging Face access token:

```text
https://huggingface.co/settings/tokens
```

The token needs permission to use Inference Providers. Then set it in the same terminal where you run the server:

```powershell
$env:HF_TOKEN="hf_your_token_here"
```

If transcript fetching fails with an XML/parser error, upgrade the package:

```powershell
python -m pip install --upgrade youtube-transcript-api
```

Start the local server:

```powershell
python server.py
```

Optional model settings:

```powershell
$env:MODEL_PROVIDER="huggingface"
$env:HF_MODEL="meta-llama/Llama-3.1-8B-Instruct"
$env:HF_PROVIDER="fireworks-ai"
$env:HF_MAX_TOKENS="4096"
$env:SUMMARY_CHUNK_WORDS="1600"
python server.py
```

You can also try another hosted model if it is available to your Hugging Face account/provider:

```powershell
$env:HF_MODEL="openai/gpt-oss-20b"
$env:HF_PROVIDER="fireworks-ai"
$env:HF_MAX_TOKENS="8192"
python server.py
```

For `.env`, use:

```env
HF_TOKEN=hf_your_token_here
MODEL_PROVIDER=huggingface
HF_MODEL=openai/gpt-oss-20b
HF_PROVIDER=fireworks-ai
HF_MAX_TOKENS=8192
SUMMARY_CHUNK_WORDS=1600
```

If you see a Cloudflare/Cerebras access denied error, avoid the automatic Cerebras route by setting a different provider:

```powershell
$env:HF_PROVIDER="fireworks-ai"
python server.py
```

Open:

```text
http://127.0.0.1:4174
```

Do not run this with VS Code Live Server or `python -m http.server`; those servers only serve static files and do not provide `/api/generate`.

To confirm the backend is running, open:

```text
http://127.0.0.1:4174/api/health
```

1. Paste a YouTube URL.
2. Choose an article angle and audience.
3. Generate the AI summary.
4. Use `PDF` to open the browser print dialog and save as PDF.

## Notes

This version uses `youtube-transcript-api` to fetch transcript text and Hugging Face Inference Providers for cloud AI summarization. It removes timestamp-like text and caption artifacts before summarizing. If the model API is unavailable, the app falls back to a simpler extractive summary.

## Requirements

- Python 3.10 or newer
- `youtube-transcript-api`
- Hugging Face account
- Hugging Face access token with Inference Providers access
- A hosted chat/instruct model, recommended: `meta-llama/Llama-3.1-8B-Instruct`
- Hugging Face credits/billing may be required depending on provider/model
- Internet access for fetching YouTube transcripts

## Optional Local Mode

If you later want local-only summarization, install Ollama and run:

```powershell
ollama pull llama3.1:8b
$env:MODEL_PROVIDER="ollama"
$env:OLLAMA_MODEL="llama3.1:8b"
python server.py
```
