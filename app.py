"""
FinanceGPT web UI.

    python app.py                                  # http://localhost:5000
    python app.py --checkpoint checkpoints/finetuned_best.pt --port 8000
"""

import argparse
import threading

import torch
from flask import Flask, jsonify, render_template_string, request

from src.inference import DEFAULT_CHECKPOINT, DEFAULT_TOKENIZER, generate_text, load

app = Flask(__name__)
_model = None
_tokenizer = None
_lock = threading.Lock()  # one generation at a time keeps CPU usage predictable


def _clamp(value, lo, hi, cast):
    return max(lo, min(hi, cast(value)))


# ============ HTML ============
HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>FinanceGPT</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         background: #0f1117; color: #e1e4e8; height: 100vh; display: flex; flex-direction: column; }
  header { padding: 16px 24px; border-bottom: 1px solid #21262d; display: flex; align-items: center; gap: 10px; }
  header h1 { font-size: 18px; font-weight: 600; color: #58a6ff; }
  header span { font-size: 12px; color: #8b949e; background: #21262d; padding: 2px 8px; border-radius: 12px; }
  #chat { flex: 1; overflow-y: auto; padding: 24px; display: flex; flex-direction: column; gap: 16px; }
  .msg { max-width: 760px; }
  .msg.user { align-self: flex-end; }
  .msg.bot  { align-self: flex-start; }
  .bubble { padding: 12px 16px; border-radius: 12px; font-size: 14px; line-height: 1.6; white-space: pre-wrap; word-break: break-word; }
  .user .bubble { background: #1f6feb; color: #fff; border-bottom-right-radius: 4px; }
  .bot  .bubble { background: #161b22; border: 1px solid #21262d; border-bottom-left-radius: 4px; }
  .bot .label  { font-size: 11px; color: #58a6ff; margin-bottom: 4px; font-weight: 600; letter-spacing: .5px; }
  .user .label { font-size: 11px; color: #8b949e; margin-bottom: 4px; text-align: right; }
  .typing .bubble { color: #8b949e; }
  footer { padding: 16px 24px; border-top: 1px solid #21262d; }
  .input-row { display: flex; gap: 10px; align-items: flex-end; }
  textarea { flex: 1; background: #161b22; border: 1px solid #30363d; border-radius: 8px;
             color: #e1e4e8; font-size: 14px; padding: 10px 14px; resize: none; outline: none;
             font-family: inherit; min-height: 42px; max-height: 160px; line-height: 1.5; }
  textarea:focus { border-color: #58a6ff; }
  button#send { background: #1f6feb; color: #fff; border: none; border-radius: 8px;
                padding: 10px 20px; font-size: 14px; cursor: pointer; white-space: nowrap; font-weight: 500; }
  button#send:hover { background: #388bfd; }
  button#send:disabled { background: #21262d; color: #8b949e; cursor: not-allowed; }
  .controls { display: flex; gap: 16px; margin-top: 10px; flex-wrap: wrap; }
  .ctrl { display: flex; align-items: center; gap: 6px; font-size: 12px; color: #8b949e; }
  .ctrl input[type=range] { width: 100px; accent-color: #58a6ff; }
  .ctrl span { min-width: 28px; }
</style>
</head>
<body>
<header>
  <h1>FinanceGPT</h1>
  <span>Local Model</span>
</header>
<div id="chat">
  <div class="msg bot">
    <div class="label">FINANCEGPT</div>
    <div class="bubble">Hello! I'm FinanceGPT, trained on financial text. Try prompts like:<br><br>
    • "The company reported quarterly revenue of"<br>
    • "Risk factors include"<br>
    • "Revenue increased 15% year-over-year due to"</div>
  </div>
</div>
<footer>
  <div class="input-row">
    <textarea id="prompt" placeholder="Enter a financial prompt..." rows="1"></textarea>
    <button id="send" onclick="sendMessage()">Generate</button>
  </div>
  <div class="controls">
    <div class="ctrl">Temperature <input type="range" id="temp" min="0.1" max="1.5" step="0.05" value="0.7"
         oninput="document.getElementById('tempVal').textContent=this.value">
         <span id="tempVal">0.7</span></div>
    <div class="ctrl">Top-K <input type="range" id="topk" min="1" max="50" step="1" value="20"
         oninput="document.getElementById('topkVal').textContent=this.value">
         <span id="topkVal">20</span></div>
    <div class="ctrl">Max tokens <input type="range" id="maxt" min="20" max="200" step="10" value="80"
         oninput="document.getElementById('maxtVal').textContent=this.value">
         <span id="maxtVal">80</span></div>
  </div>
</footer>
<script>
const chat = document.getElementById('chat');
const promptEl = document.getElementById('prompt');

function addMsg(role, text) {
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  div.innerHTML = '<div class="label">' + (role === 'user' ? 'YOU' : 'FINANCEGPT') + '</div>'
                + '<div class="bubble">' + escHtml(text) + '</div>';
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return div;
}

function escHtml(t) {
  return t.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

async function sendMessage() {
  const prompt = promptEl.value.trim();
  if (!prompt) return;
  promptEl.value = '';

  addMsg('user', prompt);
  const typing = addMsg('bot', 'Generating...');
  typing.classList.add('typing');
  document.getElementById('send').disabled = true;

  try {
    const res = await fetch('/generate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        prompt,
        temperature: parseFloat(document.getElementById('temp').value),
        top_k: parseInt(document.getElementById('topk').value),
        max_tokens: parseInt(document.getElementById('maxt').value),
      })
    });
    const data = await res.json();
    typing.classList.remove('typing');
    typing.querySelector('.bubble').textContent = data.output || data.error;
  } catch(e) {
    typing.querySelector('.bubble').textContent = 'Error: ' + e.message;
  }
  document.getElementById('send').disabled = false;
  promptEl.focus();
}

promptEl.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
});
promptEl.addEventListener('input', () => {
  promptEl.style.height = 'auto';
  promptEl.style.height = Math.min(promptEl.scrollHeight, 160) + 'px';
});
</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/health")
def health():
    return jsonify({"status": "ok", "parameters": _model.num_parameters() if _model else 0})


@app.route("/generate", methods=["POST"])
def generate():
    data = request.get_json(silent=True) or {}
    prompt = str(data.get("prompt", "")).strip()
    if not prompt:
        return jsonify({"error": "Empty prompt"}), 400
    if len(prompt) > 4000:
        return jsonify({"error": "Prompt too long (max 4000 characters)"}), 400
    try:
        temperature = _clamp(data.get("temperature", 0.7), 0.0, 2.0, float)
        top_k = _clamp(data.get("top_k", 20), 0, 200, int)
        max_tokens = _clamp(data.get("max_tokens", 80), 1, 400, int)
    except (TypeError, ValueError):
        return jsonify({"error": "temperature, top_k and max_tokens must be numbers"}), 400

    with _lock, torch.inference_mode():
        output = generate_text(_model, _tokenizer, prompt, max_new_tokens=max_tokens,
                               temperature=temperature, top_k=top_k, top_p=0.95)
    return jsonify({"output": output})


def main() -> None:
    global _model, _tokenizer
    p = argparse.ArgumentParser(description="FinanceGPT web UI")
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    p.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to expose on your network")
    p.add_argument("--port", type=int, default=5000)
    args = p.parse_args()

    print("Loading FinanceGPT...")
    _model, _tokenizer = load(args.checkpoint, args.tokenizer)
    print(f"Model ready: {_model.num_parameters():,} parameters")
    print(f"\nOpen http://localhost:{args.port} in your browser\n")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
