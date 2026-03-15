import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import json
import re
from dataclasses import dataclass
from typing import List
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)


# ============ TOKENIZER ============
class BPETokenizer:
    def __init__(self):
        self.vocab = {}
        self.inverse_vocab = {}
        self.merges = []
        self.pattern = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+""")

    def load(self, path: str):
        with open(path, 'r') as f:
            data = json.load(f)
        self.vocab = data["vocab"]
        self.merges = [tuple(m) for m in data["merges"]]
        self.inverse_vocab = {int(v): k for k, v in self.vocab.items()}

    def encode(self, text: str) -> List[int]:
        tokens = []
        words = self.pattern.findall(text.lower())
        for word in words:
            word_tokens = list(word)
            for merge in self.merges:
                i = 0
                while i < len(word_tokens) - 1:
                    if (word_tokens[i], word_tokens[i + 1]) == merge:
                        word_tokens = word_tokens[:i] + [word_tokens[i] + word_tokens[i + 1]] + word_tokens[i + 2:]
                    else:
                        i += 1
            for token in word_tokens:
                tokens.append(int(self.vocab.get(token, self.vocab.get("<UNK>", 1))))
        return tokens

    def decode(self, token_ids: List[int]) -> str:
        special = {0, 1, 2, 3, 4, 5, 6, 7}
        return "".join(self.inverse_vocab.get(int(id), "") for id in token_ids if int(id) not in special)


# ============ MODEL ============
@dataclass
class Config:
    vocab_size: int = 8000
    embed_dim: int = 384
    num_heads: int = 6
    num_layers: int = 6
    max_seq_len: int = 512
    ffn_dim: int = 1536
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.embed_dim // config.num_heads
        self.scale = math.sqrt(self.head_dim)
        self.qkv = nn.Linear(config.embed_dim, 3 * config.embed_dim)
        self.out_proj = nn.Linear(config.embed_dim, config.embed_dim)
        self.dropout = nn.Dropout(config.dropout)
        mask = torch.triu(torch.ones(config.max_seq_len, config.max_seq_len), diagonal=1)
        self.register_buffer('mask', mask.masked_fill(mask == 1, float('-inf')))

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attn = (q @ k.transpose(-2, -1)) / self.scale
        attn = attn + self.mask[:T, :T]
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.embed_dim)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(config.embed_dim, config.ffn_dim),
            nn.GELU(),
            nn.Linear(config.ffn_dim, config.embed_dim),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class FinanceGPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.embed_dim)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.embed_dim)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])
        self.ln_f = nn.LayerNorm(config.embed_dim)
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)

    def forward(self, input_ids):
        B, T = input_ids.shape
        pos = torch.arange(0, T, device=input_ids.device).unsqueeze(0)
        x = self.dropout(self.token_emb(input_ids) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=80, temperature=0.7, top_k=20):
        self.eval()
        for _ in range(max_new_tokens):
            input_crop = input_ids[:, -self.config.max_seq_len:]
            logits = self(input_crop)[:, -1, :] / temperature
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_token], dim=1)
            if next_token.item() == 3:
                break
        return input_ids


# ============ LOAD MODEL ============
print("Loading FinanceGPT...")
FinanceGPTConfig = Config

tokenizer = BPETokenizer()
tokenizer.load("checkpoints/tokenizer.json")

config = Config()
model = FinanceGPT(config)
checkpoint = torch.load("checkpoints/best.pt", map_location="cpu", weights_only=False)
model.load_state_dict(checkpoint['model'])
model.eval()
print(f"Model ready: {sum(p.numel() for p in model.parameters()):,} parameters")


def run_generate(prompt: str, max_tokens: int = 80, temperature: float = 0.7, top_k: int = 20) -> str:
    input_ids = [2] + tokenizer.encode(prompt)
    input_tensor = torch.tensor([input_ids])
    output = model.generate(input_tensor, max_new_tokens=max_tokens, temperature=temperature, top_k=top_k)
    return tokenizer.decode(output[0].tolist())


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


@app.route("/generate", methods=["POST"])
def generate():
    data = request.get_json()
    prompt      = data.get("prompt", "").strip()
    temperature = float(data.get("temperature", 0.7))
    top_k       = int(data.get("top_k", 20))
    max_tokens  = int(data.get("max_tokens", 80))

    if not prompt:
        return jsonify({"error": "Empty prompt"}), 400

    output = run_generate(prompt, max_tokens=max_tokens, temperature=temperature, top_k=top_k)
    return jsonify({"output": output})


if __name__ == "__main__":
    print("\nStarting FinanceGPT web UI...")
    print("Open http://localhost:5000 in your browser\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
