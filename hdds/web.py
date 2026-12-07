"""零依赖 Web playground：标准库 http.server + 内嵌 HTML/CSS/JS。

启动：python main.py serve --port 8765
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .schema import CLASS_KEY, FEATURES, feature_name

HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>心脏病风险诊断 · 贝叶斯网络 playground</title>
<style>
  :root{
    --bg:#eef2f7; --card:#ffffff; --ink:#16213a; --muted:#64748b;
    --line:#dbe3ee; --blue:#1d4ed8; --blue-soft:#e8efff;
    --red:#c2413a; --red-soft:#fdecea; --green:#0f766e; --green-soft:#e6f5f2;
  }
  *{box-sizing:border-box}
  body{margin:0;background:radial-gradient(1200px 600px at 15% -10%,#dbe7ff 0%,var(--bg) 55%);
       color:var(--ink);font-family:"Microsoft YaHei","PingFang SC","Segoe UI",sans-serif;}
  header{display:flex;align-items:center;justify-content:space-between;gap:24px;
         padding:26px 40px 18px;max-width:1280px;margin:0 auto;}
  .brand{display:flex;align-items:center;gap:16px}
  .logo{width:54px;height:54px;border-radius:16px;background:linear-gradient(135deg,#1d4ed8,#3b82f6);
        color:#fff;display:flex;align-items:center;justify-content:center;font-size:26px;
        box-shadow:0 10px 24px rgba(29,78,216,.28)}
  h1{margin:0;font-size:25px;letter-spacing:.5px}
  .sub{margin:5px 0 0;color:var(--muted);font-size:13px}
  .meta{font-size:12.5px;color:var(--muted);text-align:right;line-height:1.7}
  .meta b{color:var(--ink)}
  main{max-width:1280px;margin:0 auto;padding:0 40px 30px;display:grid;
       grid-template-columns:minmax(0,1fr) 390px;gap:22px;align-items:start}
  .card{background:var(--card);border:1px solid var(--line);border-radius:18px;
        box-shadow:0 14px 40px rgba(30,50,90,.07)}
  .form-card{padding:24px 26px 26px}
  .card-head{display:flex;align-items:center;justify-content:space-between;gap:16px;margin-bottom:6px}
  h2{margin:0;font-size:18px}
  .hint{color:var(--muted);font-size:12.5px;margin:4px 0 18px}
  .grid{display:grid;grid-template-columns:1fr 1fr;gap:14px 18px}
  .field{display:flex;flex-direction:column;gap:6px;min-width:0}
  .field label{font-size:13px;font-weight:600;color:#26334d}
  .field label span{color:var(--muted);font-weight:400;font-size:11.5px;margin-left:4px}
  select{width:100%;padding:9px 10px;border:1px solid var(--line);border-radius:9px;
         background:#fbfdff;color:var(--ink);font-size:13px;outline:none}
  select:focus{border-color:#93b4f8;box-shadow:0 0 0 3px #e3ecff}
  .actions{display:flex;gap:10px;margin-top:20px}
  button{font-family:inherit;font-size:13.5px;border-radius:10px;cursor:pointer;
         border:1px solid var(--line);background:#fff;color:#334155;padding:10px 16px}
  button:hover{border-color:#b8c6dc;background:#f8fafc}
  button.primary{background:linear-gradient(135deg,#1d4ed8,#2563eb);border-color:#1d4ed8;
         color:#fff;font-weight:700;padding:11px 26px;box-shadow:0 8px 18px rgba(29,78,216,.22)}
  button.primary:hover{filter:brightness(1.06)}
  button.ghost{background:#f8fafc}
  .result-card{padding:24px 24px 26px;position:sticky;top:20px}
  .empty{color:var(--muted);font-size:13.5px;line-height:1.9;padding:28px 4px}
  .risk-row{display:flex;align-items:center;gap:10px;margin:10px 0 4px}
  .badge{font-size:12.5px;font-weight:700;padding:4px 10px;border-radius:999px;white-space:nowrap}
  .badge.high{background:var(--red-soft);color:var(--red)}
  .badge.mid{background:#fff4e5;color:#b45309}
  .badge.low{background:var(--green-soft);color:var(--green)}
  .big{font-size:64px;font-weight:800;letter-spacing:-2px;line-height:1.05;margin:14px 0 6px}
  .big small{font-size:24px;font-weight:700;color:var(--muted);margin-left:4px}
  .bar{height:10px;border-radius:999px;background:#e9eef6;overflow:hidden;margin:14px 0 10px}
  .bar>div{height:100%;width:0;border-radius:999px;transition:width .45s ease}
  .summary{font-size:13px;color:#42506b;line-height:1.8;margin:8px 0 16px}
  h3{font-size:13.5px;margin:18px 0 8px;color:#334155}
  ul.ev{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:9px}
  ul.ev li{display:flex;justify-content:space-between;gap:10px;font-size:12.8px;
           padding:8px 10px;border:1px solid #eef2f8;border-radius:9px;background:#fbfdff}
  ul.ev .kl{color:var(--muted);font-variant-numeric:tabular-nums;white-space:nowrap}
  footer{max-width:1280px;margin:0 auto;padding:6px 40px 30px;color:var(--muted);font-size:12px}
  .dot{width:7px;height:7px;border-radius:50%;background:#22c55e;display:inline-block;margin-right:6px}
  @media (max-width:980px){main{grid-template-columns:1fr}.result-card{position:static}
    .grid{grid-template-columns:1fr}header,main,footer{padding-left:20px;padding-right:20px}}
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="logo">♥</div>
    <div>
      <h1>心脏病风险诊断</h1>
      <p class="sub">TAN 贝叶斯网络 · 13 项证据 · 变量消元精确推理</p>
    </div>
  </div>
  <div class="meta"><span class="dot"></span>模型已就绪<br>训练 <b>303</b> 例 · 测试准确率 <b>87.9%</b></div>
</header>
<main>
  <section class="card form-card">
    <div class="card-head">
      <div>
        <h2>检查指标</h2>
        <p class="hint">按近期体检/心电图结果选择；没有记录的指标请选择最接近的一档。</p>
      </div>
      <div class="actions" style="margin:0">
        <button id="sample" class="ghost">载入示例</button>
        <button id="reset" class="ghost">重置</button>
      </div>
    </div>
    <form id="form" class="grid" onsubmit="return false"></form>
    <div class="actions">
      <button id="run" class="primary">开始诊断</button>
    </div>
  </section>

  <aside class="card result-card">
    <h2>诊断结果</h2>
    <div id="empty" class="empty">填写左侧 13 项指标后点击“开始诊断”。<br><br>
      系统会给出 P(有心脏病)，并列出影响力最大的证据（去掉该证据后后验分布的 KL 变化）。</div>
    <div id="result" hidden>
      <div class="risk-row"><span id="badge" class="badge"></span><span id="riskText"></span></div>
      <div class="big" id="big"><span id="prob">--</span><small>%</small></div>
      <div class="bar"><div id="barFill"></div></div>
      <p id="summary" class="summary"></p>
      <h3>主要证据</h3>
      <ul id="contrib" class="ev"></ul>
    </div>
  </aside>
</main>
<footer>课程实验 · 贝叶斯网络与决策树从零实现 · 本结果不构成医学诊断，如有胸痛/气短等症状请及时就医。</footer>

<script>
let SCHEMA = null;
const $ = (id) => document.getElementById(id);

async function loadSchema(){
  const res = await fetch('/api/schema');
  SCHEMA = await res.json();
  const form = $('form');
  form.innerHTML = '';
  for (const f of SCHEMA.features){
    const wrap = document.createElement('div');
    wrap.className = 'field';
    const label = document.createElement('label');
    label.innerHTML = f.name + '<span>' + f.key + '</span>';
    const sel = document.createElement('select');
    sel.id = 'f_' + f.key;
    f.labels.forEach((text, i) => {
      const opt = document.createElement('option');
      opt.value = i; opt.textContent = text;
      sel.appendChild(opt);
    });
    wrap.appendChild(label); wrap.appendChild(sel); form.appendChild(wrap);
  }
  const params = new URLSearchParams(location.search);
  if (params.get('sample')) await loadSample(params.get('sample'));
}

async function loadSample(kind){
  const res = await fetch('/api/sample?kind=' + encodeURIComponent(kind || 'high'));
  if (!res.ok) return;
  const data = await res.json();
  for (const [k, v] of Object.entries(data.evidence)){
    const el = $('f_' + k);
    if (el) el.value = String(v);
  }
  await predict();
}

function evidence(){
  const out = {};
  for (const f of SCHEMA.features) out[f.key] = parseInt($('f_' + f.key).value, 10);
  return out;
}

async function predict(){
  const res = await fetch('/api/predict', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({evidence: evidence()})
  });
  if (!res.ok) return;
  const d = await res.json();
  $('empty').hidden = true;
  $('result').hidden = false;
  const pct = Math.round(d.posterior.yes * 1000) / 10;
  $('prob').textContent = pct.toFixed(1);
  $('badge').textContent = d.risk + '风险';
  $('badge').className = 'badge ' + d.risk_level;
  $('riskText').textContent = d.risk_text;
  const color = d.risk_level === 'high' ? '#c2413a' : (d.risk_level === 'mid' ? '#d97706' : '#0f766e');
  $('barFill').style.width = pct + '%';
  $('barFill').style.background = color;
  $('big') && ($('big').style.color = color);
  $('summary').textContent = d.summary;
  $('contrib').innerHTML = d.top.map(x =>
    '<li><span>' + x.name + '</span><span class="kl">KL ' + x.kl.toFixed(4) + '</span></li>'
  ).join('');
}

$('run').addEventListener('click', predict);
$('sample').addEventListener('click', () => loadSample('high'));
$('reset').addEventListener('click', () => {
  for (const f of SCHEMA.features) $('f_' + f.key).value = '0';
  $('result').hidden = true; $('empty').hidden = false;
});
loadSchema();
</script>
</body>
</html>"""


def _risk(p: float) -> tuple[str, str, str]:
    if p >= 0.7:
        return "高", "high", "建议尽快到心内科就诊，结合心电图、冠脉造影等进一步检查。"
    if p >= 0.4:
        return "中", "mid", "建议近期复查，并控制血压、血脂、血糖等危险因素。"
    return "低", "low", "保持健康生活方式；如出现胸痛、气短等症状仍应及时就医。"


class Handler(BaseHTTPRequestHandler):
    server_version = "HeartPlayground/1.0"
    models = None
    ds = None

    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, payload: dict):
        self._send(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif parsed.path == "/api/schema":
            self._json(200, {
                "features": [{"key": f.key, "name": f.name, "labels": list(f.labels),
                               "description": f.description} for f in FEATURES],
                "class_key": CLASS_KEY,
            })
        elif parsed.path == "/api/sample":
            kind = (parse_qs(parsed.query).get("kind") or ["high"])[0]
            self._json(200, self._sample(kind))
        elif parsed.path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
        else:
            self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/predict":
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(length) or b"{}")
            ev = data.get("evidence") or {}
            clean = {}
            for f in FEATURES:
                if f.key not in ev:
                    raise ValueError(f"缺少字段 {f.key}")
                v = int(ev[f.key])
                if not 0 <= v < f.size:
                    raise ValueError(f"{f.key} 取值越界")
                clean[f.key] = v
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)})
            return

        tan = self.models["tan"]
        post = tan.posterior(clean)
        risk, level, text = _risk(post[1])
        top = []
        for item in tan.evidence_contributions(clean)[:4]:
            feat = next(f for f in FEATURES if f.key == item["key"])
            top.append({"key": item["key"], "name": feat.name,
                        "label": feat.label(clean[item["key"]]),
                        "kl": round(item["kl"], 4),
                        "posterior_without": round(item["without"][1], 4)})
        self._json(200, {
            "posterior": {"yes": post[1], "no": post[0]},
            "risk": risk, "risk_level": level, "risk_text": text,
            "summary": f"基于 13 项证据，模型估计有心脏病的概率为 {post[1]:.1%}；"
                       f"阳性判定阈值 0.5。主要证据见下（KL 越大，说明该指标对本次判断影响越大）。",
            "top": top,
        })

    def _sample(self, kind: str) -> dict:
        ds, tan = self.ds, self.models["tan"]
        Xte, yte = ds.test
        posts = [tan.posterior(dict(row))[1] for row in Xte]
        if kind == "high":
            idx = max(range(len(Xte)), key=lambda i: posts[i])
        elif kind == "low":
            idx = min(range(len(Xte)), key=lambda i: posts[i])
        else:
            cand = [i for i, p in enumerate(posts) if 0.6 <= p <= 0.9]
            idx = (min(cand, key=lambda i: abs(posts[i] - 0.78)) if cand
                   else max(range(len(Xte)), key=lambda i: posts[i]))
        return {"evidence": dict(Xte[idx]), "true_label": int(yte[idx]),
                "posterior": round(posts[idx], 4)}


def create_server(models, ds, port: int = 8765):
    Handler.models = models
    Handler.ds = ds
    last_exc = None
    for candidate in range(port, port + 12):
        try:
            httpd = ThreadingHTTPServer(("127.0.0.1", candidate), Handler)
            httpd.daemon_threads = True
            return httpd, f"http://127.0.0.1:{candidate}/"
        except OSError as exc:
            last_exc = exc
    raise RuntimeError(f"无法绑定端口 {port}-{port + 11}：{last_exc}")