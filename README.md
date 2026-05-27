# 🛡️ TransformerWAF — AI-Powered Web Application Firewall

A next-generation WAF powered by DistilBERT that understands the *intent* of HTTP requests using NLP, not just pattern matching.

## Architecture

![TransformerWAF Architecture](docs/images/architecture.png)

```
Internet → [Reverse Proxy / TLS Termination]
               ↓
         [Fast-Path Filter] ── block → Log
               ↓ (pass)
         [DistilBERT Engine] ── malicious → Block + Log
               ↓ (benign)
         [Internal Web Server]
```

## Project Structure

```
waf-project/
├── waf_engine/          # Core AI inference engine (FastAPI)
│   ├── main.py          # FastAPI app & inference endpoint
│   ├── model.py         # DistilBERT model wrapper
│   ├── fast_filter.py   # Rule-based pre-filter
│   └── logger.py        # Structured threat logging
├── proxy/               # Reverse proxy & TLS interception
│   ├── proxy_server.py  # mitmproxy-based interceptor
│   └── tls_config.py    # Certificate management
├── dashboard/           # Real-time monitoring UI
│   └── index.html       # Single-file dashboard
├── data/                # Dataset management
│   ├── prepare_dataset.py
│   └── sample_data.csv
├── models/              # Saved fine-tuned model artifacts
├── scripts/
│   ├── train.py         # Fine-tuning script
│   ├── evaluate.py      # Model evaluation
│   └── shadow_mode.py   # Shadow mode runner
├── tests/
│   └── test_waf.py      # Unit & integration tests
├── config.yaml          # Central configuration
├── docker-compose.yml   # Full stack deployment
└── requirements.txt
```

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare training data
```bash
python data/prepare_dataset.py
```

### 3. Fine-tune the model
```bash
python scripts/train.py --epochs 3 --batch-size 16
```

### 4. Start the AI engine
```bash
uvicorn waf_engine.main:app --host 0.0.0.0 --port 8000
```

### 5. Start in Shadow Mode (log-only)
```bash
python scripts/shadow_mode.py --target http://localhost:3000
```

### 6. Docker (full stack)
```bash
docker-compose up
```

## Threat Categories
- `BENIGN` — Normal traffic
- `SQLI` — SQL Injection
- `XSS` — Cross-Site Scripting
- `LFI` — Local File Inclusion / Path Traversal
- `CMDI` — Command Injection
- `ANOMALY` — Unknown / Zero-Day pattern

## Shadow Mode vs Active Mode
Set `mode: shadow` or `mode: active` in `config.yaml`.
In shadow mode, the WAF logs decisions without blocking anything.
