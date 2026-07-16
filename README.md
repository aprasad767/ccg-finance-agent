# Intel CCG Finance Agent

Interactive finance analysis over a SKU-level product database: Price-Volume-Mix
(PVM) bridges between periods and What-If gross margin scenario modeling. All
calculations are deterministic Pandas operations (`engine.py`) over
`database.csv` (mock Q1_2026 / Q2_2026 SKU data).

Three ways to use the same calculation engine:

| File | Interface | Use |
|---|---|---|
| `app.py` | Streamlit web UI | Interactive dashboard — this is what you deploy for people to click around in |
| `main.py` | FastAPI HTTP API | REST endpoints (`/periods`, `/skus`, `/sku-data`, `/pvm`, `/what-if`) for programmatic access |
| `server.py` | MCP server | Exposes the same tools to MCP clients (Claude Code, Claude Desktop, etc.) |

## Run locally

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Opens at `http://localhost:8501`.

### Chat ("Ask" tab)

The fourth tab is a chat interface: ask questions about the data, the PVM/
What-If math, or run scenarios in plain English. It's powered by the Claude
API — Claude calls the same `engine.py` functions used by the other tabs as
tools, so answers are grounded in real calculations, not guesses.

Requires an `ANTHROPIC_API_KEY`:

- **Locally**: `export ANTHROPIC_API_KEY=sk-ant-...` before running `streamlit
  run app.py`, or put it in `.streamlit/secrets.toml` (gitignored):
  ```toml
  ANTHROPIC_API_KEY = "sk-ant-..."
  ```
- **On Streamlit Community Cloud**: see the Secrets step below.

Without a key, the rest of the app (SKU Data / PVM Bridge / What-If Scenario)
works normally — only the Ask tab is disabled, with an in-app message
explaining how to enable it.

## Deploy (Streamlit Community Cloud — free, from GitHub)

1. Push this repo to GitHub (public or private).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, pick this repo/branch, and set the main file path to `app.py`.
4. **Before or after deploying**, add your Anthropic key so the Ask tab works:
   in the app's **⋮ menu → Settings → Secrets**, add:
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   ```
   Save — Streamlit Cloud restarts the app with the secret available as
   `st.secrets["ANTHROPIC_API_KEY"]`. This is the only new configuration
   needed beyond the original setup; everything else (`requirements.txt`,
   main file path) is unchanged.
5. Click **Deploy**.

Streamlit Cloud installs `requirements.txt` and runs `app.py` for you — no
server to manage. The resulting URL is shareable; anyone with the link can
use the app concurrently (each visitor gets their own session state; the
underlying data/calculations are read-only and safe to share). Chat requests
run under your Anthropic API key and are billed to your account — anyone
with the link can use the Ask tab, so treat the URL accordingly if cost is a
concern.

To update: push to the branch Streamlit Cloud is tracking — it redeploys
automatically. Editing a secret does not require a push; it restarts the app
on its own.

### Swapping in real data

Replace `database.csv` (same columns: `Period, Segment, SKU, Units, ASP,
COGS_Per_Unit`) and push. No code changes needed as long as the column
contract holds — see the docstring at the top of `engine.py`.

## Project layout

- `engine.py` — pure Pandas calculation engine (data loading, PVM bridge, What-If scenarios). No I/O beyond reading `database.csv`; every function is a pure function of its inputs.
- `app.py` — Streamlit UI (four tabs: SKU Data, PVM Bridge, What-If Scenario, Ask).
- `main.py` — optional FastAPI wrapper, run with `uvicorn main:app --reload`.
- `server.py` — optional MCP server, run with `python server.py`.
- `database.csv` — the SKU database.

## PVM bridge math

Two reconciling decompositions, both exact (no residual/plug):

- **Revenue bridge**: `Price_Effect + Volume_Effect + Mix_Effect` sums exactly
  to the revenue change. Volume/Mix are valued at the prior period's price.
- **Gross margin bridge**: `Price_Effect + Volume_Effect_GM + Mix_Effect_GM +
  Cost_Effect` sums exactly to the gross-margin change. Volume/Mix are valued
  at the prior period's *unit margin* (price − cost) rather than price, since
  volume and mix changes flow through to margin dollars at the margin rate.

See `_pvm_bridge()` in `engine.py` for the full derivation.
