# QuantBot UI — Green/Gold on Dark Teal Navy

## Theme Colors
| Variable | Hex | Usage |
|----------|-----|-------|
| `--green` | `#00FF7F` | Neon green — success, buy signals, primary actions |
| `--gold` | `#FFD700` | Gold — warnings, accents, drawdown gauge |
| `--dark-navy` | `#0A192F` | Darkest teal navy — page background |
| `--teal` | `#172A45` | Teal navy — sidebar, metric cards, tables |
| `--dark-teal` | `#0F2640` | Slightly lighter teal — chart backgrounds, inputs |
| `--text-light` | `#cad0d6` | Main text |
| `--text-muted` | `#888888` | Secondary text |
| `--red` | `#FF4444` | Sell signals, errors |

## File Structure
```
ui/
├── app.py                          # Streamlit dashboard (live version)
├── README.md                       # This file
├── run_ui.py                       # Launcher script (at project root)
└── mockup/
    ├── index.html                  # Navigation hub
    ├── dashboard.html              # Dashboard page mockup
    ├── strategies.html             # Strategy performance page
    ├── risk.html                   # Risk dashboard page
    ├── backtesting.html            # Walk-forward / MC page
    ├── admin.html                  # Config editor with CONFIRM warning
    └── assets/
        ├── styles.css              # Shared Green/Gold/Dark Teal Navy CSS
        └── charts.js               # Chart placeholder interactivity
```

## Running the Mockups (No Server Required)
```bash
# Just open in any browser — no Python or account needed
open ui/mockup/index.html
# or double-click:
ui/mockup/index.html
```

## Running the Live Streamlit Dashboard
```bash
# Install deps (already in requirements.txt)
pip install streamlit plotly

# Run
streamlit run ui/app.py --server.port 8501
```

## Master Settings File
All UI values reference `config/settings.py` — there are NO hardcoded values in the UI layer. The Admin page allows live editing of:
- All 35+ configuration constants
- API keys (via .env, masked as password fields)
- MOO3 GP parameters
- Risk limits and circuit breakers
- Walk-forward and Monte Carlo settings

## Admin Warning Flow
1. Warning banner displayed on Admin page: "Changing configuration values can significantly affect trading behavior..."
2. Save button opens a confirmation form
3. User must type `CONFIRM` exactly to proceed
4. Changes written to `config/settings.py` and/or `.env`
5. Cache is cleared so new values take effect immediately
