# Event Meal Planner

AI-native event catering planner: from guest list to a full menu, shopping list, cost estimate and prep timeline in minutes.

## How it works
1. **First look**: a fast model (`claude-haiku-5-5`) summarises the event in plain language while the full plan runs.
2. **Full plan**: `claude-opus-5-5` returns a structured menu through tool use (JSON schema in `main.py`).
3. **Deterministic checks in Python** (the AI is not trusted with these):
   - scales every ingredient to the guest count plus a safety buffer
   - merges ingredients into one shopping list grouped by store section, with cost
   - checks every dietary group has a dish in every course (coverage matrix)
   - flags dishes containing an allergen a guest has
   - compares total cost against the budget

## Run it (GitHub Codespaces)
1. Push this folder to a GitHub repo and open it in a Codespace.
2. Optional: add `ANTHROPIC_API_KEY` as a Codespaces secret. Without it the app runs in **demo mode** with a canned plan.
3. `uvicorn main:app --reload --port 8000` and open the forwarded port.

Locally: `pip install -r requirements.txt`, then `export ANTHROPIC_API_KEY=...` and run the same command.

## Files
- `main.py`: API, prompt, tool schema, post-processing and checks
- `static/index.html`: the whole frontend (HTML/CSS/JS, no build step)
- `sample_event.json`: the "Load sample" event
- `demo_plan.json`: canned plan for demo mode

## RSVP import
The CSV upload looks for any column whose header contains "diet" or "allerg" and counts each value (split on `;` or `/`). Guest count = number of rows.

## Ideas to extend
- Recipe/price lookup from a real dataset (e.g. USDA prices) instead of model estimates
- Leftover / waste estimate by service style
- Export shopping list to CSV or Google Sheets
- Evaluation: run 20 test events and count coverage gaps and allergen misses before vs after the checks

## Final presentation and prototype
- **Video:** [`video/Event Planner Presentation Video.mp4`](video/Event%20Planner%20Presentation%20Video.mp4), the final presentation and demo
- **Prototype (live):** https://claude.ai/artifact/XtYRrvesHZ2b4MRYxcx5pL
- **Prototype (offline copy):** [`prototype/index.html`](prototype/index.html). Download it and open it in a browser. The live version saves data between visits; the offline copy runs on its own without that.
