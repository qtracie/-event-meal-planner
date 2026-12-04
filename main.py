"""
Event Meal Planner — FastAPI backend.

Flow (mirrors the PROtract pattern):
  1. /api/quicklook  -> fast model gives a plain-language first look at the event
  2. /api/plan       -> strong model returns a structured menu (via tool use / JSON)
  3. Python then does the parts an LLM should NOT be trusted with:
       - scaling quantities to the guest count
       - building the shopping list and cost total
       - checking that every dietary group can eat something in every course
       - flagging dishes that contain an allergen a guest has

Run:  uvicorn main:app --reload --port 8000
No ANTHROPIC_API_KEY set? The app runs in DEMO mode with a canned plan.
"""

import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE = Path(__file__).parent
FAST_MODEL = os.getenv("FAST_MODEL", "claude-haiku-5-5")
PLAN_MODEL = os.getenv("PLAN_MODEL", "claude-opus-5-5")
DEMO_MODE = not os.getenv("ANTHROPIC_API_KEY")

client = None
if not DEMO_MODE:
    import anthropic
    client = anthropic.Anthropic()

app = FastAPI(title="Event Meal Planner")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


# ---------------------------------------------------------------- input model
class EventRequest(BaseModel):
    event_name: str = "Untitled event"
    event_type: str = "Corporate lunch"
    guests: int = Field(ge=1, le=5000)
    budget_usd: float | None = None
    service_style: str = "Buffet"
    meals: str = "Lunch"
    cuisine: str = ""
    dietary: str = ""          # "vegetarian: 6\ngluten-free: 3\nnut allergy: 2"
    notes: str = ""            # free text: venue has no oven, halal caterer, etc.
    buffer_pct: float = 10     # extra food on top of exact portions


# Canonical labels so "veggie", "Vegetarian", "no meat" all match.
DIET_ALIASES = {
    "vegetarian": ["vegetarian", "veggie", "no meat"],
    "vegan": ["vegan", "plant based", "plant-based"],
    "gluten_free": ["gluten", "celiac", "coeliac", "gf"],
    "dairy_free": ["dairy", "lactose"],
    "halal": ["halal"],
    "kosher": ["kosher"],
    "pescatarian": ["pescatarian", "pescetarian"],
}
ALLERGEN_ALIASES = {
    "nuts": ["nut", "peanut", "tree nut", "almond", "cashew"],
    "shellfish": ["shellfish", "shrimp", "crab", "lobster"],
    "fish": ["fish allergy"],
    "eggs": ["egg"],
    "soy": ["soy"],
    "sesame": ["sesame"],
    "dairy": ["milk allergy", "dairy allergy"],
    "gluten": ["wheat allergy"],
}


def parse_dietary(text: str) -> dict:
    """'vegetarian: 6\\nnut allergy: 2' -> {'diets': {...}, 'allergens': {...}}"""
    diets, allergens = defaultdict(int), defaultdict(int)
    for line in text.splitlines():
        if not line.strip():
            continue
        m = re.match(r"\s*(.+?)\s*[:=\-]\s*(\d+)\s*$", line)
        label, count = (m.group(1), int(m.group(2))) if m else (line.strip(), 1)
        low = label.lower()
        if "allerg" in low or any(a in low for a in ("peanut", "shellfish", "sesame")):
            for key, words in ALLERGEN_ALIASES.items():
                if any(w in low for w in words):
                    allergens[key] += count
                    break
            else:
                allergens[low] += count
            continue
        for key, words in DIET_ALIASES.items():
            if any(w in low for w in words):
                diets[key] += count
                break
        else:
            diets[low.replace(" ", "_")] += count
    return {"diets": dict(diets), "allergens": dict(allergens)}


# ------------------------------------------------------------ LLM tool schema
PLAN_TOOL = {
    "name": "submit_meal_plan",
    "description": "Submit the full event meal plan.",
    "input_schema": {
        "type": "object",
        "required": ["menu", "timeline", "watchouts"],
        "properties": {
            "menu": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["course", "dish", "description", "portions_per_guest",
                                 "diet_tags", "allergens", "ingredients"],
                    "properties": {
                        "course": {"type": "string", "description": "Appetizer, Main, Side, Dessert, Drink"},
                        "dish": {"type": "string"},
                        "description": {"type": "string"},
                        "portions_per_guest": {"type": "number",
                            "description": "Expected servings per guest, e.g. 0.5 if two mains are offered"},
                        "diet_tags": {"type": "array", "items": {"type": "string",
                            "enum": list(DIET_ALIASES.keys())}},
                        "allergens": {"type": "array", "items": {"type": "string",
                            "enum": list(ALLERGEN_ALIASES.keys())}},
                        "ingredients": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "required": ["name", "qty_per_serving", "unit", "unit_cost_usd", "section"],
                                "properties": {
                                    "name": {"type": "string"},
                                    "qty_per_serving": {"type": "number"},
                                    "unit": {"type": "string", "description": "g, ml, each"},
                                    "unit_cost_usd": {"type": "number",
                                        "description": "Estimated US grocery cost per ONE unit (per g, per ml, per each)"},
                                    "section": {"type": "string",
                                        "description": "Produce, Meat & Seafood, Dairy, Pantry, Bakery, Frozen, Beverages"},
                                },
                            },
                        },
                    },
                },
            },
            "timeline": {"type": "array", "items": {"type": "object",
                "required": ["when", "task"],
                "properties": {"when": {"type": "string"}, "task": {"type": "string"}}}},
            "watchouts": {"type": "array", "items": {"type": "string"}},
        },
    },
}

SYSTEM = """You are an experienced event caterer and menu planner.
Plan a menu for the event below. Rules:
- Every dietary group listed must have at least one dish they can eat in EVERY course.
- Tag diet_tags honestly: only tag a dish 'vegan' if it has no animal products at all.
- List every allergen a dish contains, including hidden ones (pesto -> nuts, soy sauce -> soy & gluten).
- Respect the service style, budget and any venue constraints in the notes.
- qty_per_serving is per ONE serving; the app will scale to the guest count itself.
- Do NOT compute totals or shopping lists; the app does that.
- Timeline: work backwards from the event (e.g. 'T-7 days', 'T-1 day', 'T-2 hours').
- Watchouts: short, practical risks (food safety, timing, equipment, budget)."""


def event_brief(req: EventRequest, parsed: dict) -> str:
    return json.dumps({
        "event": req.event_name, "type": req.event_type, "guests": req.guests,
        "budget_usd": req.budget_usd, "service_style": req.service_style,
        "meals": req.meals, "cuisine_preferences": req.cuisine,
        "dietary_groups": parsed["diets"], "allergies": parsed["allergens"],
        "notes": req.notes,
    }, indent=2)


# --------------------------------------------------------------- endpoints
@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/api/status")
def status():
    return {"demo_mode": DEMO_MODE, "plan_model": PLAN_MODEL, "fast_model": FAST_MODEL}


@app.get("/api/sample")
def sample():
    return json.loads((BASE / "sample_event.json").read_text())


@app.post("/api/quicklook")
def quicklook(req: EventRequest):
    parsed = parse_dietary(req.dietary)
    if DEMO_MODE:
        return {"text": demo_quicklook(req, parsed)}
    msg = client.messages.create(
        model=FAST_MODEL, max_tokens=300,
        system="In 3-4 plain sentences, summarise this event for a caterer: who, how many, "
               "what makes it tricky (diets, allergies, budget per head, venue). No lists.",
        messages=[{"role": "user", "content": event_brief(req, parsed)}],
    )
    return {"text": msg.content[0].text}


@app.post("/api/plan")
def plan(req: EventRequest):
    parsed = parse_dietary(req.dietary)
    if DEMO_MODE:
        raw = json.loads((BASE / "demo_plan.json").read_text())
    else:
        msg = client.messages.create(
            model=PLAN_MODEL, max_tokens=8000, system=SYSTEM,
            tools=[PLAN_TOOL], tool_choice={"type": "tool", "name": "submit_meal_plan"},
            messages=[{"role": "user", "content": event_brief(req, parsed)}],
        )
        block = next((b for b in msg.content if b.type == "tool_use"), None)
        if block is None:
            raise HTTPException(502, "Model did not return a plan")
        raw = block.input
    return build_plan(req, parsed, raw)


# ------------------------------------------------- deterministic post-processing
def build_plan(req: EventRequest, parsed: dict, raw: dict) -> dict:
    buffer = 1 + req.buffer_pct / 100
    shopping = {}
    total_cost = 0.0

    for dish in raw["menu"]:
        servings = math.ceil(req.guests * dish["portions_per_guest"] * buffer)
        dish["servings"] = servings
        dish_cost = 0.0
        for ing in dish["ingredients"]:
            qty = ing["qty_per_serving"] * servings
            cost = qty * ing["unit_cost_usd"]
            dish_cost += cost
            key = (ing["name"].strip().lower(), ing["unit"])
            row = shopping.setdefault(key, {"item": ing["name"], "unit": ing["unit"],
                                            "qty": 0.0, "cost_usd": 0.0,
                                            "section": ing["section"], "used_in": []})
            row["qty"] += qty
            row["cost_usd"] += cost
            row["used_in"].append(dish["dish"])
        dish["est_cost_usd"] = round(dish_cost, 2)
        total_cost += dish_cost

    shopping_list = sorted(
        ({**r, "qty": nice_qty(r["qty"], r["unit"]), "cost_usd": round(r["cost_usd"], 2)}
         for r in shopping.values()),
        key=lambda r: (r["section"], r["item"]))

    coverage, gaps = check_coverage(raw["menu"], parsed["diets"])
    allergen_flags = check_allergens(raw["menu"], parsed["allergens"])

    return {
        "demo_mode": DEMO_MODE,
        "guests": req.guests,
        "parsed_dietary": parsed,
        "menu": raw["menu"],
        "shopping_list": shopping_list,
        "cost": {
            "total_usd": round(total_cost, 2),
            "per_guest_usd": round(total_cost / req.guests, 2),
            "budget_usd": req.budget_usd,
            "over_budget": bool(req.budget_usd and total_cost > req.budget_usd),
        },
        "coverage": coverage,
        "coverage_gaps": gaps,
        "allergen_flags": allergen_flags,
        "timeline": raw["timeline"],
        "watchouts": raw["watchouts"],
    }


def nice_qty(qty: float, unit: str) -> str:
    u = unit.lower()
    if u == "g" and qty >= 1000:
        return f"{qty/1000:.1f} kg"
    if u == "ml" and qty >= 1000:
        return f"{qty/1000:.1f} L"
    if u in ("each", "pc", "pcs", "unit"):
        return f"{math.ceil(qty)} {unit}"
    return f"{qty:.0f} {unit}"


def check_coverage(menu: list, diets: dict):
    """For every dietary group x course: how many dishes can they eat?"""
    courses = list(dict.fromkeys(d["course"] for d in menu))
    groups = list(diets.keys())
    # vegans can eat vegan dishes; vegetarians can eat vegetarian OR vegan, etc.
    implies = {"vegetarian": {"vegetarian", "vegan"}, "pescatarian": {"pescatarian", "vegetarian", "vegan"}}
    table, gaps = [], []
    for g in groups:
        ok_tags = implies.get(g, {g})
        row = {"group": g, "guests": diets[g], "courses": {}}
        for c in courses:
            n = sum(1 for d in menu if d["course"] == c and ok_tags & set(d["diet_tags"]))
            row["courses"][c] = n
            if n == 0 and c.lower() != "drink":
                gaps.append(f"No {c.lower()} for {g.replace('_', ' ')} guests ({diets[g]})")
        table.append(row)
    return {"courses": courses, "rows": table}, gaps


def check_allergens(menu: list, allergens: dict):
    flags = []
    for a, n in allergens.items():
        hits = [d["dish"] for d in menu if a in d["allergens"]]
        if hits:
            flags.append({"allergen": a, "guests": n, "dishes": hits,
                          "action": "Label clearly and serve separately with its own utensils"})
    return flags


def demo_quicklook(req: EventRequest, parsed: dict) -> str:
    per_head = f"${req.budget_usd / req.guests:.0f} per head" if req.budget_usd else "no set budget"
    d = ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in parsed["diets"].items()) or "no special diets"
    a = ", ".join(f"{v} with {k} allergy" for k, v in parsed["allergens"].items())
    return (f"{req.event_name}: a {req.service_style.lower()} {req.meals.lower()} for {req.guests} guests "
            f"with {per_head}. Dietary needs: {d}{'; ' + a if a else ''}. "
            f"(Demo mode: set ANTHROPIC_API_KEY for a real AI first look.)")
