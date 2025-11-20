# bot.py
"""
Predictharding - All-in-one Telegram bot file
Features:
 - /start
 - /predict <vals...>           (manual prediction using supplied recent values)
 - /predictlive                 (fetch live rounds via Selenium, predict next round)
 - /accuracy                    (compute accuracy from logged results)
 - /exportlog                   (dump predictions_log.csv -- useful for backups)
 - Auto logging to predictions_log.csv
 - Pending predictions: track predicted next round_id and fill actual_outcome on next fetch
 - Caching of live fetches to avoid repeated scraping

SECURE TOKEN USAGE (IMPORTANT):
 - Do NOT hardcode your Telegram token in this file.
 - Option A (recommended): export TELEGRAM_TOKEN into environment:
       export TELEGRAM_TOKEN="123456:ABC-DEF..."
 - Option B: create a .env file in the same directory with:
       TELEGRAM_TOKEN="123456:ABC-DEF..."
   This script will read .env automatically if present.

Place your model file at: ./model.pkl  (or set MODEL_PATH env var)

Before running:
  pip install -r requirements.txt
    (requirements: python-telegram-bot, joblib, pandas, selenium, python-dotenv)

Run:
  python bot.py

Note: Selenium requires chromedriver (matching your Chrome/Chromium) in PATH.
      Replace the placeholder CSS selectors in fetch_recent_rounds() after inspecting the site.
"""

import os
import time
import csv
import logging
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from typing import List, Tuple, Optional, Dict

# Telegram imports (python-telegram-bot v20+)
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes

# Selenium for live fetch
from selenium import webdriver
from selenium.webdriver.chrome.options import Options

# Optional: load .env if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# -------------------------
# CONFIG
# -------------------------
LOG_FILE = os.getenv("LOG_FILE", "predictions_log.csv")
MODEL_PATH = os.getenv("MODEL_PATH", "model.pkl")
GAME_URL = os.getenv(
    "GAME_URL",
    "https://bettomax.sl/en/virtuals/agregator/games?provider=5&code=aviator&demo=false&playBonus=false"
)
WAIT_SECONDS = int(os.getenv("WAIT_SECONDS", "5"))
NUM_ROUNDS = int(os.getenv("NUM_ROUNDS", "10"))
CACHE_SECONDS = int(os.getenv("CACHE_SECONDS", "30"))
PORT = int(os.getenv("PORT", "8443"))  # not used locally but left for deployers

# token is loaded from the environment; do not embed here
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
if not TELEGRAM_TOKEN:
    raise RuntimeError("TELEGRAM_TOKEN not found in environment. Set TELEGRAM_TOKEN before running.")

BOT_NAME = os.getenv("BOT_NAME", "Predictharding")
BOT_USERNAME = os.getenv("BOT_USERNAME", "@Predictharding_bot")

# -------------------------
# LOGGING
# -------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("predictharding")

# ensure log file exists and header is set
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "mode", "features", "prediction", "probability", "round_id", "actual_outcome"])

# -------------------------
# MODEL LOADER
# -------------------------
def load_model(path: str = MODEL_PATH):
    if not os.path.exists(path):
        logger.warning(f"Model file not found at {path}. Predictions will fail until you place your joblib model there.")
        return None
    model = joblib.load(path)
    logger.info(f"Loaded model from {path}")
    return model

MODEL = load_model()

# -------------------------
# FEATURE ENGINEERING
# -------------------------
def featurize_recent(recent_values: List[float], timestamp: Optional[datetime] = None) -> pd.DataFrame:
    if timestamp is None:
        timestamp = datetime.utcnow()
    n = len(recent_values)
    prev1 = recent_values[-1] if n >= 1 else 0.0
    prev2 = recent_values[-2] if n >= 2 else 0.0
    prev3 = recent_values[-3] if n >= 3 else 0.0
    rolling_mean3 = float(np.mean(recent_values[-3:])) if n >= 3 else float(np.mean(recent_values)) if n > 0 else 0.0
    rolling_std3 = float(np.std(recent_values[-3:])) if n >= 3 else float(np.std(recent_values)) if n > 0 else 0.0
    hour = timestamp.hour
    minute = timestamp.minute
    features = {
        "prev1": prev1,
        "prev2": prev2,
        "prev3": prev3,
        "rolling_mean3": rolling_mean3,
        "rolling_std3": rolling_std3,
        "hour": hour,
        "minute": minute
    }
    return pd.DataFrame([features])

# -------------------------
# CSV LOGGING
# -------------------------
def log_prediction_csv(features: Dict, prediction: Optional[str], probability: Optional[float],
                       round_id: Optional[str], mode: str, actual_outcome: Optional[str] = None):
    ts = datetime.utcnow().isoformat()
    with open(LOG_FILE, "a", newline="") as f:
        w = csv.writer(f)
        w.writerow([ts, mode, str(features), prediction, probability, round_id, actual_outcome])

# -------------------------
# CACHING & PENDING PREDICTIONS
# -------------------------
cache = {
    "multipliers": None,
    "round_ids": None,
    "timestamp": 0.0
}
pending_predictions: Dict[str, Dict] = {}  # {round_id: {features, prediction, probability, mode}}

# -------------------------
# SELENIUM LIVE FETCH
# -------------------------
def create_driver_headless() -> webdriver.Chrome:
    options = Options()
    # headless modern
    options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    # add other arguments if needed
    driver = webdriver.Chrome(options=options)
    return driver

def fetch_recent_rounds_selenium(n_rounds: int = NUM_ROUNDS) -> Tuple[List[float], List[str]]:
    """
    Uses Selenium to fetch recent multipliers and round_ids.
    IMPORTANT: Replace the placeholder CSS selectors below with the actual selectors from the page.
    Prefer to use a JSON/XHR endpoint if the site exposes one — faster and more reliable than Selenium.
    """
    logger.info("Starting Selenium fetch for recent rounds...")
    driver = create_driver_headless()
    try:
        driver.get(GAME_URL)
        time.sleep(WAIT_SECONDS)  # wait for JS to render
        # ---------- TODO: inspect the page and replace selectors ----------
        # Example placeholders - change these!
        # multiplier_selector = ".history .item .multiplier"
        # round_id_selector = ".history .item .round-id"
        multiplier_selector = ".multiplier-class"   # <<--- REPLACE
        round_id_selector = ".round-id-class"       # <<--- REPLACE
        # -----------------------------------------------------------------
        mult_elements = driver.find_elements("css selector", multiplier_selector)
        id_elements = driver.find_elements("css selector", round_id_selector)
        multipliers = []
        round_ids = []
        for el in mult_elements[:n_rounds]:
            text = el.text.strip().replace("x", "").replace(",", ".")
            try:
                val = float(text)
            except Exception:
                # fallback attempt: try to parse or skip
                continue
            multipliers.append(val)
        for el in id_elements[:n_rounds]:
            round_ids.append(el.text.strip())
        if not multipliers or not round_ids:
            logger.warning("Selenium fetched empty multipliers or round_ids. Check selectors or site changes.")
        return multipliers, round_ids
    finally:
        driver.quit()

def fetch_recent_rounds(n_rounds: int = NUM_ROUNDS) -> Tuple[List[float], List[str]]:
    """
    Wrapper that uses cache and the Selenium fetcher.
    """
    now = time.time()
    if cache["multipliers"] and (now - cache["timestamp"] < CACHE_SECONDS):
        logger.debug("Using cached rounds")
        return cache["multipliers"], cache["round_ids"]
    try:
        multipliers, round_ids = fetch_recent_rounds_selenium(n_rounds)
        cache["multipliers"] = multipliers
        cache["round_ids"] = round_ids
        cache["timestamp"] = now
        return multipliers, round_ids
    except Exception as e:
        logger.exception("fetch_recent_rounds failed: %s", e)
        # if cache present return stale
        if cache["multipliers"]:
            return cache["multipliers"], cache["round_ids"]
        raise

# -------------------------
# PREDICTION UTIL
# -------------------------
def model_predict_from_values(values: List[float]):
    """
    Returns (prediction, probability) based on loaded MODEL.
    If MODEL is not loaded returns (None, None).
    """
    if MODEL is None:
        return None, None
    features_df = featurize_recent(values)
    try:
        if hasattr(MODEL, "predict_proba"):
            prob = float(MODEL.predict_proba(features_df)[0][1])
            return None, prob
        else:
            pred = MODEL.predict(features_df)[0]
            return pred, None
    except Exception as e:
        logger.exception("Model prediction failed: %s", e)
        return None, None

# -------------------------
# TELEGRAM COMMAND HANDLERS
# -------------------------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (
        f"Hello — I am {BOT_NAME} ({BOT_USERNAME}).\n\n"
        "Commands:\n"
        "/predict <v1> <v2> ... - manual predict using recent values (e.g. /predict 1.2 2.5 1.0)\n"
        "/predictlive - fetch recent rounds from site and predict next round\n"
        "/accuracy - show accuracy over logged outcomes\n"
        "/exportlog - get predictions_log.csv file\n\n"
        "Note: site selectors may need update in the bot code to fetch live rounds."
    )
    await context.bot.send_message(chat_id=update.effective_chat.id, text=text)

async def predict_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    args = context.args
    if not args:
        await context.bot.send_message(chat_id=update.effective_chat.id, text="Usage: /predict 1.2 2.3 1.0")
        return
    try:
        vals = [float(x) for x in args]
    except Exception:
        await context.bot.send_message(chat_id=update.effective_chat.id, text="Could not parse numbers.")
        return
    pred, prob = model_predict_from_values(vals)
    features = featurize_recent(vals).to_dict(orient="records")[0]
    if prob is not None:
        await context.bot.send_message(chat_id=update.effective_chat.id,
                                       text=f"Predicted probability (class1): {prob:.3f}\nFeatures: {features}")
        # log without round_id because manual
        log_prediction_csv(features=features, prediction=None, probability=prob, round_id=None, mode="manual")
    else:
        await context.bot.send_message(chat_id=update.effective_chat.id,
                                       text=f"Predicted: {pred}\nFeatures: {features}")
        log_prediction_csv(features=features, prediction=pred, probability=None, round_id=None, mode="manual")

async def predictlive(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await context.bot.send_message(chat_id=update.effective_chat.id, text="Fetching live rounds... (this may take a few seconds)")
    try:
        multipliers, round_ids = fetch_recent_rounds()
    except Exception as e:
        await context.bot.send_message(chat_id=update.effective_chat.id, text=f"Error fetching live rounds: {e}")
        return
    if not multipliers or not round_ids:
        await context.bot.send_message(chat_id=update.effective_chat.id, text="No recent rounds found.")
        return

    # First: fill actual outcomes for any pending predictions that match fetched round_ids
    for pending_rid in list(pending_predictions.keys()):
        if pending_rid in round_ids:
            idx = round_ids.index(pending_rid)
            actual_val = multipliers[idx]
            entry = pending_predictions[pending_rid]
            # Update CSV row: we will append a row now with actual_outcome (we logged earlier without actual)
            log_prediction_csv(features=entry["features"],
                               prediction=entry.get("prediction"),
                               probability=entry.get("probability"),
                               round_id=pending_rid,
                               mode=entry.get("mode"),
                               actual_outcome=str(actual_val))
            # remove pending
            del pending_predictions[pending_rid]

    # Build features from recent multipliers
    features_df = featurize_recent(multipliers)
    features = features_df.to_dict(orient="records")[0]

    # predict
    if MODEL is None:
        await context.bot.send_message(chat_id=update.effective_chat.id, text="Model not loaded on server. Place model.pkl in working dir.")
        return

    try:
        if hasattr(MODEL, "predict_proba"):
            prob = float(MODEL.predict_proba(features_df)[0][1])
            # schedule pending for next round id (top of list)
            next_round_id = round_ids[0] if len(round_ids) > 0 else None
            pending_predictions[next_round_id] = {"features": features, "prediction": None, "probability": prob, "mode": "live"}
            # log current prediction (without actual_outcome yet)
            log_prediction_csv(features=features, prediction=None, probability=prob, round_id=next_round_id, mode="live")
            await context.bot.send_message(chat_id=update.effective_chat.id,
                                           text=f"Predicted probability (class1) for next round ({next_round_id}): {prob:.3f}\nRecent: {multipliers}")
        else:
            pred = MODEL.predict(features_df)[0]
            next_round_id = round_ids[0] if len(round_ids) > 0 else None
            pending_predictions[next_round_id] = {"features": features, "prediction": pred, "probability": None, "mode": "live"}
            log_prediction_csv(features=features, prediction=pred, probability=None, round_id=next_round_id, mode="live")
            await context.bot.send_message(chat_id=update.effective_chat.id,
                                           text=f"Predicted value for next round ({next_round_id}): {pred}\nRecent: {multipliers}")
    except Exception as e:
        logger.exception("Error when making model prediction: %s", e)
        await context.bot.send_message(chat_id=update.effective_chat.id, text=f"Prediction failed: {e}")

async def accuracy_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # read CSV and compute accuracy where actual_outcome is not empty
    if not os.path.exists(LOG_FILE):
        await context.bot.send_message(chat_id=update.effective_chat.id, text="No log file found.")
        return
    df = pd.read_csv(LOG_FILE)
    df_known = df[df["actual_outcome"].notnull() & df["actual_outcome"].notna() & (df["actual_outcome"] != "None")]
    if df_known.empty:
        await context.bot.send_message(chat_id=update.effective_chat.id, text="No predictions have actual outcomes yet.")
        return

    # If discrete predictions were logged (prediction column), compute simple equal-match accuracy
    if df_known["prediction"].notnull().any():
        # attempt numeric compare if both numeric-like
        def cmp(row):
            try:
                return float(row["prediction"]) == float(row["actual_outcome"])
            except Exception:
                return str(row["prediction"]) == str(row["actual_outcome"])
        df_known["correct"] = df_known.apply(cmp, axis=1)
        accuracy = df_known["correct"].mean()
        text = f"Evaluated predictions: {len(df_known)}\nAccuracy: {accuracy:.2%}"
        await context.bot.send_message(chat_id=update.effective_chat.id, text=text)
    else:
        # Otherwise report average probability calibration
        probs = pd.to_numeric(df_known["probability"], errors="coerce").dropna()
        if probs.empty:
            await context.bot.send_message(chat_id=update.effective_chat.id, text="No usable prediction fields to compute accuracy.")
            return
        avg_prob = probs.mean()
        text = f"Evaluated predictions: {len(df_known)}\nAverage predicted probability: {avg_prob:.3f}"
        await context.bot.send_message(chat_id=update.effective_chat.id, text=text)

async def exportlog_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not os.path.exists(LOG_FILE):
        await context.bot.send_message(chat_id=update.effective_chat.id, text="No log to export.")
        return
    # send file
    await context.bot.send_document(chat_id=update.effective_chat.id, document=open(LOG_FILE, "rb"))

# -------------------------
# APPLICATION START
# -------------------------
def main():
    # Create and run the Telegram bot
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("predict", predict_cmd))
    app.add_handler(CommandHandler("predictlive", predictlive))
    app.add_handler(CommandHandler("accuracy", accuracy_cmd))
    app.add_handler(CommandHandler("exportlog", exportlog_cmd))

    logger.info(f"Starting bot {BOT_NAME} with username {BOT_USERNAME}")
    app.run_polling()

if __name__ == "__main__":
    main()
