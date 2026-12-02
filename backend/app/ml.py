"""ML classifiers (topic and urgency of a client message), trained in ml/intents.py.

The model file ml/models/logiagent_ml.joblib is created by ml/train.py. If it is missing or outdated,
the server trains the model itself on startup (about a second) and saves it.
"""
import logging
import sys
from functools import lru_cache

from . import config

log = logging.getLogger(__name__)
ML_DIR = config.BACKEND_DIR.parent / "ml"
MODEL_PATH = ML_DIR / "models" / "logiagent_ml.joblib"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

COMPLAINT_ESCALATE = 0.6  # complaints above this probability go to a manager right away


@lru_cache(maxsize=1)
def model():
    try:
        import joblib
        import intents
    except ImportError as e:
        log.warning("ML disabled: %s", e)
        return None
    try:
        m = joblib.load(MODEL_PATH)
        if m.get("version") == intents.MODEL_VERSION:
            return m
    except (OSError, ValueError, EOFError, AttributeError, KeyError):
        pass
    log.info("Training ML classifiers (model file missing or outdated)")
    m = intents.train()
    try:
        MODEL_PATH.parent.mkdir(exist_ok=True)
        joblib.dump(m, MODEL_PATH)
    except OSError as e:
        log.warning("Could not save ML model: %s", e)
    return m


def classify(text: str) -> dict | None:
    """Topic and urgency of a message, or None if ML is unavailable."""
    m = model()
    if not m:
        return None
    import intents
    p_intent = m["intent"].predict_proba([text])[0]
    classes = list(m["intent"].classes_)
    best = max(range(len(classes)), key=lambda i: p_intent[i])
    p_urgent = dict(zip(m["urgent"].classes_, m["urgent"].predict_proba([text])[0])).get(True, 0.0)
    return {
        "intent": str(classes[best]),
        "intent_label": intents.INTENTS[classes[best]],
        "intent_conf": round(float(p_intent[best]), 2),
        "urgent": bool(p_urgent >= 0.5),
        "urgent_conf": round(float(p_urgent), 2),
    }
