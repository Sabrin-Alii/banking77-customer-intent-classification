"""Predict the intent of a new banking customer message."""
from __future__ import annotations

from pathlib import Path
import argparse
import joblib

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.joblib"


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict a BANKING77 customer-message intent.")
    parser.add_argument("text", nargs="+", help="A customer message in English.")
    args = parser.parse_args()
    message = " ".join(args.text).strip()
    if not message:
        parser.error("Please provide a non-empty message.")
    if not MODEL_PATH.exists():
        print("Best model not found. Run: python run_all.py")
        return 1
    model = joblib.load(MODEL_PATH)
    prediction = model.predict([message])[0]
    print("Message:", message)
    print("Predicted intent:", prediction)
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([message])[0]
        classes = model.classes_
        top = probabilities.argsort()[::-1][:3]
        print("Top alternatives:")
        for index in top:
            print(f"  {classes[index]}: {probabilities[index]:.4f}")
    else:
        print("This classifier does not provide calibrated probabilities.")
    print("Note: This is an educational prediction, not a bank decision or a substitute for human customer support.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
