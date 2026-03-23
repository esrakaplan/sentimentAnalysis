"""
Hugging Face NLP - Text Classification & Sentiment Analysis
============================================================
Uses: distilbert-base-uncased-finetuned-sst-2-english
"""

from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch
from typing import Union


# ── Constants ──────────────────────────────────────────────────────────────────
MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
BATCH_SIZE = 8
MAX_LENGTH = 512

SAMPLE_TEXTS = [
    "I absolutely loved this movie! The acting was phenomenal.",
    "This product is terrible. Completely waste of money.",
    "The weather today is okay, nothing special.",
    "Best experience I've ever had. Highly recommend!",
    "I'm not sure how I feel about this. It has pros and cons.",
    "Horrible customer service. Never coming back.",
    "The food was delicious and the ambiance was great.",
    "Disappointing results after months of use.",
]


# ── Model Loading ───────────────────────────────────────────────────────────────
def load_model(model_name: str = MODEL_NAME):
    """Load tokenizer and model from Hugging Face Hub."""
    print(f"\n📦 Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    device = 0 if torch.cuda.is_available() else -1
    device_name = "GPU (CUDA)" if device == 0 else "CPU"
    print(f"✅ Model loaded successfully | Device: {device_name}")
    return tokenizer, model, device


def build_pipeline(tokenizer, model, device: int):
    """Build the sentiment analysis pipeline."""
    classifier = pipeline(
        task="sentiment-analysis",
        model=model,
        tokenizer=tokenizer,
        device=device,
        truncation=True,
        max_length=MAX_LENGTH,
    )
    return classifier


# ── Prediction ──────────────────────────────────────────────────────────────────
def predict_single(classifier, text: str) -> dict:
    """Run sentiment prediction on a single text."""
    result = classifier(text)[0]
    return {
        "text": text,
        "label": result["label"],
        "score": round(result["score"], 4),
        "confidence": f"{result['score'] * 100:.2f}%",
    }


def predict_batch(classifier, texts: list[str]) -> list[dict]:
    """Run sentiment prediction on a batch of texts."""
    results = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        batch_results = classifier(batch)
        for text, res in zip(batch, batch_results):
            results.append({
                "text": text,
                "label": res["label"],
                "score": round(res["score"], 4),
                "confidence": f"{res['score'] * 100:.2f}%",
            })
    return results


# ── Display ─────────────────────────────────────────────────────────────────────
def display_result(result: dict, index: int = None) -> None:
    """Pretty-print a single prediction result."""
    label_emoji = "🟢" if result["label"] == "POSITIVE" else "🔴"
    prefix = f"[{index}] " if index is not None else ""
    print(f"\n{prefix}Text     : {result['text'][:80]}{'...' if len(result['text']) > 80 else ''}")
    print(f"   Label    : {label_emoji} {result['label']}")
    print(f"   Confidence: {result['confidence']}")


def display_summary(results: list[dict]) -> None:
    """Print a summary of batch prediction results."""
    positive = sum(1 for r in results if r["label"] == "POSITIVE")
    negative = len(results) - positive
    avg_score = sum(r["score"] for r in results) / len(results)

    print("\n" + "=" * 60)
    print("📊 BATCH SUMMARY")
    print("=" * 60)
    print(f"  Total texts  : {len(results)}")
    print(f"  🟢 Positive  : {positive} ({positive/len(results)*100:.1f}%)")
    print(f"  🔴 Negative  : {negative} ({negative/len(results)*100:.1f}%)")
    print(f"  Avg confidence: {avg_score * 100:.2f}%")
    print("=" * 60)


# ── Interactive Mode ─────────────────────────────────────────────────────────────
def interactive_mode(classifier) -> None:
    """Allow the user to type custom texts for real-time analysis."""
    print("\n" + "=" * 60)
    print("💬 INTERACTIVE MODE  |  type 'quit' to exit")
    print("=" * 60)

    while True:
        user_input = input("\nEnter text: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            print("👋 Exiting interactive mode.")
            break
        if not user_input:
            print("⚠️  Empty input — please enter some text.")
            continue
        result = predict_single(classifier, user_input)
        display_result(result)


# ── Main ─────────────────────────────────────────────────────────────────────────
def main() -> None:
    print("=" * 60)
    print("🤗 HUGGING FACE  —  Sentiment Analysis")
    print("=" * 60)

    # 1. Load model
    tokenizer, model, device = load_model()
    classifier = build_pipeline(tokenizer, model, device)

    # 2. Batch prediction on sample texts
    print("\n📝 Running batch prediction on sample texts...")
    batch_results = predict_batch(classifier, SAMPLE_TEXTS)

    print("\n" + "=" * 60)
    print("BATCH RESULTS")
    print("=" * 60)
    for idx, result in enumerate(batch_results, start=1):
        display_result(result, index=idx)

    display_summary(batch_results)

    # 3. Interactive mode
    interactive_mode(classifier)


if __name__ == "__main__":
    main()