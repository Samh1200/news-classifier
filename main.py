from fastapi import FastAPI
from transformers import pipeline

app = FastAPI()

print("Loading model...")
model = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
print("Model ready.")

CATEGORIES = [
    "politics",
    "technology",
    "science",
    "sports",
    "business",
    "health",
    "entertainment",
    "world news"
]

@app.get("/")
def root():
    return {"status": "ok"}

@app.get("/health")
def health():
    return {"status": "ok", "model": "facebook/bart-large-mnli"}

@app.get("/categories")
def categories():
    return {"categories": CATEGORIES}





@app.get("/classify")
def classify(text: str):
    result = model(text, candidate_labels=CATEGORIES)
    return {
        "text": text,
        "label": result["labels"][0],
        "score": round(result["scores"][0], 4),
        "all_scores": {
            label: round(score, 4)
            for label, score in zip(result["labels"], result["scores"])
        }
    }
