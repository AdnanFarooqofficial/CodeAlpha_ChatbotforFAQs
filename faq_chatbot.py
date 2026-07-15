"""
FAQ Chatbot
-----------
Matches a user's question against a bank of FAQs using NLTK preprocessing
(tokenize, lowercase, remove stopwords, lemmatize) and TF-IDF + cosine
similarity, then returns the best-matching answer.

Usage:
    python3 faq_chatbot.py            # interactive CLI chat
    python3 faq_chatbot.py --demo     # run a few sample questions and exit
"""

import argparse
import csv
import json
import string
import sys
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Setup: make sure the NLTK data we need is available (silent if already there)
# ---------------------------------------------------------------------------
for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(
            f"tokenizers/{pkg}" if "punkt" in pkg else f"corpora/{pkg}"
        )
    except LookupError:
        nltk.download(pkg, quiet=True)

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()
PUNCT_TABLE = str.maketrans("", "", string.punctuation)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def preprocess(text: str) -> str:
    """Lowercase, strip punctuation, tokenize, remove stopwords, lemmatize."""
    text = text.lower().translate(PUNCT_TABLE)
    tokens = word_tokenize(text)
    cleaned = [
        LEMMATIZER.lemmatize(tok)
        for tok in tokens
        if tok.isalpha() and tok not in STOP_WORDS
    ]
    return " ".join(cleaned)


# ---------------------------------------------------------------------------
# FAQ store + matcher
# ---------------------------------------------------------------------------
class FAQChatbot:
    def __init__(self, faqs: list[dict], similarity_threshold: float = 0.25):
        """
        faqs: list of {"question": str, "answer": str} dicts
        similarity_threshold: below this cosine similarity, treat it as "no match"
        """
        if not faqs:
            raise ValueError("faqs list cannot be empty")

        self.faqs = faqs
        self.threshold = similarity_threshold
        self.questions_raw = [f["question"] for f in faqs]
        self.questions_clean = [preprocess(q) for q in self.questions_raw]

        # TF-IDF is fit once, on the FAQ bank, at startup
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.faq_matrix = self.vectorizer.fit_transform(self.questions_clean)

    def match(self, user_question: str, top_k: int = 3):
        """Return the top_k (score, faq_dict) matches, best first."""
        cleaned = preprocess(user_question)
        if not cleaned.strip():
            return []

        user_vec = self.vectorizer.transform([cleaned])
        scores = cosine_similarity(user_vec, self.faq_matrix)[0]

        ranked = sorted(
            zip(scores, self.faqs), key=lambda pair: pair[0], reverse=True
        )
        return ranked[:top_k]

    def respond(self, user_question: str) -> dict:
        """
        Return a dict describing the chatbot's response:
        {
          "answer": str,
          "matched_question": str | None,
          "confidence": float,
          "matched": bool,
          "alternatives": [ {"question": str, "score": float}, ... ]
        }
        """
        ranked = self.match(user_question, top_k=3)

        if not ranked or ranked[0][0] < self.threshold:
            return {
                "answer": (
                    "I'm not confident I have an answer for that. Could you "
                    "rephrase, or ask something else about the topic?"
                ),
                "matched_question": None,
                "confidence": float(ranked[0][0]) if ranked else 0.0,
                "matched": False,
                "alternatives": [
                    {"question": f["question"], "score": round(float(s), 3)}
                    for s, f in ranked[1:]
                ],
            }

        best_score, best_faq = ranked[0]
        return {
            "answer": best_faq["answer"],
            "matched_question": best_faq["question"],
            "confidence": round(float(best_score), 3),
            "matched": True,
            "alternatives": [
                {"question": f["question"], "score": round(float(s), 3)}
                for s, f in ranked[1:]
                if s >= self.threshold * 0.6  # only show reasonably close runners-up
            ],
        }


# ---------------------------------------------------------------------------
# Loading FAQs from disk
# ---------------------------------------------------------------------------
def load_faqs(path: str) -> list[dict]:
    p = Path(path)
    if p.suffix.lower() == ".json":
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    elif p.suffix.lower() == ".csv":
        with open(p, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            return [
                {"question": row["question"], "answer": row["answer"]}
                for row in reader
            ]
    else:
        raise ValueError("FAQ file must be .json or .csv")


# ---------------------------------------------------------------------------
# Sample FAQ bank (a fictional SaaS product, "Loop", for demo purposes)
# ---------------------------------------------------------------------------
SAMPLE_FAQS = [
    {"question": "How do I reset my password?",
     "answer": "Go to Settings > Account > Security and click 'Reset password'. We'll email you a reset link that's valid for 30 minutes."},
    {"question": "How much does the Pro plan cost?",
     "answer": "The Pro plan is $12 per user per month, billed annually, or $15 per user per month billed monthly."},
    {"question": "Can I cancel my subscription anytime?",
     "answer": "Yes, you can cancel anytime from Settings > Billing > Cancel plan. You'll keep access until the end of your current billing period."},
    {"question": "Do you offer a free trial?",
     "answer": "Yes, every new account gets a 14-day free trial of the Pro plan, no credit card required."},
    {"question": "How do I invite team members?",
     "answer": "Go to Settings > Team > Invite members, then enter their email addresses. They'll get an invite link by email."},
    {"question": "Is there a mobile app?",
     "answer": "Yes, Loop is available on both iOS and Android. Search for 'Loop' in the App Store or Google Play."},
    {"question": "What payment methods do you accept?",
     "answer": "We accept all major credit cards (Visa, Mastercard, Amex) as well as PayPal. Enterprise plans can be paid via bank transfer."},
    {"question": "How do I export my data?",
     "answer": "Go to Settings > Data > Export, choose CSV or JSON, and we'll email you a download link when the export is ready."},
    {"question": "Do you support single sign-on (SSO)?",
     "answer": "SSO via Google, Microsoft, and SAML 2.0 is available on the Enterprise plan."},
    {"question": "What happens to my data if I cancel?",
     "answer": "Your data is kept for 30 days after cancellation in case you want to reactivate, then it's permanently deleted."},
    {"question": "How do I contact customer support?",
     "answer": "You can reach us via the in-app chat, or email support@loop.example — we typically reply within a few hours."},
    {"question": "Can I change my billing email?",
     "answer": "Yes, go to Settings > Billing > Billing contact and update the email address there."},
]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def run_demo(bot: FAQChatbot):
    demo_questions = [
        "how can I get my password back",
        "is there a trial version",
        "can my team use SSO login",
        "what's the weather like today",
    ]
    for q in demo_questions:
        result = bot.respond(q)
        print(f"\nYou: {q}")
        print(f"Bot: {result['answer']}")
        if result["matched"]:
            print(f"     (matched: \"{result['matched_question']}\", "
                  f"confidence={result['confidence']})")


def run_chat(bot: FAQChatbot):
    print("FAQ Chatbot — ask me a question (type 'quit' or 'exit' to stop)\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Goodbye!")
            break

        if user_input.lower() in {"quit", "exit"}:
            print("Bot: Goodbye!")
            break
        if not user_input:
            continue

        result = bot.respond(user_input)
        print(f"Bot: {result['answer']}")
        if result["matched"]:
            print(f"     [matched FAQ: \"{result['matched_question']}\" | "
                  f"confidence: {result['confidence']}]")
        if result["alternatives"]:
            print("     Related questions you might mean:")
            for alt in result["alternatives"]:
                print(f"       - {alt['question']} (score: {alt['score']})")
        print()


def main():
    parser = argparse.ArgumentParser(description="FAQ Chatbot")
    parser.add_argument("--faqs", type=str, default=None,
                         help="Path to a .json or .csv file of FAQs. "
                              "Defaults to a built-in sample FAQ set.")
    parser.add_argument("--threshold", type=float, default=0.25,
                         help="Minimum cosine similarity to count as a match (default 0.25).")
    parser.add_argument("--demo", action="store_true",
                         help="Run a few sample questions instead of an interactive chat.")
    args = parser.parse_args()

    faqs = load_faqs(args.faqs) if args.faqs else SAMPLE_FAQS
    bot = FAQChatbot(faqs, similarity_threshold=args.threshold)

    if args.demo:
        run_demo(bot)
    else:
        run_chat(bot)


if __name__ == "__main__":
    main()
