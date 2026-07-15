FAQ Chatbot

Two deliverables, both built around the same idea: preprocess text with NLP techniques, then match the user's question to the closest FAQ using TF-IDF vectors and cosine similarity.

Files


faq_chatbot.py — Python implementation using NLTK (tokenize, remove stopwords, lemmatize) and scikit-learn (TF-IDF + cosine similarity). Runs as a CLI chatbot.
sample_faqs.json — the sample FAQ bank (12 Q&A pairs for a fictional product, "Loop"), in the format the script expects if you want to load your own.
faq_chat_ui.html — the optional chat UI. A single self-contained HTML file that reimplements the same TF-IDF + cosine similarity approach in plain JavaScript, so it runs entirely in the browser with no backend.


1. Python chatbot (faq_chatbot.py)

Install dependencies

bashpip install nltk scikit-learn --break-system-packages

(drop --break-system-packages if you're in a virtualenv)

Run it

bashpython3 faq_chatbot.py            # interactive chat in your terminal
python3 faq_chatbot.py --demo     # runs 4 sample questions and exits, no input needed
python3 faq_chatbot.py --faqs sample_faqs.json   # load FAQs from a file instead of the built-in set
python3 faq_chatbot.py --threshold 0.3           # require a closer match before answering

How it works


Collect FAQs — a list of {"question": ..., "answer": ...} pairs, either the built-in sample set or loaded from a .json/.csv file via --faqs.
Preprocess — each question (both the FAQ bank and the user's input) is lowercased, stripped of punctuation, tokenized, stopwords removed, and lemmatized with NLTK.
Vectorize & match — the cleaned FAQ questions are fit into a TF-IDF matrix (unigrams + bigrams) at startup. Each user question is transformed into the same vector space, and cosine similarity is computed against every FAQ.
Respond — the highest-scoring FAQ's answer is returned, along with the confidence score. If the best score falls below --threshold (default 0.25), the bot admits it isn't confident instead of guessing, and offers close runner-up questions.


Bringing your own FAQs

Format as JSON:

json[
  {"question": "How do I do X?", "answer": "Here's how..."},
  {"question": "What is Y?", "answer": "Y is..."}
]

or CSV with question,answer columns.

2. Chat UI (faq_chat_ui.html)

Open faq_chat_ui.html directly in any browser — no server, no install. It has its own JavaScript implementation of the same pipeline (stopword removal, TF-IDF with unigrams/bigrams, cosine similarity) so it's a fully working demo on its own, independent of the Python script.

Features:


Chat bubble interface with a typing indicator
Shows which FAQ it matched and the confidence score under each answer
When confidence is borderline, offers "Did you mean…" alternatives as clickable buttons
Suggested starter questions as chips below the chat window


To point the UI at your own FAQs, edit the FAQS array near the top of the <script> block in faq_chat_ui.html.

Notes & limitations


TF-IDF + cosine similarity works well for FAQ banks where questions use distinct vocabulary. With only a handful of FAQs and heavy word overlap (e.g. two FAQs that both mention "team"), it can occasionally pick the wrong one — a larger FAQ bank, or upgrading to sentence embeddings (e.g. sentence-transformers) instead of TF-IDF, would improve accuracy for production use.
The confidence threshold controls how eager the bot is to answer vs. say "I don't know" — tune it against your own FAQ set.
Neither version calls an external API, so both run fully offline once dependencies are installed.
