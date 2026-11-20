"""Benchmark workloads (deterministic).

short           varied one-line questions, ~20-40 prompt tokens
shared-prefix   the same ~1,500-token system prompt (a support policy) + a different question each time:
                the pattern prefix caching is built for (RAG templates, agent system prompts)
unique-prefix   same length and shape, but every request's long prefix is different,
                so no prefix can be reused; the control group for shared-prefix
"""

import random

QUESTIONS = [
    "What is the capital of Rajasthan?", "Explain what a hash map is in two sentences.",
    "Give three tips for writing clear commit messages.", "What does HTTP status 429 mean?",
    "Summarise the water cycle briefly.", "Why is the sky blue?", "What is a Python generator?",
    "Name two differences between TCP and UDP.", "What is gradient descent?", "Define latency vs throughput.",
    "How do vaccines work, simply?", "What is the Pythagorean theorem?", "Translate 'good morning' to Hindi.",
    "What is a REST API?", "List three sorting algorithms.", "What is overfitting in machine learning?",
]

TOPICS = ["refunds", "shipping", "warranty", "account security", "billing", "returns", "data privacy",
          "subscriptions", "gift cards", "international orders", "damaged items", "price matching"]


def _policy(rng: random.Random, words: int = 1100) -> str:
    """A long, deterministic pseudo-policy document (~1,500 tokens)."""
    sentences = []
    while sum(len(s.split()) for s in sentences) < words:
        t, d = rng.choice(TOPICS), rng.randint(2, 60)
        sentences.append(f"For {t}, customers must contact support within {d} days and quote the order "
                         f"number; agents verify identity, record the case ID and confirm the outcome in writing.")
    return "You are a support assistant. Follow this policy exactly.\n" + " ".join(sentences)


def short() -> list[list[dict]]:
    return [[{"role": "user", "content": q}] for q in QUESTIONS]


def shared_prefix() -> list[list[dict]]:
    system = _policy(random.Random(1))
    return [[{"role": "system", "content": system}, {"role": "user", "content": q}] for q in QUESTIONS]


def unique_prefix() -> list[list[dict]]:
    # 64 distinct prefixes so even long runs do not reuse one
    return [[{"role": "system", "content": _policy(random.Random(100 + i))},
             {"role": "user", "content": QUESTIONS[i % len(QUESTIONS)]}] for i in range(64)]


WORKLOADS = {"short": short, "shared-prefix": shared_prefix, "unique-prefix": unique_prefix}
