"""
news_sentiment.py — Phase 4: read crypto news and score its sentiment.

The idea: prices don't only move on math — they move on what people *feel*.
A wave of scary headlines ("SEC sues...", "exchange hacked") tends to push
price down; bullish news ("ETF approved", "record adoption") pushes it up.
We can't read every article, so we:

  1. Pull recent headlines from free crypto RSS feeds (no API key needed).
  2. Score each headline's tone with VADER, a lexicon-based sentiment tool
     designed for short text. It returns a "compound" score from
     -1 (very negative) to +1 (very positive).
  3. Average them into one market-mood number we can feed into our signal.

Honest caveats: headlines are noisy, often clickbait, and VADER doesn't know
finance jargon perfectly ("bear" isn't always negative, a "crash" in price is
bad but VADER may miss context). It's a rough mood gauge, not truth — which is
exactly why it's only ONE vote among our indicators.
"""

import feedparser
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Free crypto-news RSS feeds (no signup). feedparser follows redirects, so the
# CoinDesk URL works even though it 308-redirects.
RSS_FEEDS = [
    "https://cointelegraph.com/rss",
    "https://cryptopanic.com/news/rss/",
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
]

# One shared analyzer instance (loading its lexicon has a small cost).
_analyzer = SentimentIntensityAnalyzer()


def fetch_headlines(max_per_feed: int = 15) -> list[str]:
    """Pull recent headlines from all feeds into one list of strings."""
    headlines = []
    for url in RSS_FEEDS:
        try:
            parsed = feedparser.parse(url)
            for entry in parsed.entries[:max_per_feed]:
                title = entry.get("title", "").strip()
                if title:
                    headlines.append(title)
        except Exception:
            # One dead feed shouldn't break the whole thing — just skip it.
            continue
    return headlines


def score_headline(text: str) -> float:
    """VADER compound sentiment for one headline: -1 (bad) .. +1 (good)."""
    return _analyzer.polarity_scores(text)["compound"]


def analyze_news(max_per_feed: int = 15) -> dict:
    """
    Fetch headlines, score each, and summarise the overall market mood.

    Returns a dict with:
      avg_score   : average compound sentiment across all headlines (-1..+1)
      mood        : plain-English label for that average
      n           : how many headlines were scored
      headlines   : list of (score, title), sorted most-negative -> most-positive
                    so you can eyeball what's driving the mood.
    """
    titles = fetch_headlines(max_per_feed)
    if not titles:
        return {"avg_score": 0.0, "mood": "NO DATA", "n": 0, "headlines": []}

    scored = [(score_headline(t), t) for t in titles]
    avg = sum(s for s, _ in scored) / len(scored)

    # VADER's own rule-of-thumb thresholds for the compound score.
    if avg >= 0.05:
        mood = "POSITIVE (bullish tone)"
    elif avg <= -0.05:
        mood = "NEGATIVE (bearish tone)"
    else:
        mood = "NEUTRAL / MIXED"

    scored.sort(key=lambda x: x[0])  # most negative first
    return {"avg_score": avg, "mood": mood, "n": len(scored), "headlines": scored}


if __name__ == "__main__":
    result = analyze_news()
    print(f"Scored {result['n']} headlines.")
    print(f"Overall mood: {result['mood']}  (avg score {result['avg_score']:+.3f})\n")

    if result["headlines"]:
        print("Most BEARISH headlines:")
        for score, title in result["headlines"][:3]:
            print(f"  {score:+.2f}  {title}")
        print("\nMost BULLISH headlines:")
        for score, title in result["headlines"][-3:][::-1]:
            print(f"  {score:+.2f}  {title}")
