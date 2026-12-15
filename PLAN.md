# Review Insights AI: plan

## Problem
Apify already has popular review scrapers (Google Maps reviews ~10k monthly users,
Trustpilot ~1.7k, app stores and Amazon ~600-900 each). They all return raw review
text. Nobody turns that text into something a business owner or agency can act on.

## What the tool does
Takes reviews (from another Actor's dataset, or pasted in) and returns one report per
business, app or product:

- Rating stats computed in code: average, star breakdown, owner reply rate,
  recent 90 days vs earlier
- A short summary and overall sentiment
- Top complaints and top praises, each with the review IDs and real quotes behind them
- Urgent issues (safety, hygiene, fraud, legal threats, staff misconduct)
- Suggested actions
- Draft replies for the most recent unanswered negative reviews

## Inputs
- `datasetId`: dataset from a reviews scraper run (main way to use it)
- `reviews`: array of review objects (for testing or other sources)
- `maxReviewsPerGroup` (default 300), `reportLanguage` (default English),
  `replyDrafts` (default 3), `businessContext` (optional, improves reply drafts)
- `fieldMapping` (optional): override which fields hold text, rating, date, group

Supported out of the box: Google Maps reviews (compass), Trustpilot, app stores,
Amazon and most review datasets with common field names.

## Rules
- Numbers come from code, never from the LLM.
- Quotes shown in the report are copied from real reviews, matched by review ID.
  Review IDs the LLM invents are dropped.
- If more reviews than the limit: keep all 1-2 star reviews first (up to half the
  budget), then the most recent ones.
- A report is charged only if the analysis succeeded.

## Pricing (pay per event)
- `report`: $0.20 per business/app/product analysed (up to 1,000 reviews)
- No start fee. LLM cost per report is about $0.01-0.03.

## Stack
Python 3.12, Apify SDK, Google Gemini (JSON output), Pydantic, pytest.

## Later (only if people use it)
- MCP server version (same code) for Smithery and the MCP registry
- Comparison report across competitors
- Scheduled monthly monitoring with "what changed since last time"
