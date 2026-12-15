# Review Insights AI: complaints, praises and reply drafts from your reviews

Turn hundreds of Google Maps, Trustpilot, app store or Amazon reviews into one clear report per business. Find out what customers complain about, what they love, whether ratings are getting better or worse, which reviews need an urgent look, and get draft replies for unanswered negative reviews.

Works directly on the output of popular review scrapers, so you don't paste anything by hand.

## What you get for each business

- **Rating stats**: average, star breakdown, share of 1-2 star reviews, owner reply rate, and the last 90 days compared with earlier
- **Summary and sentiment** in a few sentences
- **Top complaints and top praises**, each with how many reviews mention it and real quotes from those reviews
- **Urgent issues**: safety, hygiene, fraud or billing problems, legal threats, staff misconduct
- **Suggested actions** the owner can take
- **Draft replies** for the most recent unanswered 1-2 star reviews
- A readable **Markdown report** in the key-value store (`REPORT`)

All numbers are calculated from the data, not guessed by AI. Every quote is copied from a real review and linked by its review ID.

## How to use it

1. Run a reviews scraper, for example **Google Maps Reviews Scraper** or **Trustpilot Reviews Scraper**.
2. Open that run, go to **Storage**, and copy the **dataset ID**.
3. Paste it into **Reviews dataset ID** here and click **Start**.

You can also paste reviews as a JSON array in the **Reviews** field.

Reviews are grouped automatically by place, company, app or product, so one run can analyse many businesses, for example all competitors in your area.

### Supported data

Works out of the box with Google Maps reviews, Trustpilot, Apple App Store, Google Play, Amazon and most review datasets that use common field names (`text`, `rating` or `stars`, `date`, `reviewId`). If your data uses other names, set them in **Field mapping**:

```json
{ "textField": "comment", "ratingField": "score", "dateField": "createdAt", "groupField": "shopId", "groupNameField": "shopName" }
```

## Input options

| Field | What it does | Default |
|---|---|---|
| Reviews dataset ID | Dataset from a reviews scraper run | |
| Reviews | Or paste review objects | |
| About the business | One sentence that makes reply drafts more accurate | |
| Report language | Language of the summary, themes and replies | English |
| Reply drafts per business | Number of draft replies | 3 |
| Max reviews analysed per business | When there are more, all 1-2 star reviews come first (up to half), then the newest | 300 |
| Max businesses per run | Businesses with the most reviews go first | 50 |

## Pricing

**$0.20 per business report**, plus a tiny $0.00005 start fee per run. You pay only for reports that are produced: if a business can't be analysed, it isn't charged. A run over 10 competitors costs $2. You can set a maximum cost per run when you start it.

## Example output (shortened)

```json
{
  "name": "Demo Cafe",
  "reviewCount": 182,
  "averageRating": 3.9,
  "trend": "declining",
  "summary": "Customers love the pastries but recent reviews complain about slow service at weekends.",
  "topComplaints": [
    { "theme": "Slow service", "mentions": 23, "severity": "high",
      "examples": [{ "reviewId": "Ch...", "rating": 1, "quote": "Waited 40 minutes and the coffee was cold." }] }
  ],
  "urgentIssues": [],
  "suggestedActions": ["Add a second barista on Saturday and Sunday mornings"],
  "replyDrafts": [{ "reviewId": "Ch...", "quote": "Waited 40 minutes...", "draftReply": "We're sorry about the wait..." }]
}
```

## Use your own Gemini key (optional)

Paste your own Gemini API key from Google AI Studio into **Your own Gemini API key**. Your runs then use your Google account and plan, which is faster and more reliable at busy times. The price per report stays the same. The key is stored encrypted and is never written to logs or results.

## Good to know

- Draft replies are suggestions. Read them before posting.
- Review text is sent to Google Gemini to find themes. Without your own key, the tool currently uses Gemini's free tier, where Google may use the submitted text to improve its products. Reviews are public, but if that matters to you, add your own paid Gemini key.
- If the AI service is busy and a business can't be analysed, it is skipped and you are not charged for it. Run it again later.
- Reviewer names and personal details are not included in the report.

---

## For developers

```bash
pip install -r requirements.txt pytest
pytest
```

The Actor needs two environment variables, set as secrets in the Apify Console: `GEMINI_API_KEY` and `GEMINI_MODEL`.

Code layout: `src/normalize.py` maps scraper fields to one review shape, `src/stats.py` computes numbers and picks the sample, `src/analyzer.py` builds the prompt, validates the AI answer and assembles the report, `src/main.py` is the Actor entry point. See `PLAN.md` for the design.
