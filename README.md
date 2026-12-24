**Review Insights AI is an AI review analyzer for Google Maps reviews.** Paste a business link and get one clear report: what customers complain about, what they love, whether ratings are getting better or worse, which reviews need an urgent look, and draft replies for unanswered negative reviews.

It also analyzes Trustpilot, app store and Amazon reviews: pick the dataset of a reviews scraper run, so you don't paste anything by hand. It works for business owners, agencies and anyone comparing competitors.

## What does the review analyzer report?

- **Rating stats**: average, star breakdown, share of 1-2 star reviews, owner reply rate, and the last 90 days compared with earlier
- **Summary and sentiment** in a few sentences
- **Top complaints and top praises**, each with how many of the analysed reviews mention it and real quotes from those reviews
- **Urgent issues**: safety, hygiene, fraud or billing problems, legal threats, staff misconduct
- **Suggested actions** the owner can take
- **Draft replies** for the most recent unanswered 1-2 star reviews
- A readable **Markdown report** in the key-value store (`REPORT`)

All numbers are calculated from the data, not guessed by AI. Every quote is copied from a real review and linked by its review ID.

## How to analyze Google reviews with AI

**Fastest: paste Google Maps links.** Add one or more business links (or place IDs) to **Google Maps places** and click **Start**. The Actor fetches the newest reviews (200 per place by default) and writes the reports. Short share links (`maps.app.goo.gl/...`) work too. Tip: open the business itself in Google Maps before tapping **Share**; if you share a search results list, the Actor keeps only the place whose name best matches your search.

**Any other review source:** run a reviews scraper such as **Trustpilot Reviews Scraper** or an app store scraper, then pick that run's dataset in **Reviews dataset ID** and click **Start**.

You can also paste reviews as a JSON array in the **Reviews** field. Pasted reviews are used only when no places and no dataset are given.

Reviews are grouped automatically by place, company, app or product, so one run can analyse many businesses, for example all competitors in your area.

### Supported data

Works out of the box with Google Maps reviews, Trustpilot, Apple App Store, Google Play, Amazon and most review datasets that use common field names (`text`, `rating` or `stars`, `date`, `reviewId`). If your data uses other names, set them in **Field mapping**:

```json
{ "textField": "comment", "ratingField": "score", "dateField": "createdAt", "groupField": "shopId", "groupNameField": "shopName" }
```

## Input options

| Field | What it does | Default |
|---|---|---|
| Google Maps places | Business links or place IDs; their newest reviews are fetched for you | |
| Reviews to fetch per place | Used with Google Maps places | 200 |
| Reviews dataset ID | Dataset from a reviews scraper run | |
| Reviews | Or paste review objects | |
| About the business | One sentence that makes reply drafts more accurate | |
| Report language | Language of the summary, themes and replies | English |
| Reply drafts per business | Number of draft replies | 3 |
| Max reviews analysed per business | When there are more, all 1-2 star reviews come first (up to half), then the newest | 300 |
| Max businesses per run | Businesses with the most reviews go first | 50 |

## How much does review analysis cost?

**$0.20 per business report**, plus a tiny $0.00005 start fee per run. You pay only for reports that are produced: if a business can't be analysed, it isn't charged. A run over 10 competitors costs $2. You can set a maximum cost per run when you start it.

When you use **Google Maps places**, the reviews are fetched by [Google Maps Reviews Scraper](https://apify.com/compass/Google-Maps-Reviews-Scraper), which bills its own small fee to your account (about $0.0006 per review, so around $0.12 for 200 reviews). The Actor caps that charge at the number of reviews you asked for.

## Example output (shortened)

```json
{
  "name": "Demo Cafe",
  "aiAnalysis": "complete",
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

## FAQ

### Can I analyze my competitors' Google reviews?

Yes. Paste several Google Maps links and you get one report per business.

### Can I analyze Amazon, Trustpilot or app store reviews?

Yes. Run a reviews scraper for that site first, then pick its dataset in **Reviews dataset ID**.

### Does it write replies to negative Google reviews?

It writes draft replies for the most recent unanswered 1-2 star reviews. Read them before posting; the Actor doesn't post anything for you.

### Can I use it through an API or on a schedule?

Yes. Like every Apify Actor, it can be started through the Apify API, on a schedule, or from tools such as Make, Zapier and n8n. Results can be downloaded as JSON, CSV or Excel.

### Can I analyze social media comments too?

For YouTube, Instagram, TikTok and Facebook comments, use [Comment Insights AI](https://apify.com/abhisek-thakur/comment-insights-ai), a comment analyzer that works the same way.

## Good to know

- Draft replies are suggestions. Read them before posting.
- Review text is sent to Google Gemini to find themes. Without your own key, the tool currently uses Gemini's free tier, where Google may use the submitted text to improve its products. Reviews are public, but if that matters to you, add your own paid Gemini key.
- If the AI service is busy and a business can't be analysed, you still get its rating statistics for free (`aiAnalysis` is `unavailable` and the summary says so). You are not charged for it. Run it again later for the full report.
- Reviewer names and personal details are not included in the report.
- On the Apify free plan, one run analyses up to 3 businesses. With a paid Apify plan, or your own Gemini key, there is no such limit.
- A run reads up to 50,000 reviews from a dataset. For bigger datasets, only the first 50,000 are used.
- The rating trend compares the last 90 days with older reviews. It needs at least 5 reviews on each side; otherwise it says "not enough history". Fetch more reviews per place to get a trend.

---

## For developers

```bash
pip install -r requirements.txt pytest
pytest
```

The Actor needs two environment variables in the Apify Console: `GEMINI_API_KEY` (as a secret) and `GEMINI_MODEL`. When that model is busy, times out or has used its daily quota, the fallback models listed in `src/analyzer.py` are tried in order.

Code layout: `src/normalize.py` maps scraper fields to one review shape, `src/stats.py` computes numbers and picks the sample, `src/analyzer.py` builds the prompt, validates the AI answer and assembles the report, `src/main.py` is the Actor entry point. See `PLAN.md` for the design.
