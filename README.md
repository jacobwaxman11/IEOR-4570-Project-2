# NYC Rental Agent

**Deployed agent:** [https://nycrentalagent.app/](https://nycrentalagent.app/)

## Project overview

A chat agent for someone comparing Manhattan rentals. The target user is a renter who wants a unit in Manhattan. The user provides what they're looking for, including  neighborhood, bedroom count, budget, amentities, etc, and the agent finds them available listings. 

The page acknowledges the request, updates the search criteria and candidate count as tools run, and streams the answer as Gemini writes it. Each search returns a ranked batch. The final answer determines which listings appear together as cards and map pins. The model is Gemini on Vertex AI (`gemini-3.8-flash`), reached through the OpenAI Agents SDK and LiteLLM. Listing data lives in SQLite locally and in BigQuery in production. The model has read-only access to the listings database.

Saved listings carry what a user is looking for from one chat to the next. Each turn, the agent's instructions include the account's 20 most recent saved listings and a summary of their rent range, neighborhoods, bedroom counts, and amenities. When a request leaves those open, or says "my budget" or "like the ones I saved", the agent fills them in from the saved listings and says what it assumed. It never asks the user to save or confirm a filter. The work address and the last commute are stored on the account. The model calls `save_work_address` when the user says where they work, so "to work" keeps its meaning in a new chat. Places and Routes answers are cached on the account for 24 hours. Chart aggregates are cached for one hour for every account, because the rental rows are shared. Follow-up buttons under an answer send that sentence as the next message. They are built from the listings and charts already on screen.

`average_rent_by_neighborhood` draws a bar chart of average rent. `average_rent_by_unit_type` draws the same kind of bar for studios, 1-bedrooms, 2-bedrooms, and 3+ bedrooms. `listing_mix` draws a pie chart by neighborhood or by apartment type. `neighborhood_price_map` draws a circle on each neighborhood, colored by average rent. `commute_from_listing` calls Google Routes for up to four listings and draws the route. The destination can be the saved work address. `neighborhood_activities` calls Google Places for things to do. `show_listing_map` pins a unit from the coordinates stored on the listing, or geocodes the street once.

Deal score comes from an out-of-fold ridge on `log_rent`. A positive percent discount means the unit is listed below the model. Deal score maps that discount onto 0–10: 5 is the model's price, 10 is at least 25% under it, and 0 is at least 25% over it. Photo scores from the same Gemini model are inputs to that ridge.

Langfuse is optional. Each chat turn is one trace named `answer-rental-question`, grouped by the chat id and attributed to the signed-in account. Each `run_sql` span is scored for a read-only statement, a successful run, an active-listing filter, known enum values, and the row count.

Concepts and where they live:

- **Streaming chat** — `app.py` sends tool steps and assistant text over SSE. `static/chat.js` clears drafts when another tool runs and uses `done` for final formatting, cards, maps, and follow-ups.
- **Google sign-in, the work address, and the tool cache** — `accounts.py`.
- **Saved listings as cross-chat preferences** — `present.py` (`saved_listings_text`) and `app.py` (added to the instructions each turn).
- **Chat history** — `session_store.py`. SQLite locally, BigQuery in prod.
- **Text-to-SQL** — `tools.py`. `read_mappings`, `get_enum_values`, then one read-only `run_sql`.
- **Search, amenities, neighborhood summaries, and deal ranking** — `tools.py`.
- **Area aliases** — `tools.py`. "UES" and "Upper East Side" cover Carnegie Hill, Lenox Hill, Yorkville, and Sutton Place. "UWS" and "Upper West Side" cover Upper West Side, Lincoln Square, Manhattan Valley, and Morningside Heights. There is no `listings.neighborhood` value equal to "Upper East Side".
- **Charts** — `tools.py`, `charts.py`, and `present.py`.
- **Places, commute routes, and maps** — `tools.py` and `present.py`. The map on the page uses `GOOGLE_MAPS_API_KEY`.
- **Listing cards, saved listings, and follow-up buttons** — `present.py` and `followups.py`.
- **Per-turn state shared with tools** — `rental_context.py`.
- **Deal scores** — `scripts/features.py`.
- **Photo scores** — `scripts/score_listings.py`.
- **Traces and gold checks** — `observe.py` and `scripts/eval_sql.py`.

## What you can ask

- Filtered search: neighborhood, beds, baths, square feet, rent, amenities.
- The cheapest active listings in a neighborhood.
- Amenities for one building, or the most common amenities in a neighborhood.
- A short neighborhood profile, or a rent comparison across neighborhoods.
- Deals from the rent model: predicted rent, listed rent, percent discount, and a 0–10 deal score.
- A bar chart of average rent by neighborhood or by apartment type, a pie chart of the listing mix, or a neighborhood price map.
- A listing on a map, a commute, or things to do in a neighborhood.
- Searches shaped by your saved listings: "find more like the ones I saved" or "anything new under my budget".

The three tasks below are the ones to grade. Sign in first. The first question in a new chat reads the schema and often takes about a minute. Expand the steps above the answer to see the tool names and results. The specific unit and the amenity counts follow the current listings. A later scrape changes the address and the rent. The shape of each answer stays the same.

### 1. Cheapest 1-bedroom in Chelsea

1. Open the [deployed agent](https://nycrentalagent.app/) and sign in with Google.
2. Send: `What is the cheapest active 1-bedroom in Chelsea? Give the address, square feet, and monthly rent.`

You should see tool steps, usually `cheapest_in_neighborhood` or `search_listings`. The answer names one active 1-bedroom whose neighborhood is Chelsea, with the street address, square feet, and monthly rent. A listing card shows that unit: photo, address, neighborhood Chelsea, bedrooms, rent, a link to the listing, and a save control. West Chelsea is stored as its own neighborhood and stays out of this answer. Follow-up buttons under the answer use the street and neighborhood on the card, such as a commute, things to do in Chelsea, or a map.

### 2. Best model deal in Hell's Kitchen

1. Stay in this chat, or start a new chat from the sidebar.
2. Send: `What is the single best model deal in Hell's Kitchen? Give the address, number of bedrooms, listed rent, predicted rent, percent discount, and deal score.`

You should see `best_deals_in_neighborhood` or `get_deals`. The answer names one Hell's Kitchen listing and gives bedrooms (0 is a studio), listed rent, predicted rent, percent discount, and a deal score from 0 to 10. A listing card for that unit shows the same deal score. A positive percent discount means the listed rent is below the model's predicted rent.

### 3. Most common amenities in Chelsea

1. Send: `What are the five most common amenities among Chelsea listings, and how many Chelsea listings have each?`

You should see `summarize_neighborhood`, or `read_mappings` followed by `run_sql`. The answer ranks Chelsea amenities and gives a listing count for each. When several amenities share a count, the answer says they are tied.

## Layout and database

`listing_id` (building slug plus unit) joins the listing tables. `image_url` joins `listing_images` to `image_scores`. A shared building photo is scored once.


| Path                             | Concept                                                            | What it supports                                |
| -------------------------------- | ------------------------------------------------------------------ | ----------------------------------------------- |
| `app.py`                         | Agent, SSE stream, sign-in, saved listings in the instructions     | Every graded task                               |
| `tools.py`                       | Text-to-SQL, search, deals, charts, Places, Routes, work address   | Tasks 1–3, plus charts, maps, and commutes      |
| `present.py`                     | Listing cards, charts, maps, saved listings                        | The card on tasks 1 and 2, and any chart or map |
| `followups.py`                   | Follow-up buttons from the current answer                          | Buttons under tasks 1 and 2                     |
| `charts.py`                      | Chart specs from query rows                                        | Average rent, listing mix, price map            |
| `accounts.py`                    | Google account, work address, tool cache                           | Sign-in, "to work"                              |
| `session_store.py`               | Chat history                                                       | The Chats tab                                   |
| `rental_context.py`              | Saved listings, work address, and tool limits for one turn         | Every tool call                                 |
| `observe.py`                     | Langfuse traces and SQL scores                                     | Each chat turn, when keys are set               |
| `scripts/eval_sql.py`            | Gold checks for these questions and the chart tools                | Tasks 1–3                                       |
| `index.html`, `static/`          | Chat page                                                          | Sign-in, cards, charts, maps                    |
| `scripts/features.py`            | Ridge regression and deal score                                    | Task 2                                          |
| `scripts/score_listings.py`      | Gemini photo scores                                                | Inputs to the rent model                        |
| `scripts/db.py`                  | SQLite schema and write helpers                                    | Listings the tools read                         |
| `scripts/bq.py`                  | BigQuery dataset, loads, and merges                                | The deployed agent's listings                   |
| `scripts/migrate_to_bigquery.py` | One-time load of the local SQLite files                            | Prod dataset `IEOR_4570_Project_2`              |
| `scripts/scrape_listings.py`     | StreetEasy search scrape and photo download                        | Rows in `listings` and `listing_images`         |
| `scripts/backfill_details.py`    | Amenities, description, availability, floor plan                   | `listing_amenities` for task 3                  |
| `scripts/update_listings.py`     | Refresh stale rent and status                                      | Rent and status on later scrapes                |
| `scripts/rentals.db`             | Local listings, amenities, images, scores, deal results            | Local chat. Gitignored                          |
| `scripts/images/`                | Downloaded photos                                                  | Local photo scorer only                         |



| Table                 | Contents                                     | Used for                                                                      |
| --------------------- | -------------------------------------------- | ----------------------------------------------------------------------------- |
| `listings`            | One row per StreetEasy listing               | Tasks 1–3, search, charts, maps                                               |
| `listing_amenities`   | Amenity tags                                 | Task 3 and building amenity questions                                         |
| `listing_images`      | Photo URLs and local paths, in listing order | Card photos                                                                   |
| `image_scores`        | Gemini scores for one image                  | Photo quality                                                                 |
| `listing_scores`      | Photo aggregates for one listing             | The rent model                                                                |
| `regression_features` | Numeric frame the rent model trained on      | Deal scores. In BigQuery, `nh_Hell's Kitchen` is stored as `nh_Hells_Kitchen` |
| `regression_results`  | Predicted rent, percent discount, deal score | Task 2                                                                        |


`run_sql` allows a single `SELECT` or `WITH`. Writes, `PRAGMA`, and multiple statements are rejected before they run. Locally the connection is opened read-only. In prod the same guard runs against BigQuery Standard SQL. Results are capped at 100 rows.

Prod tables live in `IEOR_4570_Project_2`: the seven rental tables above, plus `favorites`, `agent_sessions`, and `agent_messages`. The agent catalog is the rental tables. Pipeline scripts write both SQLite and BigQuery. The page writes chats and saved listings only to the database for `APP_ENV`.

## Setup

Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
cd IEOR-4570-Project-2
uv sync
cp .env.example .env
```

The chat and the photo scorer both use Vertex AI. In `.env`, set:

- `GOOGLE_CLOUD_PROJECT` — your GCP project id.
- `GOOGLE_APPLICATION_CREDENTIALS` — path to a service-account JSON key.

Or authenticate with Application Default Credentials instead of a key file:

```bash
gcloud auth application-default login
```

`GOOGLE_CLOUD_LOCATION` defaults to `global` and is read by the photo scorer. The chat model is pinned to Vertex location `global`. `GOOGLE_MAPS_API_KEY` is used by Places, Routes, and the map on the page. That key's HTTP referrer restriction has to allow `http://localhost:8001` and the Cloud Run origin. `GOOGLE_CLIENT_ID` is the OAuth client id for Google sign-in. `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_HOST` are optional. `LANGFUSE_BASE_URL` is accepted as well. Empty Langfuse keys leave the chat running and skip traces.

Listing data also lives in BigQuery, in dataset `IEOR_4570_Project_2` (dataset ids cannot contain hyphens) in location `US`. `BQ_LOCATION` overrides that location. `GOOGLE_CLOUD_LOCATION` is a Vertex location, separate from the BigQuery location.

`APP_ENV` chooses which database the chat uses. `local` (the default) reads listings from SQLite and writes chats and saved listings to SQLite. `prod` reads listings from BigQuery and writes chats and saved listings only there. Cloud Run sets `K_SERVICE`, and an unset `APP_ENV` there uses BigQuery, because `rentals.db` is not in the image. The runtime service account needs `roles/bigquery.jobUser` and `roles/bigquery.dataEditor`. `GOOGLE_CLOUD_PROJECT` can be omitted on Cloud Run; the metadata server supplies the project id.

From the project root:

```bash
uv run app.py
```

Open [http://localhost:8001](http://localhost:8001). The port is `PORT`, default `8001`.

The sidebar keeps past chats and saved listings. With `APP_ENV=local` those rows are in `conversations.db` and `ui.db`, both gitignored. With `APP_ENV=prod` they are in BigQuery, in `agent_sessions`, `agent_messages`, and `favorites`. When a turn returns listings, the page shows a card grid, one card, or a pair, depending on the question.

## Streaming regression tests

These tests simulate model events and the browser DOM. They do not call Vertex or Google Maps. The UI tests use Node 20+ and jsdom, installed here in a temporary directory.

```bash
uv run python -m unittest discover -s tests
deps=$(mktemp -d)
npm install --prefix "$deps" jsdom@26.1.0
NODE_PATH="$deps/node_modules" node --test tests/chat.test.cjs
```

## Build the database

From `scripts/`:

```bash
cd scripts

# Search pages. The example below is Manhattan, $3,000–$7,000, 250 new listings.
uv run scrape_listings.py

# Detail pages: amenities, description, availability, floor plan.
uv run backfill_details.py

# Gemini scores for listing photos, then per-listing aggregates.
uv run score_listings.py

# Out-of-fold ridge on log rent. Writes regression_features and regression_results.
uv run features.py
```

`uv` uses the project environment, and each script writes `rentals.db` in the current directory. The same writes can be mirrored to BigQuery. Set `BQ_MIRROR=0` to keep a run local. Re-runs skip work that is already stored. Area ids for the search URL are documented at the top of `scrape_listings.py` (113 Chelsea, 115 Gramercy, 140 Upper East Side, 146 Hudson Yards, 158 Flatiron, and others). Re-running the scrape changes rents and which units are present.

`uv run scripts/migrate_to_bigquery.py` loads the current SQLite files into BigQuery dataset `IEOR_4570_Project_2` in location `US`.

`update_listings.py` refreshes rent and status for rows whose `last_updated_date` is older than a week. `first_scraped_at` is left alone.

Photo scoring needs the same Vertex credentials as the chat. It sends local images to `gemini-3.8-flash`, caches one score per image URL, and rolls those up into `listing_scores`.

`features.py` fits a ridge on standardized predictors of `log_rent`. Alpha is chosen by out-of-fold RMSE. A listing is never scored by a model that trained on it. Pass `--output features.csv` to also dump the frame, `--include-unscored` to keep listings that have no photo scores, or `--raw` to skip the amenity-tier and image-composite transforms.