# Live Gemini evaluation runner

This is an isolated, one-off evaluation of 90 database-backed questions (30 per source).
It calls the same Gemini answer-generation functions and RAG helpers as the bot, but does
not import the Telegram application entry point.

## Safety properties

- Supabase access is read-only: SELECT, existing read-only RPCs, and Storage downloads.
- No Telegram client is created, no webhook is touched, and no message is sent.
- No database rows, schema, or storage objects are written or changed.
- Logs contain record IDs, answer labels, retrieval counts, and timing only. They do not
  contain question text, explanations, raw model responses, or credentials.
- The GitHub Actions workflow skips before model/API requests unless all credentials are
  configured and the repository variable `GEMINI_FREE_TIER_CONFIRMED` is exactly `true`.

## Manual setup

In the repository's Settings → Secrets and variables → Actions, add these encrypted
secrets (do not commit them or paste them into chat):

- `SUPABASE_URL`
- `SUPABASE_SECRET`
- Either `GEMINI_API_KEY` or `GEMINI_API_KEYS`

Before any live run, set `GEMINI_FREE_TIER_CONFIRMED=true` in the execution environment
only after personally confirming that the Gemini API project/key is limited to a no-cost
quota. The runner itself checks this flag before it makes even a Supabase read. If the flag
is absent or false, it exits without sending a request. A free-tier quota limit can still
stop a run; verify billing and quota settings first.

The temporary Render web service in `render.yaml` references the existing bot's Supabase
and Gemini variables internally through Render `fromService` references. It exposes only
`/health`; results are written to private Render logs. Set `GEMINI_FREE_TIER_CONFIRMED=true`
on that temporary service only after confirming the no-cost quota. The service must remain
suspended until this confirmation is complete. Do not copy secret values into GitHub or
source control.

The runner makes up to 90 sequential generation requests and pauses between requests.
Its default model is `gemini-3.5-flash-lite` for both primary and fallback.

This branch is a test-only branch. Do not merge it into `main` or deploy it to Render
without a separate review and approval.
