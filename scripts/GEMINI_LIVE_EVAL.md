# Live Gemini evaluation runner

This is an isolated evaluation of 90 database-backed questions (30 per source). It calls
the same Gemini answer-generation functions and RAG helpers as the bot, but does not import
the Telegram application entry point.

## Evaluation fidelity

- For reading-comprehension items with a NULL `passage_id`, the runner attaches passage
  text linked to the same source page. It does not attach unrelated passages to other verbal
  question types.
- When the quantitative prompt explicitly depends on a diagram, the runner prioritizes that
  question's own source-page image ahead of similar-question images and logs whether the
  exact page image was loaded.
- Answer extraction checks the complete response for the final explicit choice, rather than
  relying only on the first sentence. Regression tests cover Arabic and English labels,
  same-page passage context, and diagram-image selection.
- Two source answer-key conflicts verified directly from their stored question/options/
  explanation are classified as `gold_key_review`, not as Gemini errors:
  `einstein#641` and `muaser#2187`. This is a report-only safeguard; it does not update
  either source record.

## Deterministic arithmetic guard

The bot now has a strict exact-arithmetic path for fully textual two-value comparison
questions. It evaluates only numeric constants and the basic operators +, -, ×, ÷,
and parentheses using rational arithmetic, so decimal zeroes are preserved exactly.
It returns a letter only when the four option labels and their meanings can be matched
unambiguously. It declines variables, image-dependent questions, missing values,
unsupported operations, ambiguous options, and invalid expressions. In these safe
cases it skips the Gemini request entirely; all other questions continue through the
normal Gemini/RAG path. The live evaluation report labels each answer as
`deterministic` or `gemini` so the two methods are not conflated.

## Safety properties

- Supabase access is read-only: SELECT, the existing read-only question-search RPC, and
  Storage downloads.
- No Telegram client is created, no webhook is touched, and no message is sent.
- No database rows, schema, or storage objects are written or changed.
- Logs include record IDs, expected/predicted labels, retrieval/image flags and latency.
  For non-correct responses only, a short preview (up to 220 characters) is written to the
  private Render logs to aid debugging. Credentials are never logged.
- GitHub Actions does not start a live test on a push. It is manual-dispatch only and
  skips before API calls unless all credentials are present and
  `GEMINI_FREE_TIER_CONFIRMED` is exactly `true`.

## Manual setup

In the repository's Settings → Secrets and variables → Actions, configure encrypted
secrets without committing or pasting their values into chat:

- `SUPABASE_URL`
- `SUPABASE_SECRET`
- Either `GEMINI_API_KEY` or `GEMINI_API_KEYS`

Before a GitHub live run, set `GEMINI_FREE_TIER_CONFIRMED=true` only after confirming
that the execution key is constrained to a no-cost quota. The runner checks this before
any Supabase or Gemini request. A free-tier quota limit can still stop a run.

The temporary Render service in `render.yaml` references the production bot's
Supabase/Gemini variables through internal `fromService` references. It exposes only
`/health`; results are written to private Render logs. Keep that service suspended unless
a separate live evaluation is intentionally approved. Do not copy secret values into GitHub
or source control.

The runner makes up to 90 sequential generation requests and pauses between requests.
Its default model is `gemini-3.5-flash-lite` for both primary and fallback.

This branch is test-only. Do not merge it into `main` or deploy it to the production
Render service without a separate review and approval.
