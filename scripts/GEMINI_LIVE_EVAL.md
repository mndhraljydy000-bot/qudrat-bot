# Live Gemini evaluation runner

This is an isolated evaluation of 90 database-backed questions (30 per source). It uses
the same Gemini answer-generation implementation and source-retrieval helpers as the bot,
but it does not import the Telegram application entry point.

## Evaluation fidelity

- The model-facing prompt and retrieval query are now separate. RAG receives only the
  original question stem plus its choices, without artificial headings or answer instructions
  that can suppress exact full-text matches.
- For reading-comprehension items with a NULL `passage_id`, the runner attaches passage
  text linked to the same source page. It does not attach unrelated passages to other verbal
  question types.
- When a quantitative question explicitly depends on a diagram, the runner prioritizes that
  question's own source-page image ahead of similar-question images and records whether the
  exact page image was loaded.
- Answer extraction checks the entire response and preserves mathematical operators when
  matching a formula to a saved option. Tests cover Arabic/English labels, source-option
  wording, formula options, and ambiguous matches.
- Two independently identified source-answer conflicts are classified as
  `gold_key_review`, not as model errors: `einstein#641` and `muaser#2187`. This is
  report-only; neither source record is changed.

## Bot reasoning improvements on the test branch

- Odd-one-out answers must establish a coherent common property for three choices and explain
  why the fourth differs. Positive/negative tone alone is not a sufficient grouping rule.
- Sentence completion, contextual-error, and reading-comprehension questions receive
  category-specific reasoning instructions.
- A verbal source answer marked `verified=false` is described as not independently verified,
  not as automatically unreliable. When the current question and choices truly match the
  record, its answer and explanation are source evidence to evaluate rather than discard.
- Fully textual two-value numerical comparisons can use a conservative exact-arithmetic
  verifier. It skips Gemini only when the arithmetic, options, and comparison are all
  unambiguous; variables, diagrams, incomplete data, and unsupported expressions are declined.

## Safety properties

- Supabase access is read-only: SELECT, the existing search RPCs, and Storage downloads.
- No Telegram client is created, no webhook is touched, and no message is sent.
- No database rows, schema, or storage objects are written or changed.
- Logs include record IDs, answer labels, retrieval/image flags, and latency. For non-correct
  answers only, a short preview is written to private Render logs to help diagnosis.
  Credentials are never logged.
- GitHub Actions does not start a live evaluation on push. It is manual-dispatch only and
  skips before API calls unless credentials exist and `GEMINI_FREE_TIER_CONFIRMED` is
  exactly `true`.

## Render wrapper: no automatic live run

The temporary Render web service starts a health-only web server. A restart or deploy does
**not** begin a Gemini evaluation. A live run requires a separate authenticated
`POST /run` request with the `X-Evaluation-Trigger-Token` header, and it can be started
only once per process. The service returns 404 when the trigger token is absent or incorrect.
Set `EVALUATION_TRIGGER_TOKEN` as a private Render environment variable only when a
specific live evaluation has been approved. Never put its value in source control or chat.

The temporary service also remains separate from production. Keep it suspended and remove
its inherited keys after an approved run. Do not sync or deploy its blueprint merely to
update code; inspect the Render plan first.

## Manual GitHub Actions setup

In repository Settings → Secrets and variables → Actions, configure encrypted secrets:

- `SUPABASE_URL`
- `SUPABASE_SECRET`
- Either `GEMINI_API_KEY` or `GEMINI_API_KEYS`

Set `GEMINI_FREE_TIER_CONFIRMED=true` only after personally verifying that the execution
keys use a no-cost quota. The runner checks this before its first Supabase or Gemini request.
A free-tier quota limit can still stop a run.

The runner makes up to 90 sequential generation requests and pauses between requests.
Its default model is `gemini-3.5-flash-lite` for both primary and fallback.

This branch is test-only. Do not merge it into `main` or deploy it to the production
Render service without a separate review and approval.
