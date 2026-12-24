# Live Gemini evaluation runner

This is an isolated evaluation of 90 database-backed multiple-choice questions (30 per source).
It uses the same Gemini answer-generation implementation and source-retrieval helpers as the bot,
but does not import the Telegram application entry point.

## Evaluation scope and data audit

- The 90-case run is a multiple-choice benchmark, not a full audit of every question format.
  It requires four options, so it intentionally excludes the Einstein open-answer records.
- A read-only inventory found 1,921 quantitative records: 918 Einstein and 1,003 Al-Moaser.
  No stored answer was missing in either source.
- Einstein contains 91 open-answer exercises with no option array (37 algebra and 54 arithmetic).
  They have saved answers; 12 Einstein arithmetic records have no saved explanation, but their
  stored answers remain present. These require a separate open-answer evaluation, not an
  artificial four-choice score.
- A text-only duplicate scan found seven candidate groups with differing stored answers.
  Most are diagram-dependent geometry exercises on different pages or different positions
  within a page, not duplicates to merge. Einstein #683/#684 remain a source-page review
  candidate: same short stem and options on scan page 107, different saved answers, and the
  page extraction is marked needs_review. No source keys were changed.
- Two independently established source-key conflicts are classified as gold_key_review,
  not as Gemini errors: einstein#641 and muaser#2187. This is report-only.

## Separate open-answer benchmark

A second runner, `scripts/gemini_open_answer_eval.py`, covers the Einstein exercises that have
no answer options. It selects 24 items: 12 algebra, 8 arithmetic with saved explanations, and
4 arithmetic without saved explanations. It accepts only numeric answers or simple one-variable
relations that can be compared exactly; unsupported expressions are excluded from the sample.
Arabic numerals, decimal commas, fractions, and inequalities are normalized conservatively.
An answer that cannot be parsed safely is marked unclear rather than counted as wrong or correct.

This open-answer runner has unit coverage but has **not yet had a separate live Gemini run**.
The temporary Render service selects its mode through the private `EVALUATION_MODE` variable:
`multiple_choice` by default or `open_answer`. Both require the same authenticated manual
`POST /run` trigger; service restart and health checks never start either evaluation.

## Evaluation fidelity

- The model-facing prompt and retrieval query are separate. RAG receives the original question
  stem plus its choices, without artificial headings or answer instructions that can suppress
  exact full-text matches.
- For reading-comprehension items with a NULL passage_id, the runner attaches passage text
  linked to the same source page. It does not attach unrelated passages to other verbal
  question types.
- For Einstein geometry, the runner prioritizes the question's own source-page image even though
  older Einstein rows do not set needs_image. For other quantitative items, explicit diagram
  flags and diagram-dependent wording trigger exact-page image priority.
- Retrieved source context includes the internal record ID and source question order when
  available. If multiple records have similar stems/options but different answers, the model
  is instructed to match the student's actual image and page context instead of transferring
  an answer from an adjacent question.
- Answer extraction checks the complete response and preserves mathematical operators when
  matching a formula to an option. Regression tests cover Arabic/English labels, option text,
  formula options, and ambiguous cases.

## Bot reasoning improvements on the test branch

- Odd-one-out answers must establish a coherent common property for three choices and explain
  why the fourth differs. Positive/negative tone alone is not a sufficient grouping rule.
- Sentence completion, contextual-error, and reading-comprehension questions receive
  category-specific reasoning instructions.
- A verbal source answer marked verified=false is described as not independently verified,
  not as automatically unreliable. When the current question and choices truly match the
  record, its answer and explanation are source evidence to evaluate rather than discard.
- Fully textual two-value numerical comparisons can use a conservative exact-arithmetic verifier.
  It skips Gemini only when the arithmetic, options, and comparison are unambiguous; variables,
  diagrams, incomplete data, and unsupported expressions are declined.

## Safety properties

- Supabase access is read-only: SELECT, existing search RPCs, and Storage downloads.
- No Telegram client is created, no webhook is touched, and no message is sent.
- No database rows, schema, or storage objects are written or changed.
- Logs include record IDs, answer labels, retrieval/image flags, and latency. For non-correct
  answers only, a short preview is written to private Render logs to aid diagnosis.
  Credentials are never logged.
- GitHub Actions does not start a live evaluation on push. It is manual-dispatch only and
  skips before API calls unless credentials exist and GEMINI_FREE_TIER_CONFIRMED is exactly
  true.

## Render wrapper: no automatic live run

The temporary Render web service starts a health-only web server. A restart or deploy does
not begin a Gemini evaluation. A live run requires a separate authenticated POST /run
request with the X-Evaluation-Trigger-Token header, and it can be started only once per
process. The service returns 404 when the trigger token is absent or incorrect. Set
EVALUATION_TRIGGER_TOKEN as a private Render environment variable only when a specific
live evaluation has been approved. Never put its value in source control or chat.

The temporary service also remains separate from production. Keep it suspended and remove its
inherited keys after an approved run. Do not sync or deploy its blueprint merely to update code;
inspect the Render plan first.

## Manual GitHub Actions setup

In repository Settings → Secrets and variables → Actions, configure encrypted secrets:

- SUPABASE_URL
- SUPABASE_SECRET
- Either GEMINI_API_KEY or GEMINI_API_KEYS

Set GEMINI_FREE_TIER_CONFIRMED=true only after personally verifying that the execution keys
use a no-cost quota. The runner checks this before its first Supabase or Gemini request. A
free-tier quota limit can still stop a run.

The runner makes up to 90 sequential generation requests and pauses between requests. Its
default model is gemini-3.5-flash-lite for both primary and fallback.

This branch is test-only. Do not merge it into main or deploy it to the production Render
service without a separate review and explicit approval.
