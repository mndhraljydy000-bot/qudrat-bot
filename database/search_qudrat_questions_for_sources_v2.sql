-- Additive v2 source retrieval for quantitative and verbal questions.
-- The original RPC remains untouched until the bot switches to this function.
CREATE INDEX IF NOT EXISTS idx_passages_fts_arabic
    ON public.passages
    USING gin (to_tsvector('arabic'::regconfig, COALESCE(passage_text, ''::text)));

CREATE OR REPLACE FUNCTION public.search_qudrat_questions_for_sources_v2(
    query_text text,
    match_count integer DEFAULT 5,
    source_code_filters text[] DEFAULT ARRAY['muaser','einstein','ihab_verbal']::text[]
)
RETURNS TABLE (
    id bigint,
    question_text text,
    options jsonb,
    stored_answer text,
    category text,
    subcategory text,
    explanation text,
    verified boolean,
    needs_image boolean,
    source_file text,
    source_page_id bigint,
    source_code text,
    scan_page integer,
    printed_page_label text,
    image_storage_path text,
    page_audit_status text,
    passage_id bigint,
    passage_title text,
    passage_text text,
    passage_display_order integer,
    passage_continuation_key text,
    section_id bigint,
    section_name text,
    section_number integer,
    question_order integer,
    item_kind text,
    incomplete boolean,
    incomplete_reason text,
    answer_selection_method text,
    match_origin text
)
LANGUAGE sql
STABLE
SECURITY INVOKER
SET search_path = pg_catalog, public
AS $function$
    WITH search_input AS (
        SELECT plainto_tsquery('arabic'::regconfig, query_text) AS tsq
        WHERE query_text IS NOT NULL AND btrim(query_text) <> ''
    ),
    allowed_sources AS (
        SELECT array_agg(DISTINCT allowed.source_code) AS codes
        FROM unnest(
            COALESCE(
                source_code_filters,
                ARRAY['muaser','einstein','ihab_verbal']::text[]
            )
        ) AS allowed(source_code)
        WHERE allowed.source_code IN ('muaser','einstein','ihab_verbal')
    ),
    matched_questions AS (
        SELECT
            q.id,
            CASE
                WHEN q.fts @@ si.tsq THEN ts_rank(q.fts, si.tsq)
                ELSE 0::real
            END AS question_rank,
            CASE
                WHEN p.passage_text IS NOT NULL
                 AND to_tsvector('arabic'::regconfig, COALESCE(p.passage_text, ''))
                     @@ si.tsq
                THEN ts_rank(
                    to_tsvector('arabic'::regconfig, COALESCE(p.passage_text, '')),
                    si.tsq
                )
                WHEN p.passage_text IS NOT NULL
                 AND strpos(
                     regexp_replace(lower(p.passage_text), 'و(ال)', '\\1', 'g'),
                     lower(btrim(query_text))
                 ) > 0
                THEN 1.0::real
                ELSE 0::real
            END AS passage_rank,
            (q.fts @@ si.tsq) AS question_matched,
            (
                (
                    p.passage_text IS NOT NULL
                    AND to_tsvector('arabic'::regconfig, COALESCE(p.passage_text, ''))
                        @@ si.tsq
                )
                OR (
                    p.passage_text IS NOT NULL
                    AND strpos(
                        regexp_replace(lower(p.passage_text), 'و(ال)', '\\1', 'g'),
                        lower(btrim(query_text))
                    ) > 0
                )
            ) AS passage_matched
        FROM public.questions AS q
        JOIN public.source_pages AS sp
          ON sp.id = q.source_page_id
        LEFT JOIN public.passages AS p
          ON p.id = q.passage_id
        CROSS JOIN search_input AS si
        CROSS JOIN allowed_sources AS src
        WHERE sp.source_code = ANY(COALESCE(src.codes, ARRAY[]::text[]))
          AND (
              q.fts @@ si.tsq
              OR (
                  p.passage_text IS NOT NULL
                  AND to_tsvector(
                      'arabic'::regconfig,
                      COALESCE(p.passage_text, '')
                  ) @@ si.tsq
              )
              OR (
                  p.passage_text IS NOT NULL
                  AND strpos(
                      regexp_replace(lower(p.passage_text), 'و(ال)', '\\1', 'g'),
                      lower(btrim(query_text))
                  ) > 0
              )
          )
          -- Preserve the existing exclusion of duplicated Al-Moaser imports.
          AND NOT (
              sp.source_code = 'muaser'
              AND q.id BETWEEN 2258 AND 3596
              AND q.source_file LIKE 'muaser%'
              AND EXISTS (
                  SELECT 1
                  FROM public.questions AS original
                  WHERE original.id = q.id - 1339
                    AND original.source_file IS NOT DISTINCT FROM q.source_file
                    AND original.question_text IS NOT DISTINCT FROM q.question_text
                    AND original.options IS NOT DISTINCT FROM q.options
                    AND original.stored_answer IS NOT DISTINCT FROM q.stored_answer
                    AND original.category IS NOT DISTINCT FROM q.category
                    AND original.subcategory IS NOT DISTINCT FROM q.subcategory
                    AND original.image_url IS NOT DISTINCT FROM q.image_url
                    AND original.passage_id IS NOT DISTINCT FROM q.passage_id
              )
          )
    )
    SELECT
        q.id,
        q.question_text,
        q.options,
        q.stored_answer,
        q.category,
        q.subcategory,
        q.explanation,
        COALESCE(q.verified, false),
        COALESCE(q.needs_image, false),
        q.source_file,
        q.source_page_id,
        sp.source_code,
        sp.scan_page,
        sp.printed_page_label,
        sp.image_storage_path,
        sp.audit_status,
        q.passage_id,
        p.title,
        p.passage_text,
        p.display_order,
        p.continuation_key,
        q.section_id,
        s.name,
        s.number,
        q.question_order,
        q.item_kind,
        COALESCE(q.incomplete, false),
        q.incomplete_reason,
        q.answer_selection_method,
        CASE
            WHEN m.question_matched AND m.passage_matched
                THEN 'question_and_passage'
            WHEN m.passage_matched THEN 'passage'
            ELSE 'question'
        END::text
    FROM matched_questions AS m
    JOIN public.questions AS q
      ON q.id = m.id
    JOIN public.source_pages AS sp
      ON sp.id = q.source_page_id
    LEFT JOIN public.passages AS p
      ON p.id = q.passage_id
    LEFT JOIN public.sections AS s
      ON s.id = q.section_id
    ORDER BY
        GREATEST(m.question_rank, m.passage_rank) DESC,
        m.question_rank DESC,
        q.id ASC
    LIMIT GREATEST(1, LEAST(COALESCE(match_count, 5), 8));
$function$;

REVOKE ALL ON FUNCTION public.search_qudrat_questions_for_sources_v2(text, integer, text[])
    FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION public.search_qudrat_questions_for_sources_v2(text, integer, text[])
    TO service_role;
