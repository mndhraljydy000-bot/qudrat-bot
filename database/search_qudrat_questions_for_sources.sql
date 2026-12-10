-- Source-aware RAG search for the enabled quantitative sources (Moaser + Einstein).
-- Einstein questions are linked to source_pages after the original page images are uploaded.
CREATE OR REPLACE FUNCTION public.search_qudrat_questions_for_sources(
    query_text text,
    match_count integer DEFAULT 3,
    source_code_filters text[] DEFAULT ARRAY['muaser','einstein']::text[]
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
    page_audit_status text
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
        SELECT array_agg(allowed.source_code) AS codes
        FROM unnest(
            COALESCE(source_code_filters, ARRAY['muaser','einstein']::text[])
        ) AS allowed(source_code)
        WHERE allowed.source_code IN ('muaser','einstein')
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
        sp.audit_status
    FROM public.questions AS q
    CROSS JOIN search_input AS si
    CROSS JOIN allowed_sources AS src
    JOIN public.source_pages AS sp
      ON sp.id = q.source_page_id
    WHERE q.fts @@ si.tsq
      AND sp.source_code = ANY(COALESCE(src.codes, ARRAY[]::text[]))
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
    ORDER BY ts_rank(q.fts, si.tsq) DESC, q.id ASC
    LIMIT GREATEST(1, LEAST(COALESCE(match_count, 3), 10));
$function$;

REVOKE ALL ON FUNCTION public.search_qudrat_questions_for_sources(text, integer, text[])
    FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION public.search_qudrat_questions_for_sources(text, integer, text[])
    TO service_role;
