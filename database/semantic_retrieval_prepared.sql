-- Prepared migration only. Do not apply until explicitly approved.
-- Adds a 768-dim Gemini semantic layer while preserving lexical search and
-- all existing question/answer/source records.

ALTER TABLE public.questions
  ADD COLUMN IF NOT EXISTS embedding_model text,
  ADD COLUMN IF NOT EXISTS embedding_content_hash text;

ALTER TABLE public.passages
  ADD COLUMN IF NOT EXISTS embedding_model text,
  ADD COLUMN IF NOT EXISTS embedding_content_hash text;

ALTER TABLE public.rules
  ADD COLUMN IF NOT EXISTS embedding public.vector(768),
  ADD COLUMN IF NOT EXISTS embedding_model text,
  ADD COLUMN IF NOT EXISTS embedding_content_hash text;

-- HNSW is appropriate for this read-heavy retrieval workload. The dimensions
-- match the existing questions/passages columns and Gemini's 768-dim output.
CREATE INDEX IF NOT EXISTS idx_questions_embedding_hnsw
  ON public.questions USING hnsw (embedding public.vector_cosine_ops)
  WITH (m = 16, ef_construction = 64)
  WHERE embedding IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_passages_embedding_hnsw
  ON public.passages USING hnsw (embedding public.vector_cosine_ops)
  WITH (m = 16, ef_construction = 64)
  WHERE embedding IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_rules_embedding_hnsw
  ON public.rules USING hnsw (embedding public.vector_cosine_ops)
  WITH (m = 16, ef_construction = 64)
  WHERE embedding IS NOT NULL;


CREATE OR REPLACE FUNCTION public.apply_qudrat_embedding_batch_v1(
  target_table text,
  updates jsonb
)
RETURNS integer
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path TO 'pg_catalog', 'public'
AS $function$
DECLARE
  updated_count integer := 0;
BEGIN
  IF target_table IS NULL OR target_table NOT IN ('questions', 'passages', 'rules') THEN
    RAISE EXCEPTION 'Unsupported embedding target table';
  END IF;

  IF jsonb_typeof(updates) IS DISTINCT FROM 'array' THEN
    RAISE EXCEPTION 'Embedding updates must be a JSON array';
  END IF;

  IF jsonb_array_length(updates) < 1 OR jsonb_array_length(updates) > 100 THEN
    RAISE EXCEPTION 'Embedding batch exceeds 100 rows';
  END IF;

  IF EXISTS (
    SELECT 1
    FROM jsonb_array_elements(updates) AS item(value)
    WHERE jsonb_typeof(item.value->'id') IS DISTINCT FROM 'number'
       OR jsonb_typeof(item.value->'embedding') IS DISTINCT FROM 'array'
       OR COALESCE(item.value->>'embedding_model', '') <> 'gemini-embedding-2'
       OR COALESCE(item.value->>'embedding_content_hash', '') !~ '^[0-9a-f]{64}

  IF target_table = 'questions' THEN
    WITH batch AS (
      SELECT
        (item.value->>'id')::bigint AS id,
        (item.value->'embedding')::text::public.vector(768) AS embedding,
        item.value->>'embedding_model' AS embedding_model,
        item.value->>'embedding_content_hash' AS embedding_content_hash
      FROM jsonb_array_elements(updates) AS item(value)
    )
    UPDATE public.questions AS target
    SET embedding = batch.embedding,
        embedding_model = batch.embedding_model,
        embedding_content_hash = batch.embedding_content_hash
    FROM batch
    WHERE target.id = batch.id;
  ELSIF target_table = 'passages' THEN
    WITH batch AS (
      SELECT
        (item.value->>'id')::bigint AS id,
        (item.value->'embedding')::text::public.vector(768) AS embedding,
        item.value->>'embedding_model' AS embedding_model,
        item.value->>'embedding_content_hash' AS embedding_content_hash
      FROM jsonb_array_elements(updates) AS item(value)
    )
    UPDATE public.passages AS target
    SET embedding = batch.embedding,
        embedding_model = batch.embedding_model,
        embedding_content_hash = batch.embedding_content_hash
    FROM batch
    WHERE target.id = batch.id;
  ELSE
    WITH batch AS (
      SELECT
        (item.value->>'id')::bigint AS id,
        (item.value->'embedding')::text::public.vector(768) AS embedding,
        item.value->>'embedding_model' AS embedding_model,
        item.value->>'embedding_content_hash' AS embedding_content_hash
      FROM jsonb_array_elements(updates) AS item(value)
    )
    UPDATE public.rules AS target
    SET embedding = batch.embedding,
        embedding_model = batch.embedding_model,
        embedding_content_hash = batch.embedding_content_hash
    FROM batch
    WHERE target.id = batch.id;
  END IF;

  GET DIAGNOSTICS updated_count = ROW_COUNT;
  RETURN updated_count;
END;
$function$;


CREATE OR REPLACE FUNCTION public.search_qudrat_questions_semantic_v1(
  query_embedding jsonb,
  match_count integer DEFAULT 8,
  source_code_filters text[] DEFAULT ARRAY['muaser','einstein','ihab_verbal']::text[],
  min_similarity double precision DEFAULT 0.30
)
RETURNS TABLE(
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
  match_origin text,
  semantic_similarity double precision
)
LANGUAGE sql
STABLE
SET search_path TO 'pg_catalog', 'public'
SET hnsw.ef_search = 100
SET hnsw.iterative_scan = 'relaxed_order'
SET hnsw.max_scan_tuples = 10000
AS $function$
  WITH vector_input AS (
    SELECT query_embedding::text::public.vector(768) AS query_vector
  ),
  allowed_sources AS (
    SELECT ARRAY(
      SELECT DISTINCT item
      FROM unnest(COALESCE(
        source_code_filters,
        ARRAY['muaser','einstein','ihab_verbal']::text[]
      )) AS item
      WHERE item IN ('muaser','einstein','ihab_verbal')
    ) AS codes
  ),
  question_hits AS (
    SELECT
      q.id,
      (1.0 - (q.embedding <=> vi.query_vector))::double precision AS similarity,
      'semantic_question'::text AS origin
    FROM public.questions q
    JOIN public.source_pages sp ON sp.id = q.source_page_id
    CROSS JOIN allowed_sources allowed
    CROSS JOIN vector_input vi
    WHERE q.embedding IS NOT NULL
      AND sp.source_code = ANY(allowed.codes)
      AND NOT (
        sp.source_code = 'muaser'
        AND q.id BETWEEN 2258 AND 3596
        AND q.source_file LIKE 'muaser%'
        AND EXISTS (
          SELECT 1
          FROM public.questions original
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
    ORDER BY q.embedding <=> vi.query_vector
    LIMIT GREATEST(8, LEAST(COALESCE(match_count, 8) * 4, 40))
  ),
  passage_hits AS (
    SELECT
      q.id,
      (1.0 - (p.embedding <=> vi.query_vector))::double precision AS similarity,
      'semantic_passage'::text AS origin
    FROM public.passages p
    JOIN public.questions q
      ON q.passage_id = p.id
      OR (
        q.passage_id IS NULL
        AND q.subcategory = 'reading_comprehension'
        AND q.source_page_id = p.source_page_id
        AND (
          SELECT count(*)
          FROM public.passages page_passage
          WHERE page_passage.source_page_id = p.source_page_id
        ) = 1
      )
    JOIN public.source_pages sp ON sp.id = q.source_page_id
    CROSS JOIN allowed_sources allowed
    CROSS JOIN vector_input vi
    WHERE p.embedding IS NOT NULL
      AND sp.source_code = ANY(allowed.codes)
      AND NOT (
        sp.source_code = 'muaser'
        AND q.id BETWEEN 2258 AND 3596
        AND q.source_file LIKE 'muaser%'
        AND EXISTS (
          SELECT 1
          FROM public.questions original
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
    ORDER BY p.embedding <=> vi.query_vector
    LIMIT GREATEST(4, LEAST(COALESCE(match_count, 8) * 2, 20))
  ),
  candidate_hits AS (
    SELECT * FROM question_hits
    UNION ALL
    SELECT * FROM passage_hits
  ),
  ranked AS (
    SELECT
      id,
      max(similarity) AS semantic_similarity,
      CASE
        WHEN bool_or(origin = 'semantic_question')
          THEN 'semantic_question'
        ELSE 'semantic_passage'
      END AS match_origin
    FROM candidate_hits
    GROUP BY id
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
    COALESCE(p.title, s.name),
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
    ranked.match_origin,
    ranked.semantic_similarity
  FROM ranked
  JOIN public.questions q ON q.id = ranked.id
  JOIN public.source_pages sp ON sp.id = q.source_page_id
  LEFT JOIN public.passages p
    ON p.id = q.passage_id
    OR (
      q.passage_id IS NULL
      AND q.subcategory = 'reading_comprehension'
      AND p.source_page_id = q.source_page_id
      AND (
        SELECT count(*)
        FROM public.passages same_page_passage
        WHERE same_page_passage.source_page_id = q.source_page_id
      ) = 1
    )
  LEFT JOIN public.sections s ON s.id = q.section_id
  WHERE ranked.semantic_similarity >= COALESCE(min_similarity, 0.30)
  ORDER BY ranked.semantic_similarity DESC, q.id
  LIMIT GREATEST(1, LEAST(COALESCE(match_count, 8), 12));
$function$;


CREATE OR REPLACE FUNCTION public.search_qudrat_rules_semantic_v1(
  query_embedding jsonb,
  match_count integer DEFAULT 6,
  source_code_filters text[] DEFAULT ARRAY['muaser','einstein']::text[],
  min_similarity double precision DEFAULT 0.30
)
RETURNS TABLE(
  record_type text,
  record_id bigint,
  title text,
  content_text text,
  source_file text,
  source_page_id bigint,
  source_code text,
  scan_page integer,
  page_audit_status text,
  semantic_similarity double precision
)
LANGUAGE sql
STABLE
SET search_path TO 'pg_catalog', 'public'
SET hnsw.ef_search = 100
SET hnsw.iterative_scan = 'relaxed_order'
SET hnsw.max_scan_tuples = 10000
AS $function$
  WITH vector_input AS (
    SELECT query_embedding::text::public.vector(768) AS query_vector
  )
  SELECT
    'rule'::text,
    r.id,
    r.title,
    concat_ws(E'\\n', NULLIF(r.title, ''), NULLIF(r.content, '')),
    COALESCE(r.source_file, sp.source_file),
    r.source_page_id,
    sp.source_code,
    sp.scan_page,
    sp.audit_status,
    (1.0 - (r.embedding <=> vi.query_vector))::double precision
  FROM public.rules r
  JOIN public.source_pages sp ON sp.id = r.source_page_id
  CROSS JOIN vector_input vi
  WHERE r.embedding IS NOT NULL
    AND sp.source_code = ANY(COALESCE(
      source_code_filters,
      ARRAY['muaser','einstein']::text[]
    ))
    AND (1.0 - (r.embedding <=> vi.query_vector)) >= COALESCE(min_similarity, 0.30)
  ORDER BY r.embedding <=> vi.query_vector
  LIMIT GREATEST(1, LEAST(COALESCE(match_count, 6), 8));
$function$;


REVOKE ALL ON FUNCTION public.apply_qudrat_embedding_batch_v1(text, jsonb) FROM PUBLIC;
REVOKE ALL ON FUNCTION public.search_qudrat_questions_semantic_v1(jsonb, integer, text[], double precision) FROM PUBLIC;
REVOKE ALL ON FUNCTION public.search_qudrat_rules_semantic_v1(jsonb, integer, text[], double precision) FROM PUBLIC;

DO $permissions$
BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
    REVOKE ALL ON FUNCTION public.apply_qudrat_embedding_batch_v1(text, jsonb) FROM anon;
    REVOKE ALL ON FUNCTION public.search_qudrat_questions_semantic_v1(jsonb, integer, text[], double precision) FROM anon;
    REVOKE ALL ON FUNCTION public.search_qudrat_rules_semantic_v1(jsonb, integer, text[], double precision) FROM anon;
  END IF;
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
    REVOKE ALL ON FUNCTION public.apply_qudrat_embedding_batch_v1(text, jsonb) FROM authenticated;
    REVOKE ALL ON FUNCTION public.search_qudrat_questions_semantic_v1(jsonb, integer, text[], double precision) FROM authenticated;
    REVOKE ALL ON FUNCTION public.search_qudrat_rules_semantic_v1(jsonb, integer, text[], double precision) FROM authenticated;
  END IF;
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'service_role') THEN
    GRANT EXECUTE ON FUNCTION public.apply_qudrat_embedding_batch_v1(text, jsonb) TO service_role;
    GRANT EXECUTE ON FUNCTION public.search_qudrat_questions_semantic_v1(jsonb, integer, text[], double precision) TO service_role;
    GRANT EXECUTE ON FUNCTION public.search_qudrat_rules_semantic_v1(jsonb, integer, text[], double precision) TO service_role;
  END IF;
END;
$permissions$;

  ) THEN
    RAISE EXCEPTION 'Invalid embedding batch payload';
  END IF;

  IF EXISTS (
    SELECT 1
    FROM (
      SELECT (item.value->>'id')::numeric AS id_value
      FROM jsonb_array_elements(updates) AS item(value)
    ) AS ids
    WHERE id_value <> trunc(id_value)
  ) THEN
    RAISE EXCEPTION 'Embedding record IDs must be integers';
  END IF;

  IF EXISTS (
    SELECT (item.value->>'id')::bigint
    FROM jsonb_array_elements(updates) AS item(value)
    GROUP BY (item.value->>'id')::bigint
    HAVING count(*) > 1
  ) THEN
    RAISE EXCEPTION 'Embedding batch contains duplicate record IDs';
  END IF;

  IF target_table = 'questions' THEN
    WITH batch AS (
      SELECT
        (item.value->>'id')::bigint AS id,
        (item.value->'embedding')::text::public.vector(768) AS embedding,
        item.value->>'embedding_model' AS embedding_model,
        item.value->>'embedding_content_hash' AS embedding_content_hash
      FROM jsonb_array_elements(updates) AS item(value)
    )
    UPDATE public.questions AS target
    SET embedding = batch.embedding,
        embedding_model = batch.embedding_model,
        embedding_content_hash = batch.embedding_content_hash
    FROM batch
    WHERE target.id = batch.id;
  ELSIF target_table = 'passages' THEN
    WITH batch AS (
      SELECT
        (item.value->>'id')::bigint AS id,
        (item.value->'embedding')::text::public.vector(768) AS embedding,
        item.value->>'embedding_model' AS embedding_model,
        item.value->>'embedding_content_hash' AS embedding_content_hash
      FROM jsonb_array_elements(updates) AS item(value)
    )
    UPDATE public.passages AS target
    SET embedding = batch.embedding,
        embedding_model = batch.embedding_model,
        embedding_content_hash = batch.embedding_content_hash
    FROM batch
    WHERE target.id = batch.id;
  ELSE
    WITH batch AS (
      SELECT
        (item.value->>'id')::bigint AS id,
        (item.value->'embedding')::text::public.vector(768) AS embedding,
        item.value->>'embedding_model' AS embedding_model,
        item.value->>'embedding_content_hash' AS embedding_content_hash
      FROM jsonb_array_elements(updates) AS item(value)
    )
    UPDATE public.rules AS target
    SET embedding = batch.embedding,
        embedding_model = batch.embedding_model,
        embedding_content_hash = batch.embedding_content_hash
    FROM batch
    WHERE target.id = batch.id;
  END IF;

  GET DIAGNOSTICS updated_count = ROW_COUNT;
  RETURN updated_count;
END;
$function$;


CREATE OR REPLACE FUNCTION public.search_qudrat_questions_semantic_v1(
  query_embedding jsonb,
  match_count integer DEFAULT 8,
  source_code_filters text[] DEFAULT ARRAY['muaser','einstein','ihab_verbal']::text[],
  min_similarity double precision DEFAULT 0.30
)
RETURNS TABLE(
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
  match_origin text,
  semantic_similarity double precision
)
LANGUAGE sql
STABLE
SET search_path TO 'pg_catalog', 'public'
AS $function$
  WITH vector_input AS (
    SELECT query_embedding::text::public.vector(768) AS query_vector
  ),
  allowed_sources AS (
    SELECT ARRAY(
      SELECT DISTINCT item
      FROM unnest(COALESCE(
        source_code_filters,
        ARRAY['muaser','einstein','ihab_verbal']::text[]
      )) AS item
      WHERE item IN ('muaser','einstein','ihab_verbal')
    ) AS codes
  ),
  question_hits AS (
    SELECT
      q.id,
      (1.0 - (q.embedding <=> vi.query_vector))::double precision AS similarity,
      'semantic_question'::text AS origin
    FROM public.questions q
    JOIN public.source_pages sp ON sp.id = q.source_page_id
    CROSS JOIN allowed_sources allowed
    CROSS JOIN vector_input vi
    WHERE q.embedding IS NOT NULL
      AND sp.source_code = ANY(allowed.codes)
      AND NOT (
        sp.source_code = 'muaser'
        AND q.id BETWEEN 2258 AND 3596
        AND q.source_file LIKE 'muaser%'
        AND EXISTS (
          SELECT 1
          FROM public.questions original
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
    ORDER BY q.embedding <=> vi.query_vector
    LIMIT GREATEST(8, LEAST(COALESCE(match_count, 8) * 4, 40))
  ),
  passage_hits AS (
    SELECT
      q.id,
      (1.0 - (p.embedding <=> vi.query_vector))::double precision AS similarity,
      'semantic_passage'::text AS origin
    FROM public.passages p
    JOIN public.questions q
      ON q.passage_id = p.id
      OR (
        q.passage_id IS NULL
        AND q.subcategory = 'reading_comprehension'
        AND q.source_page_id = p.source_page_id
        AND (
          SELECT count(*)
          FROM public.passages page_passage
          WHERE page_passage.source_page_id = p.source_page_id
        ) = 1
      )
    JOIN public.source_pages sp ON sp.id = q.source_page_id
    CROSS JOIN allowed_sources allowed
    CROSS JOIN vector_input vi
    WHERE p.embedding IS NOT NULL
      AND sp.source_code = ANY(allowed.codes)
      AND NOT (
        sp.source_code = 'muaser'
        AND q.id BETWEEN 2258 AND 3596
        AND q.source_file LIKE 'muaser%'
        AND EXISTS (
          SELECT 1
          FROM public.questions original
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
    ORDER BY p.embedding <=> vi.query_vector
    LIMIT GREATEST(4, LEAST(COALESCE(match_count, 8) * 2, 20))
  ),
  candidate_hits AS (
    SELECT * FROM question_hits
    UNION ALL
    SELECT * FROM passage_hits
  ),
  ranked AS (
    SELECT
      id,
      max(similarity) AS semantic_similarity,
      CASE
        WHEN bool_or(origin = 'semantic_question')
          THEN 'semantic_question'
        ELSE 'semantic_passage'
      END AS match_origin
    FROM candidate_hits
    GROUP BY id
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
    COALESCE(p.title, s.name),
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
    ranked.match_origin,
    ranked.semantic_similarity
  FROM ranked
  JOIN public.questions q ON q.id = ranked.id
  JOIN public.source_pages sp ON sp.id = q.source_page_id
  LEFT JOIN public.passages p ON p.id = q.passage_id
  LEFT JOIN public.sections s ON s.id = q.section_id
  WHERE ranked.semantic_similarity >= COALESCE(min_similarity, 0.30)
  ORDER BY ranked.semantic_similarity DESC, q.id
  LIMIT GREATEST(1, LEAST(COALESCE(match_count, 8), 12));
$function$;


CREATE OR REPLACE FUNCTION public.search_qudrat_rules_semantic_v1(
  query_embedding jsonb,
  match_count integer DEFAULT 6,
  source_code_filters text[] DEFAULT ARRAY['muaser','einstein']::text[],
  min_similarity double precision DEFAULT 0.30
)
RETURNS TABLE(
  record_type text,
  record_id bigint,
  title text,
  content_text text,
  source_file text,
  source_page_id bigint,
  source_code text,
  scan_page integer,
  page_audit_status text,
  semantic_similarity double precision
)
LANGUAGE sql
STABLE
SET search_path TO 'pg_catalog', 'public'
AS $function$
  WITH vector_input AS (
    SELECT query_embedding::text::public.vector(768) AS query_vector
  )
  SELECT
    'rule'::text,
    r.id,
    r.title,
    concat_ws(E'\\n', NULLIF(r.title, ''), NULLIF(r.content, '')),
    COALESCE(r.source_file, sp.source_file),
    r.source_page_id,
    sp.source_code,
    sp.scan_page,
    sp.audit_status,
    (1.0 - (r.embedding <=> vi.query_vector))::double precision
  FROM public.rules r
  JOIN public.source_pages sp ON sp.id = r.source_page_id
  CROSS JOIN vector_input vi
  WHERE r.embedding IS NOT NULL
    AND sp.source_code = ANY(COALESCE(
      source_code_filters,
      ARRAY['muaser','einstein']::text[]
    ))
    AND (1.0 - (r.embedding <=> vi.query_vector)) >= COALESCE(min_similarity, 0.30)
  ORDER BY r.embedding <=> vi.query_vector
  LIMIT GREATEST(1, LEAST(COALESCE(match_count, 6), 8));
$function$;


REVOKE ALL ON FUNCTION public.apply_qudrat_embedding_batch_v1(text, jsonb) FROM PUBLIC;
REVOKE ALL ON FUNCTION public.search_qudrat_questions_semantic_v1(jsonb, integer, text[], double precision) FROM PUBLIC;
REVOKE ALL ON FUNCTION public.search_qudrat_rules_semantic_v1(jsonb, integer, text[], double precision) FROM PUBLIC;

DO $permissions$
BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
    REVOKE ALL ON FUNCTION public.apply_qudrat_embedding_batch_v1(text, jsonb) FROM anon;
    REVOKE ALL ON FUNCTION public.search_qudrat_questions_semantic_v1(jsonb, integer, text[], double precision) FROM anon;
    REVOKE ALL ON FUNCTION public.search_qudrat_rules_semantic_v1(jsonb, integer, text[], double precision) FROM anon;
  END IF;
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
    REVOKE ALL ON FUNCTION public.apply_qudrat_embedding_batch_v1(text, jsonb) FROM authenticated;
    REVOKE ALL ON FUNCTION public.search_qudrat_questions_semantic_v1(jsonb, integer, text[], double precision) FROM authenticated;
    REVOKE ALL ON FUNCTION public.search_qudrat_rules_semantic_v1(jsonb, integer, text[], double precision) FROM authenticated;
  END IF;
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'service_role') THEN
    GRANT EXECUTE ON FUNCTION public.apply_qudrat_embedding_batch_v1(text, jsonb) TO service_role;
    GRANT EXECUTE ON FUNCTION public.search_qudrat_questions_semantic_v1(jsonb, integer, text[], double precision) TO service_role;
    GRANT EXECUTE ON FUNCTION public.search_qudrat_rules_semantic_v1(jsonb, integer, text[], double precision) TO service_role;
  END IF;
END;
$permissions$;
