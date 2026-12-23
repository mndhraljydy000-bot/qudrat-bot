-- Safe, source-grounded metadata links for the 2026 Al-Moaser import.
-- This script changes only foreign-key metadata:
--   * 177 rules gain their exact source_page_id by an exact source_file match.
--   * 573 questions gain section_id from the nearest preceding section heading.
-- It does not alter question text, options, answers, explanations, images, or audit flags.
-- This script is prepared for review only; it has NOT been executed.

BEGIN;

DO $validate$
DECLARE
    v_rule_rows integer;
    v_question_rows integer;
    v_existing_section_mismatches integer;
BEGIN
    SELECT count(*)
      INTO v_rule_rows
      FROM public.rules r
      JOIN public.source_pages p
        ON p.source_code = 'muaser'
       AND p.source_file = r.source_file
     WHERE (r.source_file ILIKE 'muaser%' OR r.source_file ILIKE 'imad%')
       AND r.source_page_id IS NULL;

    IF v_rule_rows <> 177 THEN
        RAISE EXCEPTION
            'Expected 177 exact Al-Moaser rule-page matches; found %',
            v_rule_rows;
    END IF;

    WITH headers AS (
        SELECT
            id,
            substring(source_file FROM 'muaser_p([0-9]+)\.json')::integer AS header_page
        FROM public.sections
        WHERE source_file ~ '^muaser_p[0-9]+\.json$'
    ),
    candidates AS (
        SELECT q.id, h.id AS expected_section_id
        FROM public.questions q
        JOIN public.source_pages p
          ON p.id = q.source_page_id
         AND p.source_code = 'muaser'
        JOIN LATERAL (
            SELECT h.id
            FROM headers h
            WHERE h.header_page <= p.scan_page
            ORDER BY h.header_page DESC, h.id DESC
            LIMIT 1
        ) h ON true
        WHERE q.section_id IS NULL
    )
    SELECT count(*) INTO v_question_rows FROM candidates;

    IF v_question_rows <> 573 THEN
        RAISE EXCEPTION
            'Expected 573 Al-Moaser questions with one preceding section heading; found %',
            v_question_rows;
    END IF;

    WITH headers AS (
        SELECT
            id,
            substring(source_file FROM 'muaser_p([0-9]+)\.json')::integer AS header_page
        FROM public.sections
        WHERE source_file ~ '^muaser_p[0-9]+\.json$'
    ),
    candidates AS (
        SELECT q.id, q.section_id, h.id AS expected_section_id
        FROM public.questions q
        JOIN public.source_pages p
          ON p.id = q.source_page_id
         AND p.source_code = 'muaser'
        JOIN LATERAL (
            SELECT h.id
            FROM headers h
            WHERE h.header_page <= p.scan_page
            ORDER BY h.header_page DESC, h.id DESC
            LIMIT 1
        ) h ON true
        WHERE q.section_id IS NOT NULL
    )
    SELECT count(*)
      INTO v_existing_section_mismatches
      FROM candidates
     WHERE section_id <> expected_section_id;

    IF v_existing_section_mismatches <> 0 THEN
        RAISE EXCEPTION
            'Found % existing Al-Moaser section links that conflict with the nearest heading',
            v_existing_section_mismatches;
    END IF;
END;
$validate$;

UPDATE public.rules r
   SET source_page_id = p.id
  FROM public.source_pages p
 WHERE p.source_code = 'muaser'
   AND p.source_file = r.source_file
   AND (r.source_file ILIKE 'muaser%' OR r.source_file ILIKE 'imad%')
   AND r.source_page_id IS NULL;

WITH headers AS (
    SELECT
        id,
        substring(source_file FROM 'muaser_p([0-9]+)\.json')::integer AS header_page
    FROM public.sections
    WHERE source_file ~ '^muaser_p[0-9]+\.json$'
),
candidates AS (
    SELECT q.id, h.id AS section_id
    FROM public.questions q
    JOIN public.source_pages p
      ON p.id = q.source_page_id
     AND p.source_code = 'muaser'
    JOIN LATERAL (
        SELECT h.id
        FROM headers h
        WHERE h.header_page <= p.scan_page
        ORDER BY h.header_page DESC, h.id DESC
        LIMIT 1
    ) h ON true
    WHERE q.section_id IS NULL
)
UPDATE public.questions q
   SET section_id = candidates.section_id
  FROM candidates
 WHERE q.id = candidates.id
   AND q.section_id IS NULL;

DO $postcheck$
DECLARE
    v_unlinked_rules integer;
    v_unlinked_questions integer;
BEGIN
    SELECT count(*)
      INTO v_unlinked_rules
      FROM public.rules r
     WHERE (r.source_file ILIKE 'muaser%' OR r.source_file ILIKE 'imad%')
       AND r.source_page_id IS NULL;

    SELECT count(*)
      INTO v_unlinked_questions
      FROM public.questions q
      JOIN public.source_pages p ON p.id = q.source_page_id
     WHERE p.source_code = 'muaser'
       AND q.section_id IS NULL;

    IF v_unlinked_rules <> 0 OR v_unlinked_questions <> 0 THEN
        RAISE EXCEPTION
            'Post-check failed: % unlinked rules, % unlinked questions',
            v_unlinked_rules, v_unlinked_questions;
    END IF;
END;
$postcheck$;

SELECT
    (SELECT count(*) FROM public.rules r
      JOIN public.source_pages p ON p.id = r.source_page_id
     WHERE p.source_code = 'muaser') AS linked_muaser_rules,
    (SELECT count(*) FROM public.questions q
      JOIN public.source_pages p ON p.id = q.source_page_id
     WHERE p.source_code = 'muaser'
       AND q.section_id IS NOT NULL) AS muaser_questions_with_section;

COMMIT;
