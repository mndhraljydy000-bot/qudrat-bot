-- Unified lexical retrieval across questions, rules, passages and worked examples.
-- Newly audited pages are eligible only after their source_page audit_status is approved.
-- Legacy records without source_page_id remain searchable until reviewed and linked.

create index if not exists idx_rules_arabic_fts
on public.rules using gin (
  to_tsvector(
    'arabic'::regconfig,
    coalesce(title, '') || ' ' || coalesce(content, '')
  )
);

create index if not exists idx_passages_arabic_fts
on public.passages using gin (
  to_tsvector(
    'arabic'::regconfig,
    coalesce(title, '') || ' ' || coalesce(passage_text, '')
  )
);

create index if not exists idx_worked_examples_arabic_fts
on public.worked_examples using gin (
  to_tsvector(
    'arabic'::regconfig,
    coalesce(title, '') || ' ' || coalesce(problem_text, '') || ' ' || coalesce(solution_text, '')
  )
);

create or replace function public.search_qudrat_knowledge(
    query_text text,
    match_count integer default 6
)
returns table (
    record_type text,
    record_id bigint,
    question_text text,
    options jsonb,
    stored_answer text,
    explanation text,
    content_text text,
    category text,
    subcategory text,
    item_kind text,
    source_code text,
    source_file text,
    scan_page integer,
    section_name text,
    section_number integer,
    score real
)
language plpgsql
security invoker
set search_path = pg_catalog, public
as $function$
declare
    v_query tsquery;
    v_limit integer;
begin
    if query_text is null or btrim(query_text) = '' then
        return;
    end if;

    v_limit := greatest(1, least(coalesce(match_count, 6), 10));
    v_query := plainto_tsquery('arabic'::regconfig, query_text);

    if numnode(v_query) = 0 then
        return;
    end if;

    return query
    with question_hits as (
        select
            'question'::text as record_type,
            q.id as record_id,
            q.question_text,
            q.options,
            q.stored_answer,
            q.explanation,
            null::text as content_text,
            q.category,
            q.subcategory,
            q.item_kind,
            coalesce(
                sp.source_code,
                case
                    when q.source_file like 'einstein%' then 'einstein'
                    when q.source_file like 'muaser%' then 'imad'
                    when q.source_file like 'verbal%' then 'ihab_verbal'
                    else null
                end
            ) as source_code,
            coalesce(sp.source_file, q.source_file) as source_file,
            sp.scan_page,
            sec.name as section_name,
            sec.number as section_number,
            ts_rank(q.fts, v_query)::real as score
        from public.questions q
        left join public.source_pages sp on sp.id = q.source_page_id
        left join public.sections sec on sec.id = q.section_id
        where q.fts @@ v_query
          and (q.source_page_id is null or sp.audit_status = 'approved')
          and not (
              q.id between 2258 and 3596
              and q.source_file like 'muaser%'
              and exists (
                  select 1
                  from public.questions original
                  where original.id = q.id - 1339
                    and original.source_file is not distinct from q.source_file
                    and original.question_text is not distinct from q.question_text
                    and original.options is not distinct from q.options
                    and original.stored_answer is not distinct from q.stored_answer
                    and original.category is not distinct from q.category
                    and original.subcategory is not distinct from q.subcategory
                    and original.image_url is not distinct from q.image_url
                    and original.passage_id is not distinct from q.passage_id
              )
          )
        order by ts_rank(q.fts, v_query) desc, q.id asc
        limit v_limit
    ),
    rule_hits as (
        select distinct on (r.source_file, r.title, r.content)
            'rule'::text as record_type,
            r.id as record_id,
            null::text as question_text,
            null::jsonb as options,
            null::text as stored_answer,
            null::text as explanation,
            concat_ws(E'\n', r.title, r.content) as content_text,
            null::text as category,
            null::text as subcategory,
            null::text as item_kind,
            coalesce(sp.source_code,
                case
                    when r.source_file like 'einstein%' then 'einstein'
                    when r.source_file like 'muaser%' then 'imad'
                    else null
                end
            ) as source_code,
            coalesce(sp.source_file, r.source_file) as source_file,
            sp.scan_page,
            null::text as section_name,
            null::integer as section_number,
            ts_rank(
                to_tsvector('arabic'::regconfig, coalesce(r.title,'') || ' ' || coalesce(r.content,'')),
                v_query
            )::real as score
        from public.rules r
        left join public.source_pages sp on sp.id = r.source_page_id
        where to_tsvector(
            'arabic'::regconfig,
            coalesce(r.title,'') || ' ' || coalesce(r.content,'')
        ) @@ v_query
          and (r.source_page_id is null or sp.audit_status = 'approved')
        order by r.source_file, r.title, r.content,
                 ts_rank(
                   to_tsvector('arabic'::regconfig, coalesce(r.title,'') || ' ' || coalesce(r.content,'')),
                   v_query
                 ) desc
    ),
    limited_rules as (
        select * from rule_hits order by score desc limit greatest(2, v_limit / 2)
    ),
    passage_hits as (
        select
            'passage'::text as record_type,
            p.id as record_id,
            null::text as question_text,
            null::jsonb as options,
            null::text as stored_answer,
            null::text as explanation,
            concat_ws(E'\n', p.title, p.passage_text) as content_text,
            null::text as category,
            null::text as subcategory,
            null::text as item_kind,
            sp.source_code,
            coalesce(sp.source_file, p.source_file) as source_file,
            sp.scan_page,
            null::text as section_name,
            null::integer as section_number,
            ts_rank(
                to_tsvector('arabic'::regconfig, coalesce(p.title,'') || ' ' || coalesce(p.passage_text,'')),
                v_query
            )::real as score
        from public.passages p
        left join public.source_pages sp on sp.id = p.source_page_id
        where to_tsvector(
            'arabic'::regconfig,
            coalesce(p.title,'') || ' ' || coalesce(p.passage_text,'')
        ) @@ v_query
          and (p.source_page_id is null or sp.audit_status = 'approved')
        order by ts_rank(
            to_tsvector('arabic'::regconfig, coalesce(p.title,'') || ' ' || coalesce(p.passage_text,'')),
            v_query
        ) desc
        limit greatest(2, v_limit / 2)
    ),
    example_hits as (
        select
            'worked_example'::text as record_type,
            e.id as record_id,
            e.problem_text as question_text,
            null::jsonb as options,
            null::text as stored_answer,
            e.solution_text as explanation,
            concat_ws(E'\n', e.title, e.solution_text) as content_text,
            e.category,
            e.subcategory,
            'worked_example_question'::text as item_kind,
            sp.source_code,
            sp.source_file,
            sp.scan_page,
            null::text as section_name,
            null::integer as section_number,
            ts_rank(
                to_tsvector('arabic'::regconfig,
                    coalesce(e.title,'') || ' ' ||
                    coalesce(e.problem_text,'') || ' ' ||
                    coalesce(e.solution_text,'')),
                v_query
            )::real as score
        from public.worked_examples e
        join public.source_pages sp on sp.id = e.source_page_id
        where sp.audit_status = 'approved'
          and to_tsvector('arabic'::regconfig,
                coalesce(e.title,'') || ' ' ||
                coalesce(e.problem_text,'') || ' ' ||
                coalesce(e.solution_text,'')
              ) @@ v_query
        order by ts_rank(
            to_tsvector('arabic'::regconfig,
                coalesce(e.title,'') || ' ' ||
                coalesce(e.problem_text,'') || ' ' ||
                coalesce(e.solution_text,'')),
            v_query
        ) desc
        limit greatest(2, v_limit / 2)
    )
    select * from question_hits
    union all select * from limited_rules
    union all select * from passage_hits
    union all select * from example_hits
    order by score desc, record_type, record_id;
end;
$function$;

revoke all on function public.search_qudrat_knowledge(text, integer)
from public, anon, authenticated;
grant execute on function public.search_qudrat_knowledge(text, integer)
to service_role;
