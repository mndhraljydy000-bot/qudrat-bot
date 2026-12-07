drop function if exists public.reserve_gemini_request(smallint, text, integer, integer, integer, integer);

create or replace function public.reserve_gemini_request(
    p_project_slot integer,
    p_model text,
    p_daily_limit integer,
    p_rpm_limit integer,
    p_tpm_limit integer default 0,
    p_token_estimate integer default 1
)
returns boolean
language plpgsql
security invoker
set search_path = pg_catalog, public
as $function$
declare
    v_usage_date date := (now() at time zone 'America/Los_Angeles')::date;
    v_window_start timestamptz := date_trunc('minute', now());
    v_daily_count integer := 0;
    v_minute_count integer := 0;
    v_minute_tokens integer := 0;
    v_token_estimate integer := greatest(coalesce(p_token_estimate, 1), 1);
begin
    if p_project_slot is null
       or p_project_slot < 1
       or p_project_slot > 9
       or p_model is null
       or btrim(p_model) = ''
       or p_daily_limit is null
       or p_daily_limit < 1
       or p_rpm_limit is null
       or p_rpm_limit < 1
       or p_tpm_limit is null
       or p_tpm_limit < 0 then
        return false;
    end if;

    perform pg_advisory_xact_lock(
        hashtextextended(
            p_project_slot::text || ':' || p_model || ':' || v_usage_date::text,
            0
        )
    );

    select coalesce(sum(request_count), 0)::integer
      into v_daily_count
      from public.gemini_usage_windows
     where project_slot = p_project_slot
       and model = p_model
       and usage_date = v_usage_date;

    select request_count, tokens_reserved
      into v_minute_count, v_minute_tokens
      from public.gemini_usage_windows
     where project_slot = p_project_slot
       and model = p_model
       and window_start = v_window_start;

    if not found then
        v_minute_count := 0;
        v_minute_tokens := 0;
    end if;

    if v_daily_count >= p_daily_limit
       or v_minute_count >= p_rpm_limit
       or (
           p_tpm_limit > 0
           and v_minute_tokens + v_token_estimate > p_tpm_limit
       ) then
        return false;
    end if;

    insert into public.gemini_usage_windows (
        project_slot, model, usage_date, window_start,
        request_count, tokens_reserved, updated_at
    )
    values (
        p_project_slot::smallint, p_model, v_usage_date, v_window_start,
        1, v_token_estimate, now()
    )
    on conflict (project_slot, model, window_start)
    do update set
        request_count = public.gemini_usage_windows.request_count + 1,
        tokens_reserved = public.gemini_usage_windows.tokens_reserved + excluded.tokens_reserved,
        usage_date = excluded.usage_date,
        updated_at = now();

    return true;
end;
$function$;

revoke all on function public.reserve_gemini_request(integer, text, integer, integer, integer, integer)
from public, anon, authenticated;

grant execute on function public.reserve_gemini_request(integer, text, integer, integer, integer, integer)
to service_role;
