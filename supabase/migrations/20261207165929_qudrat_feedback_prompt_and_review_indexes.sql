alter table public.answer_feedback
    add column if not exists feedback_prompt_message_id bigint;

create index if not exists idx_source_review_issues_question_id
    on public.source_review_issues (question_id)
    where question_id is not null;

create index if not exists idx_source_review_issues_page_id
    on public.source_review_issues (source_page_id);

create index if not exists idx_answer_feedback_prompt_reply
    on public.answer_feedback (telegram_chat_id, telegram_user_id, feedback_prompt_message_id)
    where feedback_prompt_message_id is not null;
