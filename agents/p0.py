"""Team P0 prompt adapted from origin/baseline/p0:b09150e to the shared Engine."""

import time
from .gpu_memory import GpuMemoryMonitor
from .harness import finish, prepare, memory_for
from .schemas import AgentResult
from .tools.numbers import parse_number
from .prompt_policy import ANSWER_POLICY


def build_p0_prompt(question):
    table_content = '\n'.join(f'{row.id}: ' + ' | '.join(row.cells) for row in question.table)
    text_content = '\n'.join(f'{sentence.id}: {sentence.sent}' for sentence in question.text)
    return f'''You are a financial numerical reasoning assistant.

Answer the question using only the provided financial report.
Perform any necessary calculations yourself without external tools.
If the information is insufficient, respond with INSUFFICIENT_INFORMATION.

Financial Table:
{table_content}

Financial Text:
{text_content}

Question:
{question.question}

Return only the final numerical answer, yes/no, or INSUFFICIENT_INFORMATION.
{ANSWER_POLICY}
'''


def parse_p0_response(raw):
    text = raw.strip()
    if text == 'INSUFFICIENT_INFORMATION':
        return AgentResult(status='insufficient_evidence', answer=None), None
    if text.lower() in ('yes', 'no'):
        return AgentResult(status='answered', answer=text.lower()), None
    try:
        number = parse_number(text)  # Full literal only, never extract one number from prose.
        return AgentResult(status='answered', answer=number.value, unit=number.unit), None
    except (ValueError, ArithmeticError) as exc:
        return AgentResult(status='failed', answer=None), dict(code='p0_output_failure', message=str(exc))


def run_p0(question, engine, *, memory_monitor=None, callbacks=(), clock=time.perf_counter, experiment=True):
    started = clock()
    session = prepare(question, engine, [{'role': 'user', 'content': build_p0_prompt(question)}], clock, callbacks, experiment)
    session.queued_evidence = {e.id for e in [*question.table, *question.text]}
    monitor = memory_for(experiment, memory_monitor)
    monitor.start()
    try:
        raw = session.call_llm()
        if raw is not None:
            begin = clock()
            session.result, error = parse_p0_response(raw)
            session.validation_latency += clock() - begin
            session.record(dict(event='p0_parse', error=error))
            session.reason = error['code'] if error else session.result.status
    except Exception as exc:
        session.record(dict(event='system_error', code='harness_exception', message=str(exc)))
        session.fail('harness_exception')
    finally:
        outcome = finish(session, monitor, started)
    return outcome
