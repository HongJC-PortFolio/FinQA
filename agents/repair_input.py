"""M follow-up B4/B6 (H04): the one repair call's model input without verified duplicates.

Only the model input of that single repair call is rebuilt. session.messages (the stored
conversation) is never modified; the actual input is recorded separately in history.

A value is removed only when the exact same content is verifiably present in a message that is
kept unchanged ("verbatim": its compact JSON text, as every observation is serialized, occurs in
that message; or, for a plain string, it equals that message). Nothing is summarized,
reinterpreted, merged across evidence IDs or added: no new wording, examples or rules. Message
roles and order are kept; only two kinds of message can shrink:

- the search observation: an evidence item whose full record (ID, source type, raw content)
  appears verbatim in a read observation keeps its evidence_id and source_type only (the ranked
  ID list stays);
- the check_inputs report being repaired: issues (each issue verbatim in the repair request),
  execution (verbatim in the execute_plan observation), repair_context.question (equal to the
  question message), repair_context.plan (verbatim in another message) and each
  repair_context.provided_evidence record (verbatim in a read observation).

Anything whose presence elsewhere cannot be confirmed (e.g. status, qid, validation_scope,
final_result) is kept. Sources are always messages that are not edited here, so a value can never
be removed from both of its copies.
"""

import copy
import json

from .harness import dumps

VERSION = 'verbatim-dedup-v1'


def _observation(message):
    content = message.get('content') if isinstance(message, dict) else None
    if message.get('role') != 'user' or not isinstance(content, str) or not content.startswith('{"observation"'):
        return None
    try:
        value = json.loads(content)
    except ValueError:
        return None
    if not isinstance(value, dict) or set(value) != {'observation'} or not isinstance(value['observation'], dict):
        return None
    return value['observation']


def _nontrivial(value):
    return isinstance(value, (dict, list, str)) and len(value) > 0


def _present(value, pool):
    """value appears verbatim in one of the kept message texts."""
    if not _nontrivial(value):
        return False
    text = dumps(value)
    return any(text in source for source in pool) or (isinstance(value, str) and value in pool)


def deduplicated_repair_input(messages):
    """(model_input, removed) for the repair call; `messages` ends with the repair request.

    removed: [{'message_index', 'tool', 'path', 'characters'}] for every value dropped.
    """
    observations = [_observation(m) for m in messages]
    tools = [o.get('tool') if o else None for o in observations]
    # The report being repaired is the last check_inputs observation before the repair request.
    check_index = next((i for i in range(len(messages) - 2, -1, -1) if tools[i] == 'check_inputs'), None)
    search_indexes = [i for i, t in enumerate(tools) if t == 'search_evidence']
    edited = set(search_indexes) | ({check_index} if check_index is not None else set())
    kept = [m['content'] for i, m in enumerate(messages) if i not in edited and isinstance(m.get('content'), str)]
    reads = [messages[i]['content'] for i, t in enumerate(tools) if t == 'read_evidence']
    model_input = copy.deepcopy(messages)
    removed = []

    def drop(index, path, value):
        removed.append(dict(message_index=index, tool=tools[index], path=path, characters=len(dumps(value))))

    for index in search_indexes:
        result = observations[index].get('result')
        if not isinstance(result, list):
            continue
        reduced, changed = [], False
        for position, item in enumerate(result):
            if isinstance(item, dict) and 'evidence_id' in item and _present(item, reads):
                short = {k: item[k] for k in ('evidence_id', 'source_type') if k in item}
                if short != item:
                    drop(index, f'result[{position}]:-' + ','.join(k for k in item if k not in short), item)
                    changed = True
                reduced.append(short)
            else:
                reduced.append(item)
        if changed:
            observation = dict(observations[index], result=reduced)
            model_input[index]['content'] = dumps({'observation': observation})

    if check_index is not None:
        observation = copy.deepcopy(observations[check_index])
        report = observation.get('result')
        changed = False
        if isinstance(report, dict):
            issues = report.get('issues')
            if _nontrivial(issues) and all(_present(issue, kept) for issue in issues):
                drop(check_index, 'result.issues', issues)
                del report['issues']
                changed = True
            if _present(report.get('execution'), kept):
                drop(check_index, 'result.execution', report['execution'])
                del report['execution']
                changed = True
            context = report.get('repair_context')
            if isinstance(context, dict):
                for key in ('question', 'plan'):
                    if _present(context.get(key), kept):
                        drop(check_index, f'result.repair_context.{key}', context[key])
                        del context[key]
                        changed = True
                evidence = context.get('provided_evidence')
                if isinstance(evidence, list):
                    remaining = []
                    for position, item in enumerate(evidence):
                        if isinstance(item, dict) and 'evidence_id' in item and _present(item, reads):
                            drop(check_index, f'result.repair_context.provided_evidence[{position}]', item)
                        else:
                            remaining.append(item)
                    if len(remaining) != len(evidence):
                        changed = True
                        if remaining:
                            context['provided_evidence'] = remaining
                        else:
                            del context['provided_evidence']
        if changed:
            model_input[check_index]['content'] = dumps({'observation': observation})
    return model_input, removed


deduplicated_repair_input.version = VERSION
