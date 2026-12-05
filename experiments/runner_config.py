"""Explicit experiment choices; no dataset labels or scoring configuration."""

from typing import Literal
from pydantic import Field, model_validator
from agents.schemas import SchemaModel

Condition = Literal['P0', 'P1', 'P1+A', 'P1+B', 'M']
CONDITIONS = ['P0', 'P1', 'P1+A', 'P1+B', 'M']


class Pair(SchemaModel):
    qid: str
    condition: Condition


class RunnerConfig(SchemaModel):
    questions: str
    output: str
    dataset_manifest: str | None = None
    revision: str = Field(min_length=1)
    # Explicit choices, not recommendations for the final study.
    order: Literal['sequential', 'random']
    seed: int
    warmup_calls: int = Field(ge=0)
    warmup_prompt: str = 'Reply with the number 1.'
    cache_policy: Literal['none', 'gc', 'gc_cuda']
    synchronize: bool
    repetitions: list[int] = Field(default_factory=lambda: [1, 2, 3])
    conditions: list[Condition] = Field(default_factory=lambda: list(CONDITIONS))
    question_ids: list[str] | None = None
    selected_conditions: list[Condition] | None = None
    selected_repetitions: list[int] | None = None
    pairs: list[Pair] | None = None
    resume: bool = False
    local_files_only: bool = True
    main_experiment: bool = False
    policies_confirmed: bool = False
    gpu_device: int = Field(default=0, ge=0)
    nvidia_device: str = '0'
    memory_interval_seconds: float = Field(default=0.1, gt=0, allow_inf_nan=False)

    @model_validator(mode='after')
    def valid_selection(self):
        for name in ('repetitions', 'conditions', 'question_ids', 'selected_conditions', 'selected_repetitions'):
            values = getattr(self, name)
            if values is not None and (not values or len(values) != len(set(values))):
                raise ValueError(f'{name} must be nonempty and unique')
        if any(n < 1 for n in self.repetitions):
            raise ValueError('repetition IDs start at 1')
        if self.selected_conditions is not None and not set(self.selected_conditions) <= set(self.conditions):
            raise ValueError('selected conditions outside experiment universe')
        if self.selected_repetitions is not None and not set(self.selected_repetitions) <= set(self.repetitions):
            raise ValueError('selected repetitions outside experiment universe')
        if self.pairs is not None:
            keys = [(p.qid, p.condition) for p in self.pairs]
            if not keys or len(keys) != len(set(keys)):
                raise ValueError('pairs must be nonempty and unique')
        if self.main_experiment and (not self.policies_confirmed or set(self.conditions) != set(CONDITIONS)
                                     or self.repetitions != [1, 2, 3]):
            raise ValueError('main study requires confirmed policies, five conditions and repetitions 1,2,3')
        return self

    def common(self):
        return self.model_dump(exclude={'questions', 'output', 'dataset_manifest', 'resume', 'question_ids',
            'selected_conditions', 'selected_repetitions', 'pairs', 'local_files_only'})


def targets(config, qids):
    import random
    chosen = config.question_ids if config.question_ids is not None else qids
    if not set(chosen) <= set(qids):
        raise ValueError('unknown selected qid')
    conditions = config.selected_conditions or config.conditions
    repetitions = config.selected_repetitions or config.repetitions
    pairs = {(p.qid, p.condition) for p in config.pairs} if config.pairs is not None else None
    if pairs is not None and not pairs <= {(q, c) for q in chosen for c in conditions}:
        raise ValueError('pairs outside selected questions/conditions')
    result = [dict(qid=q, condition=c, repetition=r) for r in repetitions for q in chosen for c in conditions
              if pairs is None or (q, c) in pairs]
    if config.order == 'random':
        random.Random(config.seed).shuffle(result)
    return result
