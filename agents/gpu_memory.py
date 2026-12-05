"""Independent per-question GPU sampling; decimal MB (bytes / 1e6).

nvidia-smi memory.used is MiB and includes resident model/other GPU processes.
This is a sampled peak, not a guarantee of observing every transient allocation.
"""

from dataclasses import dataclass, field
import math
import subprocess
import threading


@dataclass(frozen=True)
class MemoryResult:
    peak_vram: float | None = None
    torch_allocated_mb: float | None = None
    torch_reserved_mb: float | None = None
    sample_count: int = 0
    interval_seconds: float = 0.1
    unit: str = 'MB (10^6 bytes)'
    errors: list[str] = field(default_factory=list)


class GpuMemoryMonitor:
    def __init__(self, *, cuda=None, sampler=None, device=0, nvidia_device='0', interval_seconds=0.1):
        if not math.isfinite(interval_seconds) or interval_seconds <= 0:
            raise ValueError('sampling interval must be finite and positive')
        self.cuda, self.device, self.nvidia_device = cuda, device, nvidia_device
        self.sampler = sampler if sampler is not None else self._nvidia_sample
        self.interval = interval_seconds
        self._thread = None
        self._event = threading.Event()
        self._active = False
        self._result = None

    def _nvidia_sample(self):
        completed = subprocess.run(['nvidia-smi', f'--id={self.nvidia_device}',
            '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, check=True, timeout=2)
        return float(completed.stdout.strip())  # MiB, one explicitly selected GPU.

    def _sample(self):
        try:
            value = float(self.sampler())
            if not math.isfinite(value) or value < 0:
                raise ValueError('invalid GPU memory sample')
            self._samples.append(value * 1024**2 / 1_000_000)
        except Exception as exc:
            self._sampling_failed = True
            self._errors.append(f'nvidia-smi: {type(exc).__name__}: {exc}')

    def _loop(self):
        while not self._event.wait(self.interval):
            self._sample()

    def start(self):
        if self._active:
            raise RuntimeError('memory measurement already active')
        self._active, self._result = True, None
        self._event.clear()
        self._samples, self._errors = [], []
        self._sampling_failed, self._torch_ready = False, False
        self._available = False
        try:
            if self.cuda is None:
                import torch
                self.cuda = torch.cuda
            self._available = bool(self.cuda.is_available())
        except Exception as exc:
            self._errors.append(f'CUDA unavailable: {exc}')
        if not self._available:
            self._errors.append('GPU unavailable; no memory measurements taken')
            return self
        try:
            self.cuda.synchronize(self.device)
            self.cuda.reset_peak_memory_stats(self.device)
            self._torch_ready = True
        except Exception as exc:
            self._errors.append(f'PyTorch peak initialization: {exc}')
        self._sample()  # Includes memory already occupied by the loaded model.
        self._thread = threading.Thread(target=self._loop, name='finqa-gpu-sampler', daemon=True)
        self._thread.start()
        return self

    def stop(self) -> MemoryResult:
        if not self._active:
            if self._result is not None:
                return self._result
            raise RuntimeError('memory measurement not started')
        self._event.set()
        if self._thread is not None:
            self._thread.join()  # Default sampler has a bounded subprocess timeout.
            self._thread = None
        allocated = reserved = None
        if self._available:
            try:
                self.cuda.synchronize(self.device)
            except Exception as exc:
                self._torch_ready = False
                self._errors.append(f'PyTorch synchronization: {exc}')
            self._sample()
            if self._torch_ready:
                for attr in ('max_memory_allocated', 'max_memory_reserved'):
                    try:
                        value = float(getattr(self.cuda, attr)(self.device)) / 1_000_000
                        if not math.isfinite(value) or value < 0: raise ValueError('invalid memory value')
                        if attr == 'max_memory_allocated': allocated = value
                        else: reserved = value
                    except Exception as exc:
                        self._errors.append(f'{attr}: {exc}')
        self._result = MemoryResult(
            max(self._samples) if self._samples and not self._sampling_failed else None,
            allocated, reserved, len(self._samples), self.interval, errors=list(self._errors))
        self._active = False
        return self._result

    def __enter__(self): return self.start()

    def __exit__(self, *args): self.stop()
