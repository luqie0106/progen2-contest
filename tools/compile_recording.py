"""Attribute compile events to calls without sampling inside benchmark timers."""
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class _Ticket:
    recorder_id: int
    sequence: int
    load_id: str
    phase: str
    iteration: int
    event_start: int | None
    graph_breaks_start: int | None
    available: bool


class CompileRecorder:
    """Record compile deltas around a generate call.

    The caller invokes ``begin`` before starting its existing timer and
    ``finish`` after stopping that timer. This class never starts a timer,
    synchronizes a device, changes model behavior, or suppresses errors.
    """

    def __init__(self, solution: Any):
        self.session = getattr(solution, 'compile_session', None)
        self.available = (
            self.session is not None
            and callable(getattr(self.session, 'observation', None))
            and isinstance(getattr(self.session, 'events', None), list)
        )
        self.calls: list[dict] = []
        self.pending: _Ticket | None = None
        self._sequence = 0

    def _observation(self):
        observation = self.session.observation()
        if not isinstance(observation, dict):
            raise TypeError('compile_session.observation() must return a dict')
        for key in ('backend_invocations', 'graph_breaks', 'compiler_entrypoints'):
            value = observation.get(key)
            if value is not None and (not isinstance(value, int) or value < 0):
                raise TypeError(f'observation[{key!r}] must be a nonnegative int or None')
        return observation

    def begin(self, load_id: str, phase: str, iteration: int) -> _Ticket:
        if self.pending is not None:
            raise RuntimeError('Cannot begin a compile record while another call is pending')
        if not isinstance(iteration, int) or iteration < 0:
            raise ValueError('iteration must be a nonnegative integer')

        available = self.available
        observation = self._observation() if available else {}
        context = dict(load_id=str(load_id), phase=str(phase), iteration=iteration)
        ticket = _Ticket(
            recorder_id=id(self),
            sequence=self._sequence,
            load_id=str(load_id),
            phase=str(phase),
            iteration=iteration,
            event_start=len(self.session.events) if available else None,
            graph_breaks_start=observation.get('graph_breaks') if available else None,
            available=available,
        )
        if available:
            self.session.call_context = context
        self.pending = ticket
        self._sequence += 1
        return ticket

    def finish(self, ticket: _Ticket, *, elapsed_s: float | None = None,
               error: BaseException | str | None = None) -> dict:
        if not isinstance(ticket, _Ticket) or ticket.recorder_id != id(self):
            raise RuntimeError('Compile record ticket belongs to a different recorder')
        if self.pending is not ticket:
            raise RuntimeError('Compile record ticket is not the active call')
        if elapsed_s is not None and elapsed_s < 0:
            raise ValueError('elapsed_s must be nonnegative or None')

        start = ticket.event_start
        end = len(self.session.events) if ticket.available else None
        events = self.session.events[start:end] if ticket.available else []
        observation = self._observation() if ticket.available else {}
        recompiles = [event.get('is_recompile') for event in events]
        durations = [event.get('duration_s') for event in events]
        graph_start = ticket.graph_breaks_start
        graph_end = observation.get('graph_breaks') if ticket.available else None

        row = {
            'load_id': ticket.load_id,
            'phase': ticket.phase,
            'iteration': ticket.iteration,
            'elapsed_s': elapsed_s,
            'available': ticket.available,
            'compiler_entrypoints': observation.get('compiler_entrypoints') if ticket.available else None,
            'backend_event_range': [start, end] if ticket.available else None,
            'new_backend_invocations': len(events) if ticket.available else None,
            'new_recompilation_events': (
                sum(recompiles) if recompiles and all(value is not None for value in recompiles)
                else 0 if ticket.available and not events else None
            ),
            'new_graph_breaks': (
                graph_end - graph_start
                if graph_start is not None and graph_end is not None else None
            ),
            'backend_compile_s': (
                sum(durations)
                if ticket.available and all(value is not None for value in durations) else None
            ),
            'no_new_backend_invocations': len(events) == 0 if ticket.available else None,
            'error': (f'{type(error).__name__}: {error}' if isinstance(error, BaseException)
                      else str(error) if error is not None else None),
        }

        # Close the active record before persistence. If save fails, propagate
        # that error while leaving the in-memory row available for diagnosis.
        self.calls.append(row)
        self.pending = None
        if ticket.available:
            self.session.call_context = None
            save = getattr(self.session, 'save', None)
            if callable(save):
                save()
        return row

    def finish_pending(self, error: BaseException | str | None = None):
        if self.pending is None:
            return None
        return self.finish(self.pending, error=error)

    def summary(self) -> dict:
        return {
            'available': self.available,
            'calls': list(self.calls),
            'semantics': (
                'Recorded outside the existing measured interval. Backend invocations '
                'are compiler callbacks, not device kernels. No new callback does not '
                'prove hardware stability or absence of other overhead.'
            ),
        }
