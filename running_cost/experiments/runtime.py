"""A measured time budget for all fits, evaluation, and plotting in one dimension."""
import json
import signal
import time

import numpy as np

from running_cost.experiments.data import write_json
from running_cost.utils.data import artifact_path


class RuntimeLimitExceeded(RuntimeError):
    pass


class RunBudget:
    def __init__(self, name, minutes=60., reserve_minutes=10.):
        self.path = f'results/{name}/runtime.json'
        self.limit = 60 * minutes
        self.reserve = 60 * reserve_minutes
        path = artifact_path(self.path)
        self.record = json.loads(path.read_text()) if path.exists() else {}
        self.previous = self.record.get('elapsed_seconds', 0.)
        self.started = time.perf_counter()

    @property
    def elapsed(self):
        return self.previous + time.perf_counter() - self.started

    def save(self, status='running', **details):
        self.record.update(details, status=status, elapsed_seconds=self.elapsed,
                           limit_seconds=self.limit, evaluation_reserve_seconds=self.reserve,
                           scope='All fits, data preparation, evaluation and plotting; generation excluded')
        write_json(self.path, self.record)

    def check(self, stage):
        if self.elapsed >= self.limit:
            raise RuntimeLimitExceeded(f'Runtime limit reached during {stage}; run is incomplete. '
                                       'Completed checkpoints are retained. Use a faster configuration with a new --name.')

    def forecast(self, epoch_times, remaining_epochs, future_seed_warmups=0.):
        """Exclude the first epoch's compilation; require five steady epochs."""
        self.check('training')
        if len(epoch_times) < 6:
            self.save()
            return None
        steady = float(np.median(epoch_times[-5:]))
        predicted = self.elapsed + 1.15 * (steady * remaining_epochs + future_seed_warmups) + self.reserve
        self.save(projected_total_seconds=predicted, steady_epoch_seconds=steady,
                  remaining_epochs=remaining_epochs, forecast_margin=1.15)
        if predicted > self.limit:
            raise RuntimeLimitExceeded(
                f'Measured {steady:.3f}s/epoch projects {predicted/60:.1f} minutes for this run, '
                f'including the evaluation reserve; limit is {self.limit/60:g} minutes. '
                'Stopping early, with a completed-epoch checkpoint. Try a larger --batch-size '
                'or a smaller --width with a new --name and the same --data-name. '
                'Epochs, samples and seeds have not been silently reduced.')
        return predicted

    def __enter__(self):
        self.started = time.perf_counter()
        self.check('startup')
        self.old_handler = signal.getsignal(signal.SIGALRM)

        def expire(signum, frame):
            raise RuntimeLimitExceeded('Runtime limit reached; run is incomplete. '
                                       'The latest completed checkpoints are retained.')

        signal.signal(signal.SIGALRM, expire)
        self.old_timer = signal.setitimer(signal.ITIMER_REAL, self.limit - self.elapsed)
        self.save()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        signal.setitimer(signal.ITIMER_REAL, 0.)
        signal.signal(signal.SIGALRM, self.old_handler)
        if self.old_timer[0]:
            signal.setitimer(signal.ITIMER_REAL, *self.old_timer)
        status = 'stage_complete' if exc_type is None else (
            'budget_exceeded' if isinstance(exc_value, RuntimeLimitExceeded) else 'interrupted')
        self.save(status=status, message=str(exc_value) if exc_value else None)
