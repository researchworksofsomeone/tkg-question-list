# Stand-in for the fitlog experiment-tracking package, which FreqDiff imports only to record hyperparameters and
# metrics in its own dashboard. The run's metrics are printed by FreqDiff and dumped by our runner instead.
def _noop(*a, **k):
    return None


set_log_dir = add_hyper = add_hyper_in_file = add_metric = add_best_metric = add_loss = add_other = _noop
finish = commit = set_rng_seed = _noop
