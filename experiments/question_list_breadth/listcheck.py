"""listcheck: does a temporal-knowledge-graph forecaster read the other questions of the forecast day, and does the data reward it?
Needs numpy only.

data_report(train, test, n_relations)
    train, test: integer arrays with columns subject, relation, object, day. Relations that store one event as two rows are found from the
    training rows alone (at least 20 facts, at least 90% of them with a swapped row on the same day).

model_report(score, days, truth, n_entities)
    score(questions, day) -> array (len(questions), n_entities), higher is better. `questions` holds subject, relation, day; no answers.
    It must run your model exactly as at test time, building every input from the questions it is given.
    days: list of question arrays, one per test day and direction. truth[(subject, relation, day)] -> list of true objects.
    Each sampled question is scored three times: with the day's other questions, alone, and with the names in the other questions replaced.
    "Alone" sends the same question twice: some released code changes its output at batch size one for reasons unrelated to the list (Re-Temp's
    decoder does), and a repeated question adds nothing to the list. A history-only model gives the same scores three times. No retraining, so the MRR drop is only a hint; retrain to measure the loss."""
import numpy as np
from collections import defaultdict


def mirrored_relations(train, rate=0.90, support=20):
    pairs, count, hit = defaultdict(set), defaultdict(int), defaultdict(int)
    rows = np.unique(np.asarray(train)[:, :4], axis=0).tolist()
    for s, r, o, t in rows:
        pairs[s, o, t].add(r)
    for s, r, o, t in rows:
        count[r] += 1
        for x in pairs.get((o, s, t), ()):
            hit[r, x] += 1
    out = {}
    for (r, x), h in hit.items():
        if count[r] >= support and h / count[r] >= rate and h / count[r] > out.get(r, (0, 0))[1]:
            out[r] = (x, h / count[r])
    return out


def data_report(train, test):
    mirror, day = mirrored_relations(train), defaultdict(set)
    test = np.unique(np.asarray(test)[:, :4], axis=0).tolist()
    for s, r, o, t in test:
        day[r, t].add(s)
    m = [(s, r, o, t) for s, r, o, t in test if r in mirror]
    named = np.mean([o in day[mirror[r][0], t] for s, r, o, t in m]) if m else 0.0
    return dict(mirrored_relations={r: (x, round(v, 3)) for r, (x, v) in mirror.items()}, share_of_test_questions=len(m) / len(test), answer_named_by_another_question=float(named))


def _rr(y, o, others):
    return 1 / (1 + (y > y[o]).sum() - (y[others] > y[o]).sum() + ((y == y[o]).sum() - 1 - (y[others] == y[o]).sum()) / 2)


def model_report(score, days, truth, n_entities, per_day=20, n_days=6, tol=1e-3, seed=0):
    rng, rows = np.random.default_rng(seed), []
    for d in rng.choice(len(days), min(n_days, len(days)), replace=False):
        Q = np.unique(np.asarray(days[d])[:, :3], axis=0); t = int(Q[0, 2]); full = np.asarray(score(Q, t))
        for j in rng.choice(len(Q), min(per_day, len(Q)), replace=False):
            other = Q.copy(); k = np.arange(len(Q)) != j; other[k, 0] = rng.permutation(n_entities)[other[k, 0]]
            y = [full[j], np.asarray(score(Q[[j, j]], t))[0], np.asarray(score(other, t))[j]]
            y = [(v - v.mean()) / (v.std() + 1e-12) for v in y]; ans = truth[tuple(Q[j].tolist())]
            rr = [np.mean([_rr(v, o, [x for x in ans if x != o]) for o in ans]) for v in y]
            rows.append([np.abs(y[1] - y[0]).max(), np.abs(y[2] - y[0]).max(), *rr])
    R = np.array(rows); hit = (R[:, :2] > tol).any(1)
    return dict(questions=len(R), scores_that_change=float(hit.mean()), largest_change_in_sd=float(R[:, :2].max()), mrr_with_list=100 * R[:, 2].mean(), mrr_alone=100 * R[:, 3].mean(),
                mrr_others_renamed=100 * R[:, 4].mean(), verdict="reads the day's other questions" if hit.any() else "no dependence found: scores do not change")
