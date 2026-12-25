# ICEWS14, ICEWS18 and ICEWS05-15 with each event stored once

ICEWS codes some events as two rows with the actors swapped. If a model sees the questions asked about a day, the second row gives away the answer to the first. These files keep one row per event.

**What was changed**
- *Consult, Engage in negotiation, Sign formal agreement, Discuss by telephone, Meet at a 'third' location:* one of the two directions is kept, chosen at random with a fixed seed.
- *Host a visit* becomes *Make a visit*, and *Receive deployment of peacekeepers* becomes *Provide military protection or peacekeeping*, with the actors swapped.
- Everything else is unchanged: entity ids, relation ids, days and splits.

| Set | Train | Valid | Test | Rows removed |
|---|---|---|---|---|
| ICEWS14 | 65,221 | 7,323 | 6,462 | 12 to 14% |
| ICEWS18 | 328,618 | 40,390 | 43,453 | about 12% |
| ICEWS05-15 | 318,251 | 40,269 | 39,799 | 13 to 14% |

**Filtering:** when ranking, filter with `valid_filter.txt` and `test_filter.txt`, not with the question files. They hold every true fact of the day, including the dropped copies. Otherwise a true answer can count as a wrong one.

**Columns:** subject, relation, object, time (tab separated).
