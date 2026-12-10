# Reproduction results

The five-anchor MAGIC run produced 45 construction banks and 270 rule requests. The following table averages the per-request observed evaluation scores of the selected weak interval and CART rules. Each cell represents 15 runs on five anchors and three seeds. All 15 selected a rule in each row and weighting condition shown. The arrows show the effect of turning proximity weighting on. The 22 abstentions in the full experiment occurred in the separate pure-rule arm.

| Construction | Rule | Coverage, off → on | Agreement, off → on | Mean bounds, off → on |
|---|---|---:|---:|---:|
| Actual neighbors | Weak interval | .833 → .833 | .938 → .938 | 20 → 20 |
| Actual neighbors | CART | .849 → .855 | .986 → .981 | 1.0 → 1.0 |
| Interpolation | Weak interval | .593 → .593 | .947 → .947 | 20 → 20 |
| Interpolation | CART | .864 → .831 | .981 → .994 | 1.0 → 1.3 |
| Independent marginals | Weak interval | .783 → .783 | .955 → .955 | 20 → 20 |
| Independent marginals | CART | .866 → .866 | .977 → .977 | 1.1 → 1.1 |

Changing the construction changed which nearby events the interval rules covered. Weighting selected identical weak boxes in every paired bank. On interpolated construction points, weighting the tree reduced coverage by 3.3 percentage points and increased agreement by 1.3 points. The tree and interval rules attained different lengths. These figures describe a particular fitted forest and five previously inspected anchors.

To reconstruct the table, run `make example` and open `coursework_v2/requests.json`. Group by `regime`, `method` and `weighting`, retain `status == "selected"`, and average `evaluation.coverage`, the defined `evaluation.agreement` values and `box.atomic_bounds` within each group. The raw counts support alternative summaries. The reproduced requests, stability records and weighting comparisons matched the archived results after excluding timings.
