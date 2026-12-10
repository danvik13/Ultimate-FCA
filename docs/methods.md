# From a telescope event to a rule

Each MAGIC event has ten numeric measurements and a simulated particle label. The coursework study fits a 50-tree random forest of maximum depth eight. On the frozen validation partition it attains 0.914 ROC AUC and 0.817 balanced accuracy. These scores compare model predictions with class labels. Rule fidelity compares a rule with the forest's prediction at an anchor, including when that prediction is wrong.

## Build the local context

1. Fit the scaler on training rows. Select the 256 nearest training donors from distinct feature groups and fix the radius at the distance of the last donor.
2. Keep the donors, interpolate pairs, or draw each coordinate from the empirical marginal of the donor set. Add the anchor and ask the same forest for each point's class.
3. For a subset of points take the coordinatewise minima and maxima. This enclosing box is its *intent*. The *extent* contains every construction point inside the box. Taking the hull of that extent closes the interval pattern. Containment orders the resulting concepts. The main study samples at most 55 candidates per bank.
4. Select on nearby observed validation groups. A pure candidate agrees with the anchor target throughout its construction extent. A weak candidate needs at least 85% agreement there. Unweighted selection requires at least ten covered selection rows and 90% agreement, then maximizes coverage. Weighted selection also requires covered effective sample size of ten and uses weighted agreement and coverage. Fit the local CART comparator on the same construction labels.
5. Score on disjoint nearby evaluation groups using the frozen radius. Record an abstention when selection fails. Keep generated diagnostic neighborhoods separate from observed evaluation rows.

## Read the denominators

For a fixed reference set of size $N$, let $C$ count covered rows and $A$ count covered rows whose forest prediction equals the anchor target. Coverage is $C/N$. Agreement is $A/C$, undefined at zero coverage. The per-request JSON records all three counts. For proximity weights, the covered effective sample size is the squared sum of covered weights divided by the sum of their squares.

In the five-anchor study 56 of 248 selected rules cover fewer than 20 evaluation rows. One rule can attain perfect agreement on a handful of events. Read its coverage, raw count, number of bounds and abstention status together. Results from seeds on one anchor share evidence.

## When a full concept order is feasible

For row 26 the prefix experiment holds all 35 observed evaluation events fixed. Starting from the anchor, it adds the nearest training events in distance order and measures coverage by their enclosing hull. The first nonempty coverage occurs at 17 neighbors. At this prefix the 18 construction points already have 126,500 distinct extents, including the empty extent. The sweep records the covered row IDs at every prefix. Open `coursework_v2/row_26_prefix_coverage.json` in a completed run.
