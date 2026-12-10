# MAGIC Gamma Telescope

R. Bock's MAGIC Gamma Telescope dataset contains 19,020 simulated atmospheric Cherenkov telescope events. The ten continuous features describe the image recorded for each event. The final field labels gamma signal (`g`, 12,332 rows) or hadronic background (`h`, 6,688 rows). The classifiers encode `g` as 1 and `h` as 0. [UCI dataset and citation](https://doi.org/10.24432/C52C8B)

The unmodified dataset is distributed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The project's software license applies to its code. The byte digest, feature names, source URL and integrity audit are in [magic_integrity.json](raw/magic_integrity.json).

## Frozen partitions

The primary protocol assigns each of the 18,905 distinct feature vectors to one group. All observations in a group stay together. The 115 duplicated vectors have consistent labels. Stratified sampling assigns groups to training, validation and test partitions in a 60/20/20 ratio. Three disjoint subsets of validation supply pilot anchors, rule selection and rule evaluation. The zero-based row indices refer to the unmodified source file. The primary protocol fits its scaler on training rows.

The [split manifest](processed/splits_v1.json) fixes the assignments used for reproduction. Reordering rows changes their meaning. From the repository root, verify both inputs with:

```sh
sha256sum -c data/SHA256SUMS
```
