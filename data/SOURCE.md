# Data provenance

Nash, W., Sellers, T., Talbot, S., Cawthorn, A. and Ford, W. (1994) *Abalone*. [dataset] UCI Machine Learning Repository. [DOI](https://doi.org/10.24432/C55C7W) [Accessed 8 December 2026].

- [Repository record and licence](https://archive.ics.uci.edu/dataset/1/abalone)
- [ZIP archive](https://archive.ics.uci.edu/static/public/1/abalone.zip)
- [Direct raw file](https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.data)
- [Original metadata](https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.names)
- [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)

The original measurements came from Tasmanian fisheries research. The archive's `abalone.data` and `abalone.names` are included unchanged. The raw file matched the separate UCI data download byte for byte. The SHA-256 digest is `de37cdcdcaaa50c309d514f248f7c2302a5f1f88c168905eba23fe2fbc78449f`. The Git settings preserve line endings for the source files.

The file has 4,177 comma-separated rows and no header. `analysis.py` assigns the names in the order given by UCI. Continuous values use UCI's published scale. Rings are unscaled integer counts. The results and figures are derived from this source. They add line numbers, groups, validation assignments, masked predictor cells, predictions and statistical summaries. No source row was removed. No age derived from the target is supplied to the models.
