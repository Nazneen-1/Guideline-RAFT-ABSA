# Restaurant data

From the project root, run the following after checking the dataset terms.

```sh
python scripts/prepare_data.py --download
```

This uses only Python's standard library. It retrieves the [processed splits from Fehle et al.](https://github.com/JakobFehle/Fine-Tuning-LLMs-for-ABSA/tree/ccb7736e971c5999a09489de79cdbe1d1b265068/data) and verifies each file against the [manifest](../data_manifest.json). Rerun to resume. Existing files are checked and never overwritten. For an offline copy, use `python scripts/prepare_data.py "/path/to/data"` instead.

- [SemEval 2016 Task 5](https://alt.qcri.org/semeval2016/task5/index.php?id=data-and-tools) supplies the English restaurant data in `rest-16/`.
- [GERestaurant](https://github.com/NilsHellwig/GERestaurant) supplies the German restaurant data in `GERestaurant/`.

Each directory contains official train/test files, validation files and five numbered split directories. The nominal 50 condition samples 40 rows from each fold's training pool. Run `python scripts/check_splits.py` after installing dependencies to check the splits and seed-specific samples.

The GPL covers project code. Review text and annotations remain subject to their respective terms. The downloaded TSV files stay local.
