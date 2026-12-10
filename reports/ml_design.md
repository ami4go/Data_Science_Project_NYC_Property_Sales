# End-term design matrix

* Rows: 531,912 market deals (multi-lot deals excluded); response = log(sale price).
* Split (time-ordered, fixed): train = sales 2016-2023: 437,137 rows; test = 2024-2025: 94,775 rows (17.8%).
* Columns after encoding: 525 = 1 intercept + 9 numeric + 5 missing flags + 260 neighborhood + 47 building_category + 187 building_class_at_sale + 4 tax_class_at_sale + 12 sale_month one-hot.
* Size after encoding: 531,912 x 525 = 279,253,800 cells (train 437,137 x 525 = 229,496,925).
* Non-zeros in the training matrix: 7,096,420 (3.1% dense).
* Medians, means, SDs and category levels are learned on the training rows only.
