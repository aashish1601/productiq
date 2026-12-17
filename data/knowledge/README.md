# Dataset provenance and usage

ProductIQ uses these local, normalized factual specifications as retrieval evidence, not as training data. They are third-party snapshots, not independently verified current manufacturer specifications or Indian retailer listings. There are no imported prices, star ratings, images, invented measurements, or unsupported benchmark scores.

## Smartphones

- Dataset: **Global Mobile Phone Specifications & Prices**
- Publisher: Utsho Dey (Kaggle), dataset card lists MIT license.
- Dataset page: https://www.kaggle.com/datasets/utsh0dey/global-mobile-phone-specifications-and-prices
- Original source indicated in CSV URL column: MobileDokan product pages.
- Downloaded archive: `Global_Mobile_Phone_Specifications_and_Prices_2026.csv` (archive timestamp 2026-08-23).
- Source input: 6,620 device rows. Filtered: 5,304 smartphone records representing 5,301 distinct name strings. Tablets, watches, feature phones, cancelled/rumored models, and empty records were excluded.
- Normalized file: `phones.json`. Each claim stores its original CSV column and value, dataset snapshot, and original referenced page. Only explicit numeric values, explicit memory pairs, and conservative categorical mappings are used; unknown statements are not imputed.
- Note: the source covers international/regional variants and may report Bangladeshi prices. No historical or foreign-market price is imported. Multiple memory configurations are selected deterministically from explicitly documented pairs; the chosen configuration is shown. A source snapshot may contain inaccurate or outdated data; local facts are labelled "dataset," not "source verified."

## Laptops

- Dataset: **Laptops Cleaned Dataset**, GitHub author abhinavflac / Kaggle publisher githubmasterin.
- Dataset page: https://www.kaggle.com/datasets/githubmasterin/laptops-cleaned-dataset
- Repository: https://github.com/abhinavflac/laptops-specs-dataset
- Licensing: repository lists MIT; project README explicitly identifies CC0 for data/code. Attribution preserved here; original data publisher's terms apply.
- Downloaded archive: `laptops.csv` (archive timestamp 2025-12-05).
- Source input and normalized result: 992 listings. Only configuration facts are retained; no price, rating or unsubstantiated benchmarks are imported. The source describes total storage, so the app labels it as internal storage and does not infer SSD type.
- Normalized file: `laptops.json`.

## Adding a category dataset

A new local knowledge file can use the same JSON format as `phones.json` and `laptops.json`:
- `title`, `source`, `license`, `snapshot`, `records`
- each record: `name`, `brand`, `model`, `url`, `fields` (key to value/evidence), optional `variants` (explicit RAM/storage pairs) and `variant_evidence`
- field keys must match the category YAML specifications, all claims need attribution, and no historical prices should masquerade as recent verified quotes.

The optional phone_manufacturer_facts.json file is a separately attributed offline manufacturer snapshot for a few frequently used models. It corrects specific published hardware fields, not live prices, at exact-model lookup time. General retrieval still works for the full dataset without this optional file.

## December 2026 model lookup refresh
The optional phones_extra.json adds six manufacturer-sourced model records
to the original snapshot. Each record includes its own URL, snapshot date,
listed variants and factual fields, not current INR prices. The retriever
merges by exact canonical model identity, keeping the original catalog intact.
OnePlus 15 and 15R manufacturer specifications supplement existing records.
The UI offers explicit (not automatically substituted) model suggestions.

## Camera and capacity corrections
Manufacturer facts include the iPhone 17, 17 Pro and 17 Pro Max camera features
and official storage capacities. RAM remains a dataset fact, not an Apple
manufacturer assertion. Where an online listing records an impossible storage
capacity, ProductIQ retains the published local model and rejects that listing.
