# Dataset Information

- **Name:** Customer Support NLP Classification Dataset
- **Source:** Bundled project file `data/nlp_customer_support_classification.csv`
- **Format:** CSV
- **Source CSV records:** 800
- **English records used:** 391 (`language` value `en`)
- **Corpus field:** `text`
- **Other fields:** message ID, intent label, sentiment, urgency, confidence, channel, language, word count, response time, resolution, and CSAT
- **Language labels in source CSV:** English, German, French, Spanish, Arabic, and Portuguese; only English records are used
- **Train/validation/test split:** 312 / 39 / 40 English message records (80% / 10% / 10%); split before sentence segmentation to prevent document leakage
- **English sentence lines after segmentation:** 388 training / 48 validation / 53 test (489 total)
- **Split seed:** 42
- **Minimum training-word frequency:** 2
- **Preprocessing:** segment messages at sentence-ending punctuation, lowercase, remove HTML and URLs, normalize whitespace, retain alphanumerics plus dollar/percent/hyphen, add explicit `<s>` and `</s>` to each sentence
- **Unknown-word policy:** validation/test words absent from training vocabulary are replaced with `<UNK>`
