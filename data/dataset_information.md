# Dataset Information

- **Name:** Customer Support NLP Classification Dataset
- **Source:** Local file `nlp_customer_support_classification (1).csv`
- **Format:** CSV
- **Message records:** 800
- **Sentence count after segmentation:** 980
- **Corpus field:** `text`
- **Other fields:** message ID, intent label, sentiment, urgency, confidence, channel, language, word count, response time, resolution, and CSAT
- **Language labels:** English, German, French, Spanish, Arabic, and Portuguese
- **Train/validation/test split:** 640 / 80 / 80 message records (80% / 10% / 10%); split before sentence segmentation to prevent document leakage
- **Sentence lines:** 782 training / 99 validation / 99 test
- **Split seed:** 42
- **Minimum training-word frequency:** 2
- **Preprocessing:** segment messages at sentence-ending punctuation, lowercase, remove HTML and URLs, normalize whitespace, retain alphanumerics plus dollar/percent/hyphen, add explicit `<s>` and `</s>` to each sentence
- **Unknown-word policy:** validation/test words absent from training vocabulary are replaced with `<UNK>`
