# Data

`SMSSpamCollection` is the **UCI SMS Spam Collection** (5,574 real English SMS
labelled ham/spam), downloaded from
https://archive.ics.uci.edu/dataset/228/sms+spam+collection
(Tiago A. Almeida and José María Gómez Hidalgo). It is included here for
reproducibility; credit to the original authors and the UCI Machine Learning
Repository.

The India-specific examples are synthetic, generated in code by
`src/scam_detector/data.py` (`generate_synthetic_india`, seeded) — they are
not collected real messages. See the main README for the honest caveats.
