# Stayless: shorter shelter stays, paid for by pet lovers

**Live demo:** https://saggambharath.github.io/stayless/ · **Demo video:** https://youtu.be/d8bAHur81WQ · **Code:** https://github.com/saggambharath/stayless (MIT licence) · **Notebooks:** CPU pipeline and GPU photo model, under Project Files

## The problem

A generic "Donate" button rarely moves anyone, yet a rescuer's needs are specific: a RM45 vaccine, a RM120 sterilisation, a month of food. The pets that cost most are the ones nobody adopts quickly, and rescuers cannot pay for AI APIs.

Stayless (as in: shelter pets should stay less) is a free, browser-only toolkit with three ways to raise money, each powered by a model trained in the attached notebook:

1. **Photo coach (free) and Glow-Up Pack (pay what you want, from RM5).** A rescuer drops in a pet photo and gets the specific problems to fix and a rough appeal guide ("looks blurry", "text over the photo", "pet looks far away"). The paid pack adds a ready-to-post adoption story and a 1080 px sponsor card.
2. **Listing check and sponsor board.** A model predicts how likely a new listing is to wait 100+ days. High-risk pets go to the top of a sponsor board, each with one costed need that pet lovers can fund directly.
3. **Verified cheers.** Visitors cheer pets for free. Brand sponsors pay per *verified* cheer, and a bot filter makes sure they pay only for people.

All models run in the visitor's browser: one 580 KB file plus a 33 MB photo model fetched once. There is no server-side inference, no API key and no GPU server.

## Who pays, and how money reaches shelters

| Payer | Pays for | Where the money goes |
|---|---|---|
| Rescuers and pet owners | Glow-Up Pack, pay what you want from RM5 | The shelter fund the payer picks |
| Pet lovers | One costed need on a specific pet | That pet's shelter or rescuer |
| Brand sponsors (pet food, litter, clinics) | A fixed rate per verified cheer on pets they sponsor | That pet's shelter or rescuer |

Stayless keeps nothing; shelters receive the money less payment fees. **Simulated in the demo:** all checkouts (sandbox; nothing is charged), brand sponsor contracts, and shelter payout accounts. **Production path:** FPX/DuitNow through a Malaysian gateway, settled to each shelter's own account. toyyibPay's non-profit plan charges RM0 per consumer FPX payment, and its standard plan RM1.

## Data and models (all validated out-of-fold in the notebook)

Data: the two PetFinder.my starter datasets (14,993 adoption profiles; 9,912 Pawpularity photos) plus simulated visits for the bot filter. Nothing is scraped from PetFinder.my; the demo pets are invented.

**1. Long-wait risk (adoption dataset).** Target: not adopted within 100 days (AdoptionSpeed = 4, 28% of pets). It uses only 20 fields a rescuer types into a listing form, so it works on brand-new pets. Validation is 5-fold **GroupKFold by RescuerID**, so no rescuer's pets appear in both train and validation.

| Model | ROC AUC | Log loss | Brier |
|---|---|---|---|
| Base rate | 0.47* | 0.593 | 0.202 |
| Logistic regression | 0.654 | 0.565 | 0.190 |
| **LightGBM (15 leaves)** | **0.753** | **0.510** | **0.169** |

*A constant per-fold prior has no ranking power; it is listed for log loss and Brier.

The model is well calibrated: in every risk decile, predicted and observed long-wait rates differ by 3 points or less. Among the 10% of pets it ranks riskiest, 63% really waited 100+ days, against 28% overall. AUC is weakest for 4–12-month-olds (0.695) and listings with no photos (0.631). Age, breed rarity and photo count carry most of the signal. The app also shows what-if changes ("add photos up to 5", "write an 80-word story"). Across 1,708 thin listings, adding photos and a story lowers modelled risk by 13.6 points on average. The app words these associations as tips, not causes.

**2. Photo coach (Pawpularity dataset; separate GPU notebook).** My first version used 14 handcrafted image features and barely beat the mean. On a Kaggle GPU I then benchmarked seven frozen pretrained backbones on the same five folds. DINOv2-small (22M parameters) nearly matched CLIP ViT-L/14 (303M) at a size a browser can run.

| Pawpularity model (out-of-fold) | RMSE | Spearman |
|---|---|---|
| Mean baseline | 20.59 | 0.00 |
| v1: LightGBM, 14 handcrafted features (offline fallback) | 20.49 | 0.09 |
| EfficientNet-B0 + SVR | 18.36 | 0.42 |
| CLIP ViT-L/14 + SVR | 17.58 | 0.48 |
| DINOv2-small + ridge | 17.84 | 0.47 |
| **Shipped: DINOv2-small + kernel ridge/MLP blend** | **17.59** | **0.48** |

Photos the shipped model ranks in its top 20% average 56.0 Pawpularity, against 26.7 for its bottom 20% (v1: 41.3 vs 35.6). Error analysis: predictions shrink toward the middle (photos scoring above 80 are predicted 54 on average), so the app shows appeal as a rough percentile, not a score. The kernel setting was picked from 9 on the same folds, so 17.59 is slightly optimistic.

The same model detects the 12 human-labelled photo problems. AUCs: Collage 0.99, Human 0.97, Group 0.97, Near 0.96, Occlusion 0.95, Face 0.94, Info (text) 0.91, Eyes 0.88, Blur 0.84. Each tip's threshold is set out-of-fold so a shown tip is right at least 60% of the time (Blur reaches 59%), which keeps false alarms on good photos rare.

Backbone and heads ship as one 33 MB ONNX file with 8-bit block-wise weights, run by onnxruntime-web. Plain int8 moved predictions by 1.8 points on average, so I compared six schemes; the shipped one moves them by 0.14. onnxruntime-web reproduces Kaggle's Python outputs to within 5e-5. Browser-style resizing shifts predictions by 0.2–0.45 points and JPEG quality 70 by 1.6. The page answers instantly with v1, upgrades when the full model has downloaded (once, then cached), and falls back to v1 if it cannot load.

**3. Bot filter for paid cheers.** With no labelled data, I simulate visits: people on phones, with a mouse and with a keyboard, plus three training bot types. A logistic model on 14 browser-visible features (timing, scrolling, pointer-path straightness and speed variation, where on the button the click lands, pause before clicking) runs in the browser. Its threshold blocks at most 0.5% of each group of people, so phone and keyboard users are not penalised for having no pointer path. Four attacker types are **held out of training**.

| Held-out simulated visits | Flagged |
|---|---|
| People on phone / mouse / keyboard | 0.0% / 0.4% / 0.8% |
| Interval and straight-line bots (seen) | 100% |
| Pointer-imitating bots, AI browsing agents, fake phone taps (unseen) | 100% |
| Click farm, 40+ cheers per visit (unseen) | 100% |
| Click farm spread thin, 3–9 cheers per visit (unseen) | 0.1% |

Boosted trees caught only 42% of the unseen imitating bots and none of the farm, so the simpler logistic model ships. Making the imitating bot steadily more human drops its catch rate from 100% to 5%, and a thinly spread farm is invisible to behaviour. So payouts also carry server-side rules: fewer than 5 actions are never judged, a daily cap per device, a 48-hour review before sponsors are billed, and a budget cap per sponsor. Browser and notebook compute identical features (difference 7e-14).

All tree models export to flat arrays with a 10-line browser evaluator; a JavaScript-vs-Python test gives identical outputs, and the compressed adoption model matches LightGBM to within 1e-5.

## Cost and funds per 1,000 monthly active users

The notebook runs a Monte Carlo (20,000 draws) over explicit assumption ranges:

- **Glow-Up uptake:** 2–10% of listers. Benchmarks put freemium products at 2–5%.
- **Monthly sponsorship rate:** 0.5–3% of visitors, giving USD 3–12 each.
- **Sponsor fill:** 10–80% of verified cheers.
- **Fees:** payment fees are included.

| Per 1,000 MAU / month | P10 | P50 | P90 |
|---|---|---|---|
| Funds to shelters (USD) | 88 | 132 | 195 |
| Running cost (USD) | 0.80 | 0.80 | 0.80 |

Inference happens on the user's device. Static hosting and CDN fit free tiers; the photo model adds about 10 GB per 1,000 users if 30% check a photo, free on static CDNs and about $0.20 at $0.02/GB. A serverless checkout and bot-scoring endpoint plus a database cost about $30/month at 50k MAU, which is $0.60 per 1,000. A small single-shelter deployment pays roughly $1–2 per month in total.

## Limitations

- Fundraising conversion rates are assumptions taken from benchmarks, not measured on Stayless users. A pilot with one shelter is the next step.
- The adoption data is historical (Malaysia, about 2018), so risk scores need re-fitting on recent listings.
- The bot filter was trained on simulated visits; real traffic logs would replace the simulator, and its 100% catch rates hold only for the attackers simulated.
- Appeal predictions shrink toward the middle; the specific photo-problem tips are the useful part.
- The 33 MB photo model is the price of free, private, on-device inference; slow connections get the quick model first.
