# Stayless: shorter shelter stays, paid for by pet lovers

**Live demo:** https://saggambharath.github.io/stayless/ · **Demo video:** https://youtu.be/aPA5RC2VpXI · **Code:** https://github.com/saggambharath/stayless (MIT licence) · **Notebook:** attached under Project Files

## The problem

Rescuers in Malaysia list thousands of pets, but a generic "Donate" button rarely moves anyone. The money a rescuer needs is specific: a RM45 vaccine, a RM120 sterilisation, a month of food. The pets that cost the most are the ones nobody adopts quickly. Rescuers also have no budget for AI tools that need paid APIs.

Stayless (as in: shelter pets should stay less) is a free, browser-only toolkit with three ways to raise money, each powered by a model trained in the attached notebook:

1. **Photo coach (free) and Glow-Up Pack (pay what you want, from RM5).** A rescuer drops in a pet photo and gets the specific problems to fix and a rough appeal guide ("looks blurry", "text over the photo", "pet looks far away"). The paid pack adds a ready-to-post adoption story and a 1080 px sponsor card.
2. **Listing check and sponsor board.** A model predicts how likely a new listing is to wait 100+ days. High-risk pets go to the top of a sponsor board, each with one costed need that pet lovers can fund directly.
3. **Verified cheers.** Visitors cheer pets for free. Brand sponsors pay per *verified* cheer, and a bot filter makes sure they pay only for people.

All models run in the visitor's browser from one small JSON file. There is no server-side inference, no API key and no GPU.

## Who pays, and how money reaches shelters

| Payer | Pays for | Where the money goes |
|---|---|---|
| Rescuers and pet owners | Glow-Up Pack, pay what you want from RM5 | The shelter fund the payer picks |
| Pet lovers | One costed need on a specific pet | That pet's shelter or rescuer |
| Brand sponsors (pet food, litter, clinics) | A fixed rate per verified cheer on pets they sponsor | That pet's shelter or rescuer |

Stayless keeps nothing; shelters receive the money less payment fees. **Simulated in the demo:** all checkouts (sandbox; nothing is charged), brand sponsor contracts, and shelter payout accounts. **Production path:** FPX/DuitNow through a Malaysian gateway, settled to each shelter's own account. toyyibPay's non-profit plan charges RM0 per consumer FPX payment, and its standard plan RM1.

## Data and models (all validated out-of-fold in the notebook)

Data: the two PetFinder.my starter datasets (14,993 adoption profiles; 9,912 Pawpularity photos) plus documented synthetic session logs for the bot filter. Nothing is scraped from the live PetFinder.my site, and the demo pets are invented.

**1. Long-wait risk (adoption dataset).** Target: not adopted within 100 days (AdoptionSpeed = 4, 28% of pets). It uses only 20 fields a rescuer types into a listing form, so it works on brand-new pets. Validation is 5-fold **GroupKFold by RescuerID**, so no rescuer's pets appear in both train and validation (random folds leak rescuer style and inflate scores).

| Model | ROC AUC | Log loss | Brier |
|---|---|---|---|
| Base rate | 0.47* | 0.593 | 0.202 |
| Logistic regression | 0.654 | 0.565 | 0.190 |
| **LightGBM (15 leaves)** | **0.753** | **0.510** | **0.169** |

*A constant per-fold prior has no ranking power; it is listed for log loss and Brier.

The model is well calibrated: in every risk decile, predicted and observed long-wait rates differ by 3 points or less. Among the 10% of pets it ranks riskiest, 63% really waited 100+ days, against 28% overall. AUC stays between 0.70 and 0.77 across species, age bands and photo counts. It is weakest for 4–12-month-olds (0.695) and for listings with no photos (0.631). Age, breed rarity and photo count carry most of the signal. The app also shows what-if changes ("add photos up to 5", "write an 80-word story"). Across 1,708 thin listings, adding photos and a story lowers modelled risk by 13.6 points on average. These are associations, not causal effects, and the app words them as tips.

**2. Photo appeal and photo problems (Pawpularity dataset).** I compute 14 image-quality features (sharpness via Laplacian variance, centre focus, exposure clipping, colourfulness, entropy and others). The same formulas run in JavaScript on the user's device. A test on identical pixels shows the JavaScript and Python features differ by less than 1e-13.

| Pawpularity model | RMSE | Spearman |
|---|---|---|
| Mean baseline | 20.59 | 0.00 |
| Ridge, photo features | 20.52 | 0.07 |
| **LightGBM, photo features** | **20.49** | **0.09** |
| LightGBM, 12 human-labelled flags | 20.58 | 0.04 |

To be candid: photo appeal is a weak target. Page views depend on much more than the photo, and even human labels barely beat the mean. So the coach does not lean on this score. It leans on **photo-problem detectors** that clear a pre-set bar of out-of-fold AUC ≥ 0.70: Collage 0.955, Info (text) 0.860, Subject Focus 0.763, Near 0.742, Blur 0.739, Human 0.723, Occlusion 0.711. Detectors below the bar (Eyes, Face, Group, Accessory) are not used. Ranking still helps: photos the model puts in its top 20% average 41.3 Pawpularity, against 35.6 for its bottom 20%. Browsers resize images differently from PIL. Re-running the features with bicubic and Lanczos resampling moves the appeal prediction by 0.7–0.95 points, well inside its 20-point error, so the app reports appeal as a percentile band rather than a precise score.

**3. Bot filter for paid cheers.** No labelled data exists for this product, so I simulate sessions: humans, fixed-interval bots and random-interval bots. A fourth, human-mimicking bot type is **held out of training** to estimate performance on new attackers. A logistic model on 8 behaviour features (timing variability, pointer movement, scroll depth and others) runs in the browser. Its threshold is set to block at most 1% of real people.

| Held-out sessions | Flagged |
|---|---|
| Real people | 0.7% |
| Fixed- and random-interval bots | 100% |
| Human-mimicking bots (unseen) | 78% |

Fewer than 5 actions are never judged. Payouts stay pending, with server-side daily caps per device and a 48-hour review before sponsors are billed. These catch what the model misses.

All tree models export to flat arrays, and the browser evaluator is 10 lines long. After the bundle is compressed, the adoption model still matches LightGBM to within 1e-5. The appeal model matches to within 0.1 Pawpularity points. A JavaScript-vs-Python test gives identical outputs on the exported trees and the bot model.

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

Running cost is low because inference happens on the user's device. Static hosting and CDN fit free tiers (about 4 sessions × 0.5 MB per user). A serverless checkout and bot-scoring endpoint plus a database cost about $30/month at 50k MAU, which is $0.60 per 1,000. A small single-shelter deployment pays roughly $1–2 per month in total.

## Limitations

- Fundraising conversion rates are assumptions taken from benchmarks, not measured on Stayless users. A pilot with one shelter is the next step.
- The adoption data is historical (Malaysia, about 2018), so risk scores need re-fitting on recent listings.
- The bot filter was trained on simulated sessions. Real traffic logs would replace the simulator.
- What-if tips reflect correlation in past listings, not proven causes.
- The appeal score is weak (see above). The specific photo-problem detectors are the useful part.

## Demo video (under 3 minutes)

1. Check a photo with text on it, a blurry one and a clean one, and show the tips.
2. Buy the Glow-Up Pack (sandbox) and show the story and card.
3. Fill a listing, watch the risk and what-ifs, and send the pet to the sponsor board.
4. Sponsor a need, cheer pets, then press "Simulate a bot" to show the filter.
5. Open the money and metrics page.
