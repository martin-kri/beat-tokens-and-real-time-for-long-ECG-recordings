# Related work for the ECG project (ecgcard_v2)

24 December 2026, sixth version, now with our tests on SHDB-AF and IRIDIA-AF. The full plan is in the document ecg_v3. Our own tests, with all numbers and how we counted, are in its section 6.3.

Five facts matter most for the plan.

1. **Icentia11k comes in pieces of about 70 minutes.** The 2 hour and 6 hour contexts cannot be built from it as the card assumes.
2. **Only two of the four "not done by anyone" points on the card are still open:** merging normal beats under a token budget, and using the real duration as the step size on ECG. AF detection with more than 30 minutes of context on public data, and evaluation by episode and by burden, have been published.
3. **Models with short context are already very good on LTAFDB.** A CNN on single 30 second windows had a mean burden error of 2.8 points. Your long-context model has to beat that kind of baseline, not only S4ECG.
4. **Merging 90% of the beats is not possible if AF beats stay single.** About half of LTAFDB is AF. In our own test, a careful merging rule gave only 1.7 times fewer tokens there. SHDB-AF (2.9 times) and IRIDIA-AF (2.5 times) have more to merge.
5. **The total AF burden is an easy target on LTAFDB, but not on the other long datasets.** In our own test, a simple rule without a model had a median burden error of 0.8 points on LTAFDB. On SHDB-AF and IRIDIA-AF its mean error was 11.6 and 9.8 points. And almost all single episodes that it reported were wrong.

## Part 1: What is already done

### AF burden and long beat sequences

ArNet reads windows of 60 RR intervals and passes ten windows in a row to a recurrent network. It was trained on 2,228 patients. The memory of ten windows cut the median burden error from 2.2 to 1.2 points on its own test patients and from 5.1 to 2.7 on LTAFDB ([Chocron 2021](https://doi.org/10.1109/TBME.2020.3042646)). Its successor, ArNet2, reached F1 between 0.90 and 0.95 on test sets from four countries ([Biton 2023](https://doi.org/10.1038/s41746-023-00791-1)).

A model without any memory did better on LTAFDB. A multi-task CNN reads one 30 second window of raw ECG at a time, and also learns to rebuild the signal ([Prabhakararao 2022](https://doi.org/10.1109/JBHI.2022.3191682)).

| Burden error on LTAFDB (points) | Input | Context | Median | Mean |
|---|---|---|---|---|
| ArNet, no memory (Chocron) | RR | 60 beats | 5.1 | not given |
| ArNet (Chocron) | RR | 600 beats | 2.7 | not given |
| RR-only CNN (Prabhakararao) | RR | 60 beats | 1.5 | 6.5 |
| Multi-task CNN (Prabhakararao) | raw ECG | 30 s | 0.6 | 2.8 |

The two papers are not directly comparable. ArNet was trained on another hospital. The CNN was trained on LTAFDB and tested on 15 of its patients, without the noisy windows.

The waveform adds a little in F1, and more in burden. RawECGNet scored F1 0.91 to 0.94 on two outside hospitals, against 0.89 to 0.91 for ArNet2. In patients with severe AF, the upper quartile of its burden error was 1.5 points, against 11.0 ([Ben-Moshe 2024](https://doi.org/10.1109/JBHI.2024.3404877)). RR-only models suffer most when there are many ectopic beats. On a small set of 7 people with many of them, the mean burden error was 25.9 points for the RR-only CNN and 6.9 for the multi-task CNN ([Prabhakararao 2022](https://doi.org/10.1109/JBHI.2022.3191682)).

**For you:** put two simple baselines in the results table: an RR-only model with memory, and a strong raw model with one 30 second window.

### Context longer than 30 minutes

**Detection.** BioLT is the paper to know. It is a transformer with a compressed memory over 10 second windows, trained on up to 500 windows (83 minutes) and tested on full recordings. For AF, AUROC rose from 92.8 with one window to 96.8 on CPSC2021, and from 92.8 to 94.9 on VitalDB. With features from one ECG foundation model, context did not help on VitalDB (94.0 to 93.5). The authors say that the gains are smaller for AF because the local rhythm is already informative ([Han 2026](https://doi.org/10.64898/2026.11.06.26367429)). Two limits leave room for you: CPSC2021 recordings are short (about 20 minutes on average), and VitalDB comes from patients during surgery.

**Prediction before AF starts.** AF-Mamba reads one hour of RR intervals, and longer input helped at every step from 5 to 60 minutes. Most of its AF windows come from IRIDIA-AF (228 of 256) ([Lee 2026](https://doi.org/10.48550/arXiv.2609.06984)). An earlier study on LTAFDB uses 3 minute windows, so it is not a long-context model. Its best AUC was 0.74 ([Rooney 2023](https://doi.org/10.1016/j.jelectrocard.2023.08.011)).

**Other tasks.** DeepHHF predicts heart failure from 24 hours, using one 30 second window every two minutes. AUROC was 0.80, against 0.77 from one single window. It was not compared with an average over many windows ([Zvuloni 2025](https://doi.org/10.48550/arXiv.2601.00014)).

### The closest new papers

BioLT gives the elapsed time between windows to the model as an extra input. Without it, AUROC fell by 2.3 to 2.6 points, but this was tested on sepsis, not on AF ([Han 2026](https://doi.org/10.64898/2026.11.06.26367429)). ECGTFormer uses a position code based on real time, with tokens for the parts of a heartbeat, on 10 second ECGs ([Zhylko 2026](https://neurips.cc/virtual/2026/177307)). Local token merging was tested on state space models, but on DNA sequences ([Götz 2025](https://doi.org/10.48550/arXiv.2405.17951)). None of them merges normal heartbeats or uses the duration as the step size.

## Part 2: What worked and what failed

### Longer context

In S4ECG the best length was 5 minutes on LTAFDB and 15 minutes on Icentia11k. On LTAFDB, macro AUROC went from 0.903 with one window to 0.968 with ten, and back to 0.947 with sixty. On Icentia11k, sixty windows (0.964) were worse than one (0.970) ([Wang 2026](https://doi.org/10.1088/1361-6579/ae3937)).

Be careful with the LTAFDB gain, because the single-window baseline looks weak:

- Two windows already gave 0.957. So about 80% of the gain came from the first extra 30 seconds, not from long context.
- Its AF AUROC with one window was only 0.832. The CNN above reached an accuracy of about 0.97 with 30 second windows on the same database (other split, noisy windows removed).
- Two numbers do not fit together. For AF with one window, the table gives AUROC 0.832 and specificity 0.979 at sensitivity 0.9. A curve through that point has an area of at least 0.88. This is my own check, and the paper does not explain it. The threshold may come from other data.

Other evidence is mixed. In RawECGNet, adding neighbouring windows improved the results only slightly, and training on all leads helped more ([Ben-Moshe 2024](https://doi.org/10.1109/JBHI.2024.3404877)). An RR model tested at 1.5, 3 and 6 minutes found only small differences ([Nakano 2026](https://doi.org/10.2196/91960)). A transformer on heartbeat timing was best with 128 tokens and worse with 512, but only the pre-training length changed: the sequences it classified were always 41 beats ([Tudjarski 2025](https://doi.org/10.1038/s41598-024-84270-x)). So it does not show that long context fails.

The best positive result is on Icentia11k. With self-supervised training, going from 16 seconds to 10 minutes raised AUPRC from 0.712 to 0.877 with a frozen encoder. Averaging the short predictions over the same 10 minutes gave 0.757. But AUROC did not improve (0.980 against 0.982), and there are no error bars ([Sameh 2026a](https://doi.org/10.48550/arXiv.2608.12695)).

Part of the failure is training, not data. In a sleep study by two of the S4ECG authors, a model trained from scratch on 200 windows (100 minutes) reached macro F1 0.723. The same model, trained on short inputs first, reached 0.793. It was also trained for twice as many epochs. That only brought it back to the level of 10 windows (0.790) ([Wang 2024](https://doi.org/10.48550/arXiv.2402.17779)).

**For you:** build a strong single-window baseline in step 0. Increase the length step by step during training, with the same total number of epochs for every model. Then "long context does not help" is a real possible result.

### Beat tokens

One token per beat is equal to fixed pieces, or better. In the first two papers below it is a tie. In the two with 12 leads there are clear gains.

- On Icentia11k (60 seconds), AUROC was 0.989 for fixed patches and 0.972 for beat tokens, with equal AUPRC (0.851). On PTB-XL, beat tokens were slightly better (0.895 against 0.890) with about nine times fewer tokens. Pooling a beat into one vector was clearly worse (0.828) ([Sameh 2026b](https://doi.org/10.48550/arXiv.2608.30367)).
- On 10 second ECGs, one token per beat gave 0.841 and fixed windows 0.844. Six tokens per beat gave 0.854 ([Zhylko 2026](https://neurips.cc/virtual/2026/177307)).
- With 12 leads, heartbeat tokens helped transformers (0.89 against 0.82), but a CNN and an LSTM were still better, at about 0.96 ([Li 2026](https://doi.org/10.48550/arXiv.2609.15433)).
- With 12 leads and self-supervised training, HeartLang gained 5.4 AUC points on average on PTB-XL when it used heartbeats instead of fixed pieces. Its fixed version had more empty tokens, so the comparison is not fully fair ([Jin 2025](https://doi.org/10.48550/arXiv.2502.10707)).

Two of these papers also gave the RR interval to the model as an extra input. Neither found a clear gain ([Sameh 2026b](https://doi.org/10.48550/arXiv.2608.30367), [Zhylko 2026](https://neurips.cc/virtual/2026/177307)). The second result is weak evidence, though: ECGTFormer can already see the real time through its position code, and the text does not say if that code was switched on in this test. Step 4b is still worth doing, because the step size is a different way to use the same information.

The patient template gave a small gain. On LTAFDB, F1 went from 0.967 to 0.975, less than the spread between folds (about 0.014). On one outside dataset it went from 0.936 to 0.951, and on the other it did not change ([Kim 2024](https://doi.org/10.1109/ACCESS.2024.3498043)). Step 6 can stay optional. A warning from our own test: in 53 of 285 long recordings with both rhythms, this recipe learned an AF beat as the "normal" beat. For finding AF, the shape of the beat added almost nothing to the RR intervals. For finding flutter it was very useful (see "Short episodes and flutter").

### Merging tokens

Light merging is almost free and strong merging costs accuracy. For Mamba on DNA sequences, merging gave a 1.65 times speed-up with no loss (76.0%), and a 4.09 times speed-up with a small loss (74.4%). For Hyena, strong merging cost 4.9 points. The merging was done a little after every layer, not once at the input ([Götz 2025](https://doi.org/10.48550/arXiv.2405.17951)).

In TimeSqueeze, variable patches were much better than fixed ones for forecasting: fixed patches raised the error by 31%. Removing the original time positions raised it by only 6%, and the authors call their role minor ([Ankireddy 2026](https://doi.org/10.48550/arXiv.2603.11352)).

**For you:** check the budget before you write code. If every AF beat stays a single token, the share of AF limits the compression. This is my own estimate, from the share of time in AF that the papers report:

| Dataset | Share of AF | Highest possible compression | Measured in our test |
|---|---|---|---|
| LTAFDB | 51% | about 2 times | 1.7 times |
| AFDB | 38% (our count) | about 2.7 times | 2.1 times |
| IRIDIA-AF | 24% | about 4 times | 2.5 times |
| SHDB-AF | 20% | about 5 times | 2.9 times |
| Icentia11k (with flutter) | 13% | about 8 times | not tested |

The measured values use one rule: beats are merged when the RR interval changes by less than 10%.

The card sets the threshold per recording to reach the budget. In a recording that is mostly AF, this rule would force the model to merge AF beats. We tried it with a budget of 90%. On LTAFDB it lost 505 of 7,358 AF episodes, on SHDB-AF 15 of 794, and on IRIDIA-AF none of 388. All lost episodes were shorter than 30 seconds, and IRIDIA-AF has only one of those. The 10% rule lost 11, 0 and 0. Two ways out are to put the budget only on normal beats, or to allow merging inside long, stable AF as well. The second way lost 409 episodes on LTAFDB, but only 1 on SHDB-AF and none on IRIDIA-AF. Include one light budget, for example 2 times.

### Real time as step size

This is the most important section for steps 4 and 4b, because the two best-known tests disagree.

- **It worked in S5.** On a pendulum task with irregular images, the error was 6.68 without time, 4.13 with the time as an input, and 3.41 with the time as the step size ([Smith 2023](https://doi.org/10.48550/arXiv.2208.04933)). This is almost the same comparison as your step 4b.
- **It failed first in Event-SSM.** On spoken words coded as events, S5 with real time steps reached 74.4%, but 80.8% when it ignored time. The usual formula also makes the *strength* of each input depend on the time gap. When the authors kept time only in the forgetting, accuracy rose to 86.9% ([Schöne 2024](https://doi.org/10.48550/arXiv.2404.18508)).

A transformer can do this task equally well. On the same pendulum data, a small transformer built for real-valued positions (RoMAE) had an error of 3.32, against 3.41 for S5. The difference is smaller than the spread between runs ([Zivanovic 2025](https://doi.org/10.48550/arXiv.2505.20535)). The paper describes real-valued times for irregular data in general, but does not say it again for this test. So your step 5 is a serious competitor, not only a check. The authors also say that their model does not fit very long sequences, because attention gets too expensive. That is where a state space model can win.

TIDES uses the usual formula, and it still did slightly better than Event-SSM on the same speech data (88.6% against 88.4%) ([Soydan 2026](https://doi.org/10.48550/arXiv.2605.09742)). So the formula alone does not decide the result.

Which version is right for merged beats? I ran a small check on one linear layer. With the usual formula, ten similar beats and one merged token left almost the same memory in the model (difference under 0.1%). With the Event-SSM formula the difference was about 80%, because ten inputs became one. So the usual formula fits merged runs. Multiplying the input by the number of beats does not repair the Event-SSM formula. But the usual formula has a weak point too: a short token changes the state only a little, so a single unusual beat counts much less than a long normal token. The Mamba paper describes the same effect of the step size ([Gu and Dao 2023](https://doi.org/10.48550/arXiv.2312.00752)). This is my own calculation, and a full network can behave differently.

**How far back the model can remember.** S5 and TIDES start with time scales between 0.001 and 0.1. If you measure time in seconds, the slowest part of the model forgets over about 33 minutes at the start of training (my own calculation). After 2 hours only about 3% is left. S5 needed a ten times smaller minimum for its longest task ([Smith 2023](https://doi.org/10.48550/arXiv.2208.04933)). This also makes steps 3 and 4 unequal. With a fixed step, the reach is about 2,000 *tokens*, so merging makes it longer in hours. With the real duration, the reach stays at 33 *minutes*, merged or not.

**For you:** test both formulas in step 4. Choose the starting time scales so that every variant can reach 2 hours. If you skip this, step 4 can lose to step 3 for a reason that has nothing to do with your idea. In step 5, run the transformer twice, with real-time positions and with normal positions (1, 2, 3, ...). I found no published ECG result for this comparison, so it is a small result of your own. Scale the times to a small range first: in a small RoMAE test, the model was less accurate with a wider range of positions, and near the ends of the range.

### Selective models

The evidence conflicts. On 59 time series datasets with regular sampling, simple S4-type models had lower error than Mamba models. The best variant won against Mamba-2 on 26 of 29 datasets in one benchmark ([Saadatmand 2026](https://doi.org/10.48550/arXiv.2605.27406)). But when half of the time points were removed at random, plain S5 stayed at 0.419 accuracy, while TIDES reached 0.739. The authors say that S5 is not expressive enough there ([Soydan 2026](https://doi.org/10.48550/arXiv.2605.09742)).

**For you:** run S5 and TIDES side by side. If you run only S5 and it fails, you will not know whether the time idea or the simple model is the problem.

### Short episodes and flutter

Short episodes are hard for everybody. In LTAFDB, 4,703 of 7,355 AF episodes last less than 30 seconds ([Kim 2024](https://doi.org/10.1109/ACCESS.2024.3498043)). A model that sees only three beats at a time found 96% of AF starts on MITDB but only 64% on LTAFDB, and 60% of the ends, allowing an error of 3 beats ([Hu 2023](https://doi.org/10.3390/jpm13050820)). Simulated ECGs show the same: the accuracy of a rhythm detector fell from 0.84 to 0.65 when the typical episode went from 120 to 30 beats (reported in [Butkuvienė 2021](https://doi.org/10.1109/TBME.2021.3067698)).

Mixed windows are a large part of the problem. In one RR model, 49 of the 56 missed AF windows contained both rhythms ([Nakano 2026](https://doi.org/10.2196/91960)). This supports your output per beat.

Atrial flutter is the biggest risk for your merging rule. Flutter can have a regular rhythm, so RR models miss it: ArNet2 missed 70% of flutter windows ([Biton 2023](https://doi.org/10.1038/s41746-023-00791-1)). A rule that merges "regular" beats could hide flutter inside a "normal" token. In our own test this happened: 80% of the flutter beats in AFDB and 45% in SHDB-AF ended up in merged tokens of 10 or more beats. The shape of the signal just before the beat helps. Inside one recording of SHDB-AF it separated flutter from normal rhythm with a median AUROC of 0.99, against 0.72 for the RR intervals (9 recordings). With this check, the flutter in long tokens fell from 44% to 14% in our sample. The limit was chosen on the same data, so it needs a test on other patients.

### Beat detection and evaluation

NeuroKit was one of the two best of 18 open beat detectors. AF hardly affected it (median F1 0.98 to 0.99), but on low quality recordings no detector passed 0.84 ([Kristof 2024](https://doi.org/10.1371/journal.pdig.0000538)). In our own test on 149 hours of LTAFDB, NeuroKit2 found 97.4% of the beats, but only 39% in the worst recording. In Icentia11k about 24% of the labelled beats are "unclassifiable", so your fallback for bad signal will be used often.

For evaluation, these points come from the papers:

- Test on a different database, never drop difficult recordings, and report Matthews correlation with sensitivity, specificity and PPV. The same paper advises against AUC, so keep AUROC only for the comparison with S4ECG ([Butkuvienė 2021](https://doi.org/10.1109/TBME.2021.3067698)).
- Say how much overlap counts as a detected episode. Scores by episode are much lower than scores by beat for the same detector ([Butkuvienė 2021](https://doi.org/10.1109/TBME.2021.3067698)).
- For burden, report the absolute error and not the correlation. In one study the correlation was 0.99 for every window length, so it could not separate the models ([Nakano 2026](https://doi.org/10.2196/91960)).
- Give the mean burden error too, and split patients by burden. ArNet has a median error of 1.2, but a mean error of about 17 points in patients with moderate burden ([Chocron 2021](https://doi.org/10.1109/TBME.2020.3042646)).
- Do not let a few recordings decide. In LTAFDB, five recordings hold 54% of all AF episodes, and 30 of the 84 are almost always in AF (our own count). Give the episode scores per patient, and the burden error also for the recordings with both rhythms.
- Do not take AF and normal recordings from different databases. When AF-Mamba was tested on databases that it had not seen, its mean F1 fell from 0.81 to 0.48 ([Lee 2026](https://doi.org/10.48550/arXiv.2609.06984)).
- Some "errors" are wrong labels. An expert checked 200 false alarms of RawECGNet, and about 28% had an incorrect reference label ([Ben-Moshe 2024](https://doi.org/10.1109/JBHI.2024.3404877)).

## Part 3: What to change

### Datasets for long context

Icentia11k was cut into segments of 1,048,577 samples at 250 Hz, which is 69.9 minutes. For each patient, 50 segments were then picked at random ([Tan 2019](https://doi.org/10.48550/arXiv.1910.09570)). So you cannot assume that they follow each other. The longest safe context there is about 60 minutes.

| Dataset | Size | Recording length | Good for | Watch out |
|---|---|---|---|---|
| Icentia11k | 11,000 patients | pieces of 70 min | 15 to 60 min, flutter | no 2 h context; 24% unclassifiable beats |
| [LTAFDB](https://physionet.org/content/ltafdb) | 84 records | 24 to 25 h | 2 to 6 h, many short episodes | half of it is AF, so little to merge; 30 records are almost always in AF; no flutter label |
| [SHDB-AF](https://doi.org/10.1038/s41597-025-04777-4) | 128 records of 122 patients, 98 of them annotated ([PhysioNet](https://physionet.org/content/shdb-af/)) | 24 h | 2 to 6 h, flutter, outside test | beat positions are automatic; use the NASA lead first; five patients have two records; 32 of its 36 hours of flutter come from three patients |
| [IRIDIA-AF](https://doi.org/10.1038/s41597-023-02621-1) | 167 records, 152 patients | 19 to 95 h | 2 to 6 h, long normal parts to merge | 388 AF episodes, about 4 h each on average, and only one under 30 seconds; noisy records were removed; no flutter label; the label code on GitHub misses 120 of 1,608 hours of AF; the recordings are on [Zenodo](https://zenodo.org/records/8405941) |

LTAFDB has few long normal stretches. AF-Mamba needed 2 hours of usable normal rhythm before an episode, and only 9 of the 84 patients had it. In IRIDIA-AF, 137 of 152 had it ([Lee 2026](https://doi.org/10.48550/arXiv.2609.06984)). IRIDIA-AF is therefore the better place to show what merging can do, and LTAFDB the better place for short episodes.

The NASA lead of SHDB-AF is closer to the atria. RawECGNet missed many more flutter windows with the other lead, CC5 ([Ben-Moshe 2024](https://doi.org/10.1109/JBHI.2024.3404877)).

One possible setup is to train and test long context on LTAFDB plus IRIDIA-AF, keep SHDB-AF as the outside test, and use Icentia11k only up to 60 minutes. These three sets are much smaller than Icentia11k, so runs should be cheaper.

### Changes to the card

| Card | Change | Reason |
|---|---|---|
| "Not done by anyone" (A7) | Keep only two claims: merging under a budget, and real duration as step size on ECG | BioLT, ArNet and the multi-task CNN cover the other two |
| 2 h core and 6 h optional on Icentia11k | Move to LTAFDB, IRIDIA-AF, SHDB-AF | Segments are 70 min |
| Budget: merge about 90% | Budget on normal beats only, plus a light budget | AF share limits compression to about 2 to 8 times, and a fixed 90% lost short episodes in our test |
| Only S4ECG as baseline | Add an RR-only model and a strong 30 s raw model | Both are published and hard to beat on burden |
| Step 1 optional | Make it core | You cannot claim to "lift the plateau" without it |
| Step 4: one Δ rule | Test the usual formula and the Event-SSM formula | Published results disagree |
| Step 4: starting time scales not mentioned | Set them so that every variant reaches 2 h | The default forgets over about 33 min |
| "S5 or TIDES" | Run both | They can fail for different reasons |
| Step 5: one transformer with time-based positions | Run it with real-time and with normal positions | It shows if time helps a transformer too; one such model equals S5 on the pendulum task |
| Training from scratch at each length | Increase the length step by step, equal epochs | 0.723 against 0.793 in the sleep study |
| B2 "Memory" argument | Rewrite as cost, detail and easier training | With real durations, similar beats leave the same memory, merged or not |
| TimeSqueeze: removing positions "hurts" (A7) | Say "has a small effect" | Error +6%, against +31% for fixed patches |
| S4ECG in Computers in Biology and Medicine | Physiological Measurement, 2026 | The journal version is there |

Coverage: I read these papers from your PDFs. For SHDB-AF, the number of annotated records comes from its PhysioNet page. ECGTFormer compares real-time and normal positions only in its appendix, which we could not find. My search is not exhaustive, so repeat it for the exact combination before the pitch.

Free in PubMed Central: [Hu 2023](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10220587/), [Kristof 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC7617317/), [Gilon 2023 (IRIDIA-AF)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10584890/)
