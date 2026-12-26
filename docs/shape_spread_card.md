# Card: shape spread for merged tokens

**Idea.** A merged token keeps the median beat, which shows the typical shape but hides how much the beats differ. We add three numbers: the shape spread before the QRS, in the QRS and in the T wave.

**Why.** In AF, the small atrial waves are not locked to the heartbeat, so the median mostly cancels them out. The spread before the QRS can still show them. This could reveal AF hidden inside a "normal" token.

**How.** Align the beats on the R peak, without stretching. At each point, take the median distance from the median beat, then average it per region. Divide by the patient's usual spread. Single beats get 0.

## Where it fits (ecg_v3)

| Part of the plan | Change |
|---|---|
| 5.2 Template | Also store the patient's usual spread |
| 5.4 and 10.2 Token | Add the three numbers to the format |
| Step 2b, no training | Does the spread reveal AF or flutter beyond the median and RR numbers? |
| Step 4c, new | Step 4 with and without the spread, only if 2b says yes |
| 6.2 Outcomes | "4c no better than 4: leave the spread out" |

**Fairness.** If we keep it, every model with merged tokens gets it (steps 3, 3b, 4, 4b and 5).

**Cost.** One extra training, or three with all seeds.

**Risks.** Noise and badly aligned beats also raise the spread. Merged beats are already similar, so little signal may be left. Tokens of two or three beats give a poor estimate.

**Status.** Our own idea, not tested yet. It is a small ablation, not a main claim.
