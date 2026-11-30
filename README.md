# Did It Work?

I wrote synthetic control from scratch in NumPy and SciPy and used it to ask what happened to Italians' interest in ChatGPT when Italy's data-protection authority had it blocked for four weeks in spring 2023. I measure interest as daily views of the ChatGPT article on Italian Wikipedia, and I build a "synthetic Italy" from the same article in other language editions. OpenAI restored access after four weeks, which gave me a second test: if the ban caused the change, the change should stop when access came back.

Before I used the estimator on real data, I tested it on simulated panels where I had planted the effect myself. I also compared its weights with the `pysyncon` library and reran the California Proposition 99 study.

![Italian Wikipedia views of the ChatGPT article against its synthetic control](figures/italy_chatgpt_synthetic_control.png)

## What I found

The ban had two effects, and they went in opposite directions. In the first week (31 March to 6 April 2023), as the ban made the news, views of the Italian article were 2.3 times what the synthetic control predicts, about 48,700 extra views. From the second week on, with ChatGPT out of reach, Italian readers looked it up about a third less than the synthetic control predicts (−32%, about 31,800 fewer views), and the gap grew each week. In both windows Italy ranks first of the 21 language editions in the placebo test, so p = 1/21 = 0.048, the smallest value this test can give with 20 donors.

When access returned on 28 April, the deficit stopped. Over the next 28 days views were 26% above the synthetic control, which is indistinguishable from zero (p = 0.62). I think this on-off timing is the strongest evidence in the project that the ban itself caused the drop, since a drift in the synthetic control would have carried on after the lift.

I'm less sure of the exact size of the drop. Before running anything I fixed a single 28-day ban window, and on that window the average effect is only +12.5% and not significant (p = 0.52), because the news spike and the drop mostly cancel. I chose the split into week 1 and weeks 2 to 4 after I had seen the weekly numbers, so I report both. Regulators in Spain, Germany and France also reacted to the ban while it was on, which could have raised interest in ChatGPT among their own readers and pushed the synthetic Italy up. When I drop those three languages, the weeks 2 to 4 effect shrinks to −25% (p = 0.22), and that is the size I would quote if pressed. Across 14 specifications the weeks 2 to 4 effect is between −25% and −37%.

I also looked at the Italian VPN article, on the idea that if the ban mattered to people, some of them would go looking for a way around it. Its views rose during the ban (+66%) and fell back after the lift (+5%), with the same timing as the ChatGPT article. But VPN articles get far fewer views (about 138 a day in Italian before the ban), only 7 donor languages pass the traffic screen, and with 7 donors the smallest p-value the test can give is 0.125. It reaches that, so I count the VPN result as supporting evidence, and I wouldn't rely on it alone.

On the method side, my two solvers agree to within 3.1 × 10⁻⁶ on 300 simulated problems, my weights match `pysyncon` to within 8.7 × 10⁻⁵, and on Proposition 99 I get a gap of −26.6 packs per capita in 2000, close to the roughly −26 that Abadie, Diamond and Hainmueller (2010) report. What surprised me in the simulations was that synthetic control is biased in small samples. With noisy donors, the weights fitted to the pre-period spread onto donors with flatter trends, so the synthetic unit under-predicts the trend afterwards, although the bias is still about half that of difference-in-differences when trends are not parallel. The method also fails when the treated unit lies outside what any mix of donors can reach, and in that case the pre-period fit is poor, which is the warning sign I'd check first.

## Data

I use daily human page views (`agent=user`) from the Wikimedia Pageviews API, in logs, and add in every redirect to each article so that a view under an old title still counts. The pre-period runs from 1 January to 30 March 2023, 89 days. It can't start much earlier, because ChatGPT launched on 30 November 2022 and several language editions only created their article in December or January.

My candidate donors were 26 other language editions. English isn't one of them, since Italians read it too. After screening the candidates' pre-period data for days with no views, low traffic and one-day bot bursts, I dropped six, which left 20 donors.

## How it works

The synthetic Italy is a weighted average of the other language editions. I choose non-negative weights that add up to one, so that the average tracks Italy as closely as possible before the ban. After the ban, the estimated effect is the gap between Italy and its synthetic version. I fit the weights with my own projected gradient descent and check them against SciPy's SLSQP. For inference I refit the method pretending each donor was the one treated, and see where Italy ranks.

Here the synthetic Italy is mostly French, Spanish and Hebrew (weights 0.34, 0.26 and 0.23), with small weights on German, Slovak and Danish. Its pre-period error is 0.186 log points, against 0.455 for difference-in-differences on the same data.

| Window | Effect | Views | p, any change | p, average effect |
|---|---:|---:|---:|---:|
| Ban, all 28 days (fixed in advance) | +12.5% | +16,968 | 0.048 | 0.52 |
| Ban, week 1 | +130% | +48,743 | 0.048 | 0.048 |
| Ban, weeks 2 to 4 | −32% | −31,775 | 0.048 | 0.048 |
| After the lift, 28 days (fixed in advance) | +26% | +34,470 | 0.33 | 0.62 |

Both p-values come from where Italy ranks among the placebos. The "any change" column ranks the post/pre RMSPE ratio, as Abadie et al. do, and picks up any move away from the synthetic control, including a spike followed by a drop. The "average effect" column ranks the average gap in that window, so it is the one that goes with the effect in the same row. When I pretend the ban started on 3 March, a window that includes the GPT-4 release, I get −3.1% (p = 0.67), so the synthetic control keeps tracking Italy when nothing happens.

![Placebo test: Italy against every donor refitted as if treated](figures/italy_chatgpt_placebos.png)

The full method, the simulation study, the Proposition 99 replication and every sensitivity check are in [METHOD.md](METHOD.md). The log of what I tried, including what didn't work, is in [EVALS.md](EVALS.md).

## Limitations

Wikipedia views measure how often Italian-language readers looked ChatGPT up, and I can't say from them whether anyone used ChatGPT less. People in Switzerland also read Italian Wikipedia, and ChatGPT stayed available there, which would dilute any effect.

As far as I can tell, timing is the only way to separate the news from the loss of access in this data, and as I said above, I chose the week 1 versus weeks 2 to 4 split after seeing the data. Spillover into the Spanish, German and French donors could also explain part of the deficit.

The pre-period is short, 89 days, and it starts while interest in ChatGPT was still climbing fast, so a longer history would make me trust the weights more.

## Running the code

Requires Python 3.9+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

make test        # pytest, 94 test cases (~20 s)
make simulate    # simulation study (a few minutes; uses all CPU cores)
make validate    # solver agreement, pysyncon, Proposition 99 (~2.5 min)
make analysis    # Italy analysis, offline from data/processed/ (under a minute)
make figures     # every figure from results/
make data        # optional: re-download page views (needs internet)
```

```
src/synthcontrol/
  simplex.py         projection onto the simplex
  solvers.py         SLSQP, projected gradient descent, Frank–Wolfe gap
  synth.py           synthetic control on a T x N panel
  inference.py       in-space and in-time placebos
  did.py             difference-in-differences
  dgp.py             factor-model simulator with planted effects
scripts/             data download, simulation, library checks, Italy analysis, figures
tests/               94 test cases
data/processed/      daily page views used in the analysis
data/external/       Proposition 99 panel
results/             every number quoted here and in METHOD.md
figures/             generated figures
```

### References

* A. Abadie, A. Diamond and J. Hainmueller (2010). Synthetic Control Methods for Comparative Case Studies: Estimating the Effect of California's Tobacco Control Program. *Journal of the American Statistical Association.*
* A. Abadie (2021). Using Synthetic Controls: Feasibility, Data Requirements, and Methodological Aspects. *Journal of Economic Literature.*

The full reference list is at the end of [METHOD.md](METHOD.md).
