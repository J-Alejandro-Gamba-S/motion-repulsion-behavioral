# Characterizing Motion Repulsion

Alejandro Gamba and Brian Odegaard studied sequential random-dot motion. Experiment 1 varied working-memory load across 78 people. Experiment 2 manipulated feature cue predictiveness and correctness within 41 people. The combined analysis compares angular sides and decomposes signed bias for 119 people.

## Tested workflow

Run from the repository root. The commands below were tested in installed environments. A clean installation has not been verified.

Use Python 3.11.5 and R 4.6.2. For Python use `conda env create -f environment.yml` and `conda activate motion-repulsion`, or use `python -m pip install -r requirements.txt` in a clean Python 3.11.5 environment. For R use `install.packages(c("lme4","lmerTest","emmeans","car","Matrix","jsonlite","pbkrtest","numDeriv"))` in R. Check the versions against [validation](docs/validation.md) before comparing results. Current package indexes may differ. Put the intended Rscript on PATH.

```sh
python -I -B code/preprocessing/prepare.py
Rscript --vanilla code/analyses/models.R experiment_1
Rscript --vanilla code/analyses/models.R experiment_2
Rscript --vanilla code/analyses/accuracy.R
Rscript --vanilla code/analyses/B4.R
Rscript --vanilla code/analyses/models.R combined
Rscript --vanilla code/analyses/precision.R
python -I -B code/analyses/supplement.py
Rscript --vanilla code/analyses/S3.R
Rscript --vanilla code/analyses/S5_optional.R
python -I -B tests/check.py
python -I -B code/figures/Figure1_v2.py
python -I -B code/figures/Figure2.py
python -I -B code/figures/Figure3.py
python -I -B code/figures/supplement.py
```

Preparation reads the four tables in data and rebuilds participant cells, pooled trials and summary.json under outputs. R writes model_results, B4 and precision tables there. The maximal accuracy model can take several minutes. Figure scripts use the panel assets in code/figures and write under outputs. Reruns replace generated outputs only. Outputs include participant-level results. Keep them outside version control.

## Results and materials

|Reference|Reproduction route|
|---|---|
|Figure 1|Experiment 1 CL models, signed errors, sign-normalized means, frequency, SD and cumulative distributions|
|Figure 2|Experiment 2 signed ATM models, B4 primary absolute-angle models, allocation and changed-property analyses. Panel D uses all retained trials and the three-property load baseline.|
|Figure 3|Combined side models, summary.json equivalence and decomposition, mixed models and Figure3.py|
|S1–S2|Supplement checks on comparison summaries, allocation and accuracy. Models include the maximal accuracy interaction.|
|S3–S4|Signed ATM models, precision.R, S3.R and the matched vertical analysis in supplement.py. Use summary.json for TOST.|
|S5|Excluding one property, the paired comparison and decomposition, experiment-specific fits. S5_optional.R provides the separate sensitivity model specification. It runs both sum-coded sensitivity models and Holm contrasts.|

Approved PNGs are in figures. The corrected supplement contains all five images and staircase tables. Supplemental plots are diagnostic reconstructions only. The materials directory contains acquisition parameters. See [data and methods](docs/methods.md) for table definitions and the separate, untested historical S1 workflow. Raw acquisition, complete S1 metacognition and exact supplementary composites remain outside this workflow.

Use CITATION.cff for authorship and title. No public URL, DOI or publication date is assigned. Credit Alejandro Gamba and Brian Odegaard, the title in CITATION.cff and the source. Link to [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and describe changes. This covers author-owned research data, figures, documentation and materials. Original software is licensed under [MIT](MIT.txt). See [LICENSE](LICENSE) for exclusions.
