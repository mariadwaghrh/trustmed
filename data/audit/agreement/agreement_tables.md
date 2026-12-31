# Agreement between the students (AUD-08)

Made by `src/audit/agreement_tables.py` from the saved label files. Kappa is Cohen's kappa of the two first labels; positive specific agreement is 2a/(2a+b+c) for each label.

## Benchmark A, round 1

n = 260, agreement 237/260 (91.2%), kappa 0.865

X = 'exclude' in the sheets: the student finds that the passage alone cannot settle the claim, for example because the passage is cut off (Section 3.5.4). It is a fourth label in kappa, not a missing value, so a pair with X and I counts as a disagreement. The log keeps the agreed label of every disagreement but not who settled it; Section 5.3 states that the two students settled all 23 by discussion. No pair was excluded.

| student 1 \ student 2 | S | C | I | X |
|---|---|---|---|---|
| S | 98 | 3 | 3 | 0 |
| C | 3 | 55 | 3 | 0 |
| I | 5 | 3 | 84 | 1 |
| X | 0 | 0 | 2 | 0 |

Positive specific agreement: S 0.933 (98 both, 14 one), C 0.902 (55 both, 12 one), I 0.908 (84 both, 17 one), X 0.0 (0 both, 3 one)

By pairing: hala x leen: 79/87, kappa 0.861; hala x maria: 78/86, kappa 0.854; leen x maria: 80/87, kappa 0.879

Disagreements decided: settled, agreed label in disagreement_log.csv: 23

X disagreements: A025 X / I -> insufficient; A049 X / I -> insufficient; A104 I / X -> insufficient

## Benchmark B claims

n = 186, agreement 161/186 (86.6%), kappa 0.727

D = the answer declines; X = not a claim. Labels judged with the question and the five passages.

| student 1 \ student 2 | S | C | I | D | X |
|---|---|---|---|---|---|
| S | 116 | 3 | 2 | 2 | 3 |
| C | 2 | 1 | 0 | 1 | 1 |
| I | 1 | 0 | 2 | 2 | 0 |
| D | 2 | 4 | 2 | 41 | 0 |
| X | 0 | 0 | 0 | 0 | 1 |

Positive specific agreement: S 0.939 (116 both, 15 one), C 0.154 (1 both, 11 one), I 0.364 (2 both, 7 one), D 0.863 (41 both, 13 one), X 0.333 (1 both, 4 one)

By pairing: hala x leen: 55/62, kappa 0.766; hala x maria: 54/62, kappa 0.761; leen x maria: 52/62, kappa 0.637

Disagreements decided: decided by hala: 10, decided by leen: 8, decided by maria: 7

Claim-splitting check: 177/186 both right, 9 one student says wrong, 0 both say wrong, kappa -0.01. When almost every split is judged right, kappa is near zero even with high agreement (the 'kappa paradox'); the counts are the useful figures.

## Natural set claims (stress test)

n = 107, agreement 93/107 (86.9%), kappa 0.724

| student 1 \ student 2 | S | C | I | D | X |
|---|---|---|---|---|---|
| S | 15 | 0 | 2 | 0 | 0 |
| C | 0 | 8 | 1 | 0 | 0 |
| I | 8 | 1 | 68 | 0 | 0 |
| D | 0 | 0 | 0 | 2 | 0 |
| X | 0 | 1 | 1 | 0 | 0 |

Positive specific agreement: S 0.75 (15 both, 10 one), C 0.842 (8 both, 3 one), I 0.913 (68 both, 13 one), D 1.0 (2 both, 0 one), X 0.0 (0 both, 2 one)

By pairing: hala x leen: 30/36, kappa 0.576; hala x maria: 32/35, kappa 0.796; leen x maria: 31/36, kappa 0.756

Disagreements decided: decided by hala: 5, decided by maria: 6, decided by leen: 3

Claim-splitting check: 0/0 both right, 0 one student says wrong, 0 both say wrong, kappa None. When almost every split is judged right, kappa is near zero even with high agreement (the 'kappa paradox'); the counts are the useful figures.

## Benchmark C claims that needed labels

n = 121, agreement 103/121 (85.1%), kappa 0.411

The other 75 claims kept a label they already had (Benchmark B claims, or Benchmark A pair labels made against one passage): see data/audit/c_lineage.csv.

| student 1 \ student 2 | S | C | I |
|---|---|---|---|
| S | 95 | 1 | 10 |
| C | 0 | 1 | 1 |
| I | 6 | 0 | 7 |

Positive specific agreement: S 0.918 (95 both, 17 one), C 0.5 (1 both, 2 one), I 0.452 (7 both, 17 one)

By pairing: hala x leen: 33/41, kappa 0.256; hala x maria: 34/40, kappa 0.33; leen x maria: 36/40, kappa 0.65

Disagreements decided: decided by maria: 8, decided by leen: 6, decided by hala: 4

## Citation check: right leaflet

n = 24, agreement 24/24 (100.0%), kappa 1.0

| student 1 \ student 2 | y | n |
|---|---|---|
| y | 24 | 0 |
| n | 0 | 0 |

Positive specific agreement: y 1.0 (24 both, 0 one)

By pairing: hala x leen: 24/24, kappa 1.0

Disagreements decided: none

## Citation check: right section

n = 24, agreement 22/24 (91.7%), kappa 0.455

| student 1 \ student 2 | y | n |
|---|---|---|
| y | 21 | 1 |
| n | 1 | 1 |

Positive specific agreement: y 0.955 (21 both, 2 one), n 0.5 (1 both, 2 one)

By pairing: hala x leen: 22/24, kappa 0.455

Disagreements decided: third student (maria): 2

## Citation check: passage supports the claim

n = 24, agreement 17/24 (70.8%), kappa 0.045

| student 1 \ student 2 | y | n |
|---|---|---|
| y | 16 | 3 |
| n | 4 | 1 |

Positive specific agreement: y 0.821 (16 both, 7 one), n 0.222 (1 both, 7 one)

By pairing: hala x leen: 17/24, kappa 0.045

Disagreements decided: third student (maria): 7
