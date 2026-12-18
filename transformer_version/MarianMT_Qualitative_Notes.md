# Qualitative notes on full held-out evaluation

Source · [Kaggle evaluation version 384747890](https://www.kaggle.com/code/alexanderdimmock/marianmt-full-held-out-evaluation?scriptVersionId=384747890)

## Prediction inspection

The first 24 rows of the saved shuffled test predictions were inspected as illustrative examples. This convenience sample is too small for error-rate estimates. The judgments below are provisional.

| Source | Observation |
|---|---|
| Who are you phoning now? | The tuned “Qui appelles-tu maintenant ?” is natural. The base “Qui téléphonez-vous maintenant ?” has a malformed interrogative. |
| Don't waste your time trying to convince Tom. | Both preserve the instruction. The base uses vous and the tuned model uses tu. The English does not specify register. |
| Take the elevator three floors down to the conference room. | Both outputs say “l'ascenseur à trois étages,” which can suggest an elevator with three floors and loses the downward direction. |
| She is busy cooking dinner. | The tuned “Elle est occupée à préparer le dîner” is natural. The base “cuisiner le dîner” is understandable. |
| Long-term interest rates have surged. | Both use “ont augmenté,” which weakens the intensity of “surged.” |
| Enjoy your holidays. | The base explicitly mentions vacances. The tuned “Bon séjour !” is natural in some contexts and narrows the meaning to a stay. |
| They're still kissing. | Both preserve the ongoing action with different phrasing. |

## Challenge review

The accompanying `MarianMT_Provisional_Challenge_Review.csv` records the assistant's initial blinded property judgments and the model identities revealed afterward. The original translations and properties are in `full_evaluation/challenge/review.csv` in the Kaggle output. The CSV here is an assessment overlay keyed by id.

Pass means the specified property was preserved. Fail indicates an observed problem with that property or a relevant grammatical error. Uncertain marks ambiguous evidence. Review the labels independently before treating them as human annotations. The 16 prompts are too few and too deliberately selected for reliable comparisons of grammatical competence.

## Next steps

- Independently check the challenge labels with the matching original review sheet.
- For quantitative error analysis, sample a larger random or stratified set and use a defined rubric with independent raters.
- Keep the held-out results fixed when choosing any future training changes.
