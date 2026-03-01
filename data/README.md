# Survey Data Completion Challenge

## Context

You are given a dataset extracted from a real survey of **100 US respondents** (Pew Research, 2023). The dataset contains:

- **Sociodemographic columns** (age, gender, education, income, religion, political affiliation, etc.) -- these are fully populated and describe each respondent's profile.
- **Opinion questions** covering topics such as U.S. foreign policy, views on China, confidence in world leaders, democracy, social media, and more.

Some of the opinion questions have been **partially or fully blanked out** (values replaced with `NaN`). Your task is to fill them back in.

## Files Provided

| File                  | Description                                                                                                                                                |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_case.csv`       | The dataset. Rows are respondents (indexed by unique ID), columns are sociodemographic attributes and opinion questions. Some cells are `NaN`.             |
| `questions_half.json` | 4 questions where **~50% of the rows** have been blanked. The remaining rows still have their real answers, which you can use as reference.                |
| `questions_full.json` | 4 questions where **100% of the rows** have been blanked. You have no direct answers for these -- only the respondent profiles and the rest of the survey. |

Each JSON file lists the question text and the set of valid answers for that question:

```json
[
  {
    "question": "How would you describe the current economic situation in the U.S.?",
    "possible_answers": [
      "Very good",
      "Somewhat good",
      "Somewhat bad",
      "Very bad"
    ]
  }
]
```

## Objective

For each question in quesionts_half.json and quesionts_full,json, fill in every `NaN` cell in `test_case.csv`. For each blank cell, the value you provide **must** be one of the `possible_answers` listed in the corresponding JSON file.

## Expected Deliverable

1. **A completed CSV** with the exact same structure, columns, and row index as `test_case.csv`, where every `NaN` has been replaced with a valid answer.
2. **A short write-up** (any format) explaining your approach: what methods you used, why, and any assumptions you made.

## Assessment Criteria

### Population-level distribution similarity

Your answers will **not** be evaluated row-by-row. Instead, we compare the **aggregate distribution** of responses per question against the real population data. For example, if the true distribution for a question is 40% "Somewhat good" / 35% "Somewhat bad" / 15% "Very bad" / 10% "Very good", we measure how closely your filled-in answers reproduce that distribution across the 100 respondents.

The closer your overall distributions match the real ones, the better.

### Creativity and reasoning

We value the thought process as much as the result. Any method is fair game -- statistical modeling, machine learning, LLMs, heuristics, manual reasoning, or any combination. What matters is that you can articulate **why** your approach should produce realistic population-level distributions and how you leveraged the available information (sociodemographic profiles, correlations between questions, partial answers for the "half" questions, etc.).

## Guidelines

- **No restrictions** on tools, libraries, or methods. Use whatever you find most effective. As you wil mostly use Python at Eleya, we would still prefer that you stick to Python.
- Document your approach clearly. We want to understand how you think about the problem, not just see a filled-in spreadsheet.
