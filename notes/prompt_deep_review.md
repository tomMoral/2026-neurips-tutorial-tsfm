# REVIEW.md: <subject>

*<project or talk>, <people and teams>, compiled <month year>.*

> **How to use this file.** Fill the brief below, then run the search as
> described in "How to conduct the review". Replace this instruction block
> and the guidance in each section with the review itself. The result is
> one self-contained `REVIEW.md`, plus a folder of research notes.

## Brief (fill before searching)

- **Context**: who the review is for, the partners, the data available.
- **Goal**: the question the review must answer, in one or two sentences.
- **Hypothesis**: what we expect to find. The review tests it, it does not
  assume it. Say what would contradict it.
- **Topics that must be covered**: a short numbered list.
- **Our own work**: our papers, code and partners' papers, to place every
  finding against.
- **Constraints**: time window (for example 2024 to now), fields or regions
  in or out of scope.

Do not start the search until the brief is validated by the person who
asked for the review.

## How to conduct the review

**Stance.** Organize around questions and observations, not leaderboards.
We do not want another race on benchmarks. We want understanding: which
claims hold, which rest on evidence, which are conventions.

**Four parallel strands.** Run them independently, each with the full
brief and the names of our own work, so findings come back placed relative
to it.

1. **Methods in the field.** What the main approaches do, component by
   component. Which choices are backed by an ablation (cite the table or
   figure) and which only by a leaderboard position. Where approaches
   disagree, and whether a convergence is independent or borrowed within
   one lineage.
2. **The specific idea.** The precise mechanisms behind the topics of the
   brief, their variants, and the ablations that measure what each buys.
3. **The application domain.** What practice and evaluation show: the
   benchmarks, what they measure, their known flaws (leakage, overlap,
   author-run results). For clinical topics, search PubMed.
4. **Theory.** The results that explain or question the hypothesis. Say
   plainly which links are proven and which are inferences.

**Sources.** Primary sources first: papers (arXiv, journals, proceedings),
official code and configs, model or dataset cards, lab blogs. Read the
method and ablation sections, not only abstracts. Never cite a number you
did not see in the source.

**Notes.** Each strand writes `research_notes/<title>/<strand>.md` with,
per question: a one-line takeaway, cited findings (with arXiv id, DOI or
URL), inferences labelled as such, and gaps. Facts added by the requester
during the search go in a separate note marked as authoritative.

**Tags.** Mark **[preprint]** for work that is not peer-reviewed, and
**[check]** for any author, venue, id or number not confirmed on the
primary source.

**Writing.** One writer merges the strands into this file, in the
structure below. Plain prose, short sentences.

**Checks before delivering.**
- Our own work may be the closest precedent. Read section 4 before using
  the review.
- Published figures go stale (dataset sizes, model versions). Confirm the
  current ones with the people who hold them.
- Bibliography entries come from the primary source, never from summaries.
  Write an initial when a first name is unconfirmed.

## What this is

One paragraph: the thread of the argument and the bottom line.

## How references were checked

The sources searched, the date, and what the two tags mean.

## 1. Framing

The abstract structure of the problem, and the questions it raises.

## 2. Empirical observations

Each subsection title is an observation or a question, for example
"Where X was tried, it beat Y". Under each: the evidence, its source, and
whether it comes from an ablation, a benchmark or a claim.

## 3. Theory relevant to the hypothesis

Results, then inferences, each labelled.

## 4. In perspective with our own work

Our papers and our partners' papers, what each finding means for them,
and what our project adds.

## 5. Candidate questions

Ranked. Each one a controlled comparison that the evidence leaves open.
Split into core questions and side studies. (For a talk, replace this with
the candidate slides and the claim each one makes.)

## 6. References

Grouped by theme, each with arXiv id, DOI, PMID or URL, and its tags.
