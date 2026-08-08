#!/usr/bin/env python3
"""Adds bare-instruction prompts to tasks whose farmed examples all carry a document.

The farmed corpus inherits the shape of its benchmarks. Every summarization prompt is an XSum
passage behind a short instruction, so the embedding of a training example is dominated by the
article, not by the request. A user asking "Summarise this quarterly report in three bullet points"
sends no article at all, and lands nowhere near any of them — observed misrouting to tool-use.

The same shape problem affects extraction, which is the weakest task in the corpus and whose dolly
examples all carry their context inline.

These are authored rather than model-generated: a 1B model asked for prompt variations returns
paraphrases clustered around whatever phrasing it was seeded with, which is the opposite of the
coverage needed here. Provenance is recorded as `synthetic-instruction-v1` in sources.json so the
distinction survives.

Run:  python3 synthesize_instructions.py [--out benchmark-prompts.tsv]
"""

import argparse
import pathlib
import random

HERE = pathlib.Path(__file__).parent

# Held back from training so the fix is measured on phrasings the index never saw.
EVAL_FRACTION = 0.2

SUMMARIZATION = [
    "Summarise this quarterly report in three bullet points.",
    "Give me a TL;DR of the thread above.",
    "Condense the meeting notes into a paragraph.",
    "Write an executive summary of the attached document.",
    "What are the key takeaways from this article?",
    "Boil that down to two sentences.",
    "Summarise the last release's changelog for a non-technical audience.",
    "Can you shorten this email while keeping the ask?",
    "Give me the highlights of the incident report.",
    "Recap what we discussed in bullet form.",
    "Produce a one-paragraph abstract of the paper.",
    "Cut this down to under 100 words.",
    "Summarise the customer feedback from last quarter.",
    "What's the gist of the document I pasted?",
    "Turn these meeting minutes into action-oriented bullets.",
    "Give me a short digest of this week's support tickets.",
    "Summarise the pull request description for the release notes.",
    "Write a brief overview of the findings.",
    "Reduce this spec to its essential points.",
    "Sum up the argument the author is making.",
    "Give me a two-line summary suitable for a Slack message.",
    "Compress the transcript into the decisions that were made.",
    "Summarise this in plain English for a stakeholder.",
    "What happened in the outage, briefly?",
    "Draft a summary paragraph for the top of the report.",
    "Pull out the three most important points from the deck.",
    "Give me an abridged version of the policy document.",
    "Summarise the differences between the two proposals.",
    "Write a short synopsis of the chapter.",
    "Condense the research notes into something I can skim.",
    "Give me a quick rundown of the log file.",
    "Summarise the API changes since the last version.",
    "What's the short version?",
    "Provide a concise summary of the legal terms.",
    "Turn this long explanation into a single takeaway.",
    "Summarise the interview into themes.",
    "Give me the elevator-pitch version of this proposal.",
    "Shorten the announcement for the newsletter.",
    "Summarise the discussion so far for someone joining late.",
    "Write a digest of the conversation for the record.",
]

EXTRACTION = [
    "Pull out every email address from the text I pasted.",
    "Extract the invoice number and total from this receipt.",
    "List the dates mentioned in the document.",
    "Get me all the company names from that article.",
    "Extract the phone numbers into a comma-separated list.",
    "What are the action items and who owns each one?",
    "Find the version numbers referenced in the changelog.",
    "Extract the table of prices as JSON.",
    "List every URL in the page source.",
    "Pull the author and publication date from the citation.",
    "Extract the error codes from the stack trace.",
    "Give me the names and titles of everyone quoted.",
    "Parse the address into street, city and postcode.",
    "Extract the key-value pairs from that config block.",
    "List the dependencies declared in the manifest.",
    "Find the monetary amounts and what each one is for.",
    "Extract the ticket IDs referenced in the commit messages.",
    "Pull out the deadlines and their owners.",
    "Get the latitude and longitude from the description.",
    "Extract every acronym and expand it if the text defines it.",
]


def rows(task, prompts, rng):
    held = set(rng.sample(range(len(prompts)), max(1, int(len(prompts) * EVAL_FRACTION))))
    for index, prompt in enumerate(prompts):
        split = "eval" if index in held else "train"
        yield "%s\t%s\tsynthetic-instruction-v1\t%s" % (split, task, prompt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(HERE / "benchmark-prompts.tsv"))
    args = parser.parse_args()

    rng = random.Random(20260808)
    path = pathlib.Path(args.out)
    existing = path.read_text(encoding="utf-8").rstrip("\n").split("\n")

    seen = set()
    for line in existing:
        if line.strip() and not line.startswith("#"):
            seen.add(line.split("\t", 3)[3])

    added = []
    for task, prompts in (("summarization", SUMMARIZATION), ("extraction", EXTRACTION)):
        for row in rows(task, prompts, rng):
            prompt = row.split("\t", 3)[3]
            # The corpus drops any prompt appearing under more than one task; adding a duplicate
            # here would silently delete the farmed one too.
            if prompt in seen:
                print("  skipping duplicate:", prompt[:60])
                continue
            seen.add(prompt)
            added.append(row)

    path.write_text("\n".join(existing + added) + "\n", encoding="utf-8")
    print("added %d prompts (%d train, %d eval)" % (
        len(added),
        sum(1 for r in added if r.startswith("train")),
        sum(1 for r in added if r.startswith("eval"))))


if __name__ == "__main__":
    main()
