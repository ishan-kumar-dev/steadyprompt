"""Builds sample reports in design/pages, for checking how the design looks.

The runs come from the real engine. Only the model's replies are made up.
Run with: uv run python design/preview.py
"""

import asyncio
import json
import random
import tempfile
from pathlib import Path

from steadyprompt.models import Grader, PromptVersion, Run, Sample, Suite, TestCase
from steadyprompt.providers.base import Completion, Request
from steadyprompt.reporters.html import to_html
from steadyprompt.runner import run_comparison
from steadyprompt.store import Store

HERE = Path(__file__).parent
SEEDS = (20, 0)

OLD = """Sort the customer message into one category: billing, delivery, account or other.

If the customer is asking for money back, the category is always billing, even when
the reason is a late or damaged parcel.

Reply with only a JSON object such as {"category": "other"}.

Message: {{ message }}
"""
NEW = """You are a friendly support assistant. Sort the customer message into one category:
billing, delivery, account or other.

Reply with only a JSON object such as {"category": "other"}.

Message: {{ message }}
"""
MESSAGES = """
refund-request|billing|My parcel arrived broken. I want my money back.
angry-customer|delivery|THIRD time I am writing. Where is my order??
mixed-language|account|Hola, I cannot log in, mi contraseña no funciona.
charged-twice|billing|I was charged twice for my last order.
parcel-late|delivery|My parcel was due on Monday and has not arrived.
forgot-password|account|I forgot my password and cannot sign in.
invoice-copy|billing|Can you send me a copy of my March invoice?
wrong-address|delivery|I typed the wrong street. Can you change it before it ships?
close-account|account|Please close my account and delete my data.
opening-hours|other|Are you open on public holidays?
vat-number|billing|Please add our VAT number to the invoice.
tracking-stuck|delivery|Tracking has said "in transit" for eight days.
email-change|account|I need to change the email on my account.
job-question|other|Are you hiring in Leeds?
card-declined|billing|My card is declined but the bank says it is fine.
missing-item|delivery|One of the three items was not in the box.
two-factor|account|I lost the phone I use for sign-in codes.
press-request|other|I write for a newspaper and would like a quote.
discount-code|billing|The code SAVE10 did not come off the total.
left-with-neighbour|delivery|Which neighbour has my parcel?
""".strip().splitlines()
TOPICS = ("gift-card", "subscription", "return-label", "username", "bulk-order", "courier")
EXTRA = [
    f"{topic}-{kind}|{category}|I have a question about my {topic.replace('-', ' ')} ({kind})."
    for topic, category in zip(
        TOPICS, ("billing", "billing", "delivery", "account", "other", "delivery"), strict=True
    )
    for kind in ("short", "polite", "angry", "typos", "long-and-rambling")
]


class ScriptedModel:
    """Answers correctly at a set rate for each test, before and after the change."""

    def __init__(self, rates: dict[str, tuple[float, float]], seed: int) -> None:
        self._rates = rates
        self._random = random.Random(seed)  # noqa: S311 - made-up replies
        self._tests = {m.split("|")[2]: m.split("|")[:2] for m in MESSAGES + EXTRA}

    async def complete(self, request: Request) -> Completion:
        test_id, category = self._tests[request.prompt.split("Message: ")[1].strip()]
        after = request.prompt.startswith("You are")
        right = self._random.random() < self._rates.get(test_id, (0.96, 0.95))[after]
        wrong = "delivery" if category == "billing" else "other"
        text = json.dumps({"category": category if right else wrong})
        if after and not right and self._random.random() < 0.3:
            text = (
                "I'm so sorry to hear that! I'd be happy to help you with this today.\n\n"
                f'This looks like a {wrong} question:\n\n```json\n{{"category": "{wrong}"}}\n```'
            )
        cost = 0.00011
        return Completion(text=text, input_tokens=95, output_tokens=14, cost_usd=cost)


def compare(
    lines: list[str], rates: dict[str, tuple[float, float]], seed: int, budget: int | None = None
) -> tuple[Run, list[Sample]]:
    tests = tuple(
        TestCase(
            id=i,
            variables={"message": message},
            graders=(Grader(type="json_field", options={"path": "category", "equals": category}),),
        )
        for i, category, message in (line.split("|") for line in lines)
    )
    suite = Suite(name="support-triage", tests=tests, max_calls=budget)

    def version(template: str, source: str) -> PromptVersion:
        settings = {"max_tokens": 1024}
        return PromptVersion(
            template=template, model="claude-haiku-5-5", settings=settings, source=source
        )

    with tempfile.TemporaryDirectory() as folder, Store(Path(folder) / "runs.db") as store:
        run = asyncio.run(
            run_comparison(
                suite,
                version(OLD, "main (4c1f0aa)"),
                version(NEW, "working tree"),
                ScriptedModel(rates, seed),
                store=store,
            )
        )
        return run, store.samples(run.id)


def main() -> None:
    big = {
        "refund-request": (0.93, 0.5),
        "gift-card-angry": (0.9, 0.35),
        "return-label-typos": (0.95, 0.6),
        "mixed-language": (0.15, 0.97),
        "angry-customer": (0.85, 0.66),
    }
    small = {k: big[k] for k in ("refund-request", "mixed-language", "angry-customer")}
    # Seeds chosen so that the pages show every verdict.
    cases = {
        "regression": (MESSAGES, small, SEEDS[0], None),
        "all-clear": (MESSAGES, {}, 0, None),
        "mostly-unclear": (MESSAGES, {"angry-customer": (0.85, 0.7)}, 0, 560),
        "50-tests": (MESSAGES + EXTRA, big, SEEDS[1], None),
    }
    for name, (lines, rates, seed, budget) in cases.items():
        run, samples = compare(lines, rates, seed, budget)
        (HERE / "pages" / f"{name}.html").write_text(
            to_html(run, samples), encoding="utf-8", newline="\n"
        )


if __name__ == "__main__":
    main()
