"""Course grounding: everything an agent may say comes from the knowledge graph.

`CourseContext` gives agents the facts for a concept (description,
prerequisites, misconceptions, resources), builds multiple-choice items whose
wrong options are the concept's misconceptions, and checks generated text:

- `grounding_score` is the share of a text's content words that come from the
  course material (concept graph, misconceptions, resources) or a short list of
  ordinary classroom words. Text about something else scores low.
- `asserts_misconception` is True when a text states a misconception without
  any sign that it is being corrected ("not", "wrong", "mistake"...).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from module1_knowledge_graph.catalog import match_misconceptions
from module1_knowledge_graph.knowledge_graph import classify_resource, nodes, tokens
from shared.schema import CourseCatalog

CLASSROOM_WORDS = tokens(
    """let us look example step now remember question group try answer correct idea means here first
    next good think you we why because not never always class student everyone explain compare notice key
    point check hint work together right wrong mistake common careful see show tell your our each other
    other discuss before after start begin moving move on builds build quick challenge pick option one two
    three four letter which statement true false sure about part help ask again sorry maybe guess know
    understand confused clear clearer thanks thank yes no okay well done great hear someone else who has
    hasn spoken yet talk say said would could should will can did does do have had more less same different
    use using used then also only just still find found get got go goes going take takes taken give gives
    write draw trace calculate update pop table node edge cost start goal search frontier priority queue
    lowest highest best order list case cases problem problems minute minutes recap summary reported
    seen several students struggling time slot ta teaching assistant evaluator teacher please way instead
    reason reasons another everybody quiet hand raise listen point points important concept concepts
    own words through keeping mind keep showing place definition unclear falling may behind sorting nothing
    assessment exercise quiz need small speak tas in place recap first misconception"""
)
NEGATION_CUES = tokens(
    "not never no isn aren doesn don wrong mistake misconception incorrect false careful common myth "
    "actually instead rather however but trap"
) | {"isn", "doesn", "aren", "don", "t"}


@dataclass(frozen=True)
class QuizOption:
    letter: str
    text: str
    correct: bool
    misconception_id: str | None = None


@dataclass(frozen=True)
class QuizItem:
    concept_id: str
    stem: str
    options: tuple[QuizOption, ...]

    def option_for(self, correct: bool | None, misconception_id: str | None) -> QuizOption:
        """The option a student who answered this way would have picked."""
        if correct:
            return next(o for o in self.options if o.correct)
        if misconception_id is not None:
            for o in self.options:
                if o.misconception_id == misconception_id:
                    return o
        return next(o for o in self.options if not o.correct and o.misconception_id is None)

    def render(self) -> str:
        return self.stem + " " + "  ".join(f"({o.letter}) {o.text}" for o in self.options)


@dataclass
class ConceptFacts:
    concept_id: str
    name: str
    description: str
    prerequisites: list[tuple[str, str]]  # (id, name)
    misconceptions: dict[str, str]  # id -> statement
    examples: list[str] = field(default_factory=list)
    exercises: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def as_prompt(self) -> str:
        lines = [f"Concept: {self.name} ({self.concept_id})", f"Definition: {self.description}"]
        if self.prerequisites:
            lines.append("Builds on: " + ", ".join(n for _, n in self.prerequisites))
        for mid, text in self.misconceptions.items():
            lines.append(f"Known misconception [{mid}] (FALSE): {text}")
        for kind, items in (("Worked examples", self.examples), ("Exercises", self.exercises), ("Notes", self.notes)):
            if items:
                lines.append(f"{kind}: " + "; ".join(items))
        return "\n".join(lines)


# One plausible but wrong statement per concept, used when a concept has fewer
# misconceptions than the quiz has wrong options.
GENERIC_WRONG = "It is only used for sorting lists and has nothing to do with search."


def _lower_first(text: str) -> str:
    text = text.strip().rstrip(".")
    return text[:1].lower() + text[1:] if text else text


class CourseContext:
    def __init__(self, catalog: CourseCatalog) -> None:
        self.catalog = catalog
        self._facts: dict[str, ConceptFacts] = {}
        self._vocab: dict[str, set[str]] = {}
        course_vocab: set[str] = set()
        for c in catalog.concepts:
            node = nodes[c.id]
            by_kind: dict[str, list[str]] = {"examples": [], "exercises": [], "notes": []}
            for r in node.get("resources", []):
                by_kind[classify_resource(r)].append(r)
            facts = ConceptFacts(
                concept_id=c.id,
                name=c.name,
                description=node.get("description", c.name),
                prerequisites=[(p, self.catalog.concept(p).name) for p in c.prerequisites],
                misconceptions={m.id: m.description for m in catalog.misconceptions_for(c.id)},
                examples=by_kind["examples"],
                exercises=by_kind["exercises"],
                notes=by_kind["notes"],
            )
            self._facts[c.id] = facts
            words = tokens(" ".join([facts.name, facts.description, c.id.replace("_", " "), *node.get("resources", [])]))
            words |= tokens(" ".join(facts.misconceptions.values()))
            for paraphrases in node.get("misconception_paraphrases", {}).values():
                words |= tokens(" ".join(paraphrases))
            self._vocab[c.id] = words
            course_vocab |= words
        self._course_vocab = course_vocab

    # ------------------------------------------------------------------ facts
    def facts(self, concept_id: str) -> ConceptFacts:
        return self._facts[concept_id]

    def name(self, concept_id: str) -> str:
        return self._facts[concept_id].name

    def misconception_text(self, misconception_id: str) -> str:
        return _lower_first(self.catalog.misconception(misconception_id).description)

    def example(self, concept_id: str) -> str:
        f = self._facts[concept_id]
        return (f.examples or f.notes or f.exercises or [f"an example of {f.name}"])[0]

    def exercise(self, concept_id: str) -> str:
        f = self._facts[concept_id]
        return (f.exercises or f.examples or [f"a short exercise on {f.name}"])[0]

    # ------------------------------------------------------------------- quiz
    def quiz_item(
        self,
        concept_id: str,
        available_misconceptions: list[str] | None = None,
        n_distractors: int = 3,
        step: int = 0,
    ) -> QuizItem:
        """Multiple-choice item: the correct option is the definition, wrong options are misconceptions.

        The options match the simulator's answer model (`available_misconceptions`
        are the wrong options linked to misconceptions; the rest are generic).
        """
        f = self._facts[concept_id]
        ms = available_misconceptions if available_misconceptions is not None else list(f.misconceptions)
        wrong: list[tuple[str, str | None]] = [(self.catalog.misconception(m).description, m) for m in ms]
        if len(wrong) < n_distractors:
            wrong.append((GENERIC_WRONG, None))
        raw = [(f.description, True, None)] + [(t, False, m) for t, m in wrong]
        shift = step % len(raw)  # vary where the right answer sits
        raw = raw[shift:] + raw[:shift]
        letters = "ABCDEFG"
        options = tuple(QuizOption(letters[i], t, ok, m) for i, (t, ok, m) in enumerate(raw))
        return QuizItem(concept_id, f"Which statement about {f.name} is correct?", options)

    # -------------------------------------------------------------- grounding
    def grounding_score(self, text: str) -> float:
        words = tokens(text)
        if not words:
            return 0.0
        allowed = CLASSROOM_WORDS | self._course_vocab
        return len(words & allowed) / len(words)

    def mentions_concept(self, text: str, concept_id: str) -> bool:
        name_words = tokens(self._facts[concept_id].name) | tokens(concept_id.replace("_", " "))
        return bool(tokens(text) & name_words)

    def asserts_misconception(self, text: str, concept_ids: list[str] | None = None) -> list[str]:
        """Misconceptions the text states without signalling that they are wrong."""
        if tokens(text.replace("'", " ")) & NEGATION_CUES:
            return []
        # Quoting a correct definition, a concept name or a resource title is not a claim;
        # only check the rest of the text.
        rest = text
        quoted = [q for f in self._facts.values()
                  for q in (f.description.rstrip("."), f.name, *f.examples, *f.exercises, *f.notes)]
        for q in sorted(quoted, key=len, reverse=True):
            rest = re.sub(re.escape(q), " ", rest, flags=re.IGNORECASE)
        return [m for m, _ in match_misconceptions(rest, concept_ids)]

    def is_grounded(self, text: str, concept_id: str, min_score: float = 0.6) -> bool:
        return (
            self.grounding_score(text) >= min_score
            and not self.asserts_misconception(text, [concept_id])
        )
