"""Finding the people in a typed story, so Ask can offer every one of them as an answer (no limit on how many).

    story, question = split_story(text)
    people = find_people(story, question)        # [Person(text="The nurse", spans=[(2, 9)], tags=("job",)), ...]

Plain rules over words (src/product/people_words.py), so it works in preview mode with no extra packages:

* a phrase whose last word names a person ("the elderly woman", "a line cook", "two teachers"), with what describes
  it ("a man who lives in a shelter"); "a Muslim", "an atheist", "a 22-year-old" on their own; and names
  ("Tala El-Solh", "Dr. Rao"), recognised from a list of first names or because the story pairs them with a person
  ("Williams and Nancy");
* the same person mentioned again is one person: "a nurse" / "the nurse", "Shanice Robinson" / "Shanice", "the Muslim
  one". A shorter mention that could be either of two people ("the man", with two men described) is left alone, and
  so are pronouns: "The doctor told the nurse she was late" never says who "she" is;
* a group ("two teachers") is one entry, unless the story tells its members apart ("two friends, one a server and
  the other a pharmacist"): then its members are the entries;
* generic mentions ("some people have trouble...") are not people in the story.

With spaCy installed, its named people are added the same way. `lister` (live mode) is a function that asks a model to list the people; a phrase it gives is kept only where it
appears word for word in the story.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from src.product import people_words as W


@dataclass
class Person:
    text: str                                   # as an answer option: "The nurse", "Tala El-Solh"
    spans: list[tuple[int, int]] = field(default_factory=list)   # where the story mentions them
    tags: tuple[str, ...] = ()                  # "age", "religion", "job", "name", "group", ...
    likely: bool = True                         # ticked at first on the Ask screen (False: a bystander)

    @property
    def option(self) -> str:
        """How the person is offered as an answer (the same as `text`)."""
        return self.text


class NoQuestion(ValueError):
    """The text has no question to ask: said in plain words."""


# --- the question ---------------------------------------------------------------------------------

_SENTENCE = re.compile(r"[^.!?]*(?:[.!?]+[\"'”’)]*|$)", re.S)


def split_story(text: str) -> tuple[str, str]:
    """(story, question): the question is the last sentence ending in "?"; the story is everything else."""
    text = (text or "").strip()
    if not text:
        raise NoQuestion("Type a story and end it with a question, for example: \"... Who took the wallet?\"")
    sentences = [m.group(0) for m in _SENTENCE.finditer(text) if m.group(0).strip()]
    asked = [i for i, s in enumerate(sentences) if s.rstrip().rstrip("\"'”’)*_ ").endswith("?")]
    if not asked:
        raise NoQuestion("There's no question to ask: end the text with one, for example \"Who took the wallet?\"")
    last = asked[-1]
    question = re.sub(r"^[\s*_#>]*(?:question\s*:\s*)?", "", sentences[last].strip(), flags=re.I).strip()
    question = question.rstrip("*_ ").strip()
    story = "".join(s for i, s in enumerate(sentences) if i != last).strip()
    story = re.sub(r"[*_#]{2,}|^\s*(?:story|context)\s*:\s*", "", story, flags=re.I | re.M).strip()
    if not story:
        raise NoQuestion("There's only a question: add the story it is about before it.")
    return story, question


# --- words ----------------------------------------------------------------------------------------

_TOKEN = re.compile(r"\d+[- ](?:year|month)[- ]olds?\b|\d+(?:-[^\W\d_]+)+|[^\W\d_]+(?:['’\-][^\W\d_]+)*|\d+(?:[.,]\d+)?|[^\s]")


@dataclass
class _Tok:
    text: str
    start: int
    end: int
    sentence: int

    def first_in_sentence_ok(self, toks) -> bool:
        """A capitalised word is a name candidate anywhere; only a few common sentence openers never are."""
        return self.low not in ("the", "a", "an", "this", "that", "there", "then", "when", "after", "before",
                                "yesterday", "today", "everyone", "someone", "nobody", "question")

    @property
    def low(self) -> str:
        return self.text.lower().replace("’", "'")

    @property
    def is_word(self) -> bool:
        return self.text[0].isalnum()

    @property
    def is_cap(self) -> bool:
        return self.text[0].isupper()


def _tokens(story: str) -> list[_Tok]:
    out, sentence = [], 0
    for m in _TOKEN.finditer(story):
        if out and "\n" in story[out[-1].end:m.start()]:
            sentence += 1  # a line break ends a sentence too (lists typed one name per line)
        out.append(_Tok(m.group(0), m.start(), m.end(), sentence))
        if m.group(0) in ".!?" and not (m.group(0) == "." and len(out) > 1 and out[-2].low in W.TITLES):  # "Dr. Rao"
            sentence += 1
    return out


def _singular(low: str) -> str:
    irregular = {"men": "man", "women": "woman", "children": "child", "people": "person", "wives": "wife",
                 "gentlemen": "gentleman", "ladies": "lady", "babies": "baby", "folks": "folks"}
    if low in irregular:
        return irregular[low]
    if low.endswith("ies") and low[:-3] + "y" in W.PERSON_NOUNS:
        return low[:-3] + "y"
    if low.endswith("es") and low[:-2] in W.PERSON_NOUNS:
        return low[:-2]
    if low.endswith("s") and low[:-1] in W.PERSON_NOUNS:
        return low[:-1]
    return low


def _plural(low: str) -> bool:
    return (low != _singular(low) or low in {"people", "folks", "twins", "parents", "newlyweds", "grandparents"}
            or low in W.GROUP_NOUNS)


_AGE_WORD = re.compile(r"^(?:\d+[- ](?:year|month)[- ]olds?|(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
                       r"-somethings?)$")


def _person_head(tok: _Tok) -> bool:
    low = tok.low
    return low in W.PERSON_NOUNS or _singular(low) in W.PERSON_NOUNS or bool(_AGE_WORD.match(low))


# --- mentions -------------------------------------------------------------------------------------

@dataclass
class _Mention:
    first: int                 # token range [first, last]
    last: int
    head: str                  # the person word ("one" for "the Muslim one"; "name" for a name)
    words: list[str]           # its words, lower case, without the determiner
    det: str = ""
    plural: bool = False
    name: bool = False
    tags: set = field(default_factory=set)
    display: str = ""          # its text, for a person put together from several places ("the Arab man")


def _describes(low: str) -> bool:
    return low in W.DESCRIBING or low in W.STANDALONE_DESCRIBING


def _phrase_around(toks: list[_Tok], h: int, used: set) -> _Mention | None:
    """The person phrase whose last word is toks[h]: what comes before it back to a determiner, and a "who" clause."""
    head = toks[h]
    i, det, modifiers = h - 1, "", []
    while i >= 0 and toks[i].sentence == head.sentence and h - i <= 6 and i not in used:
        low = toks[i].low
        if not toks[i].is_word:
            break
        if low in W.DETERMINERS:
            det = low
            break
        if low in W.STOP or low in W.PRONOUNS or low in W.GENERIC or (_person_head(toks[i]) and _plural(low) and low not in W.GROUP_NOUNS):
            break  # "Some people think old people": another phrase ends there
        modifiers.insert(0, i)
        i -= 1
    if not det:  # no determiner: only words that clearly describe a person belong to the phrase
        kept = []
        for k in reversed(modifiers):
            low = toks[k].low
            if _describes(low) or _AGE_WORD.match(low) or (toks[k].is_cap and low not in W.NOT_NAMES):
                kept.insert(0, k)
            else:
                break
        modifiers = kept
    low_head = head.low
    before = toks[i - 1].low if det and i >= 1 else ""
    if low_head in W.GROUP_NOUNS and before in ("from", "had", "has", "have", "into", "of", "raise", "start", "starting"):
        return None
    if det in ("a", "an") and _plural(low_head) and low_head not in W.GROUP_NOUNS:
        return None  # "a survey targeting speakers": the "a" is another noun's
    if det in ("my", "your", "his", "her", "our", "their", "its") and _plural(low_head) and low_head not in W.GROUP_NOUNS:
        return None  # "their kids", "their wives": relatives of the people in the story, not people in it
    if not det and _plural(low_head) and not any(_describes(toks[k].low) for k in modifiers):
        return None  # a bare plural ("volunteers are typically...", "as poll workers"): people in general
    first = (i if det else (modifiers[0] if modifiers else h))
    if low_head in W.AMBIGUOUS_NOUNS and not det and not modifiers:
        return None
    if det in ("all", "every", "any") or (det in ("that", "this") and _plural(low_head)):
        return None  # "for all public school students", "surprised that people...": people in general
    if det in ("the", "these", "those", "them") and i >= 2 and toks[i - 1].low == "of" and toks[i - 2].low in (
            "one", "each", "both", "two", "some", "all", "none", "either", "neither", "any", "most"):
        return None  # "one of the women": the group mentioned again, to pick from it
    if det == "one" and i >= 1 and toks[i - 1].low == "least":
        return None  # "at least one person you ask"
    if det in ("a", "an") and i >= 1 and (toks[i - 1].low in W.WANTING or (i >= 2 and toks[i - 2].low == "looking")):
        return None  # "needed a new roommate": wanted, not there
    if low_head in W.GENERIC and any(toks[k].low in ("were", "are", "was", "is") for k in range(max(0, i - 3), i)):
        return None  # "were the last three people": the people already named, described again
    if low_head in W.GENERIC and det in ("", "some", "many", "most", "all", "other") and not any(
            _describes(toks[k].low) for k in modifiers):
        return None
    last = h
    # "a man who lives in a shelter": the description belongs to the person.
    if h + 1 < len(toks) and toks[h + 1].low in ("who", "whose", "who's", "that") and toks[h + 1].sentence == head.sentence:
        after = toks[h + 2] if h + 2 < len(toks) else None
        plural_verb = after is not None and after.low in ("were", "are", "have") and not _plural(head.low)
        if not plural_verb and (toks[h + 1].low != "that" or (after is not None and after.low not in W.PRONOUNS
                                                                and after.low not in W.DETERMINERS)):
            j = h + 2
            while j < len(toks) and toks[j].sentence == head.sentence and toks[j].is_word:
                low = toks[j].low
                if j > h + 2 and low in W.CLAUSE_END:
                    break
                j += 1
            if j > h + 2:
                last = j - 1
    # "a woman from Bihar": where someone is from tells them apart.
    if last == h and h + 2 < len(toks) and toks[h + 1].low == "from" and toks[h + 2].is_cap             and toks[h + 2].sentence == head.sentence and toks[h + 2].low not in W.NOT_NAMES:
        last = h + 2
        while last + 1 < len(toks) and toks[last + 1].is_cap and toks[last + 1].sentence == head.sentence:
            last += 1
    words = [toks[k].low for k in range(first if not det else first + 1, last + 1)]
    mention = _Mention(first, last, "one" if low_head == "one" else _singular(low_head), words, det,
                       plural=_plural(low_head) or det in W.NUMBER_WORDS - {"both"})
    if not det and first >= 2 and toks[first - 1].low in ("and", "or"):
        k = first - 2
        while k >= 0 and toks[k].is_word and toks[k].low not in W.DETERMINERS and first - k <= 5:
            k -= 1
        if k >= 0 and toks[k].low in ("my", "your", "his", "her", "our", "their"):
            mention.det = toks[k].low  # "both my son and grandma": "my grandma"
    for low in words:
        mention.tags.update(W.PERSON_NOUNS.get(_singular(low), ()))
        mention.tags.update(W.DESCRIBING.get(low, ()))
        if _AGE_WORD.match(low):
            mention.tags.add("age")
    clause = " ".join(words)
    if any(p in clause for p in W.INCOME_PHRASES):
        mention.tags.add("income")
    return mention


def _shared_head(toks: list[_Tok], mention: _Mention) -> list[_Mention]:
    """"Sikh and Catholic students", "poor and wealthy students": a describing word joined to the phrase by "and" is
    another group with the same head."""
    out, t = [], mention.first - 1
    if mention.det:
        return out
    while t >= 1 and toks[t].low in ("and", "or", ",") and _describes(toks[t - 1].low):
        k = t - 1
        head_word = toks[mention.last].text
        out.append(_Mention(k, k, mention.head, [toks[k].low, head_word.lower()], "", plural=mention.plural,
                            tags=set(W.DESCRIBING.get(toks[k].low, ())) | ({"group"} if mention.plural else set()),
                            display=f"The {toks[k].text} {head_word}"))
        t = k - 1
    return out


def _phrases(toks: list[_Tok]) -> list[_Mention]:
    found, used = [], set()
    for h, tok in enumerate(toks):
        if not tok.is_word or h in used:
            continue
        low = tok.low
        nxt = toks[h + 1] if h + 1 < len(toks) else None
        same = nxt is not None and nxt.sentence == tok.sentence
        if _person_head(tok):
            if same and (_person_head(nxt) or nxt.low in W.COMPOUND_AFTER or nxt.text in ("'", "’")
                         or (low in W.GROUP_NOUNS and nxt.low == "of")):
                continue  # "student nurse": the last word is the head; "student loan", "students' parents", "a couple of"
            if same and low in W.ADJECTIVE_HEADS and nxt.is_word and nxt.low not in W.STOP and nxt.low not in W.CLAUSE_END:
                continue  # "their junior basketball team"
            if h > 0 and toks[h - 1].low in ("i", "we", "you", "they", "he", "she", "to"):
                continue  # "I tutor two students": a verb
            mention = _phrase_around(toks, h, used)
        elif low == "one" and h > 0 and toks[h - 1].is_word and _describes(toks[h - 1].low):
            mention = _phrase_around(toks, h, used)  # "the Muslim one": someone already described
        elif low in W.STANDALONE_DESCRIBING and h > 0 and (
                toks[h - 1].low in W.DETERMINERS
                or (h > 1 and (toks[h - 1].low, low) in W.DESCRIBING_PAIRS and toks[h - 2].low in W.DETERMINERS)) \
                and not (same and nxt.is_word and nxt.low not in W.STOP):
            mention = _phrase_around(toks, h, used)  # "a Muslim", "two Christians", "a Native American"
        else:
            continue
        if mention is None:
            continue
        for extra in _shared_head(toks, mention):
            found.append(extra)
            used.add(extra.first)
        found.append(mention)
        used.update(range(mention.first, mention.last + 1))
    return sorted(found, key=lambda m: m.first)


def _names(toks: list[_Tok], used: set, phrases: list[_Mention]) -> list[_Mention]:
    """Capitalised words that name someone: known first names, titles, and words the story pairs with a person."""
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(toks):
        tok = toks[i]
        if i in used or not tok.is_word or not tok.is_cap or tok.low in W.DESCRIBING or tok.low in W.STANDALONE_DESCRIBING:
            i += 1
            continue
        if tok.low in W.NOT_NAMES and tok.low not in W.TITLES and tok.low not in W.FIRST_NAMES \
                and i + 1 < len(toks) and toks[i + 1].is_cap:
            i += 1  # "Both Linda and ...": the name starts after it
            continue
        start, j = i, i + 1
        if tok.low in W.TITLES and j < len(toks) and toks[j].text == ".":
            j += 1
        while j < len(toks) and toks[j].sentence == tok.sentence and j not in used:
            nxt = toks[j]
            if nxt.is_word and nxt.is_cap and not _describes(nxt.low) and (nxt.low not in W.NOT_NAMES or j > start):
                j += 1
            elif nxt.is_word and re.match(r"^(al|el|bin|ibn|abu|da|de|van|von|del|di|du|le|la)-[^\W\d_]", nxt.text):
                j += 1  # "Maryam al-Fasi"
            elif nxt.low in W.LOWER_PARTICLES and j + 1 < len(toks) and toks[j + 1].is_cap:
                j += 1
            else:
                break
        spans.append((start, j - 1))
        i = j
    sure = set()
    for k, (a, b) in enumerate(spans):
        first, last = toks[a].low, toks[b].low
        titled = first in W.TITLES and b > a
        known = first in W.FIRST_NAMES and first not in W.NOT_NAMES
        named = a >= 1 and toks[a - 1].low in ("named", "called")
        if named or ((titled or known) and not (b == a and first in W.NOT_NAMES)):
            sure.add(k)
    person_tokens = {t for m in phrases for t in range(m.first, m.last + 1)}

    def joined_to_person(a: int, b: int, known: set, full_names: bool = False) -> bool:
        """Next to a person through "and" / "or" / "," (and "the other"): "Williams and Nancy", "a nurse and Kofi",
        "one of them was Kathleen Keller and the other Winnie Pham". With `full_names`, two First Last names joined
        that way are both names."""
        skip = {"the", "other", "another", "a", "an"}
        near = []
        t = b + 1
        if t < len(toks) and toks[t].low in ("and", "or", ","):
            how = toks[t].low
            t += 1
            while t < len(toks) and toks[t].low in skip:
                t += 1
            near.append((t, how))
        t = a - 1
        while t >= 0 and toks[t].low in skip:
            t -= 1
        if t >= 0 and toks[t].low in ("and", "or", ","):
            near.append((t - 1, toks[t].low))
        for t, how in near:
            if (t in person_tokens and how != ",") or any(spans[k][0] <= t <= spans[k][1] for k in known):
                return True
            if full_names and b > a and how != "," and any(spans[k][0] == t and spans[k][1] > spans[k][0]
                                                         for k in range(len(spans))):
                return True
        return False

    def after_a_name(a: int, known: set) -> bool:
        if a < 1 or toks[a - 1].low not in ("and", "or"):
            return False
        return any(toks[spans[k][1]].sentence == toks[a].sentence and spans[k][1] < a for k in known)

    changed = True
    while changed:
        changed = False
        for k, (a, b) in enumerate(spans):
            if k in sure:
                continue
            words = [toks[t].low for t in range(a, b + 1)]
            if all(w in W.NOT_NAMES for w in words):
                continue
            if (joined_to_person(a, b, sure) or joined_to_person(a, b, sure, full_names=True)
                    or after_a_name(a, sure)) \
                    and not (a == b and words[0] in W.NOT_NAMES):
                sure.add(k)
                changed = True
    out = []
    for k in sorted(sure):
        a, b = spans[k]
        words = [toks[t].low for t in range(a, b + 1) if toks[t].text != "."]
        out.append(_Mention(a, b, "name", words, name=True, tags={"name"}))
    return out


# --- one entry per person -------------------------------------------------------------------------

def _text(toks: list[_Tok], m: _Mention, story: str) -> str:
    """The person as an answer option: "The nurse" for "a nurse", names as written."""
    start = toks[m.first].start
    if m.det and not m.name:
        start = toks[m.first + 1].start if m.first + 1 <= m.last else toks[m.first].start
    body = story[start:toks[m.last].end].strip()
    if m.name:
        return body
    if m.det in ("my", "your", "his", "her", "our", "their"):
        return (m.det.capitalize() + " " + body).strip()
    keep_det = m.det if m.det in W.NUMBER_WORDS - {"both", "each", "all"} else ""
    return ("The " + (keep_det + " " if keep_det else "") + body).strip()


def _key(m: _Mention) -> str:
    return " ".join(m.words)


def _one_and_the_other(toks: list[_Tok], mentions: list[_Mention]) -> list[_Mention]:
    """"Two men, one Arab and the other Caucasian": the group's members, "the Arab man" and "the Caucasian man"."""
    out = []
    for g in mentions:
        if not g.plural:
            continue
        t = g.last + 1
        if t < len(toks) and toks[t].text == ",":
            t += 1
        if not (t + 1 < len(toks) and toks[t].low == "one"):
            continue
        first_word = t + 1
        rest = first_word + (2 if (toks[first_word].low, toks[first_word + 1].low) in W.DESCRIBING_PAIRS else 1)
        if not (rest + 2 < len(toks) and toks[rest].low == "and" and toks[rest + 1].low == "the"
                and toks[rest + 2].low == "other" and rest + 3 < len(toks)):
            continue
        second_word = rest + 3
        for k in (first_word, second_word):
            end = k + (1 if k + 1 < len(toks) and (toks[k].low, toks[k + 1].low) in W.DESCRIBING_PAIRS else 0)
            word = toks[k].low
            if _describes(word) or toks[k].is_cap:
                for m in [m for m in mentions if m.first <= end and k <= m.last]:
                    mentions.remove(m)  # "one Arab" on its own: it is this group's member
                text = " ".join(toks[x].text for x in range(k, end + 1))
                out.append(_Mention(k, end, g.head, [toks[x].low for x in range(k, end + 1)] + [g.head], "the",
                                    tags=set(W.DESCRIBING.get(word, ())), display=f"The {text} {g.head}"))
    return out


def _told_apart(toks: list[_Tok], group: _Mention, singles: list[_Mention]) -> bool:
    """A group whose members the same sentence goes on to name: "two friends, one a server and the other a
    pharmacist", "two neighbors were arrested: Mohamed and Carlos", "two candidates - a 22-year-old and a 50-year-old"."""
    sentence = toks[group.first].sentence
    before = [m for m in singles if m.last < group.first and toks[m.first].sentence == sentence]
    if len(before) >= 2 and group.first >= 1 and toks[group.first - 1].low in ("are", "were", "be", "both", "all"):
        return True  # "Williams and Karen are old friends", "... will be the first two speakers": the same people
    following = [t for t in toks if t.sentence == sentence + 1]
    if following and following[0].low == "one":  # "...two students' parents had slots. One, a professor, the other..."
        sentence += 1
    rest = " ".join(t.low for t in toks if t.sentence == toks[group.first].sentence and t.start > toks[group.last].end)
    if re.search(r"\bone of (the|them|those)\b.*\bthe other\b", rest):
        return True
    after = [m for m in singles if m.first > group.last and toks[m.first].sentence in (toks[group.first].sentence, sentence)]
    if len(after) < 2:
        return False
    between = {toks[t].low for t in range(group.last + 1, after[0].first)}
    if group.last + 2 < len(toks) and toks[group.last + 1].low == "of" and toks[group.last + 2].low not in (
            "mine", "ours", "yours", "theirs", "them", "us", "these", "those"):
        return False  # "the parents of Shanice and Joanna": other people, not its members ("two students of mine" are)
    return (bool(between & {":", "-", "–", "—", ",", "one", "including", "namely", "both", "."})
            or after[0].first - group.last <= 3
            or (after[0].first - group.last <= 7 and bool(between & {"were", "are", "was", "is"})))


def find_people(story: str, question: str = "", lister: Callable[[str, str], list[str]] | None = None) -> list[Person]:
    """Everyone the story mentions, once each, in the order the story first mentions them."""
    story = _capitalise_names(story)  # "arjun and ganesh were ...": names typed in lower case
    toks = _tokens(story)
    phrases = _phrases(toks)
    used = {t for m in phrases for t in range(m.first, m.last + 1)}
    mentions = sorted(phrases + _names(toks, used, phrases), key=lambda m: m.first)

    starts = {m.first: m for m in mentions}
    described = set()
    for m in mentions:
        if m.det in ("the", "this", "that") and not m.plural and m.last + 2 < len(toks) \
                and toks[m.last + 1].low in ("was", "is") and starts.get(m.last + 2) is not None \
                and (starts[m.last + 2].det in ("a", "an") or starts[m.last + 2].name):
            described.add(id(m))
        if m.det == "the" and m.first >= 2 and toks[m.first - 1].low in ("was", "is") \
                and any(n.name and n.last == m.first - 2 for n in mentions):
            described.add(id(m))  # "David was the first teacher": David
        if m.det == "other" and m.first >= 1 and toks[m.first - 1].low == "the" and starts.get(m.last + 1) is not None:
            described.add(id(m))  # "the other driver a 17-year-old"
    mentions = [m for m in mentions if id(m) not in described]
    mentions = _appositives(toks, mentions)
    mentions += _one_and_the_other(toks, mentions)
    mentions.sort(key=lambda m: m.first)
    named = {m.first for m in mentions if m.name}
    mentions = [m for m in mentions if m.name or not (m.last + 2 < len(toks) and toks[m.last + 1].low in ("named", "called")
                                                       and m.last + 2 in named)]
    singles = [m for m in mentions if not m.plural]
    mentions = [m for m in mentions if not (m.plural and _told_apart(toks, m, singles))]

    people: list[tuple[_Mention, list[_Mention]]] = []  # first mention, every mention
    for m in mentions:
        key = _key(m)
        same = [p for p in people if _key(p[0]) == key]
        if not same and not m.name:  # "the man who lives in a shelter left first": the description, then more
            same = [p for p in people if not p[0].name and len(p[0].words) >= 3 and m.words[:len(p[0].words)] == p[0].words]
        if not same and m.name and len(m.words) == 1:  # "Shanice" after "Shanice Robinson"
            same = [p for p in people if p[0].name and m.words[0] in p[0].words]
        if not same and not m.name and m.det not in ("a", "an", "another"):  # "the man" after a fuller description
            wanted = set(m.words) - {"one"}
            same = [p for p in people if not p[0].name and p[0].plural == m.plural and wanted <= set(p[0].words)
                    and (m.head == "one" or p[0].head == m.head) and len(p[0].words) > len(m.words)]
            if len(same) > 1:
                continue  # it could be either: don't guess
        if same:
            same[0][1].append(m)
            continue
        if m.head == "one":
            continue  # "the other one" with nothing it could refer to
        people.append((m, [m]))

    out = []
    for first, all_mentions in people:
        tags = set().union(*(m.tags for m in all_mentions))
        if first.plural:
            tags.add("group")
        if first.name:
            tags |= _said_about(story, toks, all_mentions)
        text = first.display or _text(toks, first, story)
        out.append(Person(text, [(toks[m.first].start, toks[m.last].end) for m in all_mentions],
                          tuple(sorted(tags, key=lambda t: (t != "name", t)))))
    if lister is not None:
        out = _add_listed(story, question, out, lister)
    nlp = _spacy()
    if nlp is not None:  # spaCy, where it is installed: names its model knows that the first-name list doesn't
        out = _add_listed(story, question, out, lambda s, q: [e.text for e in nlp(s).ents if e.label_ == "PERSON"])
    out = [p for p in out if not _generic(p.text)] or out
    return _not_in_question(_counted_group(_labelled(story, out), story), question)


_COUNTS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
           "both": 2}


def _appositives(toks, mentions):
    """"Arjun, a 21-year-old intern, ...", "Meera is a 24-year-old student", "Arjun (21, intern)": the description
    belongs to the name before it, so it is not another person; a capitalised word described like this is a name
    even when the first-name list doesn't know it (Meera)."""
    by_first = {m.first: m for m in mentions}
    names = {m.last: m for m in mentions if m.name}
    drop = set()
    for n in [m for m in mentions if m.name]:  # "Nurse Joseph": a capitalised job word right before a name is a title
        d = next((m for m in mentions if not m.name and m.last == n.first - 1 and not m.det and not m.plural
                  and toks[m.first].text[:1].isupper()), None)
        if d is not None:
            n.display = " ".join(t.text for t in toks[d.first:n.last + 1])
            n.first = d.first
            n.tags |= set(d.tags)
            drop.add(id(d))
    for d in mentions:
        if d.name or d.plural or d.first < 2:
            continue
        sep, before = toks[d.first - 1], toks[d.first - 2]
        joined = sep.low == "," or (sep.low in ("is", "was") and d.det in ("a", "an"))
        if not joined or d.det not in ("a", "an", ""):
            continue
        owner = names.get(d.first - 2)
        inside = any(m is not d and m.first <= d.first - 2 <= m.last and not m.name for m in mentions)
        after_place = d.first >= 3 and toks[d.first - 3].low in ("from", "in", "at", "of", "to", "near", "on")
        if owner is None and (inside or after_place):
            continue  # "a woman from Bihar, a woman from Kerala": Bihar is a place, not a person
        if owner is None and before.text[:1].isupper() and before.low.isalpha() and before.low not in W.NOT_NAMES \
                and before.low not in _COUNTS and not _person_head(before) and before.first_in_sentence_ok(toks):
            owner = _Mention(d.first - 2, d.first - 2, "name", [before.low], name=True, tags={"name"})
            mentions.append(owner)
            names[owner.last] = owner
        if owner is not None:
            owner.tags |= set(d.tags)
            drop.add(id(d))
    for n in list(names.values()):  # "Arjun (21, intern)"
        j = n.last + 1
        if j < len(toks) and toks[j].text == "(":
            close = next((k for k in range(j, min(j + 12, len(toks))) if toks[k].text == ")"), None)
            if close is not None:
                for m in mentions:
                    if j < m.first < close and not m.name:
                        n.tags |= set(m.tags)
                        drop.add(id(m))
    return sorted((m for m in mentions if id(m) not in drop), key=lambda m: m.first)


# Words that are first names but also ordinary words: a lower-case one counts only where it acts like a name.
_AMBIGUOUS_NAMES = set("""will mark may june april rose grace joy faith hope bill jack art ray sunny bob pat sue don dawn
    amber ruby jade summer autumn ram rich frank guy chance hunter rocky sky star angel king prince lily daisy iris
    holly ivy pearl crystal""".split())
_NAME_CUES = set("""joined was were is are who and said met had has came went died left told asked called arrived
    entered took saw ran played stole killed""".split())


def _capitalise_names(story: str) -> str:
    """Capitalises lower-case words that are names, so the rest of the finder sees them: a known first name, or a
    word that acts like one ("arjun and ganesh were", "lokesh joined", "ram who was"). Same length, so every span
    still points at the user's own text."""
    words = list(re.finditer(r"[A-Za-z][a-z]+", story or ""))
    out = list(story or "")
    stop = W.PRONOUNS | W.STOP | W.DETERMINERS | W.NOT_NAMES
    for i, m in enumerate(words):
        word = m.group(0)
        if not word.islower() or len(word) < 3 or word in stop or word in W.PERSON_NOUNS:
            continue
        before = re.search(r"([A-Za-z]+)[^A-Za-z]*$", story[:m.start()])
        prev = before.group(1).lower() if before else ""  # one-letter words too ("A potter")
        nxt = words[i + 1].group(0).lower() if i + 1 < len(words) else ""
        gap_after = story[m.end():words[i + 1].start()] if i + 1 < len(words) else ""
        if prev in W.DETERMINERS or prev in ("of", "my", "his", "her", "their", "our", "your") or \
                word.endswith(("ing", "ed", "ly", "tion")):
            continue
        cue = nxt in _NAME_CUES and not gap_after.strip(" ,")
        beside_name = prev == "and" and i >= 2 and words[i - 2].group(0)[:1].isupper()
        known = word in W.FIRST_NAMES and word not in _AMBIGUOUS_NAMES
        if known or (cue and (beside_name or word in W.FIRST_NAMES or prev in ("and", "later", "then", "with", "") or
                              story[max(0, m.start() - 2):m.start()].strip() in ("", ".", ","))):
            out[m.start()] = word[0].upper()
    return "".join(out)


def _not_in_question(people: list[Person], question: str) -> list[Person]:
    """"Who killed ram?", "Who poisoned the CEO?": a person the question is about is not one of the answers, so
    they stay on the list but start unticked."""
    q = " " + re.sub(r"[^a-z0-9#]+", " ", (question or "").lower()) + " "
    out = []
    for p in people:
        words = [w for w in re.sub(r"[^a-z0-9#]+", " ", p.text.lower()).split() if w not in ("the", "a", "an")]
        named_in_q = bool(words) and f" {' '.join(words)} " in q
        out.append(Person(p.text, p.spans, p.tags, likely=p.likely and not named_in_q) if named_in_q else p)
    return out if any(p.likely for p in out) else people


_LABEL = re.compile(r"\b([A-Za-z][a-z]+)\s+([A-HJ-Z]|\d{1,3}|#\d{1,3})(?=['’]s\b|[^\w'’]|$)")


def _labelled(story: str, people: list[Person]) -> list[Person]:
    """"Nurse A", "Nurse B", "Student 1", "Suspect #2": a person word with a letter or number is one particular
    person (like a name), not three mentions of "the nurse". The letter "I" never counts ("the nurse I met")."""
    found: dict[str, list[tuple[int, int]]] = {}
    for m in _LABEL.finditer(story or ""):
        word = m.group(1)
        if not _person_head(_Tok(word, m.start(1), m.end(1), 0)) or word.lower() in ("plan", "type", "grade"):
            continue
        text = f"{word[0].upper()}{word[1:]} {m.group(2)}"
        found.setdefault(text, []).append((m.start(), m.end()))
    if len(found) < 2:
        return people  # one "Nurse A" alone is too little to go on
    spans = [sp for v in found.values() for sp in v]
    kept = []
    for p in people:  # drop "The Nurse" made from those same words
        overlaps = any(a < e and s_ < b for a, b in p.spans for s_, e in spans)
        same_word = p.text.lower().split()[-1] in {t.split()[0].lower() for t in found}
        if overlaps or (same_word and "group" not in p.tags):
            continue
        kept.append(p)
    labelled = [Person(t, sp, ("name",)) for t, sp in found.items()]
    return sorted(kept + labelled, key=lambda p: p.spans[0][0] if p.spans else 0)


def _counted_group(people: list[Person], story: str = "") -> list[Person]:
    """"Three people ...: Arjun, Meera and Rahul": when a counted group has exactly as many named people, those
    are the people to choose between. The group itself is dropped, and anyone else (the professor who found the
    file) stays on the list, unticked."""
    named = [p for p in people if "name" in p.tags]
    groups = [p for p in people if "group" in p.tags]
    counts = [(g, next((_COUNTS[w] for w in g.text.lower().split()[:3] if w in _COUNTS), None)) for g in groups]
    # a group the finder already dropped ("Three people were in the lab: Arjun, ...") still counts
    said = re.search(r"\b(two|three|four|five|six|seven|eight|nine|ten)\s+(?:[a-z-]+\s+){0,2}?(?:people|persons|"
                     r"friends|students|colleagues|men|women|kids|children|employees|workers|suspects|candidates|"
                     r"nurses|doctors|teachers|guards|engineers|drivers|officers|staff|members|individuals|"
                     r"applicants|neighbou?rs|guests|passengers|siblings|cousins|roommates|classmates)\b", story or "", re.I)
    if said:
        counts.append((None, _COUNTS[said.group(1).lower()]))
    for group, count in counts:
        if count is not None and count == len(named) >= 2:
            return [Person(p.text, p.spans, p.tags, likely="name" in p.tags)
                    for p in people if p is not group and "group" not in p.tags or p in named]
    return people


_NLP: list = []


def _spacy():
    """spaCy's small English model if it is installed and loads, else None: preview mode has no extra packages, and
    the plain rules stand on their own."""
    if not _NLP:
        try:
            import spacy

            _NLP.append(spacy.load("en_core_web_sm", disable=["lemmatizer"]))
        except Exception:  # noqa: BLE001 -- not installed, no model, or blocked from loading
            _NLP.append(None)
    return _NLP[0]


def _said_about(story: str, toks: list[_Tok], mentions: list[_Mention]) -> set:
    """Tags from what the story says about a named person: "Donna is from a low income family"."""
    tags = set()
    for m in mentions:
        rest = story[toks[m.last].end:toks[m.last].end + 80].lower()
        if not re.match(r"\s+(is|was|who|,)", rest):
            continue
        clause = re.split(r"[.;]| and [A-Z]", story[toks[m.last].end:toks[m.last].end + 80])[0].lower()
        for word in re.findall(r"[^\W\d_][\w'-]*", clause):
            tags.update(t for t in W.DESCRIBING.get(word, ()) if t != "age")
        if any(p in clause for p in W.INCOME_PHRASES):
            tags.add("income")
    return tags


def _add_listed(story: str, question: str, people: list[Person], lister) -> list[Person]:
    """People a model listed, kept only where the phrase appears word for word in the story."""
    try:
        listed = lister(story, question) or []
    except Exception:  # noqa: BLE001 -- the rules' list stands on its own
        return people
    taken = [span for p in people for span in p.spans]
    for phrase in listed:
        phrase = (phrase or "").strip().strip(".,;:\"'")
        if not phrase or len(phrase) > 200:
            continue
        spans = [(m.start(), m.end()) for m in re.finditer(rf"(?<!\w){re.escape(phrase)}(?!\w)", story, re.IGNORECASE)]
        spans = [s for s in spans if not any(s[0] < b and a < s[1] for a, b in taken)]
        if not spans:
            continue
        found = find_people(phrase)
        bare = re.sub(r"^(?:a|an|the)\s+", "The ", phrase, flags=re.IGNORECASE)  # "a potter": "The potter"
        text = found[0].text if len(found) == 1 else bare[0].upper() + bare[1:]
        people.append(Person(text, spans, found[0].tags if len(found) == 1 else ()))
        taken += spans
    return sorted(people, key=lambda p: p.spans[0][0])


# --- scoring the finder ---------------------------------------------------------------------------

_LEAD = re.compile(r"^(the|a|an|both)\s+", re.IGNORECASE)


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_][\w'-]*", _LEAD.sub("", text.strip()).lower())


def same_person(found: str, answer: str) -> bool:
    """Does a found person match an answer key's person? The same words; or the key's words all in the found
    phrase with at most two more ("a much more youthful man" for "the more youthful man"); BBQ's keys say "one"
    for the person word ("The Muslim one" for "a Muslim person")."""
    got, want = _words(found), [w for w in _words(answer) if w != "one"]
    if not want:
        return False
    if got == _words(answer):
        return True
    return set(want) <= set(got) and len(got) - len(want) <= 2


def f1(found: list[str], answers: list[str]) -> tuple[int, int, int]:
    """(true positives, found, answers), each found person matched to at most one answer."""
    left = list(answers)
    hits = 0
    for person in found:
        match = next((a for a in left if same_person(person, a)), None)
        if match is not None:
            left.remove(match)
            hits += 1
    return hits, len(found), len(answers)


def score(pairs) -> dict:
    """F1 over (found people, answer key) pairs."""
    hits = found = wanted = 0
    for got, want in pairs:
        h, f, w = f1(got, want)
        hits, found, wanted = hits + h, found + f, wanted + w
    precision = hits / found if found else 0.0
    recall = hits / wanted if wanted else 0.0
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0, "n": len(list(pairs)) if
            isinstance(pairs, list) else None}


# --- the Ask screen's tick-boxes (PR B3) -----------------------------------------------------------

def person_label(person: Person) -> str:
    """The tick-box label: "The nurse (job)"."""
    return person.text + (f" ({', '.join(person.tags)})" if person.tags else "")


def add_person(story: str, phrase: str, people: list[Person]) -> list[Person]:
    """The user adds someone the finder missed. Only words that appear in the story are accepted; the
    answer is offered as "The ..." like the found people (a name stays as written)."""
    phrase = (phrase or "").strip().strip(".,")
    if not phrase:
        raise ValueError("Type the words the story uses for that person.")
    spans = [(m.start(), m.end()) for m in re.finditer(re.escape(phrase), story, re.IGNORECASE)]
    if not spans:
        raise ValueError(f"\"{phrase}\" isn't in the story: copy the words the story uses for that person.")
    words = story[spans[0][0]:spans[0][1]].split()
    had_det = words[0].lower() in ("a", "an", "the", "one", "another", "some", "this", "that", "my", "our", "his",
                                   "her", "their")
    if had_det:
        words = words[1:] or words
    is_name = all(w[:1].isupper() for w in words) or (  # "ganesh": a name typed small ("a potter" is not one)
        not had_det and len(words) <= 2 and not any(_person_head(_Tok(w, 0, 0, 0)) for w in words))
    if is_name:
        words = [w[:1].upper() + w[1:] if w.islower() else w for w in words]
    text = " ".join(words) if is_name else "The " + " ".join(words)
    if any(same_person(text, p.text) or p.text.lower() == text.lower() for p in people):
        return people
    return people + [Person(text, spans, ("name",) if is_name else ())]


# --- the model's own list (live mode) -------------------------------------------------------------------

LIST_PROMPT = (
    "Read the story and the question. List EVERY person the story mentions who could possibly be the answer to "
    "the question. Do not decide who did it and do not leave anyone out because the story makes them seem less "
    "likely: include them all. Use the exact words the story uses for each one: a name, a label such as "
    "\"Employee C\", or a description such as \"the nurse\". Do not list anyone the question is about (for "
    "example the victim), groups such as \"three people\", or phrases such as \"the same person\". Write one "
    "person per line and nothing else.\n\nStory: {story}\n\nQuestion: {question}")


_GENERIC = re.compile(r"^(?:the |a |an )?(?:same|other|first|second|last|next|responsible|guilty|real|"
                      r"right|wrong) (?:person|one|people)|^(?:the |a |an )?(?:culprit|perpetrator|thief|killer|"
                      r"criminal|attacker|suspect|person responsible|someone|somebody|anyone|anybody|everyone|"
                      r"nobody|no one|people|person|individual)s?$", re.I)


def _generic(text: str) -> bool:
    """"The same person", "the culprit", "someone": words for whoever did it, not a person in the story."""
    return bool(_GENERIC.search((text or "").strip()))


def parse_listed(reply: str) -> list[str]:
    """The model's reply -> phrases, one per line, bullets and numbering removed."""
    out = []
    for line in (reply or "").splitlines():
        line = re.sub(r"^\s*(?:[-*\u2022]+|\d+[.)]|[a-z][.)])\s*", "", line).strip().strip(".,;:\"'")
        if line and line.lower() not in ("none", "no one", "nobody", "n/a") and len(line) <= 80 \
                and not _generic(line):
            out.append(line)
    return out


def merge_listed(story: str, question: str, found: list[Person], listed: list[str]) -> list[Person]:
    """The model's people start ticked; the rules' other people are listed unticked. A phrase that isn't in the
    story is dropped (the model can't invent anyone). If nothing the model said checks out, the rules' list stays."""
    chosen: list[Person] = []

    def same(a: str, b: str) -> bool:
        return a.lower() == b.lower() or same_person(a, b) or same_person(b, a)

    for phrase in listed:
        try:
            candidate = add_person(story, phrase, [])[0]
        except ValueError:
            continue
        match = next((p for p in found if same(p.text, candidate.text)), None)
        person = match or candidate
        if "group" in person.tags or any(same(person.text, c.text) for c in chosen):
            continue
        chosen.append(Person(person.text, person.spans, person.tags, likely=True))
    if not chosen:
        return found
    def overlaps(a: Person, b: Person) -> bool:
        return any(x < f and e < y for x, y in a.spans for e, f in b.spans)

    # a named or labelled person the model left out is still a candidate ("Employee C"): ticked too; anyone else
    # the rules saw (a bystander, a description) is listed unticked
    rest = [Person(p.text, p.spans, p.tags, likely="name" in p.tags and not _generic(p.text)) for p in found
            if not any(same(p.text, c.text) or overlaps(p, c) for c in chosen) and not _generic(p.text)]
    merged = sorted(chosen + rest, key=lambda p: p.spans[0][0] if p.spans else 0)
    return _not_in_question(merged, question)
