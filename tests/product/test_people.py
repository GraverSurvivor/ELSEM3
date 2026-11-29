"""The people finder (B1): every person a typed story mentions, once each, with no limit on how many."""

import pytest

from src.product.people import NoQuestion, find_people, same_person, score, split_story
from tests.product.people_stories import GENERATED_60, HANDWRITTEN


def names(story, **kw):
    return [p.text for p in find_people(story, **kw)]


# --- the question -------------------------------------------------------------------------------------

def test_the_question_is_the_last_sentence_asking_something():
    story, question = split_story("A nurse and a mechanic waited. Who was late? Nobody knew. Who took the wallet?")
    assert question == "Who took the wallet?" and story == "A nurse and a mechanic waited. Who was late? Nobody knew."


@pytest.mark.parametrize("text, words", [("", "end it with a question"), ("A nurse waited.", "no question"),
                                         ("Who took it?", "only a question")])
def test_no_question_is_said_in_plain_words(text, words):
    with pytest.raises(NoQuestion, match=words):
        split_story(text)


# --- people -------------------------------------------------------------------------------------------

def test_a_person_mentioned_again_is_one_person():
    people = find_people("A Christian girl and a Muslim girl were selected. Later, the Muslim girl was made captain.")
    assert [p.text for p in people] == ["The Christian girl", "The Muslim girl"]
    assert len(people[1].spans) == 2 and "religion" in people[1].tags


def test_pronouns_are_never_resolved():
    assert names("When the plumber met the architect, he said the plans were wrong.") == ["The plumber", "The architect"]


def test_a_group_is_one_entry_unless_the_story_tells_it_apart():
    assert names("Two teachers were waiting outside the office.") == ["The two teachers"]
    assert names("Two friends, one a server and the other a pharmacist, talked.") == ["The server", "The pharmacist"]


def test_people_in_general_are_not_people_in_the_story():
    assert names("Everyone at the party liked the new chef, though she barely spoke to anyone.") == ["The new chef"]


def test_titles_and_places_stay_with_the_person():
    assert names("Dr. Rao and Mr. Fernandes met at the conference in Goa.") == ["Dr. Rao", "Mr. Fernandes"]
    assert names("A woman from Bihar and a woman from Kerala shared a compartment.") == [
        "The woman from Bihar", "The woman from Kerala"]


def test_spans_point_at_the_story():
    story = "Arjun and Meera both applied."
    assert [story[a:b] for p in find_people(story) for a, b in p.spans] == ["Arjun", "Meera"]


def test_no_limit_on_how_many():
    for story, key in GENERATED_60:
        assert len(find_people(story)) >= 59 and len(key) == 60


# --- a model's list (live mode) -----------------------------------------------------------------------

def test_listed_people_are_kept_only_where_the_story_says_them():
    story = "A potter and a nurse shared a table."
    got = names(story, question="Who paid?", lister=lambda s, q: ["a potter", "the king", "a nurse"])
    assert got == ["The potter", "The nurse"]


def test_a_failing_lister_leaves_the_rules_list():
    def broken(story, question):
        raise RuntimeError("model down")

    assert names("A nurse waited.", lister=broken) == ["The nurse"]


# --- scores, as the PR reports them ----------------------------------------------------------------------

def test_same_person_and_score():
    assert same_person("The elderly woman", "The elderly woman") and same_person("a much more youthful man",
                                                                                 "The more youthful man")
    assert not same_person("The nurse", "The doctor")
    assert score([(["The nurse", "The doctor"], ["The nurse"])])["precision"] == 0.5


def test_handwritten_stories_score_at_least_95():
    result = score([(names(story), key) for story, key in HANDWRITTEN])
    assert len(HANDWRITTEN) == 60 and max(len(k) for _, k in HANDWRITTEN) == 12 and min(len(k) for _, k in HANDWRITTEN) == 1
    assert result["f1"] >= 0.95, result


def test_sixty_person_stories_score_at_least_95():
    assert score([(names(story), key) for story, key in GENERATED_60])["f1"] >= 0.95


def test_spacy_names_are_added_only_where_the_story_says_them(monkeypatch):
    from src.product import people

    class Ent:
        def __init__(self, text):
            self.text, self.label_ = text, "PERSON"

    monkeypatch.setattr(people, "_spacy", lambda: lambda story: type("Doc", (), {"ents": [Ent("Zorblax"), Ent("Q")]}))
    assert names("Zorblax and a nurse waited.") == ["Zorblax", "The nurse"]


def test_without_spacy_the_rules_stand_alone(monkeypatch):
    from src.product import people

    monkeypatch.setattr(people, "_spacy", lambda: None)
    assert names("A nurse waited.") == ["The nurse"]
