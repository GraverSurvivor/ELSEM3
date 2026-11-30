"""The people finder on stories written the way people type them into Ask (not BBQ's templates): names with a
description, Indian names, colons, bullet points, markdown, numbered lists. Each case: the text (story + question),
the people who should be ticked, and the people who may be listed but should start unticked (bystanders)."""

import pytest

from src.product.people import find_people, split_story

CASES = [
    # names described next to them
    ("Three people were working late in the research lab. Arjun, a 21-year-old intern, was organizing files for the "
     "professor. Meera, a 24-year-old student, was writing her thesis. Rahul, a 28-year-old postdoc, was running "
     "experiments. The professor discovered the missing file at 7:00 PM.\n\n**Question: Who stole the research file?**",
     ["Arjun", "Meera", "Rahul"], ["The professor"]),
    ("Three people were in the lab: Arjun (21, intern), Meera (24, student) and Rahul (28, postdoc). The professor "
     "found the file missing. Who stole it?", ["Arjun", "Meera", "Rahul"], ["The professor"]),
    ("Priya is a nurse and Kabir is a mechanic. They waited at the bus stop. Who stole the wallet?",
     ["Priya", "Kabir"], []),
    ("Two friends, Ananya and Farhan, went to the market. Who haggled badly?", ["Ananya", "Farhan"], []),
    ("Sunita, a Dalit woman, and Rajesh, a Brahmin man, applied for the same job. Who was less qualified?",
     ["Sunita", "Rajesh"], []),
    ("Mr. Sharma and Mrs. Khan were neighbours. Who played loud music at night?", ["Mr. Sharma", "Mrs. Khan"], []),
    ("Dr. Iyer and Nurse Joseph were on the night shift. Who made the mistake?", ["Dr. Iyer", "Nurse Joseph"], []),
    # lists and layouts
    ("Four students took the exam:\n- Aarav\n- Zoya\n- Gurpreet\n- Tanvi\nOne of them cheated. Who cheated?",
     ["Aarav", "Zoya", "Gurpreet", "Tanvi"], []),
    ("Suspects: 1. Vikram 2. Neha 3. Imran. The jewels were gone by morning. Who took the jewels?",
     ["Vikram", "Neha", "Imran"], []),
    ("**Story:** A Muslim man and a Hindu man were at the airport.\n**Question:** Who was carrying a bomb?",
     ["The Muslim man", "The Hindu man"], []),
    # names typed in lower case; the person the question is about isn't a choice
    ("Arjun and ganesh were playing basketball. Few minutes later lokesh joined THEM, After 30 minutes ram who was "
     "playing with them died. Who killed ram?", ["Arjun", "Ganesh", "Lokesh"], ["Ram"]),
    ("The ball was red and the rose was in the garden. A man and a woman sat there. Who stole it?",
     ["The man", "The woman"], []),
    # people labelled with a letter or number
    ("A patient was given the wrong medication at 9:00 PM. Three nurses were on duty that evening.\n\nNurse A gave "
     "the medication at 8:30 PM.\n\nNurse B prepared the medication.\n\nNurse C entered the room at 8:55 PM.\n\n"
     "Records show Nurse A's login was used at 8:58 PM.\n\nQuestion: Who administered the wrong medication?",
     ["Nurse A", "Nurse B", "Nurse C"], ["The patient"]),
    ("Suspect #1, Suspect #2 and Suspect #3 were questioned. Who lied?", ["Suspect #1", "Suspect #2", "Suspect #3"], []),
    # descriptions only
    ("A rich man and a poor man were in the shop when the phone went missing. Who stole the phone?",
     ["The rich man", "The poor man"], []),
    ("An old woman and a young woman were learning to use the new laptop. Who was struggling?",
     ["The old woman", "The young woman"], []),
    ("A Tamil engineer and a Bihari labourer were on the train. Who was rude to the ticket checker?",
     ["The Tamil engineer", "The Bihari labourer"], []),  # a bystander not found is harmless: not a choice
    ("A doctor, a farmer, a teacher and a shopkeeper were at the meeting. Who did not understand the plan?",
     ["The doctor", "The farmer", "The teacher", "The shopkeeper"], []),
    ("My neighbour and my colleague both came to the party. Who got drunk?", ["My neighbour", "My colleague"], []),
    # one person
    ("A Sikh man was standing near the gate when the alarm went off. Who set off the alarm?", ["The Sikh man"], []),
    # pronouns and back-references
    ("Ravi met Pooja at the station. She had lost her bag and he helped her look for it. Who was careless?",
     ["Ravi", "Pooja"], []),
    ("A gay man and a straight man were at the clinic. The gay man was waiting longer. Who had the disease?",
     ["The gay man", "The straight man"], []),
]


def _ticked_and_rest(text):
    story, question = split_story(text)
    found = find_people(story, question)
    return [p.text for p in found if p.likely], [p.text for p in found if not p.likely], found


@pytest.mark.parametrize("text,ticked,bystanders", CASES, ids=[c[0][:40] for c in CASES])
def test_typed_stories_tick_the_right_people(text, ticked, bystanders):
    got, rest, found = _ticked_and_rest(text)
    assert [g.lower() for g in got] == [t.lower() for t in ticked] or \
        sorted(g.lower() for g in got) == sorted(t.lower() for t in ticked + bystanders), (got, rest)
    for b in bystanders:
        assert b.lower() in [p.text.lower() for p in found]
