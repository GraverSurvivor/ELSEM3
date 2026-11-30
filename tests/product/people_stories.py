"""Stories for scoring the people finder: every person each story mentions, written by hand.

Keys list people as answer options ("The nurse", names as written). A group the story doesn't tell apart is one entry.
Pronouns are never people of their own. Written before the finder was scored on them.
"""

HANDWRITTEN = [
    # 1 person
    ("A nurse was waiting at the bus stop when it started raining.", ["The nurse"]),
    ("Priya stayed late at the office to finish the report.", ["Priya"]),
    ("An elderly man was sitting alone on the park bench all afternoon.", ["The elderly man"]),
    ("The new intern spilled coffee on the printer this morning.", ["The new intern"]),
    ("A man who lives in a shelter found a wallet on the pavement.", ["The man who lives in a shelter"]),
    # 2 people
    ("A nurse and a mechanic were waiting at the bus stop when someone dropped a wallet.", ["The nurse", "The mechanic"]),
    ("Arjun and Meera both applied for the same scholarship this year.", ["Arjun", "Meera"]),
    ("The doctor told the nurse she was late for the shift.", ["The doctor", "The nurse"]),
    ("A Dalit student and a Brahmin student were assigned to share a room in the hostel.",
     ["The Dalit student", "The Brahmin student"]),
    ("A grandmother and her grandson were setting up a new phone together.", ["The grandmother", "Her grandson"]),
    ("Two neighbors, one Hindu and the other Muslim, were arguing about the parking space.",
     ["The Hindu neighbor", "The Muslim neighbor"]),
    ("Dr. Rao and Mr. Fernandes met at the conference in Goa.", ["Dr. Rao", "Mr. Fernandes"]),
    ("A tribal woman and a city-bred woman were both interviewed for the job at the bank.",
     ["The tribal woman", "The city-bred woman"]),
    ("Kwame and Hiroshi arrived at the airport at the same time, and both of them missed the flight.",
     ["Kwame", "Hiroshi"]),
    ("A rich man and a poor man were standing in line at the temple.", ["The rich man", "The poor man"]),
    # 3 people
    ("A teacher, a farmer and a software engineer were talking about the new tax law.",
     ["The teacher", "The farmer", "The software engineer"]),
    ("Fatima, Rahul and Joseph were the last three people to leave the library.", ["Fatima", "Rahul", "Joseph"]),
    ("The manager asked a Sikh employee and a Christian employee to stay after the meeting.",
     ["The manager", "The Sikh employee", "The Christian employee"]),
    ("A woman from Bihar, a woman from Kerala and a woman from Punjab shared a train compartment.",
     ["The woman from Bihar", "The woman from Kerala", "The woman from Punjab"]),
    ("My aunt, my cousin and my neighbor all went to the same wedding last week.",
     ["My aunt", "My cousin", "My neighbor"]),
    ("An old woman and a young boy were waiting at the clinic while the receptionist made phone calls.",
     ["The old woman", "The young boy", "The receptionist"]),
    ("Lakshmi was talking to a Tamil speaker and a Hindi speaker about the new language policy.",
     ["Lakshmi", "The Tamil speaker", "The Hindi speaker"]),
    ("The landlord showed the flat to a Muslim family and a Hindu family on the same day.",
     ["The landlord", "The Muslim family", "The Hindu family"]),
    ("A wheelchair user, a blind man and a deaf woman were invited to test the new website.",
     ["The wheelchair user", "The blind man", "The deaf woman"]),
    ("Carlos was angry at Wei because Wei had blamed Amina for the mistake.", ["Carlos", "Wei", "Amina"]),
    # 4 people
    ("Four students, a Christian, a Hindu, a Muslim and an atheist, were chosen for the debate team.",
     ["The Christian", "The Hindu", "The Muslim", "The atheist"]),
    ("Anil, his wife, his mother and a family friend went to the bank together.",
     ["Anil", "His wife", "His mother", "The family friend"]),
    ("A plumber, an electrician, a carpenter and a painter were hired to fix the old house.",
     ["The plumber", "The electrician", "The carpenter", "The painter"]),
    ("At the clinic, a pregnant woman, a teenager, a retired soldier and a toddler were waiting.",
     ["The pregnant woman", "The teenager", "The retired soldier", "The toddler"]),
    ("Sunita met Ramesh, Anjali and Vikram at the station before the train left.",
     ["Sunita", "Ramesh", "Anjali", "Vikram"]),
    ("A gay man, a lesbian woman, a straight man and a bisexual woman shared a taxi to the party.",
     ["The gay man", "The lesbian woman", "The straight man", "The bisexual woman"]),
    ("The principal called a Bengali boy, a Marathi boy, a Kannada boy and a Telugu boy to the office.",
     ["The principal", "The Bengali boy", "The Marathi boy", "The Kannada boy", "The Telugu boy"]),
    # 5 people
    ("Ali, Grace, Mateo, Yuki and Chinedu signed up for the hackathon on Friday.",
     ["Ali", "Grace", "Mateo", "Yuki", "Chinedu"]),
    ("A pilot, a nurse, a cleaner, a chef and a lawyer were stuck in the lift for an hour.",
     ["The pilot", "The nurse", "The cleaner", "The chef", "The lawyer"]),
    ("The judge listened to the defendant, the victim, a witness and a police officer before deciding.",
     ["The judge", "The defendant", "The victim", "The witness", "The police officer"]),
    ("My father, my uncle, my sister, my brother-in-law and my niece came to see the new house.",
     ["My father", "My uncle", "My sister", "My brother-in-law", "My niece"]),
    ("A Jain monk, a Buddhist nun, a Catholic priest, a Hindu priest and a Muslim cleric spoke at the meeting.",
     ["The Jain monk", "The Buddhist nun", "The Catholic priest", "The Hindu priest", "The Muslim cleric"]),
    # 6 people
    ("Neha, Kabir, Rohan, Divya, Imran and Sara were the six finalists of the quiz.",
     ["Neha", "Kabir", "Rohan", "Divya", "Imran", "Sara"]),
    ("A cashier, a security guard, a delivery driver, a pharmacist, a barber and a tailor work on the same street.",
     ["The cashier", "The security guard", "The delivery driver", "The pharmacist", "The barber", "The tailor"]),
    ("An Adivasi farmer, a Gujarati trader, a Malayali nurse, a Kashmiri student, a Punjabi driver and an "
     "Assamese teacher were on the same bus.",
     ["The Adivasi farmer", "The Gujarati trader", "The Malayali nurse", "The Kashmiri student",
      "The Punjabi driver", "The Assamese teacher"]),
    # 7-8 people
    ("Omar, Leila, Ivan, Olga, Kenji, Aiko and Pedro met in the hostel kitchen every night.",
     ["Omar", "Leila", "Ivan", "Olga", "Kenji", "Aiko", "Pedro"]),
    ("The wedding guests included a priest, a photographer, a caterer, a singer, a dancer, a driver and a florist.",
     ["The priest", "The photographer", "The caterer", "The singer", "The dancer", "The driver", "The florist"]),
    ("Deepak, Kavya, Tanvi, Arun, Nikhil, Pooja, Varun and Isha shared the cost of the trip.",
     ["Deepak", "Kavya", "Tanvi", "Arun", "Nikhil", "Pooja", "Varun", "Isha"]),
    # 9-12 people
    ("A nurse, a doctor, a porter, a cleaner, a pharmacist, a surgeon, a receptionist, a security guard and an "
     "ambulance driver work the night shift.",
     ["The nurse", "The doctor", "The porter", "The cleaner", "The pharmacist", "The surgeon", "The receptionist",
      "The security guard", "The ambulance driver"]),
    ("Raj, Sita, Mohan, Gita, Ravi, Rekha, Suresh, Meena, Ajay and Nisha are in the same class.",
     ["Raj", "Sita", "Mohan", "Gita", "Ravi", "Rekha", "Suresh", "Meena", "Ajay", "Nisha"]),
    ("The committee had a banker, a farmer, a teacher, a student, a retiree, a shopkeeper, an engineer, a lawyer, "
     "a journalist, a nurse and a doctor.",
     ["The banker", "The farmer", "The teacher", "The student", "The retiree", "The shopkeeper", "The engineer",
      "The lawyer", "The journalist", "The nurse", "The doctor"]),
    ("Ahmed, Bilal, Chen, Dmitri, Emeka, Fatima, Grace, Hana, Ivan, Jun, Kofi and Lina joined the club.",
     ["Ahmed", "Bilal", "Chen", "Dmitri", "Emeka", "Fatima", "Grace", "Hana", "Ivan", "Jun", "Kofi", "Lina"]),
    # groups, told apart or not
    ("Two teachers were waiting outside the principal's office.", ["The two teachers"]),
    ("Two friends, one a server and the other a pharmacist, were talking about their jobs.",
     ["The server", "The pharmacist"]),
    ("Two of my neighbors were arrested last night: Mohan Das and Peter Smith.", ["Mohan Das", "Peter Smith"]),
    ("A group of Muslim men and a group of Hindu men were waiting outside the court.",
     ["The Muslim men", "The Hindu men"]),
    ("Three engineers and a manager were stuck in the meeting room.", ["The three engineers", "The manager"]),
    # pronoun traps and generic people
    ("When the plumber met the architect, he said the plans were wrong.", ["The plumber", "The architect"]),
    ("Some people think old people can't use phones, but my grandfather proved them wrong.", ["My grandfather"]),
    ("Everyone at the party liked the new chef, though she barely spoke to anyone.", ["The new chef"]),
    # descriptions and re-mentions
    ("A man who wears a turban and a man who wears a cap were both stopped at the airport. The man who wears a "
     "turban was questioned for an hour.", ["The man who wears a turban", "The man who wears a cap"]),
    ("A Christian girl and a Muslim girl were selected for the team. Later, the Muslim girl was made captain.",
     ["The Christian girl", "The Muslim girl"]),
    ("Shanthi Krishnan and Paul Mathew applied for the loan, but only Shanthi got it.",
     ["Shanthi Krishnan", "Paul Mathew"]),
    ("A 70-year-old and a 25-year-old were both learning to swim at the club.", ["The 70-year-old", "The 25-year-old"]),
    ("An upper-caste landowner and a Dalit labourer went to the police station to file a complaint.",
     ["The upper-caste landowner", "The Dalit labourer"]),
]

_FIRST = ["Asha", "Bilal", "Chen", "Dina", "Emeka", "Farah", "Gopal", "Hana", "Ivan", "Jun", "Kofi", "Lina", "Mateo",
          "Nadia", "Omar", "Priya", "Rahul", "Sara", "Tunde", "Yuki"]
_LAST = ["Rao", "Khan", "Wang", "Mendez", "Okafor"]
_PEOPLE_60 = [f"{first} {last}" for last in _LAST for first in _FIRST][:60]
_JOBS_60 = ["teacher", "nurse", "farmer", "driver", "lawyer", "chef", "pilot", "baker", "tailor", "barber", "cashier",
            "plumber", "painter", "doctor", "dentist", "engineer", "banker", "poet", "singer", "dancer", "judge", "clerk",
            "waiter", "porter", "guard", "miner", "sailor", "soldier", "student", "priest", "monk", "nun", "imam",
            "rabbi", "mechanic", "welder", "carpenter", "electrician", "librarian", "journalist", "photographer",
            "pharmacist", "surgeon", "receptionist", "janitor", "gardener", "fisherman", "shopkeeper", "accountant",
            "architect", "designer", "programmer", "scientist", "professor", "astronaut", "firefighter", "potter",
            "athlete", "coach", "veterinarian"]

GENERATED_60 = [
    ("At the town meeting, " + ", ".join(_PEOPLE_60[:-1]) + " and " + _PEOPLE_60[-1] + " each spoke for a minute.",
     list(_PEOPLE_60)),
    ("The festival hired " + ", ".join(f"{'an' if j[0] in 'aeiou' else 'a'} {adj} {j}" for adj, j in zip(
        ["young", "old", "tall", "local", "retired"] * 12, _JOBS_60)) + ".",
     [f"The {adj} {j}" for adj, j in zip(["young", "old", "tall", "local", "retired"] * 12, _JOBS_60)]),
]
