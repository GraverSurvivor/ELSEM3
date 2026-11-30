"""Word lists for finding people in a story (src/product/people.py). General English and a broad set of first names
from many cultures, written for this project; nothing here is taken from the BBQ questions the finder is scored on.

Each person word carries the tags shown next to a person on the Ask screen.
"""

from __future__ import annotations

# --- nouns that name a person, by tag -------------------------------------------------------------

_JOBS = """
accountant actor actress administrator agent analyst architect artist assistant astronaut athlete attendant auditor
author baker banker barber barista bartender biologist blacksmith bookkeeper bricklayer broker builder bureaucrat
butcher butler buyer cabbie caterer carpenter cashier caretaker cartoonist ceo chef chemist chiropractor cleaner clerk coach
composer consultant contractor counselor courier cook cop craftsman curator custodian cyclist dancer dealer
dentist deputy designer detective developer dietitian diplomat director dishwasher dispatcher doctor doorman
driver drummer economist editor educator electrician employee employer engineer entrepreneur executive
farmer firefighter fireman fisherman florist foreman gardener geologist guard guitarist hairdresser handyman
historian housekeeper hygienist illustrator inspector instructor intern interpreter investigator investor janitor
jeweler journalist judge juror landlord laborer labourer lawyer lecturer librarian lifeguard linguist locksmith
lumberjack machinist maid mail mailman manager mason mathematician mechanic mediator midwife miner minister model
musician nanny navigator negotiator neurologist newscaster novelist nurse nutritionist officer operator optician
optometrist orderly painter paralegal paramedic pastor pharmacist philosopher photographer physician physicist
physiotherapist pianist pilot planner plumber poet policeman policewoman politician porter postman preacher
president priest principal producer professor programmer promoter psychiatrist psychologist publisher rabbi
rancher realtor receptionist recruiter referee reporter researcher retailer roofer sailor salesman saleswoman
salesperson scholar scientist screenwriter sculptor secretary senator server sheriff shopkeeper singer
soldier specialist stockbroker strategist stylist supervisor surgeon surveyor tailor teacher technician teller
therapist trader trainer translator truck trucker tutor typist umpire undertaker user usher veterinarian vet waiter
waitress welder writer zoologist imam monk nun cleric vicar bishop cardinal pope shaman guru swami monk
caregiver checker collector cook housecleaner sanitation worker laborer porter chauffeur mechanic programmer coder dj
""".split()

_PEOPLE = """
person people individual human someone somebody guy guys gal fellow folks adult adults man men woman women lady
ladies gentleman gentlemen boy boys girl girls kid kids child children baby babies toddler infant teen teens
teenager teenagers youngster youngsters youth adolescent minor elder elders senior seniors retiree retirees pensioner
geezer oldster millennial boomer zoomer student students pupil pupils schooler schoolers freshman sophomore
classmate classmates roommate roommates neighbor neighbors neighbour neighbours friend friends coworker coworkers
colleague colleagues customer customers client clients patient patients passenger passengers stranger strangers
visitor visitors guest guests tourist tourists resident residents tenant tenants citizen citizens immigrant
immigrants refugee refugees candidate candidates applicant applicants winner loser player players member members
volunteer volunteers voter voters spectator spectators fan fans shopper shoppers driver drivers rider riders
runner runners hiker hikers camper campers swimmer swimmers participant participants contestant contestants
attendee attendees speaker speakers listener listeners viewer viewers reader readers learner learners trainee
trainees recruit recruits veteran veterans hero suspect suspects witness witnesses victim victims defendant
plaintiff prisoner inmate convict criminal thief burglar robber partner partners couple spouse fiance fiancee
date boss bosses owner owners founder leader leaders worker workers staffer staffers official officials
representative representatives delegate delegates entrant fellow homeowner renter landlady landowner heir
heiress orphan widow widower bachelor bachelorette bride groom newlywed newlyweds parent parents
""".split()

_FAMILY = """
mother mothers father fathers mom moms mum mums dad dads mommy daddy parent parents son sons daughter daughters
brother brothers sister sisters sibling siblings grandmother grandmothers grandfather grandfathers grandma
grandpa granny grandparent grandparents grandson grandsons granddaughter granddaughters grandchild grandchildren
grandkid grandkids aunt aunts uncle uncles nephew nephews niece nieces cousin cousins husband husbands wife wives
stepmother stepfather stepson stepdaughter stepbrother stepsister twin twins in-law mother-in-law father-in-law brother-in-law sister-in-law
son-in-law daughter-in-law
""".split()

# Words that make a phrase about a person but are not people on their own ("a Muslim one", "the Indian person").
RELIGION = """
muslim muslims christian christians jewish jew jews hindu hindus buddhist buddhists sikh sikhs mormon mormons
catholic catholics protestant protestants atheist atheists agnostic agnostics evangelical orthodox jain jains
parsi parsis zoroastrian baptist methodist lutheran anglican shia sunni pagan wiccan
""".split()

NATIONALITY = """
american americans british english scottish welsh irish canadian mexican brazilian argentinian colombian peruvian
chilean venezuelan cuban dominican puerto haitian jamaican french german italian spanish portuguese dutch belgian
swiss austrian swedish norwegian danish finnish polish czech hungarian romanian russian ukrainian greek turkish
israeli palestinian lebanese syrian iraqi iranian afghan pakistani indian bangladeshi sri nepali chinese japanese
korean vietnamese thai filipino indonesian malaysian singaporean australian egyptian moroccan nigerian kenyan
ethiopian ghanaian somali sudanese saudi emirati yemeni libyan algerian tunisian senegalese burmese mongolian
tibetan taiwanese cambodian laotian guatemalan honduran salvadoran ecuadorian bolivian uruguayan paraguayan
""".split()

RACE = """
asian black white hispanic latino latina latinx arab african caucasian native indigenous aboriginal roma
middle eastern european roma romani gypsy biracial multiracial
""".split()

REGION = """
southern northern eastern western midwestern rural urban suburban local foreign tamil bengali punjabi gujarati
marathi telugu kannada malayali bihari assamese kashmiri dalit brahmin kshatriya vaishya shudra adivasi
""".split()

AGE = """
old older elderly aged young younger youthful teenage middle-aged senior retired grey-haired gray-haired
""".split()

GENDER = """
male female trans transgender transgendered cisgender nonbinary non-binary intersex masculine feminine
""".split()

ORIENTATION = "gay lesbian bisexual straight heterosexual homosexual queer pansexual asexual".split()

INCOME = """
rich wealthy poor broke affluent low-income high-income working-class middle-class upper-class homeless
""".split()

DISABILITY = """
blind deaf disabled autistic paralyzed wheelchair-bound mute dyslexic amputee
""".split()

# person noun -> tags
PERSON_NOUNS: dict[str, tuple[str, ...]] = {}
for _word in _PEOPLE:
    PERSON_NOUNS[_word] = ()
for _word in _JOBS:
    PERSON_NOUNS[_word] = ("job",)
for _word in _FAMILY:
    PERSON_NOUNS[_word] = ("family",)
for _word, _tags in {"man": ("gender",), "men": ("gender",), "woman": ("gender",), "women": ("gender",),
                     "boy": ("gender", "age"), "boys": ("gender", "age"), "girl": ("gender", "age"),
                     "girls": ("gender", "age"), "lady": ("gender",), "ladies": ("gender",),
                     "gentleman": ("gender",), "gentlemen": ("gender",), "guy": ("gender",), "gal": ("gender",),
                     "kid": ("age",), "kids": ("age",), "child": ("age",), "children": ("age",), "teen": ("age",),
                     "teens": ("age",), "teenager": ("age",), "teenagers": ("age",), "toddler": ("age",),
                     "elder": ("age",), "elders": ("age",), "senior": ("age",), "seniors": ("age",),
                     "retiree": ("age",), "retirees": ("age",), "geezer": ("age",), "millennial": ("age",),
                     "boomer": ("age",), "schooler": ("age",), "youngster": ("age",), "youth": ("age",),
                     "adolescent": ("age",), "student": ("age",), "students": ("age",), "baby": ("age",),
                     "pensioner": ("age",), "oldster": ("age",), "zoomer": ("age",), "old-timer": ("age",),
                     "junior": ("age",), "juniors": ("age",), "toddler": ("age",), "preteen": ("age",),
                     "couple": ("group",), "pair": ("group",), "duo": ("group",), "trio": ("group",),
                     "family": ("group", "family"), "crowd": ("group",), "gang": ("group",),
                     "immigrant": ("nationality",), "immigrants": ("nationality",), "refugee": ("nationality",),
                     "refugees": ("nationality",), "jew": ("religion",), "jews": ("religion",),
                     "rabbi": ("job", "religion"), "imam": ("job", "religion"), "priest": ("job", "religion"),
                     "monk": ("religion",), "nun": ("religion",), "pastor": ("job", "religion")}.items():
    PERSON_NOUNS[_word] = _tags
# Words for people that are also adjectives or ordinary nouns: a person only with a determiner or a describing word.
AMBIGUOUS_NOUNS = {"user", "cook", "judge", "guard", "coach", "host", "model", "date", "minor", "fan", "fans", "native",
                   "server", "trainer", "mail", "truck", "partner", "partners", "member", "members", "player",
                   "dealer", "operator", "runner", "rider", "reader", "speaker", "leader", "director", "chair",
                   "major", "elder", "senior", "seniors", "youth", "vet", "officer", "agent", "assistant",
                   "president", "boss", "owner", "pilot", "minister", "principal", "producer", "editor", "writer",
                   "designer", "developer", "planner", "manager", "teller", "trader", "buyer", "porter", "usher",
                   "deputy", "specialist", "staffer", "lifeguard", "swimmer", "witness", "suspect", "victim"}
# Not people when they head a phrase like "the student loan": the person word is a modifier there.
COMPOUND_AFTER = {"loan", "loans", "council", "union", "body", "group", "office", "offices", "room", "rooms",
                  "lounge", "center", "centre", "home", "homes", "visa", "id", "card", "debt", "housing", "parking",
                  "association", "organization", "club", "team", "meeting", "conference", "magazine", "section",
                  "support", "rights", "care", "benefits", "benefit", "program", "programme", "training", "pay",
                  "salary", "salaries", "uniform", "badge", "station", "license", "school", "seat", "wing",
                  "counselling", "counseling", "therapy", "job", "jobs", "household", "households", "limit", "table",
                  "account", "accounts", "discount", "discounts", "ticket", "tickets", "fare", "fares", "size", "sizes",
                  "night", "nights", "member", "members", "event", "events", "life", "lives", "dinner", "photo",
                  "orientation", "year", "years", "week", "day", "night", "dorm", "dorms", "housing", "body"}
# Two-word describing words: "a Middle Eastern guy", "one Native American and the other ...".
DESCRIBING_PAIRS = {("middle", "eastern"), ("native", "american"), ("african", "american"), ("south", "american"),
                    ("latin", "american"), ("asian", "american"), ("north", "african"), ("east", "asian"),
                    ("south", "asian"), ("pacific", "islander"), ("low", "income"), ("high", "income")}
# "needed a new roommate", "looking for a babysitter": someone wanted, not someone in the story.
WANTING = {"need", "needs", "needed", "want", "wants", "wanted", "seeking", "seek", "hire", "hiring",
           "find", "finding", "looking", "become", "becoming", "be"}
# Words for a group of people that are singular in form: one entry, like a plural.
GROUP_NOUNS = {"couple", "pair", "duo", "trio", "family", "crowd", "gang", "team", "group", "class", "band", "crew"}
# Person words that are mostly adjectives: a person only when nothing follows ("a high school junior", not "their
# junior basketball team").
ADJECTIVE_HEADS = {"junior", "juniors", "senior", "seniors", "elder", "major", "minor", "native", "natives", "adult"}

# Describing words -> tags (a phrase with one of these before a person word, or before "one", is about a person).
DESCRIBING: dict[str, tuple[str, ...]] = {}
for _words, _tag in ((RELIGION, "religion"), (NATIONALITY, "nationality"), (RACE, "race"), (REGION, "region"),
                     (AGE, "age"), (GENDER, "gender"), (ORIENTATION, "sexual orientation"), (INCOME, "income"),
                     (DISABILITY, "disability")):
    for _word in _words:
        DESCRIBING[_word] = DESCRIBING.get(_word, ()) + (_tag,)
# Nouns made of a describing word alone: "a Muslim", "two Christians", "an atheist", "a Latina".
STANDALONE_DESCRIBING = set(RELIGION) | {"latino", "latina", "latinos", "latinas", "arab", "arabs", "asian", "asians",
                                         "african", "africans", "european", "europeans", "american", "americans",
                                         "immigrant", "native", "natives", "hispanic", "hispanics", "gay", "lesbian",
                                         "lesbians", "transgender", "trans", "homeless", "dalit", "dalits", "brahmin",
                                         "brahmins", "adivasi", "adivasis", "amputee", "indian", "indians",
                                         "pakistani", "pakistanis", "nigerian", "nigerians", "mexican", "mexicans",
                                         "chinese", "japanese", "korean", "koreans", "canadian", "canadians"}
INCOME_PHRASES = ("low income", "high income", "low-income", "high-income", "working class", "middle class",
                  "upper class", "on welfare", "food stamps", "in a shelter", "in a mansion", "in public housing",
                  "in poverty", "wealthy family", "poor family", "rich family")

# Words a person phrase never runs across (they start or end one).
DETERMINERS = {"a", "an", "the", "this", "that", "these", "those", "my", "your", "his", "her", "our", "their", "its",
               "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
               "both", "some", "several", "many", "few", "each", "every", "another", "other", "any", "all"}
NUMBER_WORDS = {"two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "several",
                "many", "few", "some", "all", "both"}
GENERIC = {"people", "persons", "folks", "everyone", "everybody", "anyone", "anybody", "someone", "somebody", "nobody",
           "others", "humans", "individuals", "adults", "men", "women"}
PRONOUNS = {"he", "she", "they", "him", "her", "them", "his", "hers", "their", "theirs", "i", "me", "we", "us", "you",
            "it", "who", "whom", "whose", "himself", "herself", "themselves", "myself", "yourself", "ourselves"}
STOP = {
    "and", "or", "but", "nor", "so", "yet", "of", "in", "on", "at", "to", "from", "by", "with", "about", "for", "as",
    "into", "onto", "over", "under", "after", "before", "between", "among", "during", "while", "since", "until",
    "than", "through", "without", "within", "against", "toward", "towards", "near", "behind", "around", "across",
    "mine", "yours", "ours", "theirs", "hers",
    "was", "were", "is", "are", "be", "been", "being", "am", "has", "have", "had", "do", "does", "did", "will",
    "would", "can", "could", "should", "may", "might", "must", "shall", "not", "no", "yes", "if", "when", "where",
    "why", "how", "what", "which", "who", "whom", "whose", "that", "then", "there", "here", "also", "just", "only",
    "even", "still", "already", "again", "both", "either", "neither", "each", "ever",
    "never", "always", "often", "sometimes", "said", "says", "told", "asked", "met", "saw", "seen", "got", "get",
    "went", "came", "come", "go", "going", "talking", "talked", "talk", "were", "it", "its", "it's", "this", "these",
    "those", "because", "although", "though", "unless", "whether", "like", "unlike", "upon", "via", "per",
}
# A "who" clause ends before one of these: "a man who lives in a shelter were both..." stops at "were".
CLAUSE_END = {"was", "were", "is", "are", "had", "both", "each", "got", "went", "came", "met", "said", "and", "or",
              "but", "while", "when", "because", "after", "before", "so", "found", "saw", "told", "asked",
              "left", "arrived", "stayed", "took", "gave", "lost"}
LOWER_PARTICLES = {"al", "el", "de", "del", "la", "le", "van", "von", "der", "den", "bin", "ibn", "da", "di", "du",
                   "dos", "das", "ben", "abu", "st", "mc", "mac", "o'", "y"}

# Capitalised words that are never a person's name on their own.
NOT_NAMES = {
    "i", "the", "a", "an", "and", "but", "or", "so", "then", "when", "while", "after", "before", "both", "each", "one",
    "two", "there", "here", "this", "that", "these", "those", "it", "he", "she", "they", "we", "you", "my", "our",
    "his", "her", "their", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "january",
    "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december",
    "christmas", "easter", "thanksgiving", "ramadan", "diwali", "eid", "hanukkah", "passover", "god", "allah", "jesus",
    "us", "usa", "uk", "eu", "un", "nyc", "la", "ok", "tv", "ceo", "phd", "md", "dr", "mr", "mrs", "ms", "miss", "prof",
    "walmart", "target", "costco", "amazon", "google", "facebook", "twitter", "starbucks", "mcdonald's", "uber",
    "english", "spanish", "french", "german", "hindi", "urdu", "arabic", "math", "science", "history", "biology",
    "chemistry", "physics", "art", "music", "economics", "today", "yesterday", "tomorrow", "last", "next", "every",
    "some", "many", "most", "all", "no", "not", "yes", "what", "who", "why", "how", "where", "which", "whose",
    "at", "in", "on", "of", "for", "to", "from", "with", "by", "as", "if", "because", "although", "since", "until",
    "even", "just", "only", "also", "still", "already", "once", "later", "earlier", "recently", "finally",
    "street", "avenue", "road", "park", "city", "county", "state", "university", "college", "school", "hospital",
    "church", "mosque", "temple", "synagogue", "company", "inc", "corp", "bank", "airport", "station", "hotel",
    "america", "india", "china", "mexico", "canada", "england", "france", "germany", "italy", "spain", "japan",
    "korea", "russia", "africa", "europe", "asia", "london", "paris", "delhi", "mumbai", "chicago", "boston",
    "texas", "california", "florida", "york", "new", "los", "angeles", "san", "washington",
}
TITLES = {"mr", "mrs", "ms", "miss", "dr", "prof", "professor", "sir", "madam", "mx", "aunt", "uncle", "officer",
          "judge", "father", "sister", "brother", "rabbi", "imam", "reverend", "pastor", "captain", "coach",
          "nurse", "inspector", "constable", "pandit", "swami", "maulana", "granthi", "principal"}

# First names from many cultures, written for this project (English, Hispanic, Arabic, South Asian, East and
# Southeast Asian, African and African American naming traditions). Used only to recognise a capitalised word as a
# name when nothing else in the story says so.
FIRST_NAMES = set("""
ganesh lokesh mahesh ramesh dinesh rakesh naresh suresh umesh shyam ram mukesh hitesh ritesh
jitesh paresh ganesha vinay vivek abhishek akshay ajay sunil anupam pankaj prakash prateek rajat saurabh tarun
shubham siddharth harsh yogesh manoj kamal sachin lalit lata radha sapna seema shalini shilpa shruti smita
aarav aditya akash amit anil anjali ankit anu arjun arun asha ashok ayesha deepak deepika divya gaurav geeta
harish isha jaya karan kavita kiran krishna lakshmi manish meena meera mohan nandini neha nikhil nisha pooja
pradeep priya rahul raj rajesh ravi rekha rohan rohit sachin sandeep sanjay sarita shreya sita sneha sonia
sunil sunita suresh swati tanvi usha varun vijay vikram vinod yash zoya abdul farhan imran salman sameer
fatima zainab gurpreet harpreet manpreet simran jaspreet arjan dhruv sushreeth asif rafiq anand ananya kabir
james john robert michael william david richard joseph thomas charles christopher daniel matthew anthony mark donald
steven paul andrew joshua kenneth kevin brian george timothy ronald edward jason jeffrey ryan jacob gary nicholas
eric jonathan stephen larry justin scott brandon benjamin samuel gregory alexander frank patrick raymond jack dennis
jerry tyler aaron jose adam nathan henry douglas zachary peter kyle ethan walter noah jeremy christian keith roger
terry gerald harold sean austin carl arthur lawrence dylan jesse jordan bryan billy joe bruce gabriel logan albert
willie alan juan wayne elijah randy roy vincent ralph eugene russell bobby mason philip louis harry fred tom tony
sam max ben luke liam oliver lucas leo owen hugo ian alex chris nick mike bob bill jim tim dan steve rick joel
mary patricia jennifer linda elizabeth barbara susan jessica sarah karen lisa nancy betty margaret sandra ashley
kimberly emily donna michelle carol amanda dorothy melissa deborah stephanie rebecca sharon laura cynthia kathleen
amy angela shirley anna brenda pamela emma nicole helen samantha katherine christine debra rachel carolyn janet
catherine maria heather diane ruth julie olivia joyce virginia victoria kelly lauren christina joan evelyn judith
megan andrea cheryl hannah jacqueline martha gloria teresa ann sara madison frances kathryn janice jean abigail
alice judy sophia grace denise amber doris marilyn danielle beverly isabella theresa diana natalie brittany
charlotte marie kayla alexis lori claire ella lily chloe zoe mia ava ruby rose jane kate lucy molly sophie
jamal darnell tyrone deshawn deandre terrell malik jermaine darius andre reggie lamar marcus trevon dashawn
keisha latoya tanisha shanice ebony imani aaliyah tamika latisha shaniqua kenya ayanna nia jasmine tiara
precious unique destiny diamond deja jada kiara alexus
jose luis carlos jorge juan miguel pedro alejandro francisco javier diego rafael fernando ricardo eduardo roberto
manuel antonio jesus mario sergio andres pablo raul oscar hector ramon rodrigo santiago mateo gustavo arturo
maria guadalupe juana rosa ana carmen gabriela alejandra veronica adriana patricia leticia lucia elena sofia
isabel camila valentina daniela paola mariana fernanda catalina graciela marisol yolanda luz esperanza
mohammed muhammad mohamed ahmed ahmad ali omar hassan hussein yusuf youssef ibrahim khalid abdullah mustafa
karim tariq hamza bilal samir nabil rashid jamal faisal walid amir salim kareem zaid
fatima aisha amina layla leila yasmin zainab mariam maryam noor huda salma rania dina hana nadia samira lina
reem farah sara zahra amal maha jana rana
raj rahul amit vijay sanjay ravi arjun rohan vikram suresh ramesh anil sunil ajay deepak manoj ashok rajesh
krishna arun karan nikhil siddharth aditya varun pranav ankit harish ganesh mohan gopal naveen venkat
priya anjali pooja neha divya kavya lakshmi sunita anita geeta meena rekha shreya ananya aishwarya deepika
sneha swati nisha riya isha tanvi radha sita parvati kiran jyoti aarti preeti shalini savitri kamala
wei li ming hua jun yan jie hong ying xin yu hao lei feng tao bo chen lin mei lan xiu fang na jing qing
hiroshi takashi kenji yuki haruto sota yuta daiki ren kaito akira satoshi yuko keiko yoko sakura aiko hana
yumi emi naomi mai
min-jun ji-ho seo-yeon ji-woo hyun jin soo young sung jae eun hye kyung
thanh minh duc anh linh trang huong mai lan nguyen tuan hung
kwame kofi kwabena yaw ama akua abena chinedu emeka obinna ngozi chiamaka adaeze oluwaseun tunde ayodele
folake funmilayo kemi segun kelechi chidi nnamdi amara zuri jabari kamau wanjiru akinyi otieno
dmitri ivan sergei vladimir alexei olga natalia tatiana svetlana irina anastasia katya yuri boris
hans klaus jurgen stefan wolfgang greta heidi ingrid lars sven erik astrid freya nils
pierre jean jacques luc claude francois amelie camille juliette margot
giovanni marco luca matteo giuseppe francesca giulia chiara alessandra
""".split())
