"""Deterministic token streams for the lattice discovery experiment.

For prose, math and code we provide fixed-length prefixes. Generate the
remaining tokens with the teacher before passing the complete rows to any
model. Random and induction rows are complete, teacher-forced sequences.
Each record is a separate context with positions restarting at zero.
"""

import math
import re
import numpy as np


FAMILIES = ("prose", "math", "code", "random", "induction")
SPLITS = ("train", "val", "test")

# Each split has its own templates. Short prefixes are intentionally allowed
# to end mid-sentence. A prompt has no chat template, padding or BOS token.
_PROMPTS = {
    "prose": (
        (
            "By the time {name} reached {place}, the sky had turned silver. The last ferry was pulling away from the pier and the only other passenger seemed to have forgotten something.",
            "On Monday, {name} presented the library plans to the council in {place}. The architects proposed two new reading rooms and a courtyard where children could meet after school.",
            "The first thing {name} noticed about the lighthouse at {place} was the silence. Even on stormy nights the wooden steps usually creaked as the old keeper walked up to the lantern.",
            "Dear {name}, I promised to write as soon as I arrived in {place}. The house looks just like the picture you sent me, including the apple tree leaning against the west wall.",
            "When {name} opened a bakery near the market in {place}, there were just three items on the menu. By the end of the summer people were lining up outside the shop before dawn.",
            "Morning temperatures in {place} have fallen for {a} consecutive days. Farmers say the unusual weather has changed the timing of the harvest, especially in the valleys closest to the river.",
        ),
        (
            "In an interview with the local radio station, {name} described a walking tour of {place} that starts at the old bridge and follows a narrow canal to the edge of town.",
            "According to {name}, the expedition outside {place} began with a simple survey of native plants. A week later the researchers made a discovery that completely changed their plans.",
            "Every autumn {name} took the train to {place} with an empty suitcase. The annual book fair was a good excuse to see friends and to look for rare editions of old novels.",
        ),
        (
            "The museum in {place} asked {name} to restore a map found inside the cover of a ledger. Small pencil marks along one side suggested that the map had been used for navigation.",
            "At sunrise {name} stood in the empty stadium in {place} and listened as a team of volunteers began setting out chairs for the opening ceremony of the festival.",
            "For a decade, {name} kept a journal of birds visiting a garden in {place}. Each entry gave the date, the species and a brief note about what the bird was doing.",
        ),
    ),
    "math": (
        (
            "{name} has {a} boxes containing {b} pencils each. If {c} pencils are handed out during a class, how many pencils remain in total? Work through the arithmetic step by step.",
            "A train travels {a} kilometers in {b} minutes at a constant speed. How many kilometers will it travel if it maintains that speed for another {c} minutes? Start with the rate per minute.",
            "A rectangular sheet of paper is {a} centimeters long and {b} centimeters wide. Find its perimeter and its area. Explain the difference between the units used in the two answers.",
            "Suppose a jar contains {a} blue marbles and {b} red marbles. We draw two marbles without replacement. What is the probability that both of the marbles we draw are red?",
            "Solve the equation {b} * x + {a} = {d} for x. Show each step and use substitution to check that the solution satisfies the original equation.",
            "Find the sum of the first {a} terms of an arithmetic sequence with first term {b} and common difference {c}. Begin by calculating the value of the last term.",
        ),
        (
            "There are {a} students in a club. How many different committees of {b} students can be chosen when every student is eligible and the order in which the students are chosen is irrelevant?",
            "A store marks a jacket priced at {a} dollars down by {b} percent and then adds a sales tax of {c} percent. Calculate the final price paid by a customer.",
            "Compute the greatest common divisor of {a} and {d} using the Euclidean algorithm. Write each division with its remainder and explain why the algorithm terminates.",
        ),
        (
            "A tank holds {a} liters of water. One pipe pours in {b} liters every minute and a second pipe drains one liter every minute. How long will it take to double the initial volume?",
            "The radius of a circle is {a} millimeters. A second circle has a radius {b} times as large. Calculate the ratio of their areas and explain how the scale factor changes.",
            "Let f(x) = {b}x^2 + {a}x - {c}. Evaluate f(3) and determine the derivative at x = 3. Use the power rule to show all intermediate steps.",
        ),
    ),
    "code": (
        (
            "def moving_average({field}, window={b}):\n    \"\"\"Return the mean for every complete window, skipping any window with missing samples.\"\"\"\n    result = []\n    for i in range(len({field}) - window + 1):\n",
            "def normalize_{field}(values):\n    \"\"\"Scale a list of measurements to the interval from zero to one.\"\"\"\n    if not values:\n        return []\n    low, high = min(values), max(values)\n",
            "def read_{field}(path, delimiter=','):\n    \"\"\"Read a two-column text file and return a dictionary of floating point values.\"\"\"\n    with open(path, encoding='utf-8') as stream:\n",
            "function filter_{field}(samples, limit = {a}) {{\n  // Return an array containing only finite values below the limit.\n  const result = [];\n  for (const sample of samples) {{\n",
            "SELECT station_id, AVG({field}) AS average_value, COUNT(*) AS sample_count\nFROM daily_measurements\nWHERE {field} IS NOT NULL\nGROUP BY station_id\nHAVING COUNT(*) > {b}\n",
            "class {title}Buffer:\n    \"\"\"A fixed capacity buffer storing the most recent measurements.\"\"\"\n    def __init__(self, capacity={a}):\n        self.capacity = capacity\n        self.data = []\n",
        ),
        (
            "def median_{field}(records):\n    \"\"\"Compute the median for a field in a sequence of dictionaries.\"\"\"\n    values = sorted(r['{field}'] for r in records if r.get('{field}') is not None)\n",
            "function group_{field}(records) {{\n  // Index readings by location, preserving the input order within each group.\n  const groups = new Map();\n  for (const record of records) {{\n",
            "def test_{field}_round_trip(tmp_path):\n    \"\"\"Writing and reading measurements should preserve their original order.\"\"\"\n    path = tmp_path / 'values.csv'\n    values = [1, {a}, {d}]\n",
        ),
        (
            "def interpolate_{field}(timestamps, values, t):\n    \"\"\"Estimate the value at time t by linear interpolation between the nearest samples.\"\"\"\n    for i in range(1, len(timestamps)):\n",
            "WITH ranked_{field} AS (\n    SELECT sensor_id, {field}, ROW_NUMBER() OVER (PARTITION BY sensor_id ORDER BY created_at DESC) AS position\n    FROM measurements\n)\nSELECT sensor_id, {field}\n",
            "async function fetch_{field}(url, timeout = {a}00) {{\n  // Abort a slow request and parse the response as JSON.\n  const controller = new AbortController();\n  const timer = setTimeout(() => controller.abort(), timeout);\n",
        ),
    ),
}


def _prefixes(tokenizer, family, split_id, count, size, rng):
    templates = _PROMPTS[family][split_id]
    names = "Ada Nina Max Tariq Rose Maya Omar Caleb Ana Idris Carla Ming Ece John Ben Sana Leo Sofia June Alex Petra Emma Jose Sara Rina Raj Clare Henry Eric Mari Inez Jo".split()
    places = "Boston Lisbon Ankara York Florence London Vienna Madrid Izmir Prague Oslo Dublin Lyon Paris Rome Lima Cairo Naples Porto Sydney Delhi Athens Berlin Milan Tokyo Chicago Zurich Seattle Nairobi Tunis Valencia Denver".split()
    fields = "temperature speed humidity pressure volume density height depth distance duration energy mass power voltage current weight angle radius altitude rainfall sunlight wind latency throughput loss score count cost price yield growth area".split()
    for words in (names, places, fields):
        rng.shuffle(words)
    for i in range(count):
        j, k = divmod(i, len(templates))
        field = fields[j % len(fields)]
        if j >= len(fields):
            field += "_" + str(j // len(fields))
        a = 19 + (17 * j + k * 31 + split_id * 13) % 79
        b = int(rng.integers(2, 10))
        values = dict(name=names[j % len(names)], place=places[j % len(places)],
                      field=field, title=field.title(), a=a, b=b,
                      c=int(rng.integers(2, 10)), d=a + b * int(rng.integers(3, 18)))
        text = templates[k].format(**values)
        enc = tokenizer.encode(text, add_special_tokens=False)
        # For long custom contexts, concatenate related examples rather than pad.
        while len(enc) < size:
            k = (k + 1) % len(templates)
            enc.extend(tokenizer.encode("\n\n" + templates[k].format(**values),
                                        add_special_tokens=False))
        yield enc[:size]


def make_data(tokenizer, n=160, length=128, seed=42):
    """Return 5*n independent contexts, split 60/20/20 per workload.

    Prefix rows end in -1 sentinels. Slice them to prefix_len before generation.
    gap is the distance from the earlier cue to the final cue. cue_len is the
    number of symbols copied, ending in that cue. The target follows the earlier
    occurrence and is never appended to the input. Metadata is -1 off task.

    Disjoint lag grids and template banks separate the splits. Each ordered
    cue/target pair is used only once, while the component symbols recur.
    Vocabulary pools are disjoint among cues, targets and distractors. Random
    controls consist of uniformly drawn distractors without replacement.
    """
    if n < 5 or length < 32:
        raise ValueError("use at least five sequences per family and 32 tokens")
    rng = np.random.default_rng(seed)
    ids = np.full((len(FAMILIES) * n, length), -1, dtype=np.int64)
    prefix_len = length // 4
    family = np.repeat(FAMILIES, n)
    counts = [n - 2 * (n // 5), n // 5, n // 5]
    split = np.tile(np.repeat(SPLITS, counts), len(FAMILIES))
    target, gap, cue_len, cue = np.full((4, len(ids)), -1, dtype=np.int64)

    # Qwen BPE's initial-space marker. Use frequent single-token lowercase
    # symbols, excluding special tokens, punctuation and chat control tokens.
    symbols = np.array(sorted(idx for s, idx in tokenizer.get_vocab().items()
                              if idx < 15000 and re.fullmatch("Ġ[a-z]{3,8}", s)))
    width = 4 * math.ceil(math.sqrt(n) / 4)
    if len(symbols) < 2 * width + length:
        raise ValueError("insufficient single-token symbols in Qwen vocabulary")
    rng.shuffle(symbols)
    cues, targets, pool = np.split(symbols, [width, 2 * width])
    order = rng.permutation(width)
    pairs = [(cues[i], targets[(i + shift) % width])
             for shift in order for i in rng.permutation(width)][:n]
    lag_grid = np.linspace(length // 8, length - length // 8, 9, dtype=int)
    width_copy = min(6, length // 8)
    for split_id, part in enumerate(SPLITS):
        for name in FAMILIES:
            rows = np.flatnonzero((family == name) & (split == part))
            if name in _PROMPTS:
                ids[rows, :prefix_len] = list(_prefixes(
                    tokenizer, name, split_id, len(rows), prefix_len, rng))
                continue
            for j, row in enumerate(rows):
                ids[row] = rng.choice(pool, size=length, replace=False)
                if name == "induction":
                    gap[row] = lag_grid[split_id + (j % 3) * 3]
                    cue_len[row] = 1 if j % 2 == 0 else width_copy
                    cue[row], target[row] = pairs[row % n]
                    pos = length - 1 - gap[row]
                    ids[row, pos:pos+2] = cue[row], target[row]
                    ids[row, -cue_len[row]:] = ids[row, pos+1-cue_len[row]:pos+1]

    return dict(ids=ids, family=family, split=split, generate=np.isin(family, tuple(_PROMPTS)),
                prefix_len=np.int64(prefix_len), target=target, gap=gap, cue_len=cue_len, cue=cue)
