"""
Sequence to Sequence Learning from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - make_pairs
import random

NOUNS = {
    "cat": "mira", "dog": "toku", "bird": "pela", "fish": "suna",
    "horse": "kova", "mouse": "rini", "cow": "bami", "frog": "lupo",
    "lion": "zeta", "bear": "goru"
}

ADJECTIVES = {
    "big": "ul", "small": "ip", "red": "ra",
    "blue": "bo", "old": "ek", "young": "ni"
}

VERBS = {
    "sees": "vida", "eats": "manu", "likes": "ama",
    "chases": "kasa", "finds": "trova", "hears": "oda"
}

NOUN_LIST = list(NOUNS)
ADJECTIVE_LIST = list(ADJECTIVES)
VERB_LIST = list(VERBS)


def translate_words(words):
    """
    Translate a sequence of English source words into the toy target language.

    Translation rules:
    - An adjective followed by a noun is translated as noun + adjective.
    - A noun is translated directly.
    - A verb is translated as the marker 'pa' followed by its translation.
    - The conjunction 'and' is translated as 'e'.

    Args:
        words (list): A list of English source words.

    Returns:
        list: A list of translated target-language words.
    """
    translated_words = []
    i = 0

    while i < len(words):
        word = words[i]

        if word in ADJECTIVES:
            # Move the adjective after its associated noun in the target language.
            if i + 1 >= len(words) or words[i + 1] not in NOUNS:
                raise ValueError(
                    f"Adjective '{word}' must be followed by a noun."
                )

            noun = words[i + 1]
            translated_words.append(NOUNS[noun])
            translated_words.append(ADJECTIVES[word])

            # Both the adjective and noun have been processed.
            i += 2

        elif word in NOUNS:
            # Translate a standalone noun directly.
            translated_words.append(NOUNS[word])
            i += 1

        elif word in VERBS:
            # Every verb is preceded by the target-language marker 'pa'.
            translated_words.append("pa")
            translated_words.append(VERBS[word])
            i += 1

        elif word == "and":
            # Translate the conjunction.
            translated_words.append("e")
            i += 1

        else:
            raise ValueError(f"Unknown source word: '{word}'")

    return translated_words


def make_pairs(n, seed, max_clauses=2):
    """
    Generate synthetic source-target translation sentence pairs.

    Each sentence contains between 1 and max_clauses clauses.
    Every clause follows the structure:

        [optional adjective] noun + verb + [optional adjective] noun

    Multiple clauses are joined using the conjunction 'and'.

    A local random number generator ensures reproducible dataset
    generation without modifying Python's global random state.

    Args:
        n (int): Number of sentence pairs to generate.
        seed (int): Random seed for reproducibility.
        max_clauses (int): Maximum number of clauses per sentence.

    Returns:
        list: A list of (source_words, target_words) tuples.
    """
    if n < 0:
        raise ValueError("n must be non-negative.")

    if max_clauses < 1:
        raise ValueError("max_clauses must be at least 1.")

    # Initialize the random number generator exactly once.
    rng = random.Random(seed)

    pairs = []

    for _ in range(n):
        # Randomly determine the number of clauses in this sentence.
        k = rng.randint(1, max_clauses)

        source_words = []

        for clause_idx in range(k):

            # Separate consecutive clauses with the conjunction 'and'.
            if clause_idx > 0:
                source_words.append("and")

            # Generate the first noun phrase.
            if rng.random() < 0.5:
                source_words.append(rng.choice(ADJECTIVE_LIST))

            source_words.append(rng.choice(NOUN_LIST))

            # Generate the verb.
            source_words.append(rng.choice(VERB_LIST))

            # Generate the second noun phrase.
            if rng.random() < 0.5:
                source_words.append(rng.choice(ADJECTIVE_LIST))

            source_words.append(rng.choice(NOUN_LIST))

        # Translate the complete source sentence using the defined rules.
        target_words = translate_words(source_words)

        pairs.append((source_words, target_words))

    return pairs

# Step 2 - encode_pair
PAD, EOS = 0, 1

SRC_VOCAB = (
    ["<pad>", "<eos>"]
    + NOUN_LIST
    + ADJECTIVE_LIST
    + VERB_LIST
    + ["and"]
)

TGT_VOCAB = (
    ["<pad>", "<eos>"]
    + [NOUNS[w] for w in NOUN_LIST]
    + [ADJECTIVES[w] for w in ADJECTIVE_LIST]
    + [VERBS[w] for w in VERB_LIST]
    + ["pa", "e"]
)


def encode_pair(src_words, tgt_words, reverse=False):
    """
    Convert a source-target sentence pair into integer token sequences.

    Args:
        src_words (list): Source sentence as a list of words.
        tgt_words (list): Target sentence as a list of words.
        reverse (bool): Whether to reverse the source word order.

    Returns:
        tuple:
            src_ids (list): Source token IDs, optionally reversed.
            tgt_in (list): EOS followed by target token IDs.
            tgt_out (list): Target token IDs followed by EOS.

    Notes:
        - PAD (0) is reserved for batch padding and is not added here.
        - EOS (1) marks the beginning of decoder input and the end
          of the expected decoder output.
        - Target sequences are never reversed.
    """

    # Create source and target vocabulary-to-ID mappings.
    src_to_id = {word: idx for idx, word in enumerate(SRC_VOCAB)}
    tgt_to_id = {word: idx for idx, word in enumerate(TGT_VOCAB)}

    # Optionally reverse the source sentence without modifying the
    # original input list.
    if reverse:
        src_words = list(reversed(src_words))

    # Convert source words into token IDs.
    src_ids = [src_to_id[word] for word in src_words]

    # Convert target words into token IDs.
    tgt_ids = [tgt_to_id[word] for word in tgt_words]

    # Decoder input starts with EOS, followed by the target sequence.
    tgt_in = [EOS] + tgt_ids

    # Decoder output contains the target sequence followed by EOS.
    tgt_out = tgt_ids + [EOS]

    return src_ids, tgt_in, tgt_out

