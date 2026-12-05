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

# Step 3 - bucket_batches
import torch


def bucket_batches(lengths, batch_size, seed):
    """
    Group example indices into batches of similar sequence lengths.

    The indices are sorted by (sequence length, original index),
    divided into consecutive batches, and then the batch order
    is shuffled using a seeded random number generator.

    Args:
        lengths (list): Source sequence lengths for all examples.
        batch_size (int): Maximum number of examples per batch.
        seed (int): Random seed used to shuffle the batch order.

    Returns:
        list: A list of batches, where each batch contains example indices.

    Notes:
        - Examples are sorted by length, with original index as a
          tie-breaker.
        - The final batch may contain fewer examples.
        - Examples inside each batch are never shuffled.
        - Every example index appears exactly once.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    # Sort example indices by sequence length, then by original index.
    sorted_indices = sorted(
        range(len(lengths)),
        key=lambda i: (lengths[i], i)
    )

    # Divide the sorted indices into consecutive batches.
    batches = [
        sorted_indices[i:i + batch_size]
        for i in range(0, len(sorted_indices), batch_size)
    ]

    # Shuffle the order of batches without changing their contents.
    random.Random(seed).shuffle(batches)

    return batches


def pad_batch(seqs):
    """
    Pad a batch of variable-length token sequences with PAD.

    Padding is applied to the right so that every sequence
    has the same length as the longest sequence in the batch.

    Args:
        seqs (list): A list of token ID sequences.

    Returns:
        tuple:
            ids (torch.Tensor): Long tensor of shape (B, L),
                containing the padded sequences.
            lengths (torch.Tensor): Long tensor of shape (B,),
                containing the original sequence lengths.

    Notes:
        - PAD is used exclusively for padding.
        - Original sequence lengths are preserved.
        - Sequences are padded on the right.
    """
    # Calculate the original length of every sequence.
    lengths = torch.tensor(
        [len(seq) for seq in seqs],
        dtype=torch.long
    )

    # Find the maximum sequence length in the batch.
    longest = max((len(seq) for seq in seqs), default=0)

    # Initialize the padded tensor with PAD tokens.
    ids = torch.full(
        (len(seqs), longest),
        fill_value=PAD,
        dtype=torch.long
    )

    # Copy each sequence into the tensor, leaving PAD on the right.
    for i, seq in enumerate(seqs):
        if len(seq) > 0:
            ids[i, :len(seq)] = torch.tensor(
                seq,
                dtype=torch.long
            )

    return ids, lengths

# Step 4 - Encoder
import torch.nn as nn


class Encoder(nn.Module):
    """
    Multi-layer LSTM encoder for sequence-to-sequence learning.

    Converts source token IDs into embeddings and processes them
    through a stacked LSTM. Returns the final hidden and cell states
    for each sentence, excluding any right-padding tokens.
    """

    def __init__(self, vocab_size, embed_dim=32, hidden_dim=64, num_layers=2):
        """
        Initialize the encoder.

        Args:
            vocab_size (int): Number of tokens in the source vocabulary.
            embed_dim (int): Dimension of token embeddings.
            hidden_dim (int): Number of hidden units in each LSTM layer.
            num_layers (int): Number of stacked LSTM layers.
        """
        super().__init__()

        # Convert source token IDs into dense embeddings.
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        # Stacked LSTM that processes embedded source sequences.
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )

    def forward(self, src, lengths):
        """
        Encode a batch of source sentences.

        Args:
            src (torch.Tensor): Padded source token IDs of shape (B, T).
            lengths (torch.Tensor): Original source lengths of shape (B,).

        Returns:
            tuple:
                h (torch.Tensor): Final hidden states of shape
                    (num_layers, B, hidden_dim).
                c (torch.Tensor): Final cell states of shape
                    (num_layers, B, hidden_dim).

        Padding tokens are excluded from LSTM processing using
        packed sequences.
        """

        # Convert source token IDs into embeddings: (B, T, embed_dim).
        embedded = self.embedding(src)

        # Pack sequences so the LSTM processes only actual words,
        # excluding right-padding tokens.
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        # Process the packed sequences through the stacked LSTM.
        # The returned states correspond to each sentence's last
        # real word, regardless of the amount of padding.
        _, (h, c) = self.lstm(packed)

        return h, c

# Step 5 - Decoder
class Decoder(nn.Module):
    """
    Multi-layer LSTM decoder for sequence-to-sequence learning.

    Takes target token IDs as input and generates vocabulary logits
    at every time step. Its initial hidden and cell states are supplied
    by the encoder's final states.
    """

    def __init__(self, vocab_size, embed_dim=32, hidden_dim=64, num_layers=2):
        """
        Initialize the decoder.

        Args:
            vocab_size (int): Number of tokens in the target vocabulary.
            embed_dim (int): Dimension of token embeddings.
            hidden_dim (int): Number of hidden units in each LSTM layer.
            num_layers (int): Number of stacked LSTM layers.
        """
        super().__init__()

        # Convert target token IDs into dense embeddings.
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        # Stacked LSTM that processes the embedded target sequence.
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )

        # Project each LSTM output into the target vocabulary space.
        self.out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, tokens, state):
        """
        Generate vocabulary logits for a batch of target sequences.

        Args:
            tokens (torch.Tensor): Target token IDs of shape (B, T).
            state (tuple): Initial (h, c) states, each of shape
                (num_layers, B, hidden_dim).

        Returns:
            tuple:
                logits (torch.Tensor): Vocabulary logits of shape
                    (B, T, vocab_size).
                new_state (tuple): Updated (h, c) states returned
                    by the LSTM.
        """

        # Convert target token IDs into embeddings: (B, T, embed_dim).
        embedded = self.embedding(tokens)

        # Process the embedded sequence using the supplied LSTM state.
        outputs, new_state = self.lstm(embedded, state)

        # Generate vocabulary logits for every time step.
        logits = self.out(outputs)

        return logits, new_state

# Step 6 - Seq2Seq
class Seq2Seq(nn.Module):
    """
    Sequence-to-sequence learning model using stacked LSTM networks.

    Combines an Encoder and Decoder without an attention mechanism.
    The encoder's final hidden and cell states initialize the decoder.

    All model parameters are initialized uniformly within the
    specified range.
    """

    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        embed_dim=32,
        hidden_dim=64,
        num_layers=2,
        init_range=0.08
    ):
        """
        Initialize the complete Seq2Seq model.

        Args:
            src_vocab_size (int): Number of tokens in the source vocabulary.
            tgt_vocab_size (int): Number of tokens in the target vocabulary.
            embed_dim (int): Dimension of token embeddings.
            hidden_dim (int): Number of hidden units in each LSTM layer.
            num_layers (int): Number of stacked LSTM layers.
            init_range (float): Bound for uniform parameter initialization.
        """
        super().__init__()

        # Initialize the encoder.
        self.encoder = Encoder(
            vocab_size=src_vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers
        )

        # Initialize the decoder.
        self.decoder = Decoder(
            vocab_size=tgt_vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers
        )

        # Initialize every parameter of the complete model uniformly.
        # This includes embedding weights, LSTM weights and biases,
        # and the decoder's linear output layer.
        for param in self.parameters():
            nn.init.uniform_(param, -init_range, init_range)

    def forward(self, src, lengths, tgt_in):
        """
        Encode the source sequence and decode the target input sequence.

        Args:
            src (torch.Tensor): Padded source token IDs of shape (B, T).
            lengths (torch.Tensor): Original source lengths of shape (B,).
            tgt_in (torch.Tensor): Decoder input token IDs of shape (B, T').

        Returns:
            torch.Tensor: Decoder vocabulary logits of shape
                (B, T', tgt_vocab_size).
        """

        # Encode the source and obtain its final hidden and cell states.
        encoder_state = self.encoder(src, lengths)

        # Initialize the decoder with the encoder's final states
        # and generate logits for the supplied target input sequence.
        logits, _ = self.decoder(tgt_in, encoder_state)

        return logits

# Step 7 - sentence_nll
import math
import torch.nn.functional as F


def sentence_nll(logits, tgt_out):
    """
    Calculate the batch-averaged sentence-level negative log-likelihood.

    The negative log-probabilities are summed across all non-padding
    target positions in each sentence, then averaged across the batch.

    Args:
        logits (torch.Tensor): Model output logits of shape (B, T, V),
            where B is batch size, T is sequence length, and V is
            target vocabulary size.
        tgt_out (torch.Tensor): Target token IDs of shape (B, T),
            padded with PAD.

    Returns:
        torch.Tensor: Scalar tensor containing the average sentence
            negative log-likelihood across the batch.

    Notes:
        - PAD positions are ignored.
        - Loss is summed within each sentence.
        - Loss is averaged across the batch, not across tokens.
    """

    # Calculate the negative log-probability for every target position.
    # Transpose logits from (B, T, V) to (B, V, T) for cross_entropy.
    token_losses = F.cross_entropy(
        logits.transpose(1, 2),
        tgt_out,
        reduction="none",
        ignore_index=PAD
    )

    # Sum the non-padding token losses within each sentence.
    sentence_losses = token_losses.sum(dim=1)

    # Average the sentence losses across the batch.
    return sentence_losses.mean()


def perplexity(model, examples, batch_size=256):
    """
    Calculate corpus-level perplexity over a collection of examples.

    Evaluates the model in evaluation mode without computing gradients.
    Processes examples in batches to avoid unnecessary memory usage.

    Args:
        model (torch.nn.Module): Trained Seq2Seq model.
        examples (list): List of (src_ids, tgt_in, tgt_out) tuples.
        batch_size (int): Number of examples processed per batch.

    Returns:
        float: Corpus-level perplexity, calculated as the exponential
            of total negative log-likelihood divided by the total
            number of non-padding target tokens.

    Notes:
        - The model is switched to evaluation mode.
        - Gradient computation is disabled.
        - Padding is handled using pad_batch().
        - Negative log-likelihood is accumulated across all batches.
        - Perplexity is normalized by the total number of valid
          target tokens, not by the number of sentences.
    """

    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    if len(examples) == 0:
        raise ValueError("examples must not be empty.")

    # Switch the model to evaluation mode.
    model.eval()

    # Determine the device on which the model parameters reside.
    device = next(model.parameters()).device

    total_nll = 0.0
    total_tokens = 0

    # Disable gradient computation during evaluation.
    with torch.no_grad():

        # Process examples in consecutive batches.
        for start in range(0, len(examples), batch_size):
            chunk = examples[start:start + batch_size]

            # Separate source inputs, decoder inputs, and expected outputs.
            src_seqs = [example[0] for example in chunk]
            tgt_in_seqs = [example[1] for example in chunk]
            tgt_out_seqs = [example[2] for example in chunk]

            # Pad all three groups of sequences.
            src, src_lengths = pad_batch(src_seqs)
            tgt_in, _ = pad_batch(tgt_in_seqs)
            tgt_out, _ = pad_batch(tgt_out_seqs)

            # Move model inputs and targets to the model's device.
            src = src.to(device)
            tgt_in = tgt_in.to(device)
            tgt_out = tgt_out.to(device)

            # Generate decoder logits.
            logits = model(src, src_lengths, tgt_in)

            # Accumulate negative log-likelihood over all valid tokens.
            batch_nll = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                tgt_out.reshape(-1),
                reduction="sum",
                ignore_index=PAD
            )

            total_nll += batch_nll.item()

            # Count only non-padding target tokens.
            total_tokens += (tgt_out != PAD).sum().item()

    if total_tokens == 0:
        raise ValueError("No non-padding target tokens found in examples.")

    # Corpus-level perplexity.
    return math.exp(total_nll / total_tokens)

# Step 8 - clip_gradient_norm
def clip_gradient_norm(parameters, max_norm=5.0):
    """
    Clip the combined L2 norm of gradients to a maximum value.

    Computes the L2 norm of all available gradients as if they
    were concatenated into one long vector.

    If the combined norm exceeds max_norm, every gradient is
    scaled by the same factor so that the resulting norm equals
    max_norm.

    Args:
        parameters (iterable): Model parameters whose gradients
            should be clipped.
        max_norm (float): Maximum allowed combined gradient norm.

    Returns:
        float: Original combined L2 gradient norm before clipping.

    Notes:
        - Parameters with grad=None are ignored.
        - Gradients are modified in place.
        - Gradient scaling is performed without tracking gradients.
        - No PyTorch built-in gradient clipping utility is used.
    """

    # Collect all parameters that have computed gradients.
    parameters = list(parameters)
    grads = [
        param.grad
        for param in parameters
        if param.grad is not None
    ]

    # Return zero if no gradients are available.
    if not grads:
        return 0.0

    # Calculate the squared L2 norm of all gradients combined.
    grad_norm_squared = sum(
        torch.sum(grad.detach() ** 2)
        for grad in grads
    )

    # Calculate the original combined L2 norm.
    total_norm = torch.sqrt(grad_norm_squared)

    # Convert the original norm into a Python float.
    original_norm = total_norm.item()

    # Clip gradients only when the combined norm exceeds max_norm.
    if original_norm > max_norm:

        # Calculate the common scaling factor.
        scale = max_norm / original_norm

        # Scale every gradient in place.
        with torch.no_grad():
            for grad in grads:
                grad.mul_(scale)

    # Return the norm before clipping.
    return original_norm

# Step 9 - learning_rate
def learning_rate(epoch, lr=0.7, decay_start=5.0):
    """
    Calculate the learning rate using the specified decay schedule.

    Before decay_start, the learning rate remains constant.
    Starting at decay_start, it is halved immediately and then
    halved again after every additional half epoch.

    Args:
        epoch (float): Number of completed training epochs.
        lr (float): Initial learning rate.
        decay_start (float): Epoch at which learning-rate decay begins.

    Returns:
        float: Learning rate corresponding to the current epoch.
    """

    # Keep the learning rate constant before the decay period.
    if epoch < decay_start:
        return float(lr)

    # Calculate the number of half-epoch intervals elapsed
    # since decay began. The first halving occurs immediately.
    num_halvings = math.floor((epoch - decay_start) * 2) + 1

    # Apply the required successive halvings.
    return float(lr / (2 ** num_halvings))

# Step 10 - train_seq2seq
def train_seq2seq(
    model,
    examples,
    epochs,
    batch_size=32,
    lr=0.7,
    decay_start=5.0,
    max_norm=5.0,
    seed=0
):
    """
    Train a Seq2Seq model using the training procedure from the paper.

    Training uses plain SGD without momentum, length-bucketed batches,
    sentence-level negative log-likelihood, gradient clipping, and
    the specified learning-rate decay schedule.

    Args:
        model (torch.nn.Module): Seq2Seq model to train.
        examples (list): List of (src_ids, tgt_in, tgt_out) triples.
        epochs (float): Total number of training epochs. Fractional
            values are supported.
        batch_size (int): Maximum number of examples per batch.
        lr (float): Initial learning rate for SGD.
        decay_start (float): Epoch at which learning-rate decay begins.
        max_norm (float): Maximum allowed combined gradient norm.
        seed (int): Base random seed for batch shuffling.

    Returns:
        list: Training loss values as Python floats, one per
            optimization step.

    Notes:
        - Uses plain SGD without momentum.
        - Batches are grouped by source sequence length.
        - The learning rate is calculated separately at every step.
        - Training stops when the fractional epoch progress reaches
          the requested number of epochs.
    """

    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    if epochs < 0:
        raise ValueError("epochs must be non-negative.")

    # Set the model to training mode.
    model.train()

    # Return an empty loss history if there are no training examples.
    if len(examples) == 0:
        return []

    # Calculate the number of optimization steps per complete epoch.
    steps_per_epoch = math.ceil(len(examples) / batch_size)

    # Extract the source sequence length of every example.
    lengths = [len(example[0]) for example in examples]

    # Determine the device used by the model.
    device = next(model.parameters()).device

    # Store the loss from every optimization step.
    losses = []

    # Iterate over complete and partial epochs.
    for epoch in range(math.ceil(epochs)):

        # Create length-bucketed batches.
        # The seed changes for each epoch to shuffle batch order.
        batches = bucket_batches(
            lengths,
            batch_size,
            seed + epoch
        )

        # Process each batch in the current epoch.
        for i, batch_indices in enumerate(batches):

            # Calculate fractional training progress.
            progress = epoch + i / steps_per_epoch

            # Stop immediately when the requested training duration
            # has been reached.
            if progress >= epochs:
                return losses

            # Retrieve the examples belonging to the current batch.
            batch_examples = [
                examples[idx] for idx in batch_indices
            ]

            # Separate source sequences, decoder inputs, and targets.
            src_seqs = [example[0] for example in batch_examples]
            tgt_in_seqs = [example[1] for example in batch_examples]
            tgt_out_seqs = [example[2] for example in batch_examples]

            # Pad the three groups of sequences independently.
            src, src_lengths = pad_batch(src_seqs)
            tgt_in, _ = pad_batch(tgt_in_seqs)
            tgt_out, _ = pad_batch(tgt_out_seqs)

            # Move model inputs and targets to the model's device.
            src = src.to(device)
            tgt_in = tgt_in.to(device)
            tgt_out = tgt_out.to(device)

            # Forward pass: encode the source and decode the target input.
            logits = model(src, src_lengths, tgt_in)

            # Calculate sentence-level negative log-likelihood.
            loss = sentence_nll(logits, tgt_out)

            # Clear gradients from the previous optimization step.
            model.zero_grad()

            # Backpropagate the loss.
            loss.backward()

            # Clip the combined gradient norm.
            clip_gradient_norm(
                model.parameters(),
                max_norm=max_norm
            )

            # Calculate the learning rate for the current progress.
            current_lr = learning_rate(
                progress,
                lr=lr,
                decay_start=decay_start
            )

            # Update parameters using plain SGD without momentum.
            with torch.no_grad():
                for param in model.parameters():
                    if param.grad is not None:
                        param -= current_lr * param.grad

            # Record the loss as a Python float.
            losses.append(loss.item())

    return losses

# Step 11 - greedy_decode
def greedy_decode(model, src_seqs, max_len=40):
    """
    Translate a batch of source sequences using greedy decoding.

    At each decoding step, the most likely next token is selected
    and fed back into the decoder.

    Args:
        model: Trained Seq2Seq model or compatible decoding model.
        src_seqs (list): List of source sequences containing token IDs.
        max_len (int): Maximum number of target tokens to generate
            per sentence, excluding EOS.

    Returns:
        list: Generated target token ID lists, with EOS excluded.

    Notes:
        - The model is switched to evaluation mode.
        - Gradient computation is disabled.
        - Decoding starts with EOS for every sentence.
        - Each sentence stops independently when EOS is generated.
        - Generation stops when all sentences finish or max_len
          tokens have been generated.
    """

    if max_len < 0:
        raise ValueError("max_len must be non-negative.")

    if not src_seqs:
        return []

    # Switch the model to evaluation mode.
    model.eval()

    # Pad the source sequences into a batch.
    src, lengths = pad_batch(src_seqs)

    # Determine the model's device safely.
    # Some test models have no parameters, so provide fallbacks.
    parameter = next(model.parameters(), None)

    if parameter is not None:
        device = parameter.device
    else:
        buffer = next(model.buffers(), None)
        device = buffer.device if buffer is not None else src.device

    # Move the source tensor to the appropriate device.
    src = src.to(device)

    batch_size = len(src_seqs)

    # Store generated token IDs for each sentence.
    results = [[] for _ in range(batch_size)]

    # Track which sentences have generated EOS.
    finished = [False] * batch_size

    # Disable gradient computation during decoding.
    with torch.no_grad():

        # Encode the source sequences.
        state = model.encoder(src, lengths)

        # Initialize every decoder sequence with EOS.
        tokens = torch.full(
            (batch_size, 1),
            EOS,
            dtype=torch.long,
            device=device
        )

        # Generate target tokens one step at a time.
        for _ in range(max_len):

            # Decode the current input token.
            logits, state = model.decoder(tokens, state)

            # Select the most likely token for each sentence.
            next_tokens = logits[:, -1, :].argmax(dim=-1)

            # Update each sentence independently.
            for i in range(batch_size):

                # Ignore sentences that have already finished.
                if finished[i]:
                    continue

                next_id = next_tokens[i].item()

                # Stop when the first EOS token is generated.
                if next_id == EOS:
                    finished[i] = True
                else:
                    results[i].append(next_id)

            # Stop if every sentence has generated EOS.
            if all(finished):
                break

            # Use EOS as the next input for already-finished sentences.
            next_tokens = next_tokens.masked_fill(
                torch.tensor(finished, dtype=torch.bool, device=device),
                EOS
            )

            # Feed predictions into the next decoding step.
            tokens = next_tokens.unsqueeze(1)

    return results

# Step 12 - beam_search
def beam_search(model, src_ids, beam_size, max_len=40):
    """
    Perform left-to-right beam search decoding for one source sentence.

    Each hypothesis stores:
        - Its generated target token IDs.
        - Its cumulative log-probability.
        - Its current decoder hidden and cell states.

    At every step, all active hypotheses are extended with every
    possible target vocabulary token. Only the highest-scoring
    beam_size extensions are retained.

    Args:
        model (Seq2Seq): Trained sequence-to-sequence model.
        src_ids (list): Source sentence represented as token IDs.
        beam_size (int): Maximum number of active hypotheses.
        max_len (int): Maximum number of target tokens to generate.

    Returns:
        tuple:
            ids (list): Best translation's token IDs, excluding
                the final EOS token.
            score (float): Total log-probability of the translation,
                including the final EOS token when generated.

    Notes:
        - The encoder processes the source sentence only once.
        - Decoding starts with EOS as the first decoder input.
        - Completed hypotheses are removed from the active beam.
        - The search stops early when the best completed hypothesis
          cannot be beaten by any remaining active hypothesis.
        - If no hypothesis generates EOS, the best active hypothesis
          is returned.
    """

    if beam_size <= 0:
        raise ValueError("beam_size must be a positive integer.")

    if max_len < 0:
        raise ValueError("max_len must be non-negative.")

    # Switch the model to evaluation mode.
    model.eval()

    # Pad the source sentence into a batch of one.
    src, lengths = pad_batch([src_ids])

    # Determine the model's device safely.
    # This also supports testing models without parameters.
    parameter = next(model.parameters(), None)

    if parameter is not None:
        device = parameter.device
    else:
        buffer = next(model.buffers(), None)
        device = buffer.device if buffer is not None else src.device

    # Move the source tensor to the model's device.
    src = src.to(device)

    # Disable gradient computation during decoding.
    with torch.no_grad():

        # Encode the source sentence and obtain its initial state.
        initial_state = model.encoder(src, lengths)

        # A hypothesis is represented as:
        # (generated_token_ids, cumulative_log_probability, decoder_state).
        #
        # Start with an empty translation, score 0, and encoder state.
        beam = [
            ([], 0.0, initial_state)
        ]

        # Store completed hypotheses separately.
        completed = []

        # Perform left-to-right beam search.
        for _ in range(max_len):

            # Store every possible one-token extension.
            candidates = []

            # Expand each active hypothesis.
            for ids, score, state in beam:

                # The decoder reads EOS for an empty prefix.
                # Otherwise, it reads the most recently generated token.
                last_token = ids[-1] if ids else EOS

                tokens = torch.tensor(
                    [[last_token]],
                    dtype=torch.long,
                    device=device
                )

                # Run the decoder using this hypothesis's state.
                logits, new_state = model.decoder(tokens, state)

                # Calculate log-probabilities over the vocabulary.
                log_probs = F.log_softmax(
                    logits[0, -1, :],
                    dim=-1
                )

                # Extend the current hypothesis with every
                # possible target vocabulary token.
                for token_id in range(log_probs.size(0)):

                    # Accumulate the total log-probability.
                    new_score = score + log_probs[token_id].item()

                    # Create the extended translation.
                    new_ids = ids + [token_id]

                    candidates.append(
                        (new_ids, new_score, new_state)
                    )

            # Stop if there are no possible extensions.
            if not candidates:
                break

            # Keep only the beam_size highest-scoring extensions.
            candidates.sort(
                key=lambda hypothesis: hypothesis[1],
                reverse=True
            )

            candidates = candidates[:beam_size]

            # Separate completed hypotheses from active hypotheses.
            new_beam = []

            for ids, score, new_state in candidates:

                # A hypothesis ending in EOS is complete.
                if ids[-1] == EOS:

                    # Store the translation without its final EOS.
                    completed.append(
                        (ids[:-1], score)
                    )

                else:
                    # Retain incomplete hypotheses for the next step.
                    new_beam.append(
                        (ids, score, new_state)
                    )

            # Update the active beam.
            beam = new_beam

            # Stop if no active hypotheses remain.
            if not beam:
                break

            # Early stopping:
            # Future extensions can only decrease log-probability.
            # Therefore, stop when the best completed score is at
            # least as high as the best remaining active score.
            if completed:

                best_complete_score = max(
                    hypothesis[1] for hypothesis in completed
                )

                best_active_score = max(
                    hypothesis[1] for hypothesis in beam
                )

                if best_complete_score >= best_active_score:
                    break

        # Return the highest-scoring completed translation, if any.
        if completed:
            best_ids, best_score = max(
                completed,
                key=lambda hypothesis: hypothesis[1]
            )

            return best_ids, float(best_score)

        # If no hypothesis generated EOS, return the best active one.
        if beam:
            best_ids, best_score, _ = max(
                beam,
                key=lambda hypothesis: hypothesis[1]
            )

            return best_ids, float(best_score)

        # Handle the case where no decoding steps were performed.
        return [], 0.0

# Step 13 - corpus_bleu
from collections import Counter


def corpus_bleu(candidates, references, max_n=4):
    """
    Calculate corpus-level BLEU score on a scale of 0 to 100.

    Uses clipped n-gram precision, geometric mean, and brevity
    penalty to evaluate a collection of candidate translations
    against their corresponding reference translations.

    Args:
        candidates (list): List of candidate translations, where
            each translation is a list of tokens.
        references (list): List of reference translations, where
            each reference is a list of tokens.
        max_n (int): Maximum n-gram order to consider.

    Returns:
        float: Corpus BLEU score between 0 and 100.

    Notes:
        - Each candidate has exactly one corresponding reference.
        - N-gram matches are clipped against reference counts.
        - Precision is calculated over the entire corpus.
        - The geometric mean is used to combine n-gram precisions.
        - The brevity penalty penalizes overly short translations.
        - Returns 0.0 if any n-gram precision is zero.
    """

    if len(candidates) != len(references):
        raise ValueError(
            "Candidates and references must have the same length."
        )

    if not isinstance(max_n, int) or max_n <= 0:
        raise ValueError("max_n must be a positive integer.")

    # Calculate the total candidate and reference lengths.
    candidate_length = sum(len(candidate) for candidate in candidates)
    reference_length = sum(len(reference) for reference in references)

    # Return zero if the candidates contain no tokens.
    if candidate_length == 0:
        return 0.0

    # Store the corpus-level n-gram precisions.
    precisions = []

    # Calculate clipped precision for every n-gram order.
    for n in range(1, max_n + 1):

        clipped_matches = 0
        total_candidate_ngrams = 0

        # Process each candidate and its corresponding reference.
        for candidate, reference in zip(candidates, references):

            # Count candidate n-grams.
            candidate_ngrams = Counter(
                tuple(candidate[i:i + n])
                for i in range(len(candidate) - n + 1)
            )

            # Count reference n-grams.
            reference_ngrams = Counter(
                tuple(reference[i:i + n])
                for i in range(len(reference) - n + 1)
            )

            # Count the total candidate n-grams.
            total_candidate_ngrams += sum(
                candidate_ngrams.values()
            )

            # Calculate clipped matches.
            # Each candidate n-gram can match at most as many times
            # as it occurs in its corresponding reference.
            for ngram, count in candidate_ngrams.items():
                clipped_matches += min(
                    count,
                    reference_ngrams[ngram]
                )

        # Avoid division by zero when no n-grams are available.
        if total_candidate_ngrams == 0:
            return 0.0

        # Calculate corpus-level precision for this n-gram order.
        precision = clipped_matches / total_candidate_ngrams

        # BLEU is zero if any n-gram precision is zero.
        if precision == 0:
            return 0.0

        precisions.append(precision)

    # Calculate the brevity penalty.
    if candidate_length > reference_length:
        brevity_penalty = 1.0
    else:
        brevity_penalty = math.exp(
            1.0 - reference_length / candidate_length
        )

    # Calculate the geometric mean of n-gram precisions.
    geometric_mean = math.exp(
        sum(math.log(p) for p in precisions) / max_n
    )

    # Return the BLEU score on a 0-100 scale.
    return float(100.0 * brevity_penalty * geometric_mean)

# Step 14 - reversal_experiment
def reversal_experiment(
    train_pairs,
    test_pairs,
    epochs,
    batch_size=32,
    seed=0,
    hidden_dim=64,
    num_layers=2,
    init_range=0.32
):
    """
    Compare Seq2Seq models trained on normal and reversed source sentences.

    Both models use identical initial weights and training settings.
    The experiment evaluates each model using test perplexity and
    corpus BLEU after greedy decoding.

    Args:
        train_pairs (list): Training sentence pairs in the form
            (source_words, target_words).
        test_pairs (list): Test sentence pairs in the same format.
        epochs (float): Number of training epochs.
        batch_size (int): Training batch size.
        seed (int): Random seed used for model initialization
            and batch shuffling.
        hidden_dim (int): Number of hidden units in each LSTM layer.
        num_layers (int): Number of stacked LSTM layers.
        init_range (float): Uniform parameter initialization range.

    Returns:
        dict: Results containing two experiment configurations:

            {
                "forward": {
                    "model": trained forward model,
                    "losses": training loss history,
                    "perplexity": test perplexity,
                    "bleu": test corpus BLEU score
                },
                "reversed": {
                    "model": trained reversed model,
                    "losses": training loss history,
                    "perplexity": test perplexity,
                    "bleu": test corpus BLEU score
                }
            }

    Notes:
        - Both models begin with identical parameter initialization.
        - Target sentences are never reversed.
        - The learning-rate decay starts at max(0, epochs - 2.5).
        - Evaluation uses greedy decoding and corpus BLEU.
        - The final EOS token is excluded from BLEU references.
    """

    results = {}

    # Define the two source-order configurations.
    configurations = [
        ("forward", False),
        ("reversed", True)
    ]

    # Run the experiment independently for both configurations.
    for name, reverse in configurations:

        # Encode training and test sentence pairs.
        train_examples = [
            encode_pair(src, tgt, reverse=reverse)
            for src, tgt in train_pairs
        ]

        test_examples = [
            encode_pair(src, tgt, reverse=reverse)
            for src, tgt in test_pairs
        ]

        # Reset the random seed so both models start with
        # exactly the same initial parameter values.
        torch.manual_seed(seed)

        # Initialize the Seq2Seq model.
        model = Seq2Seq(
            len(SRC_VOCAB),
            len(TGT_VOCAB),
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            init_range=init_range
        )

        # Train using the paper's specified learning-rate schedule.
        losses = train_seq2seq(
            model,
            train_examples,
            epochs,
            batch_size=batch_size,
            decay_start=max(0.0, epochs - 2.5),
            seed=seed
        )

        # Evaluate test perplexity.
        test_perplexity = perplexity(model, test_examples)

        # Extract source sequences for greedy decoding.
        test_sources = [
            src_ids
            for src_ids, _, _ in test_examples
        ]

        # Generate translations using greedy decoding.
        candidates = greedy_decode(model, test_sources)

        # Extract target references without their final EOS tokens.
        references = [
            tgt_out[:-1]
            for _, _, tgt_out in test_examples
        ]

        # Calculate corpus BLEU on the test translations.
        test_bleu = corpus_bleu(
            candidates,
            references
        )

        # Store all experiment results.
        results[name] = {
            "model": model,
            "losses": losses,
            "perplexity": test_perplexity,
            "bleu": test_bleu
        }

    return results

