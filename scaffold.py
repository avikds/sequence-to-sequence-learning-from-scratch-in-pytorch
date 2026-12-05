"""
Sequence to Sequence Learning from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Sequence to Sequence Learning with Neural Networks (Sutskever, Vinyals and Le, 2014), on a toy translation task.

Story: generate English sentences and their translations into a small invented language, batch them by
length, and train the same deep LSTM encoder-decoder twice with the paper's recipe: once on sources in
their normal order, once on reversed sources. Compare test perplexity and BLEU, decode the reversed model
with beams of size 1, 2, 4 and 8, and look at BLEU by sentence length. Takes a few minutes on a CPU.
"""
import random
import torch


def main():
    # ---- 0. Data: held-out test sentences never appear in training ----
    train = make_pairs(4000, seed=0)
    seen = {tuple(s) for s, _ in train}
    test = [p for p in make_pairs(400, seed=1) if tuple(p[0]) not in seen][:300]
    print(f"{len(train)} training pairs, {len(test)} test pairs, source vocabulary {len(SRC_VOCAB)}, target vocabulary {len(TGT_VOCAB)}")
    for s, t in train[:2]:
        print(f"    {' '.join(s)}  ->  {' '.join(t)}")

    # ---- 1. Length-bucketed batches waste far less on padding ----
    lengths = [len(s) for s, _ in train]

    def pad_fraction(batches):
        real = sum(lengths[i] for b in batches for i in b)
        return 1 - real / sum(len(b) * max(lengths[i] for i in b) for b in batches)

    perm = list(range(len(train)))
    random.Random(0).shuffle(perm)
    random_batches = [perm[i:i + 32] for i in range(0, len(perm), 32)]
    print(f"\n[1] padding in batches of 32: random {pad_fraction(random_batches):.1%}, "
          f"length-bucketed {pad_fraction(bucket_batches(lengths, 32, seed=0)):.1%}")

    # ---- 2. The reversal experiment: same model, same weights at the start, same recipe ----
    epochs = 10
    res = reversal_experiment(train, test, epochs=epochs)
    v = 2 * res["reversed"]["model"].encoder.lstm.num_layers * res["reversed"]["model"].encoder.lstm.hidden_size
    print(f"\n[2] two-layer LSTM encoder and decoder, a {v}-number vector per sentence, {epochs} epochs of plain SGD "
          f"(lr 0.7, halved every half epoch over the last 2.5), gradient norm clipped at 5")
    for name in ("forward", "reversed"):
        r = res[name]
        print(f"    {name:>8} source: test perplexity {r['perplexity']:.3f}, greedy test BLEU {r['bleu']:.1f}")
    steps = -(-len(train) // 32)
    print("    mean training loss per sentence in epochs 1, 2, 3, 5 and 10 (it starts near 19.6):")
    for name in ("forward", "reversed"):
        curve = [sum(res[name]["losses"][k * steps:(k + 1) * steps]) / steps for k in (0, 1, 2, 4, epochs - 1)]
        print(f"    {name:>8} source: " + "  ".join(f"{x:5.2f}" for x in curve))

    # ---- 3. Beam search on the reversed model ----
    model = res["reversed"]["model"]
    test_rev = [encode_pair(s, t, reverse=True) for s, t in test]
    refs = [e[2][:-1] for e in test_rev]
    print("\n[3] beam search, reversed model (BLEU, mean log-probability of the output, exact translations)")
    for beam in (1, 2, 4, 8):
        outs = [beam_search(model, e[0], beam) for e in test_rev]
        exact = sum(o[0] == r for o, r in zip(outs, refs)) / len(refs)
        print(f"    beam {beam}: BLEU {corpus_bleu([o[0] for o in outs], refs):.1f}, "
              f"log p {sum(o[1] for o in outs) / len(outs):.3f}, exact {exact:.1%}")

    # ---- 4. Long sentences ----
    print("\n[4] greedy BLEU by source length")
    for lo, hi in ((3, 5), (6, 8), (9, 11)):
        group = [p for p in test if lo <= len(p[0]) <= hi]
        row = []
        for name, reverse in (("forward", False), ("reversed", True)):
            ex = [encode_pair(s, t, reverse) for s, t in group]
            hyp = greedy_decode(res[name]["model"], [e[0] for e in ex])
            row.append(f"{name} {corpus_bleu(hyp, [e[2][:-1] for e in ex]):5.1f}")
        print(f"    {lo:>2}-{hi:<2} words ({len(group):>3} sentences): " + "   ".join(row))

    # ---- 5. Translations ----
    print("\n[5] translations of held-out sentences")
    for s, t in test[1:4:2]:
        print(f"    source:   {' '.join(s)}")
        print(f"    truth:    {' '.join(t)}")
        for name, reverse in (("forward", False), ("reversed", True)):
            ids = greedy_decode(res[name]["model"], [encode_pair(s, t, reverse)[0]])[0]
            print(f"    {name:<9} {' '.join(TGT_VOCAB[i] for i in ids)}")

    f, r = res["forward"], res["reversed"]
    print(f"\nsummary: test perplexity {f['perplexity']:.3f} -> {r['perplexity']:.3f} and greedy BLEU "
          f"{f['bleu']:.1f} -> {r['bleu']:.1f} when the source is reversed")


if __name__ == "__main__":
    main()

