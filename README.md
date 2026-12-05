# Sequence to Sequence Learning from Scratch in PyTorch

Sutskever, Vinyals and Le's 2014 paper, Sequence to Sequence Learning with Neural Networks, rebuilt in PyTorch on a small translation task you generate. One deep LSTM reads the source sentence into a fixed-size vector (its final hidden and cell states), and a second deep LSTM writes the translation from that vector, one word at a time, until it emits the end-of-sentence token. There is no attention: the whole sentence has to pass through the vector. You implement the paper's training recipe: every weight drawn from a small uniform range, the loss summed over the words of each sentence and averaged over the batch, plain SGD with the learning rate halved every half epoch near the end, the gradient norm clipped at 5, and batches built from sentences of similar length. Then you decode with greedy search and with the paper's left-to-right beam search, write corpus BLEU yourself, and run the paper's key experiment: the same model trained on reversed source sentences against the same model trained on sentences in their normal order.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** make_pairs
- [x] **2.** encode_pair
- [x] **3.** bucket_batches
- [x] **4.** Encoder
- [x] **5.** Decoder
- [x] **6.** Seq2Seq
- [x] **7.** sentence_nll
- [x] **8.** clip_gradient_norm
- [x] **9.** learning_rate
- [x] **10.** train_seq2seq
- [x] **11.** greedy_decode
- [x] **12.** beam_search
- [x] **13.** corpus_bleu
- [x] **14.** reversal_experiment

---

Built on Deep-ML.
