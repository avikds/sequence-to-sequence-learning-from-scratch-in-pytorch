# Results

```
4000 training pairs, 300 test pairs, source vocabulary 25, target vocabulary 26
    cow sees old frog and red frog likes fish  ->  bami pa vida lupo ek e lupo ra pa ama suna
    big bear likes lion  ->  goru ul pa ama zeta

[1] padding in batches of 32: random 38.8%, length-bucketed 0.7%

[2] two-layer LSTM encoder and decoder, a 256-number vector per sentence, 10 epochs of plain SGD (lr 0.7, halved every half epoch over the last 2.5), gradient norm clipped at 5
     forward source: test perplexity 1.144, greedy test BLEU 82.7
    reversed source: test perplexity 1.073, greedy test BLEU 91.9
    mean training loss per sentence in epochs 1, 2, 3, 5 and 10 (it starts near 19.6):
     forward source: 19.69  14.08  11.44   7.53   0.83
    reversed source: 19.56  11.82   8.09   3.94   0.38

[3] beam search, reversed model (BLEU, mean log-probability of the output, exact translations)
    beam 1: BLEU 91.9, log p -0.521, exact 84.0%
    beam 2: BLEU 93.5, log p -0.493, exact 85.7%
    beam 4: BLEU 93.7, log p -0.487, exact 86.0%
    beam 8: BLEU 93.9, log p -0.486, exact 86.3%

[4] greedy BLEU by source length
     3-5  words (134 sentences): forward  99.5   reversed 100.0
     6-8  words ( 57 sentences): forward  87.1   reversed  93.8
     9-11 words (109 sentences): forward  73.9   reversed  87.7

[5] translations of held-out sentences
    source:   dog chases blue cow and cat hears young fish
    truth:    toku pa kasa bami bo e mira pa oda suna ni
    forward   toku pa kasa bami e mira ip pa oda suna ul
    reversed  toku pa kasa bami bo e mira ni pa oda suna
    source:   cow hears small frog and lion eats young fish
    truth:    bami pa oda lupo ip e zeta pa manu suna ni
    forward   bami pa oda lupo ip e zeta pa manu suna ni
    reversed  bami pa oda lupo ip e goru pa manu suna ul

summary: test perplexity 1.144 -> 1.073 and greedy BLEU 82.7 -> 91.9 when the source is reversed
```
