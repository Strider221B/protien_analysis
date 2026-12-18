# 1st place solution [UPDATED]

- **Author**: Victor Shlepov
- **Topic ID**: 519020
- **Post Date**: 2024-07-09 11:04:51.178000
- **Votes**: 86
- **Comment Count**: 39
- **Writeup URL**: https://www.kaggle.com/competitions/leash-BELKA/writeups/victor-shlepov-1st-place-solution-updated
- **Discussion URL**: https://www.kaggle.com/competitions/leash-BELKA/discussion/519020
- **Notebook**: [belka2024-1stplacesolution.ipynb](1st_place_kernel/belka2024-1stplacesolution.ipynb)
- **Code & Vocab**: [belka.py](1st_place_kernel/belka.py), [vocab.txt](1st_place_kernel/vocab.txt)

---

[UPDATE]

a) Here is the [dataset](https://www.kaggle.com/datasets/victorshlepov/belka2024-finalsolution) with the (i) code  - model and data processing utils (ii) SMILES encoder vocabulary. I will upload processed training data too (just to save ones time). Once I recover the the trained weights I will add them as well - I have only the light version of the model left (tf.keras.export), so I will likely retrain it from scratch. For those of you who prefer Kaggle notebooks - here is [one](https://www.kaggle.com/code/victorshlepov/belka2024-1stplacesolution/edit) (but I would not really process data here - it should take close to infinity). 

b) The architecture is fairly simple and model is very flat - just 4 encoder layers with 8 heads. With a vocabulary size of just 43 tokens I end-up with a fixed dimensionality of 32. I've tried 64 and 16 too - they do not perform.

c) I guess I used [atomInSmiles](https://pypi.org/project/atomInSmiles/) in a somewhat incorrect way and end up with a schema where separate tokens are either, atom (C, H, S, etc)  or digits, or anything in square brackets, like [C@@] are distinct tokens. I leave it to chemistry practitioners to decide what this mess really means :)

d) Pre-training. I pre-trained model from scratch in two stages:

- MLM - the standard prediction of masked tokens (15% of which 80% are masked, 10% are replaced with random token and 10% are retained - classics from "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"). I used dynamic mini-batch alpha weights for CategoricalFocalCrossEntropy, but it was just for fun. Not sure it contributed much. II've trained for about 100 epochs 10K steps each with 2028 samples per batch - the model processed dataset for about 20 times. Note that I've combined all the data here - train, test and external data (reference is in the original text below).

- SMILES-to-ECFP (size=2048, include_chirality=True). Same model, just a different head (Dense layer with sigmoid activation) and locked embeddings. Some 20-50 epochs, if I recall correctly. The model did not performed great (there's many papers saying that SMILES encoders generally have a difficult time to predict topological fingerprints, and it was exactly the case) with MAP around 0.4, however, I guess that's exactly where it learned some useful representations.

- My motivation here was to train model on some general task without taking a major overfitting risk. I picked ECFP for 2 reasons (a) performance - they were fast enough to compute, especially with [scikit-fingerprints](https://scikit-fingerprints.github.io/scikit-fingerprints/index.html) library, and (b) predicting fingerprints with no predefined meanings for each bit position (unlike MACCS or PubChem) is a challenging task for SMILES transformer, which is good - "no pain - no gain", as they say…

And, yes, I still wonder what "chirality" is :)


e) Training. Combined BELKA train set and external data. Masked loss and metrics since external data has labels just for sEH protein.

f) Validation. I put aside 3% of blocks from train set so my validation set included molecules with one ore more non-shared blocks - some 9 million of samples.

g) Tech - A100 on google collab.

That's it. As being said - no magic, just a pure luck and randomness…

---

Frankly speaking, the final LB results came as a bit of a surprise to me. The winning model is a very basic encoder: Self-Attention -> FeedForward with 4 layers and 8 heads per layer and  key/value dimension of 32. The classics from the Transformers chapter of Tensorflow tutorials :)

I used the [atomInSmiles](https://pypi.org/project/atomInSmiles/) tokenizer, but I did it incorrectly, so my tokenization scheme was almost character-based. I have not used any pre-trained models like ChemBERTa or similar.

The difference might have come from a two-stage pre-training schedule: (a) MLM - with 15% masking rate (b) SMILES to ECFP prediction. I'm not good at chemistry, to tell the truth, but I guess the second stage is where the encoder "learned" to extract some meaningful results from the SMILES.

Oh, last but not least: I used the data provided by the competition host and the dataset from ["Building Block-Based Binding Predictions for DNA-Encoded Libraries"](https://chemrxiv.org/engage/chemrxiv/article-details/6438943f08c86922ffeffe57), sited by [@hengck23](https://www.kaggle.com/hengck23) and preprocessed by [@chemdatafarmer](https://www.kaggle.com/chemdatafarmer) early in the competition.

Now, the list of things that didn't work out as expected:

1) Complex tokenization schemes: bi- and tri-grams, atomInSmiles

2) Any model with a depth above 32 and more than 6 encoder layers

3) Multi-input models (SMILES + fingerprints)

4) Pre-training on a larger dataset—I spent about a month experimenting with ZINC…

5) Custom loss functions—BinaryFocusLoss was just fine

6) Gated fusion of building blocks

7) And many more—I will update the list.

---

## Discussion Comments

### C R Suthikshn Kumar (2024-07-10 03:54:50.357000, 2 votes)

Congratulations on winning this competition. Thanks for sharing details of your approach.

### Jack Li (2024-07-10 00:38:06.353000, 2 votes)

Congratulations on winning the competition! Your innovative approach and persistence have paid off. Well done!

### Robert Hatch (2024-07-09 15:08:59.210000, 2 votes)

So you pretrained the model to predict ECFP first, and then with same inputs (smiles in both case) that took the pretrained final output layer as input to the transformer?

Or something like that?

Smart! As much randomness as there was, honestly something like that is what I would've expected to win, something that avoids just learning the character strings matched to "good BBs".

### Francois Berenger (2024-07-22 01:57:14.293000, 1 votes)

I think the extracted tokens (and so your use of atomInSMILES) are correct. I know SMILES pretty well and I looked at your tokens dictionary.

### Luigi Brancati (2024-07-21 14:56:06.050000, 1 votes)

Quite informative post, congrats on the win!

### Rishit Jakharia (2024-07-19 05:00:26.220000, 1 votes)

Congratulations!

And thank you, the post sure is insightful

### amulya_incorrigible (2024-07-18 07:35:21.537000, 1 votes)

Woww! Simple approach and yet powerful….can you share your notebook if possible?

### Gitanshu Vaghasiya (2024-07-13 07:27:30.923000, 1 votes)

Congratulations!!! Great work!!!

### Kaavya Mahajan (2024-07-12 21:16:46.620000, 1 votes)

Congratulations on the win! Thank you for sharing the approach as well as the things that didn't work, it's truly informative.

### Vlad Vinogradov (2024-07-12 20:37:53.230000, 1 votes)

Congratulations on the winning solution! Please, link it as your team's solution using this instruction: [https://www.kaggle.com/discussions/product-feedback/373153](https://www.kaggle.com/discussions/product-feedback/373153)

### Francois Berenger (2024-07-11 08:44:58.287000, 1 votes)

Is there some code somewhere we can look at?

### Andrius Bernatavicius (2024-07-10 15:29:11.550000, 1 votes)

Thanks for sharing this!

I just wanted to know whether the key/value dimension that you used was per head or per attention layer?

### Aaron Ma (2024-07-10 04:44:08.717000, 1 votes)

Congrats on the win!

### qtx202 (2024-07-09 22:21:00.547000, 1 votes)

Great job！I learnt a lot

### kostopr4v (2024-07-09 14:18:55.953000, 1 votes)

Congratulations!!!

### William Zebrowski (2024-07-09 13:08:10.303000, 1 votes)

Great work! [@victorshlepov](https://www.kaggle.com/victorshlepov) !! Just, wow.

### Antonina Dolgorukova (2024-07-09 11:30:56.997000, 1 votes)

WOw! thanks for sharing and congrats 🥳! 

interesting approach :) could you please share some code?

I also wonder what part of the test was most successfully predicted? (at least which one of shared, non-shared triazines, and non-triazines) 

[here](https://www.kaggle.com/competitions/leash-BELKA/discussion/518967) I have posted ours scores for non-triazines

### khaldi Abdeldjalil (2024-09-19 04:44:51.130000, 0 votes)

can we have a check to the winning notbook ? i'll appriciat it

### Akshhat Shethia (2024-07-31 15:57:46.637000, 0 votes)

Congratulations and thanks for sharing :)

### yoruoo (2024-07-30 19:47:14.150000, 0 votes)

Congratulations on winning this competition. Thanks for sharing your approach.

### Arjan Hada (2024-07-26 23:07:09.620000, 0 votes)

In the additional dataset, how did you decide on 1 and 0 for your labels (binding to sEH)? Did you process read_count somehow?

###  (2024-07-26 23:06:04.137000, 0 votes)



###  (2024-07-10 04:59:08.170000, 0 votes)



### Gcdelgado (2024-07-09 18:22:51.077000, 1 votes)

Nice! Awesome job, thanks for sharing!

### rhubain mageswaran (2024-07-23 04:42:23.580000, 0 votes)

Congratulations!, thanks for sharing :)
