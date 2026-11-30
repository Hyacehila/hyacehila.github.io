---
title: "Is Perplexity Intelligence? From Predicting the Next Word to Choosing the Next Lesson"
title_zh: "困惑度即智能？从预测下一个词，到决定下一课"
date: 2026-11-30 00:00:00 +0800
categories: ["Foundation Models", "Model Mechanics"]
tags: ["Evaluation", "LLM Training", "Data Curation"]
author: Hyacehila
mathjax: true
hidden: false
excerpt: "The probabilities a model assigns to each next token determine the cross-entropy loss used in pretraining. For a given text, exponentiating the average loss per token gives the model’s perplexity on that text, a measure of how hard it is for the model to predict. Are texts the model finds harder to predict worth learning from first?"
description: "The probabilities a model assigns to each next token determine the cross-entropy loss used in pretraining. For a given text, exponentiating the average loss per token gives the model’s perplexity on that text, a measure of how hard it is for the model to predict. Are texts the model finds harder to predict worth learning from first?"
excerpt_zh: "从模型给下一个 token 的概率算起，就能得到预训练中的交叉熵损失。对一篇文本，按 token 求平均损失，再取指数，就是模型在这篇文本上的困惑度，它体现了模型预测一篇文本的难度。而模型更难预测的文本，会值得优先学习吗？"
permalink: '/blog/2026/11/30/perplexity-and-the-next-token/'
lang: en
translation_key: 2026-11-30-perplexity-and-the-next-token
translation_status: machine
---

<aside class="translation-notice" role="note">This English version was machine-translated from the Chinese original. Technical terms may require verification.</aside>

On November 22, OpenAI’s chief scientist Jakub Pachocki put the words *perplexity* and *intelligence* side by side in the title of an essay. I clicked expecting a new intelligence benchmark. What I found was a series of perplexity measurements for OpenAI’s base models going back to GPT-3.5. Log perplexity was about 0.99 for GPT-3.5, about 0.91 for GPT-4, and below 0.8 for GPT-6.2 Astra. Over that span the models went from conversation to reasoning to solving difficult math problems. Somehow this fairly simple number seems to track the intelligence gained through pretraining. [Perplexity and Intelligence](https://openai.com/index/perplexity-and-intelligence/)

Log perplexity is familiar territory for pretraining researchers. Cross-entropy loss curves and loss landscapes are common ways to study a new optimizer or architecture. A smoother curve often suggests more stable training, and the shape of a loss landscape can offer clues about the stability of an architecture. Yet we rarely read a model’s intelligence directly off its loss. The number measures how hard a text is for this model to predict, which makes comparisons across settings tricky. What happens if we turn the question around? Should a model give priority to the texts it finds harder to predict?

## From loss to perplexity

Suppose we ask a model to complete the game tip “Press the space bar to …” The original says “jump.” Let’s treat “jump” as a single token to keep the arithmetic simple. If the model gives it a 50% probability, the loss at that position is $-\ln(0.5)$, about 0.69. Another model gives “jump” only 5%, and its loss is about 3.00. This negative log loss is common in classification, too. “Roll” might make perfect sense in a different game. Here we’re measuring how well the model predicts the text in front of us.

Now take a whole strategy guide. Suppose there are $N$ tokens to score. At position $t$, we show the model the original preceding text and write the probability it assigns to the actual token as $p_t=p_\theta(x_t\mid x_{<t})$. Take the negative log at each position and average. That gives us the familiar cross-entropy loss from autoregressive pretraining. I’m using natural logarithms throughout.

$$
L=-\frac{1}{N}\sum_{t=1}^{N}\ln p_t
$$

Perplexity (PPL) is just one step away. Exponentiate that average and expand it:

$$
\mathrm{PPL}=\exp(L)
=\left(\prod_{t=1}^{N}p_t\right)^{-1/N}.
$$

So the log perplexity in OpenAI’s post is the cross-entropy loss we already know. The reciprocal of PPL is the geometric mean of the probabilities assigned to the actual tokens. On the same data, loss and PPL tell us about the same thing. Because PPL takes probabilities into account, it can register improvements that accuracy misses and give us a finer-grained signal to follow on a smooth training curve.

## PPL and evals

When training loss falls, we can see how the model is doing on the data it is learning from. To see whether it can read something new, we set texts aside and measure PPL periodically, keeping tokenization and scoring fixed. Overall PPL might barely move even as it falls on code and rises on papers. That’s a good reason to break PPL down by domain, much as we design task evaluations to examine different abilities. [Paloma](https://proceedings.neurips.cc/paper_files/paper/2024/file/760b2d94398aa61468aa3bc11506d9ea-Paper-Datasets_and_Benchmarks_Track.pdf)

“Read” may be giving the model a little too much credit. Remember “Press the space bar to …”? Suppose the probability of “jump” rises from 5% to 40%, but “roll” still comes first. PPL registers progress. The player still gets the wrong instructions. PPL is an eval in its own right. For a player who needs the correct key binding, accuracy captures the outcome they care about, and PPL serves as a proxy.

Table 3 of the GPT-2 paper puts the two scores side by side. LAMBADA gives the model a passage and asks it to guess the final word. One column reports PPL and another the fraction guessed correctly. Accuracy asks whether the model’s first choice was right. Perplexity tells us how much probability went to the word in the text. Two versions of a model can both get an item wrong while PPL picks up progress invisible in the accuracy column. [GPT-2, Table 3 and Sections 3.1 and 3.3](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf#page=5)

GPT-4’s technical report makes the distinction particularly clear for code. Figure 1 in Section 3 takes held-out code from OpenAI’s internal repositories, asks the model to predict the next token at each position and records the final loss. Figure 2 also evaluates code, this time using 23 HumanEval problems. The model has to write functions, which are then tested. How well can it anticipate what comes next in code it has never seen? Given a new problem, how likely is it to write a working program? If I wanted to know whether a model had improved at coding, I’d look at both numbers. A technique such as chain-of-thought prompting can improve answer accuracy without improving the underlying model’s perplexity. Measuring what a user needs and measuring intelligence remain different undertakings. [GPT-4 Technical Report, Section 3, Figures 1 and 2](https://cdn.openai.com/papers/gpt-4.pdf#page=3)

PPL can be tracked in training as well as at evaluation time. Its relationship to a conventional capability benchmark is close, though each measures something different. PPL offers a finer-grained signal than accuracy, and its sensitivity to the choice of texts calls for careful evaluation across domains. We often combine metrics for a fuller picture. When the results disagree, it’s worth looking more closely and deciding which ability we actually care about.

## From evaluation to curriculum learning

So far we’ve used texts to test models. Let’s turn that around and let a model help us choose texts.

Say I have a small collection of well-written API docs and want to find more material like it among a pile of web pages. I’d start at the low-PPL end. Now suppose I already have a fairly clean set of textbooks and the budget to train on only half. Should I spend those precious tokens on the chapters the model already finds easiest to read?

CCNet tackled something like the first problem. The authors wanted web pages from Common Crawl suitable for language-model pretraining. For each language they trained a cheap 5-gram model on Wikipedia, scored web text in that language, and divided the corpus into low-, medium- and high-perplexity groups. Low PPL has a straightforward appeal here. A model accustomed to the words and phrasing of an encyclopedia finds a page easy to read when its vocabulary and local expressions are similar. Use an encyclopedia model to pick game dialogue, though, and a terrific line may rank poorly precisely because it sounds so little like Wikipedia. Low perplexity serves as a proxy for similarity to the target style. Training and comparison can tell us how well that proxy works. [CCNet, Section 3.4 and Table 1](https://aclanthology.org/2020.lrec-1.494.pdf)

What about the high-PPL end? *Perplexed by Perplexity* tried a different approach. The authors trained a 125M-parameter model on one split of a pretraining corpus, scored a separate pool from the same source and selected a subset to train a larger model from scratch. On The Pile, keeping the higher-PPL half raised a 3B model’s average normalized downstream accuracy from 18.63 to 20.67. On Dolma, the middle half performed best. So texts that are difficult for a small model can contain material worth a larger model’s time. To find out whether that means specialist knowledge, varied web writing or something else, we need to see what made it through the filter. [Perplexed by Perplexity, Table 1 and Figure 4](https://openreview.net/pdf?id=1GTARJhxtq)

**When a model finds a text difficult, how much of that difficulty can it learn to overcome?** Recursive code and a string of random order numbers can both have high PPL. Once the model has seen other recursive programs, it might be able to anticipate where this one terminates. Show it a thousand independently generated order numbers and the last few digits of the next one will still be hard to guess. PPL alone can’t tell those two kinds of difficulty apart.

*Irreducible Curriculum* gets at this with a neat trick. Train a small model for a while and save early and late checkpoints. Use both to read the same sample, held out from the small model’s training. Subtract the later loss from the earlier one. A larger drop suggests that, while studying other material, the model picked up patterns useful on this example. That gives us a clue about the room for learning: at least one model has already made progress here. The authors compute the ranking in advance and use it to set a curriculum for another model. In one configuration, sampling begins with the top-scoring 50% in each domain. The pool widens over the first 5,000 steps until every sample is eligible. In that setting the 124M target model achieved lower validation PPL than random sampling in all seven domains. [Irreducible Curriculum, Equations 7–8 and Figure 1](https://arxiv.org/html/2310.15389)

ScalingFilter also scores the same text twice, but changes the comparison. The curriculum paper tracks improvement in one small model over time. ScalingFilter looks at the improvement across model sizes when the models have been trained on the same data. Divide the smaller model’s PPL by the larger model’s PPL and take the log: that gives the difference between their losses, which can be used to rank training data. Some material becomes easy for a small model after a little practice, making it a candidate for early lessons. Other texts remain difficult for the small model and show a marked improvement only at a larger scale. I’d put those later in the course. [ScalingFilter, Equation 1 and Table 1](https://aclanthology.org/2024.emnlp-main.187.pdf)

So should a model learn first from texts it finds harder to predict? If the aim is to gather more writing in a particular style, I’d start with the texts the reference model finds easy. If the aim is to choose the next lesson, I’d want evidence that what the model struggles with today is something it can learn. When it comes to finding out whether it can actually solve the problem, PPL has less to offer. I’d still start with benchmarks built for the domain.
