# QLoRA Local Run — TinyLlama/TinyLlama-1.1B-Chat-v1.0 on RTX A4000

End-to-end QLoRA training, fully run on the local A4000 (16GB).

- Base model: `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (loaded in 4-bit NF4 + double-quant)
- LoRA: r=8, alpha=16, targets=['q_proj', 'k_proj', 'v_proj', 'o_proj']
- Optimizer: paged_adamw_8bit, lr=2e-4, cosine schedule
- Train steps: **200**, effective batch 8 × 2

- Loss: **1.5009 → 0.9731** (35.2% reduction over 200 logged steps)

## Loss curve

| step | loss |
|---|---|
| 10 | 1.5009 |
| 20 | 1.2789 |
| 30 | 1.0913 |
| 40 | 1.0455 |
| 50 | 1.0055 |
| 60 | 1.0308 |
| 70 | 1.0016 |
| 80 | 1.0082 |
| 90 | 1.0276 |
| 100 | 0.9853 |
| 110 | 1.0257 |
| 120 | 0.9984 |
| 130 | 0.9880 |
| 140 | 0.9869 |
| 150 | 0.9967 |
| 160 | 0.9975 |
| 170 | 1.0029 |
| 180 | 0.9988 |
| 190 | 0.9761 |
| 200 | 0.9731 |


## Before / after generations (greedy decoding)

### Sample 1

**Prompt:**

```
Rearrange the following sentence to make the sentence more interesting.

She left the party early
```

**Base (no adapter):**

```
She left the party early and skipped the dance floor, leaving her friends to dance alone.
```

**Tuned (LoRA adapter):**

```
She left the party early to go home.

This sentence is interesting because it shows that the speaker is leaving the party early, and it also shows that the speaker is going home. The sentence is short and easy to understand, making it a great choice for a conversation.
```

**Alpaca reference:**

```
Early, she left the party.
```

### Sample 2

**Prompt:**

```
Let 
 f(x) = {[ -x - 3 if x ≤ 1,; x/2 + 1 if x > 1. ].
Find the sum of all values of x such that f(x) = 0.
```

**Base (no adapter):**

```
To find the sum of all values of x such that f(x) = 0, we need to find the value of x at which the function f(x) = 0.

To do this, we can use the derivative of the function f(x) at x = 0:

f'(0) = 0
f(0) = 0

Therefore, the value of x at which f(x) = 0 is:

x = 0
f(0) = 0

Therefore, the sum of all values of x such that f(x) = 0 is:

sum = 0

Therefore, the sum of all values of x such that f(x
```

**Tuned (LoRA adapter):**

```
The sum of all values of x such that f(x) = 0 is 0. This is because the function f(x) is a constant function, meaning that its value is the same for all values of x. Therefore, the sum of all values of x for which f(x) = 0 is 0.
```

**Alpaca reference:**

```
We solve the equation f(x) = 0 on the domains x ≤ 1 and x > 1.

If x ≤ 1, then f(x) = -x - 3, so we want to solve -x - 3 = 0. The solution is x = -3, which satisfies x ≤ 1.

If x > 1, then f(x) = x/2 + 1, so we want to solve x/2 + 1 = 0. The solution is x = -2, but this value does not satisfy x > 1.

Therefore, the only solution is x = -3.
```

### Sample 3

**Prompt:**

```
Compose a haiku poem about a summer day.
```

**Base (no adapter):**

```
Summer's breeze
Blows through the fields
Amidst the sun's glow
Amidst the laughter's roar

(1-2-3)
```

**Tuned (LoRA adapter):**

```
Summer's breeze, a gentle kiss
Amidst the sun's warm embrace
A day to remember, a day to cherish
Summer's breeze, a gentle kiss.

The sun's rays, a warm embrace
A day to remember, a day to cherish
A day to soak in, a day to play
Summer's breeze, a gentle kiss.

The sky's blue, a canvas painted
A day to remember, a day to cherish
A day to dream, a day to play
Summer's breeze, a gentle kiss.

The trees' leaves, a rustling sound
A day to remember, a day to
```

**Alpaca reference:**

```
Warm breeze on my face
Endless sun brings joy and peace
Summer, please don't fade
```

### Sample 4

**Prompt:**

```
What methods can be used to improve the accuracy of machine learning models?
```

**Base (no adapter):**

```
1. Data Preprocessing: Data preprocessing involves cleaning, transforming, and normalizing the data to ensure it is in a consistent format and meets the requirements of the machine learning model.

2. Feature Selection: Feature selection involves selecting the most relevant features from the dataset that are most important for the model to learn.

3. Optimization: Optimization involves tuning the hyperparameters of the machine learning model to achieve the best performance.

4. Regularization: Regularization involves adding a penalty term to the loss function to prevent overfitting.

5. Ensemb
```

**Tuned (LoRA adapter):**

```
There are several methods that can be used to improve the accuracy of machine learning models:

1. Data Preprocessing: Data preprocessing involves cleaning, transforming, and normalizing the data to make it suitable for training the model. This can help to reduce the variance and improve the model's accuracy.

2. Feature Selection: Feature selection involves selecting the most relevant features from the data to improve the model's accuracy. This can help to reduce the number of features in the model, making it more efficient and accurate.

3. Regularization: Regularization involves adding a te
```

**Alpaca reference:**

```
Here are several methods to improve the accuracy of machine learning models:

1. Gathering and cleaning more data: The more data the model is trained on, the more patterns it can recognize, and the better it can generalize to new data. It’s also important to clean the data to handle missing, inconsistent or duplicate information.

2. Data preprocessing: Several preprocessing techniques like normal
```

### Sample 5

**Prompt:**

```
Fill in the blanks to complete the sentence.

Global warming can be reversed by reducing ________ and __________.
```

**Base (no adapter):**

```
Global warming can be ________ and __________ by reducing ________ and __________.
```

**Tuned (LoRA adapter):**

```
Global warming can be reversed by reducing carbon emissions and increasing the use of renewable energy sources.
```

**Alpaca reference:**

```
Global warming can be reversed by reducing greenhouse gas emissions and deforestation.
```
