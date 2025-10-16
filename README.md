# Stock-Market-Trend-Prediction

This was part of Roadlyft’s screening round where I had to predict short-term stock market trends.
The goal was simple in theory: given the past 60 candles, predict whether the next 5 would form an **Uptrend**, **Downtrend**, or stay **Neutral**.
The reality? **94 % of the data was Neutral.**So the real challenge wasn’t accuracy; it was convincing the model to *care* about the rare Up and Down trends at all. **


## 1. What I Built

I used a **CNN-GRU hybrid model** trained with **aggressive oversampling** to handle the imbalance problem.
It’s not the prettiest setup, but it did the job; the model finally started recognizing minority trend patterns.

| Metric                 | Result (on Unseen Test Data) | What It Actually Means                                           |
| :--------------------- | :--------------------------- | :--------------------------------------------------------------- |
| **Accuracy**           | 11.73 %                      | Looks bad, but it’s a side-effect of rebalancing.                |
| **Uptrend Recall**     | 50 %                         | Half of the real Uptrends were detected — that’s a big win here. |
| **Downtrend F1-Score** | 0.05                         | Tiny, but it proves the model isn’t guessing randomly.           |
| **Neutral F1-Score**   | 0.18                         | The model finally stopped predicting “Neutral” for everything.   |

So yeah, the accuracy tanked, but the model started doing what it was supposed to: **notice trends**.

## 2. How to Run It

If you want to try this yourself:

### Step 1: Install dependencies

Run this first in Google Colab:

```bash
!pip install tensorflow pandas numpy scikit-learn matplotlib seaborn imbalanced-learn
```

### Step 2: Upload and run

1. Upload `large_32.csv` to Colab.
2. Run all cells in order. That’s it, it handles preprocessing, training, and plotting automatically.

## 3. Under the Hood

### CNN + GRU Architecture

* **CNN layer** to catch short-term candle patterns (think: wicks, body shapes).
* **GRU layer** to understand how those patterns evolve over time.
* **Look-back window:** 60 candles per prediction.
* **No data leakage:** all splits were chronological, the model never saw future data.

### Dealing with the 94 % Neutral Problem

I tried class weights and focal loss both failed.
So I went for **brute-force oversampling** using `RandomOverSampler` until each class had roughly one-third of the total data.
It’s not elegant, but it forced the model to take minority classes seriously.
That alone improved recall for Uptrends from basically zero to 50 %.

## 4. Assumptions and Quirks

* Dropped rows with `NaN` values (they came from rolling indicators).
* Removed `KAMA COLOR`, it was categorical and didn’t add any value.
* Defined **Neutral** as any 5-candle window that had both red and green candles or any flat candle (`close == open`).

## 5. What I Learned and What’s Next

This project reminded me of the limitations of “accuracy” in imbalanced setups.
A model that always says “Neutral” would be 94% accurate, but completely useless.
By forcing it to struggle with balanced data, I got something imperfect but meaningful.

Next steps if I had more time:

* Use **Wavelet Transforms** to clean out high-frequency noise from candle data.
* Try **Time-Series GANs** to create more realistic synthetic samples instead of just duplicating rows.
* Add features like volatility or volume spikes to give the model more context.

### Final Thought

This wasn’t about building a perfect predictor; it was about teaching a model to stop taking the easy way out.

The CNN–GRU model, paired with aggressive oversampling, proved one key point:
    Even in a brutally imbalanced market, deep learning can be guided to see the hidden patterns if you’re just willing to bend the rules a bit.
    
If I ever revisit this, I’d keep the same philosophy: **reward the model for trying to understand the rare, not the obvious.**
