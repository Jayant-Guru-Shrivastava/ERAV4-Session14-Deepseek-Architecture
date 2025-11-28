# DeepSeek-V3 Architecture Implementation

This repository contains a custom implementation of the **DeepSeek-V3** architecture, focusing on its two core innovations: **Multi-Head Latent Attention (MLA)** and **DeepSeekMoE** with Loss-Free Load Balancing.

## 1. Multi-Head Latent Attention (MLA)

MLA is designed to deliver the performance of standard Multi-Head Attention (MHA) while significantly reducing the Key-Value (KV) cache memory footprint, making it more efficient than Grouped-Query Attention (GQA).

-   **Low-Rank Key-Value Joint Compression**: Instead of storing full KV heads, MLA projects the hidden state into a lower-dimensional latent vector (latent dimension = `hidden_size // compression_ratio`). This compressed latent vector is then up-projected to generate the Keys and Values for attention.
-   **Decoupled RoPE**: Rotary Positional Embeddings (RoPE) are applied to a subset of the query and key dimensions, decoupled from the content-based attention, ensuring that positional information is preserved even with heavy compression.
-   **Configuration**:
    -   **Compression Ratio**: 8
    -   **Latent Dimension**: 96 (derived from 768 / 8)

## 2. DeepSeekMoE (Mixture-of-Experts)

The model utilizes a fine-grained Mixture-of-Experts architecture designed for high expert specialization and efficient knowledge sharing.

-   **Shared Experts**: A dedicated "Shared Expert" is always active for every token. This captures common knowledge and ensures stability, unlike standard MoE where all experts are routed.
-   **Routed Experts**: The remaining experts are "Routed Experts". For each token, a router selects the top-k most relevant experts.
-   **Loss-Free Load Balancing**: To prevent expert collapse (where one expert gets all the tokens), the router adds a dynamic bias term to the logits. This bias is updated during training based on the load of each expert, encouraging balanced usage without requiring an auxiliary loss function that could degrade performance.
-   **Configuration**:
    -   **Total Experts**: 8
    -   **Shared Experts**: 1 (Always active)
    -   **Routed Experts**: 7
    -   **Active Experts per Token**: 2 (Top-K) + 1 (Shared) = 3 Total

## 3. Model Configuration

The implementation is scaled for experimentation (e.g., on consumer GPUs or Colab T4/A10G) while preserving the architectural integrity of DeepSeek-V3.

| Parameter | Value | Description |
| :--- | :--- | :--- |
| **Hidden Size** | 768 | Model width |
| **Layers** | 30 | Number of Transformer blocks |
| **Attention Heads** | 12 | Head dimension = 64 |
| **Sequence Length** | 128 | Context window |
| **Vocab Size** | 49152 | Tokenizer vocabulary |
| **Intermediate Size** | 1536 | MLP expansion factor |

## 4. Generated Outputs (After 10,000 Steps)

The following text samples were generated using the trained model (checkpoint step 10,000):

### Output 1
> **Prompt**: "The king said"
>
> The king saidy Come,
> With aid is dead, as they canius,
> Where we would not send me mellow,
> And that once shunn'd itself much salt him.
>
> MENENIUS:
>  Here is banish'd:
>  counsel, sceptre't please you,
> Where he were his father's father's choice.
>
> MARCIUS:
> There's in days' name?
>
>  and thy commission; the gods meanest sleep,
> You being

### Output 2
> **Prompt**: "Once upon a time"
>
> Once upon a time
> Than upon the flowers of!
>
> AUFIDIUS:
>  hang Marcius,
> I am hath in pains: on the high's eyes
> Might the weal our use, which some other hath
>  upon the action of ourorns, whom
>
> Of our lives-Ofeth sure, since
> Our enemy hath too muchate.
>
> MENENIUS:
> He's a son, that for the eyes of the people,
> That hath too

### Output 3
> **Prompt**: "In the dark forest"
>
> In the dark forest and abysm of?
> Our then, andARD, and all say is a sw
> To answer their faults.
>
> Provost:
> I would not weep,
> Unless he comes well.
>
> DUKE VINCENTIO:
> Well,be, at least. Sir, poor self.
>
> LUCIO:
> Are they still told me of this morning?
>
> DUKE VINCENTIO:
> I know not where;

### Output 4
> **Prompt**: "To be or not to be"
>
> To be or not to be o'erpower'd
> Thy death was doth away; that is,
> The want of thy the lie.
>
> CORIOLANUS:
> Where is't o'er-day
> More than a ragged eye? the other is nothing:
> I' the sun is the of anointed king;
> The flattering piteous, and the lark,
> The nose of Edward's gentle, where care the sun
> Whereof and full foot and King

### Output 5
> **Prompt**: "The great battle"
>
> The great battle of my peace's peace,
> And yet well could layise thy lord's son,
> And will of thee, ere, ere thou drink
> Thy friends of friend, wasDidst for both
> A man's hope of thy country's loins;
> And still my foes, for with use of w,
> Thy son full and cut offend.
>
> GREY:
>  moved, bloody one word hast true!
>
> DUKE OF YORK

## 5. Training Logs

Below are the training logs from the 10,000 step run on AWS g5.2xlarge:

```text
Using device: cuda
Total parameters: 1,022,248,704
Model compiled with reduce-overhead mode
Starting training from step 0 to 10000
Effective batch size: 8
step 1/10000 | loss 11.2808
step 50/10000 | loss 6.2186
step 100/10000 | loss 5.7492
...
step 9900/10000 | loss 0.1325
step 9950/10000 | loss 0.2011
step 10000/10000 | loss 0.0969
```

**Final Loss**: ~0.0969

> **Note on Loss Value**: The final loss (~0.09) is significantly lower than the typical range (1.5 - 3.0) for this architecture. This is due to:
> 1.  **Reduced Sequence Length**: We reduced `max_position_embeddings` to **128** (from 2048) to fit on the available compute.
> 2.  **Dataset Size**: The model (~1B parameters) is very large relative to the Tiny Shakespeare dataset, leading to faster convergence and memorization of the short sequences.
>
> Despite this, the generated outputs demonstrate that the model has successfully learned the language structure and style.

For full logs, please refer to `training_log.txt`.
