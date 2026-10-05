# Final STEGO Auditing Writeup & Pipeline Discoveries

## 1. The Core Objective
The goal of this investigation was to evaluate the `stego_colocated` pipeline for zero-shot liver segmentation and diagnose why attempting to "improve" the loss function or add traditional regularization techniques (like Cluster Probes or CRF) degraded the final evaluation metric.

## 2. The 86.72% Frozen Baseline Champion
Our rigorous testing confirmed that the **Frozen Baseline (86.72% Liver IoU)** is mathematically superior to all trained STEGO configurations for this specific task.
*   **Why it works:** The frozen BiomedCLIP features already possess a smooth, continuous probability gradient separating different biological tissues.
*   **The Rescue Mechanism:** The pipeline relies on a spatial `Guided Filter` (size=25) to smooth out the edges of the initial soft predictions. Because the frozen features are continuously distributed (soft margins), the Guided Filter works perfectly.

## 3. Ablation & Failure Analysis

### A. The Contrastive Loss "Confidence Trap" (83.92%)
When we allow the STEGO head to train using the `ContrastiveCorrelationLoss`, it pulls similar pixels closer together and pushes dissimilar pixels further apart.
*   **The Flaw:** While this creates beautiful, sharp clusters, it builds massive "probability cliffs" (e.g., 99.9% probability of Liver directly adjacent to 0.1% probability of Background).
*   **The Consequence:** The Guided Filter fails completely on sharp cliffs. Without soft gradients to process, the filter cannot physically smooth the mask, leading to jagged, pixelated liver predictions and a degraded IoU.

### B. The Cross-Domain Negative Degradation (83.59%)
Introducing Lung CT scans as a negative dataset successfully pushed Liver features away from Lung features.
*   **The Flaw:** By forcing the model to aggressively discriminate, the probability cliffs became even steeper. 
*   **The Consequence:** The sharper the feature space, the worse the Guided Filter performs, leading to a further drop in IoU.

### C. The CRF (Conditional Random Field) Collapse (82.90%)
We injected `ContrastiveCRFLoss` to enforce spatial smoothness.
*   **The Flaw:** CRF penalizes the model when adjacent pixels with identical intensity (Hounsfield Units) are assigned different classes. Because the Liver and the adjacent Spleen share identical physical density (HU) on a CT scan, the CRF forces the model to merge them.
*   **The Consequence:** Massive "organ fusion," causing the Liver mask to bleed into the Spleen and devastating the precision metric.

### D. The Phantom Cluster Loss (46.88%)
The original pipeline implemented a `ClusterLookup` loss to regularize the features.
*   **The Discovery:** The original codebase passed `.detach()` on the feature embeddings before feeding them to the Cluster Probe. **The cluster loss was a complete phantom observer.** Zero gradients ever reached the network weights.
*   **The Active Test:** When we removed `.detach()` and forced the gradients to flow, the cluster centroids overpowered the contrastive loss, triggering an immediate and catastrophic **mode collapse**. The network mapped all pixels to identical vectors, dropping the IoU to 46.88%.

## 4. Final Conclusion
Every attempt to sharpen the feature space, cluster the outputs, or enforce intensity-based smoothness fundamentally breaks the delicate, soft probability gradients required by the Guided Filter rescue step. The **Frozen BiomedCLIP features** provide the perfect balance of semantic distinction and spatial softness, allowing the downstream filter to extract an 86.72% zero-shot Liver IoU without a single step of training.
