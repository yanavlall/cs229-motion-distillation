# Size Doesn't Matter: Motion-Based Guidance for Video Understanding

Stanford CS229 final project (Fall 2025). A teacher-student distillation pipeline that uses a compact, pose-derived motion network to improve a large video-language model on action recognition.

## TL;DR

Video models like X-CLIP rely heavily on appearance (objects, backgrounds, coarse pose), but humans recognize actions from skeletal motion alone. We built a ~1M-parameter motion teacher that extracts joint velocities from pose data and produces soft pseudo-labels to supervise a frozen X-CLIP student. On UCF-101, this gets 91.1% top-1 accuracy in a 2-shot setting, outperforming prior motion-based baselines (MoCLIP-Lite) at comparable parameter scale.

## Pipeline

1. **Pose extraction** — RT-DETR detects people, ViTPose extracts 17 COCO joints per frame
2. **Motion features** — normalized joint velocities + speeds, yielding a 51-D per-frame motion vector
3. **Motion teacher** — transformer encoder + gated attention MIL pooling, trained on UCF-101 with label smoothing
4. **Student distillation** — multi-head architecture on a frozen X-CLIP backbone; one head for ground-truth labels, one for teacher soft labels

## Results (UCF-101 Top-1)

| Method | Accuracy |
|---|---|
| X-CLIP zero-shot | 72.0 |
| Few-shot X-CLIP (k=2) | 86.7 |
| Motion teacher only | 79.4 |
| **Motion teacher + X-CLIP (k=2)** | **91.1** |
| Motion teacher + X-CLIP (k=8) | 94.7 |
| MoCLIP-Lite (prior baseline) | 89.2 |

Full results, ablations, and confusion-matrix analysis in `report.pdf`.

## Files

- `UCF101_speed.ipynb` — pose extraction and motion-vector computation notebook (RT-DETR + ViTPose preprocessing)
- `train_pose_mil.py` — motion teacher training (transformer encoder + gated attention MIL pooling)
- `baseline1_fewshot.py` — few-shot X-CLIP baseline
- `baseline2_zeroshot.py` — zero-shot X-CLIP baseline
- `baseline3_fullsupervised.py` — fully supervised X-CLIP upper bound
- `run_experiments.py` — teacher-student distillation training and evaluation
- `visualize_confusion_matrices.py` — error analysis on class confusions
- `visualize_tsne_k8.py` — feature geometry comparison between X-CLIP and motion-teacher spaces

## Stack

PyTorch, HuggingFace Transformers, X-CLIP, RT-DETR, ViTPose, NumPy, SciPy, scikit-learn.

## Team

Ayaan Malik, Miko Rimer, Yanav Lall.
