# GGIK+: Learned Inverse Kinematics with Graph Attention

This fork of [Generative Graphical Inverse Kinematics](https://github.com/utiasSTARS/generative-graphik) (GGIK) holds the code behind **GGIK+**, a 2025 course project by Calvin Stahoviak and Gabriel Urbaitis. It asks whether GGIK can learn inverse kinematics for arms whose consecutive joint axes are not coplanar. The original GGIK README follows below, unchanged.

**Write-up:** [GGIK+ (PDF)](https://calvinstahoviak.com/papers/ggik-plus.pdf) &middot; LaTeX source in [`paper/`](https://github.com/cjstahoviak/IK-Solving-With-AI-Paper)

<p align="center">
  <img src="assets/ggik_plus_attention_layer.png" width="560" alt="Flow diagram of one GGIK+ graph layer: node positions, node types and edge attributes pass through small networks that produce an attention score, a hidden message and a spatial message, which are summed to update each node.">
</p>

## The idea

GGIK describes a robot as a distance graph: joints are nodes, and each edge carries the distance between two of them. When consecutive joint axes are not coplanar, two mirror-image arms give exactly the same distances, so the graph cannot tell them apart. GGIK+ tried two changes to the equivariant graph network (EGNN) in GGIK's encoder and decoder:

- **Direction vectors.** Each edge also carries the vector between its two joints, $x_j - x_i$, so mirror-image arms get different graphs.
- **Attention-weighted message passing.** A small network scores each edge from the features of both nodes and the edge's attributes. The scores are normalized with a softmax over each node's neighbours and scale both the hidden and the spatial messages before they are summed.

## Results

GGIK and GGIK+ were each trained on two datasets of 5,120 random arms with 5 to 8 joints, one with coplanar joint axes and one without, for 50 epochs. Each of the four models was then tested on 100 random IK problems for each of five commercial arms (UR10, Schunk LWA4P and LWA4D, KUKA iiwa, Franka Panda).

| Model | Trained on | Mean position error | Mean rotation error |
|-------|------------|--------------------:|--------------------:|
| GGIK  | coplanar arms     | 486 mm | 53.5&deg; |
| GGIK  | non-coplanar arms | **415 mm** | **51.0&deg;** |
| GGIK+ | coplanar arms     | 682 mm | 98.7&deg; |
| GGIK+ | non-coplanar arms | 687 mm | 102.2&deg; |

- **GGIK+ did not beat the base model.** It reached a lower KL divergence and total loss than GGIK, but a higher pose loss: it fitted the latent distribution at the expense of accuracy.
- **The base model improved on non-coplanar arms**, even without direction vectors: the mirror-image ambiguity did less harm than expected.
- **The errors are far larger than the published GGIK's** few millimetres. That is a matter of scale: the original was trained on 4,096,000 arms for 300 epochs, and these models on 5,120 for 50, on one GPU. Compare the four models with each other, not with the original paper.

## What is in this fork

- Generation of random arms with non-coplanar joint axes, in `generative_graphik/utils/dataset_generation.py`, backed by the [`GraphIK`](https://github.com/gvurbaitis/GraphIK/tree/generative_ik) submodule (branch `generative_ik`)
- The accuracy, timing and loss-curve experiments and plots from the write-up, under `experiments/`
- Conda environments for GPU and CPU-only setups (`environment*.yml`)

The GGIK+ network changes themselves (labelled `egat` in the experiment plots) are not in this repository.

---

# generative-graphIK
Code for paper on [Generative Graphical Inverse Kinematics](https://arxiv.org/abs/2209.08812).

## Installation
Install matching versions of [PyTorch](https://pytorch.org/get-started/previous-versions/#v1101:~:text=org/whl/cpu-,v1.10.1,-Conda) and [PyTorch-Geometric](https://pytorch-geometric.readthedocs.io/en/2.0.3/notes/installation.html). We used `torch-1.10.1` and `torch-geometric-2.0.4` but other versions should work as well. 

After installing the above:
```
pip install -e .
```

## Generate a dataset and train
```
./train.sh <yourmodelname> <yourdatasetname>
```

See `./generative-graphik/generative_graphik/args/parser.py` for more details on data generation and model parameters.

## Modifying data generation
To modify the training data, modify lines 29-35 of `train.sh`.

To train on specific robots:
```
    python -u ${SRC_PATH}/generative_graphik/utils/dataset_generation.py \
        --id "${DATASET_NAME}" \
        --robots ur10 kuka panda lwa4d lwa4p \
        --num_examples 512000 \
        --max_examples_per_file 512000 \
        --goal_type pose \
        --randomize False
```

To train on random robots of DOFs 6 and 7:
```
    python -u ${SRC_PATH}/generative_graphik/utils/dataset_generation.py \
        --id "${DATASET_NAME}" \
        --robots revolute_chain \
        --dof 7 6 \
        --num_examples 512000 \
        --max_examples_per_file 512000 \
        --goal_type pose \
        --randomize True \
        --randomize_percentage 0.4
```

## Modifying hyperparameters
To modify the model parameters, modify lines 43-77 of `train.sh`.
