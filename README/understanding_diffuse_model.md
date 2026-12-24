# Generative Image Models

## 1. Core Terminology

| Term                       | What is it?                                                                                             |                       Can generate images by itself? |
| -------------------------- | ------------------------------------------------------------------------------------------------------- | ---------------------------------------------------: |
| **Model Architecture**     | The neural-network design, such as U-Net or Transformer/DiT                                             |                                                    ❌ |
| **Diffusion / Flow Model** | A generative model that learns to transform noise into an image using a diffusion or flow-based process | ✅ When trained and combined with required components |
| **Checkpoint**             | Saved trained weights of a model; may contain the complete model or several model components            |   ✅ Usually, if all required components are included |
| **LoRA**                   | A small set of learned weight modifications applied to a trained model                                  |                                                    ❌ |
| **Safetensors**            | A file format used to safely store model weights, checkpoints, LoRAs, VAEs, text encoders, etc.         |                                                    ❌ |

### Simple Relationship

```text
Model Architecture
       │
       │  e.g. U-Net / Transformer / DiT
       ▼
Generative Method
       │
       │  e.g. Diffusion / Rectified Flow
       ▼
     Training
       │
       ▼
 Trained Weights
       │
       ▼
   Checkpoint
       │
       ├── + LoRA
       ├── + LoRA
       └── + LoRA
```

A `.safetensors` file is simply a **container/file format** for storing tensors. Therefore, a `.safetensors` file could contain a checkpoint, diffusion-model weights, a LoRA, a VAE, or a text encoder.

---

## 2. Major Generative Image Model Families

```text
Generative Image Models
│
├── GANs
│   ├── StyleGAN
│   └── CycleGAN
│
├── Diffusion / Flow Models
│   ├── Stable Diffusion 1.x / 2.x
│   ├── SDXL
│   ├── Stable Diffusion 3 / 3.5
│   ├── FLUX.1
│   └── FLUX.2
│
└── Autoregressive Models
    └── Generate image representations sequentially
```

### GANs

**Generative Adversarial Networks (GANs)** use two competing neural networks:

```text
Generator
    ↓
Generated Image
    ↓
Discriminator
    ↓
Real or Fake?
```

Examples include **StyleGAN** and **CycleGAN**.

### Diffusion / Flow Models

These models generate images by progressively transforming an initial noisy representation into a meaningful image.

Modern models may use **diffusion**, **flow matching**, or **rectified flow** rather than exactly the same mathematical process.

Examples include:

* Stable Diffusion 1.x / 2.x
* SDXL
* Stable Diffusion 3 / 3.5
* FLUX.1
* FLUX.2

### Autoregressive Models

Autoregressive image models generate an image representation sequentially, predicting the next token or representation based on previous ones.

---

## 3. U-Net vs Transformer Architecture

Diffusion and flow models can use different neural-network architectures.

### U-Net-Based Models

Earlier Stable Diffusion generations primarily use a **U-Net** architecture for denoising.

```text
Stable Diffusion 1.x
        │
Stable Diffusion 2.x
        │
       SDXL
        │
        ▼
      U-Net
```

### Transformer-Based Models

Newer image-generation models increasingly use transformer architectures.

```text
Stable Diffusion 3 / 3.5
        │
        ▼
      MMDiT
  (Transformer)

FLUX.1 / FLUX.2
        │
        ▼
Transformer-based
flow architecture
```

Therefore:

```text
U-Net / Transformer / DiT
        =
Neural-network architecture

Diffusion / Flow / Rectified Flow
        =
Generative/training formulation

Checkpoint
        =
Saved trained weights

LoRA
        =
Small learned adaptation

Safetensors
        =
File format for storing weights
```

---

## 4. Checkpoint vs LoRA

A **checkpoint** contains the main trained model weights.

```text
Model Architecture
       ↓
    Training
       ↓
   Checkpoint
```

A **LoRA (Low-Rank Adaptation)** contains a much smaller set of learned modifications that can be applied to an existing trained model.

```text
Base Checkpoint
      │
      ├── + Character LoRA
      ├── + Style LoRA
      ├── + Lighting LoRA
      └── + Architecture LoRA
```

The base model can work without a LoRA.

A LoRA normally **cannot work without a compatible base model**.

---

## 5. Checkpoints in ComfyUI

In ComfyUI, the word **checkpoint** often refers to a packaged model containing several components.

For example:

```text
Checkpoint
│
├── MODEL
│   └── U-Net / Transformer weights
│
├── CLIP / Text Encoder
│
└── VAE
```

Therefore, a **Load Checkpoint** node can often provide:

```text
Load Checkpoint
      │
      ├── MODEL
      ├── CLIP
      └── VAE
```

Some newer models, particularly FLUX workflows, may distribute these components separately:

```text
Diffusion / Flow Model
        +
Text Encoder
        +
VAE / Autoencoder
        =
Complete Generation Pipeline
```

This is why ComfyUI has separate directories and loaders such as:

```text
models/checkpoints/
models/diffusion_models/
models/loras/
models/vae/
models/text_encoders/
```

---

## 6. Diffusion / Flow Models for an 8 GB GPU

The following is a practical guide for an **RTX 4070 Laptop GPU with 8 GB VRAM**. Actual memory requirements depend on resolution, precision, quantization, ComfyUI workflow, attention implementation, and CPU/RAM offloading.

| Model               | 8 GB VRAM                              | Relative Speed                  | Quality / Capability   | Suggested Use                             |
| ------------------- | -------------------------------------- | ------------------------------- | ---------------------- | ----------------------------------------- |
| **SD 1.5**          | 🟢 Excellent                           | Very fast                       | Good                   | Lightweight workflows and experimentation |
| **SDXL**            | 🟢 Good                                | Fast                            | Very good              | General-purpose local generation          |
| **SD 3.5 Medium**   | 🟡 Possible                            | Moderate                        | Very good              | Prompt-following experiments              |
| **FLUX.1 Schnell**  | 🟢/🟡 Good with optimized weights      | Fast for FLUX                   | Very good              | Faster FLUX generation                    |
| **FLUX.1 Dev FP8**  | 🟡 Tight                               | Slow                            | Excellent              | Higher-quality FLUX generation            |
| **FLUX.2 Klein 4B** | 🟢 Good fit with appropriate precision | Fast                            | Excellent for its size | Newer FLUX experimentation                |
| **FLUX.2 Klein 9B** | 🟡 Tight                               | Slower                          | Higher capability      | Quantization and/or offloading            |
| **FLUX.2 Dev 32B**  | 🔴 Poor fit                            | Very slow with heavy offloading | Very high capability   | Not recommended for normal 8 GB local use |

### Practical Choices for 8 GB VRAM

For an RTX 4070 Laptop GPU with 8 GB VRAM:

```text
Want maximum compatibility / LoRAs?
        ↓
      SDXL

Want something very lightweight?
        ↓
      SD 1.5

Want modern FLUX with reasonable hardware requirements?
        ↓
 FLUX.2 Klein 4B

Want FLUX.1 quality and can accept slower generation?
        ↓
 FLUX.1 Dev FP8

Want full FLUX.2 Dev?
        ↓
Not practical for normal 8 GB VRAM use
```

## 7. Quick Mental Model

The simplest way to remember everything is:

```text
Architecture = Design of the brain
      │
      │  U-Net / Transformer / DiT
      ▼
Model = The AI system
      │
      │  SDXL / FLUX / etc.
      ▼
Checkpoint = Learned knowledge
      │
      │  Billions of trained parameters
      ▼
LoRA = Small learned modification
      │
      │  Style / character / concept / behavior
      ▼
Safetensors = File used to store the weights
```

In short:

> **Architecture defines the model's structure. A checkpoint stores what the model learned. A LoRA modifies what the trained model does. Safetensors is simply a format used to store those weights.**
