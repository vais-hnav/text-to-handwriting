# Data Collection Guide

This document explains how to prepare handwriting reference samples for the
finished app.

## Goal

Reference samples should show handwriting style clearly:

- letter shapes
- spacing
- slant
- stroke thickness
- line consistency

## Recommended Format

Use:

```text
PNG or JPG
```

Prefer PNG when possible because it avoids compression artifacts.

## Page And Background

Use:

- plain white paper
- dark blue or black pen
- good lighting
- no shadows across the text
- no ruled lines if possible

Avoid:

- tilted photos
- blurry images
- strong shadows
- patterned paper
- low contrast writing

## What To Write

Use short words or short handwritten lines. The current app works best when the
reference images are narrow enough to be resized into DiffusionPen's native
`256x64` style window without crushing the writing too much.

Useful starter text:

```text
hello
world
machine
learning
sample text
```

## Labelled Samples

A labelled sample means:

```text
handwriting image + exact text written in that image
```

Example:

```text
image: a cropped handwritten line
transcription: bye see you
```

This is the correct format for a future supervised dataset because the computer
gets both the image and the ground-truth text label.

Important: uploading a label does not instantly retrain DiffusionPen. During
current inference, DiffusionPen mainly uses the uploaded image as a style
reference. The saved text label helps us build a clean dataset for later
fine-tuning, evaluation, and quality checks.

For best current output quality, labelled samples should still be:

- short
- cleanly cropped
- written by one person
- made with the same pen style
- matched exactly by the typed transcription

## How Many Samples

Start with:

```text
1 to 5 clear images
```

Best quality usually comes from:

```text
3 to 5 images from the same writer and same pen style
```

## Crop Rules

Crop each sample so:

- one word or one short line is visible
- there is a small margin around the text
- extra background is removed
- the image is not rotated
- the text is dark and the background is bright

## Naming Convention

Place files in:

```text
data/reference_samples/
```

Use simple lowercase names:

```text
sample_01.png
sample_02.png
sample_03.png
```

Do not include personal IDs or sensitive information in filenames.

## Current App Behavior

The app duplicates your uploaded references until it has 5 style images because
the DiffusionPen style path expects 5 reference slots.

Examples:

- upload 1 image -> app repeats it 5 times
- upload 3 images -> app repeats some of them to reach 5
- upload 5 or more images -> app uses the first 5

Labelled samples are shown first in the app and are preferred first during
generation. This helps because labelled samples are usually cleaner,
better-controlled references.

## Practical Tips

- keep all uploaded references from the same handwriting style
- avoid mixing print-style and cursive samples in one run
- avoid very long full-page photos for now
- short, clean crops work better than wide notebook snapshots
- dark ink on white paper gives the model the clearest signal

## Safety Reminder

Use only your own handwriting or samples you have permission to use. This
project must not be used for impersonation, forged signatures, or deceptive
documents.
