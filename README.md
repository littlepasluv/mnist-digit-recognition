# Handwritten Digit Recognition with a Neural Network

Train a small neural network that recognises handwritten digits from the MNIST dataset, then improve it with a small convolutional neural network (CNN) and compare the two on the test set. Built with TensorFlow / Keras.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/littlepasluv/mnist-digit-recognition/blob/main/mnist_digit_recognition.ipynb)

> **If the badge does not open:** check that the repository is named `mnist-digit-recognition`, that it is public, and that your default branch is `main`.

## Result: which model is better, and by how much

| Model | Test accuracy | Wrong of 10,000 test images |
| --- | ---: | ---: |
| Dense network (Flatten > Dense 128 ReLU > Dense 10 softmax) | 97.43% | 257 |
| Small CNN (two Conv2D + MaxPooling layers) | **98.72%** | **128** |

**The small CNN is better by 1.29 percentage points of test accuracy** (98.72% against 97.43%). That is 129 fewer mistakes on the 10,000 test images, about half as many errors as the dense network.

Both accuracies are measured on the MNIST **test set** (10,000 images), which is never used for training or validation.

![Test accuracy of both models](images/test_accuracy.png)

## What is included

- `mnist_digit_recognition.ipynb` — the complete, executed notebook with printed outputs and plots.
- `images/` — the plots shown in this README, saved by the notebook.
- `my_digits/` — 30 extra digit images (3 of each digit) supplied by VirtualWorks, used for the extra check at the end.
- `requirements.txt` — the Python packages needed to run the notebook locally.

## Dataset

MNIST, loaded with `tf.keras.datasets.mnist.load_data()`: 60,000 training images and 10,000 test images of handwritten digits, 28 x 28 greyscale pixels. Pixel values are scaled from 0-255 to 0-1.

![First 10 MNIST training images](images/samples.png)

## Method

1. Load MNIST and scale the pixels to 0-1.
2. Train the dense network for 5 epochs with `validation_split=0.1` (54,000 images to learn from, 6,000 for validation).
3. Plot training and validation accuracy and loss.
4. Train the small CNN with the same optimiser (Adam), epochs and validation split.
5. Evaluate both models once on the 10,000 test images.
6. Show five test digits the CNN got wrong.

## Training plots

### Dense network

![Dense network accuracy and loss](images/dense_history.png)

**Yes, a little, from epoch 3 onwards.**

- Training accuracy keeps climbing every epoch, from 92.35% to 98.70%, and training loss keeps falling, from 0.268 to 0.045.
- Validation accuracy flattens out: 97.40% after epoch 2, a best of 97.63% at epoch 4, then a small drop to 97.52% at epoch 5. Validation loss is lowest at epoch 4 (0.0862) and ticks up to 0.0872 at epoch 5.
- So after epoch 3 the two lines move apart. By epoch 5 the network scores 1.18 percentage points higher on the images it trained on than on the validation images it has not seen.

That gap is overfitting: the network is starting to memorise details of the training images that do not help on new ones. It is mild here, because validation accuracy has stopped improving rather than collapsed, but training for more epochs would most likely widen the gap without making the model better. Stopping around epoch 4, or adding dropout, would be the usual fixes.

(In epoch 1 the training accuracy is *below* validation accuracy. That is not a mistake: training accuracy is averaged over the whole epoch while the network is still learning, and validation is measured at the end of the epoch.)

### Small CNN

![Small CNN accuracy and loss](images/cnn_history.png)

**The CNN overfits too, and a little earlier.** Training accuracy rises every epoch to 99.48%, but validation accuracy peaks at 98.98% at epoch 3 and then slips to 98.83% and 98.75%. Validation loss is lowest at epoch 3 (0.0342) and rises to 0.0524 by epoch 5, while training loss keeps falling to 0.0164. On this run, epochs 4 and 5 made the CNN more confident on the training images without helping on unseen ones. Even so, its validation accuracy stays above the dense network's at every epoch.

## Five digits the CNN got wrong

![Five test digits the CNN got wrong](images/cnn_mistakes.png)

What the CNN predicted, and what the image looks like:

1. **Test image #321 — true 2, predicted 7 (96.1% confident).** The 2 has no curved top and almost no flat base, so the shape is one bar and a diagonal stroke, like a 7 with a small hook.
2. **Test image #326 — true 2, predicted 1 (62.8% confident; 36.9% for 2).** A tall upright stroke on a flat base. The model was unsure, and 2 was its second guess. The dense network got this one right.
3. **Test image #340 — true 5, predicted 3 (99.9% confident).** The 5 is written without its top bar, as one S-shaped curve, which is close to the curves of a 3.
4. **Test image #359 — true 9, predicted 4 (52.6% confident).** The loop of the 9 is open at the top, which is exactly how many people write a 4.
5. **Test image #448 — true 9, predicted 8 (99.0% confident).** The tail curls back towards the loop, so the digit looks like it has two loops.

The dense network made the same wrong guess on four of these five images, and 65 test images are wrong for both models. So many of the remaining mistakes are about unusual handwriting, not about one model's design.

One weakness is specific to this trained CNN: reading a **5 as a 3** is its most common mistake by far, 32 of its 128 errors (see the confusion matrix above). The next most common is 9 read as 4, 15 times.

![Confusion matrix of the CNN on the test set](images/cnn_confusion_matrix.png)

## Extra: 30 digits the model has never seen

![CNN predictions on the 30 new digit images](images/my_digits.png)

On these 30 new images the CNN gets **29 of 30** right and the dense network **27 of 30**. The CNN's only miss is `digit_2_3.png`, a 2 with thick strokes and a closed loop, which both models read as an 8. The dense network also reads two of the 1s (drawn with a flag and a base) as a 3 and a 2.

Thirty images is a very small sample, so this is a sanity check, not a second test score. It does point the same way as the MNIST test set: the CNN copes better with handwriting that is a little different from its training data.

## Conclusion

**The small CNN is the better model, by 1.29 percentage points of test accuracy.** That looks small, but it means 129 fewer mistakes on the 10,000 test images: the CNN makes about half as many errors as the dense network (128 against 257). It does this with a similar number of weights (121,930 against 101,770), because its filters look at neighbouring pixels together instead of treating the image as a flat list.

Both accuracies are measured on the test set, which was not used for training or for validation. Both models show mild overfitting by epoch 5, so the next thing to try would be stopping earlier or adding dropout. These numbers come from one training run with a fixed seed; a rerun, especially on a GPU, can differ by a few hundredths of a percentage point.

## How to run

**Google Colab:** click the **Open In Colab** badge above, then choose **Runtime > Run all**. A GPU is optional. The notebook downloads the `my_digits` images from this repository by itself.

**Locally:**

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook mnist_digit_recognition.ipynb
```

## Checklist

- The notebook runs from top to bottom without errors.
- Test accuracy is measured on the test set, not on training data.
- Every plot has a title and axis labels.
- This README says which model is better and by how much.
